"""Merge probe results, measured latency (trained BiLSTM, mT5) and verified training times into the tables.

  PYTHONPATH=. python .../merge_results.py --drive DRIVE_COPY --probes DIR_WITH_zero_* --data DIR_WITH_data/
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np, torch

from src.models.factory import build_model
from src.translation.gloss_to_arabic import PROMPT_PREFIX

ap = argparse.ArgumentParser()
ap.add_argument("--drive", required=True); ap.add_argument("--probes", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args()
P = Path("research_reports/preprint_v0.2")
read = lambda p: list(csv.reader(open(p, encoding="utf-8")))

probe = []
for z in ("lips", "body", "hands_only"):
    d = Path(a.probes) / f"zero_{z}"
    r = read(next(d.glob("09_*.csv")))
    head, probe_rows = r[0], [[z, *x] for x in r[1:]]
    probe += probe_rows
csv.writer(open(P / "09c_LANDMARK_MASKING_PROBE.csv", "w", newline="")).writerows([["blanked_block", *head], *probe])

torch.set_num_threads(4)
rng = np.random.default_rng(0)
ck = torch.load(f"{a.drive}/runs/checkpoints/best.pt", map_location="cpu")
bi = build_model(ck["config"]["model"], ck["input_dim"], len(ck["vocab"])).eval(); bi.load_state_dict(ck["model"])

def bench(fn, n, warm):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append(1000 * (time.perf_counter() - s))
    t = np.array(t)
    return [round(t.mean(), 3), round(float(np.median(t)), 3), round(float(np.percentile(t, 95)), 3), round(t.std(), 3), n, warm]

perf = read(P / "15_COMPUTATIONAL_PERFORMANCE.csv")
new = {}
with torch.no_grad():
    for T in (64, 187, 400):
        x, L = torch.from_numpy(rng.standard_normal((1, T, 172)).astype(np.float32)), torch.tensor([T])
        new[f"bilstm_forward_T{T}"] = ["latency_ms", *bench(lambda: bi(x, L), 100, 10), "VERIFIED", "random input; trained weights"]
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    m = f"{a.drive}/runs_translation/mt5_gloss2arabic"
    tok, mt5 = AutoTokenizer.from_pretrained(m), AutoModelForSeq2SeqLM.from_pretrained(m).eval()
    gl = [r["gloss_text"] for r in csv.DictReader(open(f"{a.data}/data/manifests/test.csv", encoding="utf-8"))][:60]
    it = iter(gl * 3)
    new["mt5_greedy_one_sentence"] = ["latency_ms", *bench(
        lambda: mt5.generate(**tok([PROMPT_PREFIX + next(it)], return_tensors="pt"), max_new_tokens=64), 50, 5),
        "VERIFIED", "real SI test glosses"]
    params = sum(p.numel() for p in mt5.parameters() if p.requires_grad)
drop = {"bilstm_training_minutes", "conformer_training_minutes", "translation_training_minutes"}
out = [perf[0]] + [[r[0], *new.pop(r[0])] if r[0] in new else r for r in perf[1:] if r[0] not in drop]
pad = lambda r: r + [""] * (len(perf[0]) - len(r))
out += [[k, *v] for k, v in new.items()]
for name, n, f in (("bilstm", 30, "runs/training_history.csv"), ("conformer", 30, "runs_conformer/training_history.csv"),
                   ("mt5", 15, "runs_translation/translation_history.csv")):
    sec = [float(r["sec"]) for r in csv.DictReader(open(f"{a.drive}/{f}"))]
    out.append([f"{name}_training", "training_time_min", round(sum(sec) / 60, 2), round(float(np.median(sec)) / 60, 3), "", "",
                len(sec), "", "VERIFIED", f"sum of per-epoch seconds in {f}; median column = one epoch; Colab Tesla T4"])
for name, path in (("bilstm_best.pt", "runs/checkpoints/best.pt"), ("mt5_model.safetensors", "runs_translation/mt5_gloss2arabic/model.safetensors")):
    out.append([name, "checkpoint_bytes", Path(f"{a.drive}/{path}").stat().st_size, "", "", "", "", "", "VERIFIED", "Drive"])
out.append(["mt5", "trainable_parameters", params, "", "", "", "", "", "VERIFIED", ""])
csv.writer(open(P / "15_COMPUTATIONAL_PERFORMANCE.csv", "w", newline="")).writerows([pad(r) for r in out])
print(params, [r for r in out if r[0].startswith(("bilstm_forward", "mt5_greedy"))])
