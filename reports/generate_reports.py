"""Regenerate every report that needs only files committed to this repo.

Run from the project root:  PYTHONPATH=. python reports/generate_reports.py
Latency depends on the machine; the retrained US model can vary across library versions.
"""
import collections, csv, json, platform, subprocess, sys, tempfile, time
from pathlib import Path

import torch

from src.models.factory import build_model
from src.translation.predict import translate
from src.translation.small_transformer import load_model

OUT = Path("reports")
CONF, TRANS = "models/best_conformer.pt", "models/translation_small_transformer.pt"


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pair(r):
    return r["gloss_text"].strip(), r["arabic_text"].strip()


def run(*args):
    subprocess.run([sys.executable, *args], check=True, stdout=subprocess.DEVNULL)


conf = torch.load(CONF, map_location="cpu", weights_only=False)
tm, sv, tv, tck = load_model(TRANS, torch.device("cpu"))

# I02 signer prefixes, I08 overlap
signers, overlap = {}, {}
for name, d in (("translation_SI", "data/translation"), ("manifests_US", "data/manifests_us")):
    sp = {s: rows(f"{d}/{s}.csv") for s in ("train", "dev", "test")}
    signers[name] = {s: dict(sorted(collections.Counter(r["sample_id"].split("_")[0] for r in v).items()))
                     for s, v in sp.items()}
    ids = {s: {r["sample_id"] for r in v} for s, v in sp.items()}
    pairs = {s: {pair(r) for r in v} for s, v in sp.items()}
    gl = {r["gloss_text"].strip() for r in sp["train"]}
    ar = {r["arabic_text"].strip() for r in sp["train"]}
    overlap[name] = {"rows": {s: len(v) for s, v in sp.items()},
                     "shared_sample_ids": {f"train_{s}": len(ids["train"] & ids[s]) for s in ("dev", "test")}}
    for s in ("dev", "test"):
        v = sp[s]
        overlap[name][f"{s}_rows_found_in_train_pct"] = {
            "gloss": round(100 * sum(r["gloss_text"].strip() in gl for r in v) / len(v), 2),
            "arabic": round(100 * sum(r["arabic_text"].strip() in ar for r in v) / len(v), 2),
            "pair": round(100 * sum(pair(r) in pairs["train"] for r in v) / len(v), 2)}
dump("I02_signer_ids.json", {
    "caveat": "Prefix of sample_id is taken to be the signer ID. data/translation holds a reduced set of "
              "pairs, NOT the full recognition split (documented as 10000/1000/4000), so this does not "
              "prove signer independence. data/manifests/*.csv is needed for that.",
    "signer_counts": signers})
dump("I08_sentence_overlap.json", overlap)

# I04 vocabulary (same format as Vocab.save)
dump("I04_gloss_vocab.json", {"id_to_gloss": conf["vocab"]})

# I07 + I13 translation test (repo's own evaluator)
run("src/translation/evaluate_transformer.py", "--checkpoint", TRANS, "--device", "cpu",
    "--out-eval", str(OUT / "I07_translation_eval.json"),
    "--out-pred", str(OUT / "I13_translation_predictions.csv"))
train_pairs = {pair(r) for r in rows("data/translation/train.csv")}
test = rows("data/translation/test.csv")
preds = rows(OUT / "I13_translation_predictions.csv")
seen = collections.defaultdict(list)
for r, p in zip(test, preds):
    seen["pair_in_train" if pair(r) in train_pairs else "pair_not_in_train"].append(
        p["reference"].strip() == p["prediction"].strip())
ev = json.loads((OUT / "I07_translation_eval.json").read_text())
ev["exact_match_by_overlap"] = {k: {"n": len(v), "exact_match": sum(v) / len(v)} for k, v in seen.items()}
dump("I07_translation_eval.json", ev)

# I14 unseen sentences: the committed model is not used; a fresh one is trained on the US train split
with tempfile.TemporaryDirectory() as tmp:
    data, ck = f"{tmp}/data", f"{tmp}/us.pt"
    run("src/translation/build_translation_data.py", "--manifest-dir", "data/manifests_us", "--out-dir", data)
    run("src/translation/train_transformer.py", "--data-dir", data, "--out", ck, "--device", "cpu")
    us = {"note": "Translation only (gold gloss input). Same architecture and default settings, retrained "
                  "on data/manifests_us/train.csv. n=50 per split, so treat as indicative."}
    for s in ("dev", "test"):
        run("src/translation/evaluate_transformer.py", "--checkpoint", ck, "--data-dir", data, "--split", s,
            "--device", "cpu", "--out-eval", f"{tmp}/{s}.json", "--out-pred", str(OUT / f"I14_us_{s}_predictions.csv"))
        us[s] = json.loads(Path(f"{tmp}/{s}.json").read_text())
        us[s]["checkpoint"] = "retrained on US split (not committed)"
    dump("I14_us_translation_eval.json", us)

# I10 parameters, I11 latency (CPU)
T, F, V = 187, conf["input_dim"], len(conf["vocab"])
cm = build_model(conf["config"]["model"], F, V)
cm.load_state_dict(conf["model"])
bm = build_model({"name": "bilstm_ctc"}, F, V)
models = {"conformer_ctc": cm, "bilstm_ctc_defaults_untrained": bm, "small_transformer_translator": tm}
dump("I10_parameter_counts.json", {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()})


def timed(fn, n=30):
    for _ in range(3):
        fn()
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ms.append(1000 * (time.perf_counter() - t))
    ms.sort()
    return {"median_ms": round(ms[n // 2], 2), "p95_ms": round(ms[int(n * .95)], 2),
            "sequences_per_s": round(1000 / (sum(ms) / n), 2)}


torch.manual_seed(0)
x, lens = torch.randn(1, T, F), torch.tensor([T])
with torch.no_grad():
    lat = {k: timed(lambda m=m: m.eval()(x, lens)) for k, m in list(models.items())[:2]}
glosses = [r["gloss_text"] for r in test[:30]]
it = iter(glosses * 2)
lat["small_transformer_translator"] = timed(
    lambda: translate(next(it), tm, sv, tv, torch.device("cpu"), 64))
dump("I11_latency.json", {
    "hardware": {"device": "cpu", "machine": platform.machine(), "torch_threads": torch.get_num_threads(),
                 "torch": torch.__version__},
    "input": f"batch 1, {T} random frames x {F} features (recognizers); one test gloss (translator)",
    "excluded": "video decoding, MediaPipe pose extraction, normalization, CTC decoding",
    "results": lat})

# I15 configuration and seeds as stored in the checkpoints
dump("I15_training_configuration.json", {
    "conformer": {"stored_config": conf["config"], "input_dim": F, "vocab_size": V,
                  "best_epoch": conf["epoch"], "dev_wer": conf["dev_wer"],
                  "colab_overrides_not_in_config": {"batch_size": 16, "max_len": 400, "epochs": 30, "lr": 3e-4}},
    "translator": {"model_config": tck["model_config"], "best_epoch": tck["epoch"], "dev_loss": tck["dev_loss"],
                   "script_defaults": {"seed": 42, "epochs": 50, "batch_size": 32, "lr": 3e-4,
                                       "weight_decay": 0.01, "grad_clip": 1.0}},
    "note": "Script defaults and notebook overrides are read from the code; the checkpoints do not prove "
            "which command-line values were used. Exact library versions of the training runs are not recorded."})
