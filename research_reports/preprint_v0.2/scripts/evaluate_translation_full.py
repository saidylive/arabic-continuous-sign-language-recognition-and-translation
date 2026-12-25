"""Gloss-to-Arabic on the full SI dev/test manifests, from reference and from recognizer-predicted glosses.

  PYTHONPATH=. python .../evaluate_translation_full.py --manifests DIR/data/manifests \
      --mt5 DIR/runs_translation/mt5_gloss2arabic --recognition 10_RECOGNITION_PREDICTIONS.jsonl --out-dir DIR

Settings follow the training notebooks: mT5 prefix, 64 input / 64 new tokens, greedy. Nothing is tuned.
Rewrites 11/12; the US subset rows already in 11/12 (from build_evidence.py) are kept.
"""
import argparse, collections, csv, json
from pathlib import Path

import jiwer, numpy as np, sacrebleu, torch

from src.translation.gloss_to_arabic import PROMPT_PREFIX
from src.translation.predict import translate
from src.translation.small_transformer import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--manifests", required=True); ap.add_argument("--mt5", required=True)
ap.add_argument("--recognition"); ap.add_argument("--out-dir", required=True)
ap.add_argument("--cache", default="translation_cache.json")
a = ap.parse_args()
out = Path(a.out_dir)
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
D = {s: rows(f"{a.manifests}/{s}.csv") for s in ("train", "dev", "test")}
torch.set_num_threads(4)
cache = json.loads(Path(a.cache).read_text(encoding="utf-8")) if Path(a.cache).exists() else {"mt5": {}, "small": {}}

recognized = {}
if a.recognition:
    for line in open(a.recognition, encoding="utf-8"):
        p = json.loads(line)
        if p["decoder"] == "greedy":
            recognized.setdefault(p["model"], {})[p["sample_id"]] = p["prediction"]

jobs = [("dev", "reference gloss", [r["gloss_text"] for r in D["dev"]]), ("test", "reference gloss", [r["gloss_text"] for r in D["test"]])]
jobs += [("test", f"predicted gloss ({m}, greedy)", [p[r["sample_id"]] for r in D["test"]]) for m, p in recognized.items()]
need = sorted({g for _, _, gs in jobs for g in gs if g.strip()})

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.mt5)
mt5 = AutoModelForSeq2SeqLM.from_pretrained(a.mt5).eval()
todo = [g for g in need if g not in cache["mt5"]]
for i in range(0, len(todo), 32):
    chunk = todo[i:i + 32]
    enc = tok([PROMPT_PREFIX + g for g in chunk], return_tensors="pt", padding=True, truncation=True, max_length=64)
    with torch.no_grad():
        cache["mt5"].update(zip(chunk, tok.batch_decode(mt5.generate(**enc, max_new_tokens=64, num_beams=1), skip_special_tokens=True)))
    Path(a.cache).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    print(f"mt5 {min(i + 32, len(todo))}/{len(todo)}", flush=True)
tm, sv, tv, _ = load_model("models/translation_small_transformer.pt", torch.device("cpu"))
for g in need:
    if g not in cache["small"]:
        cache["small"][g] = translate(g, tm, sv, tv, torch.device("cpu"), 64)
Path(a.cache).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

table = collections.defaultdict(collections.Counter)
for r in D["train"]:
    table[r["gloss_text"]][r["arabic_text"]] += 1
exact_lk = lambda g: table[g].most_common(1)[0][0] if g in table else ""
near = {}
def nearest_lk(g):
    if g in table or not g.strip():
        return exact_lk(g)
    if g not in near:
        n = len(g.split())
        near[g] = min(table, key=lambda k: (jiwer.wer(g, k) * n, k))
    return exact_lk(near[g])

systems = {"mT5-small (Drive checkpoint)": lambda g: cache["mt5"].get(g, ""),
           "small_transformer (committed checkpoint)": lambda g: cache["small"].get(g, ""),
           "phrase_lookup_exact": exact_lk, "phrase_lookup_nearest_gloss": nearest_lk}
bleu, chrf = sacrebleu.BLEU(), sacrebleu.CHRF()
def score(ref, hyp):
    ex = np.array([r.strip() == h.strip() for r, h in zip(ref, hyp)], float)
    boot = ex[np.random.default_rng(42).integers(0, len(ex), (2000, len(ex)))].mean(1)
    return [len(ref), round(bleu.corpus_score(hyp, [ref]).score, 4), round(chrf.corpus_score(hyp, [ref]).score, 4),
            round(jiwer.cer(ref, hyp), 6), round(ex.mean(), 6), round(np.quantile(boot, .025), 4), round(np.quantile(boot, .975), 4)]

old = [r for r in csv.reader(open(out / "11_TRANSLATION_RESULTS.csv", encoding="utf-8"))]
header, keep = old[0], [r for r in old[1:] if r[1] == "US"]
oldp = [l for l in open(out / "12_TRANSLATION_PREDICTIONS.jsonl", encoding="utf-8") if json.loads(l)["track"] == "US"]
seen = {(r["gloss_text"], r["arabic_text"]) for r in D["train"]}
res, preds = [], []
for split, inp, glosses in jobs:
    ref = [r["arabic_text"] for r in D[split]]
    for name, fn in systems.items():
        hyp = [fn(g) for g in glosses]
        note = "full SI manifest; closed-phrase"
        res.append([name, "SI", split, inp, "all", *score(ref, hyp), "VERIFIED", note])
        for label, flag in (("pair_in_train", True), ("pair_not_in_train", False)):
            idx = [i for i, r in enumerate(D[split]) if ((r["gloss_text"], r["arabic_text"]) in seen) == flag]
            if idx:
                res.append([name, "SI", split, inp, label, *score([ref[i] for i in idx], [hyp[i] for i in idx]), "VERIFIED", note])
        if split == "test":
            for sg in sorted({r["sample_id"][:2] for r in D[split]}):
                idx = [i for i, r in enumerate(D[split]) if r["sample_id"][:2] == sg]
                res.append([name, "SI", split, inp, f"signer_{sg}", *score([ref[i] for i in idx], [hyp[i] for i in idx]), "VERIFIED", note])
        preds += [{"system": name, "track": "SI", "split": split, "sample_id": r["sample_id"], "input": inp,
                   "gloss": g, "reference": r["arabic_text"], "prediction": h} for r, g, h in zip(D[split], glosses, hyp)]
# the notebook's selection subset: first 300 dev rows
ref = [r["arabic_text"] for r in D["dev"][:300]]
res.append(["mT5-small (Drive checkpoint)", "SI", "dev_first300", "reference gloss", "all",
            *score(ref, [cache["mt5"][r["gloss_text"]] for r in D["dev"][:300]]), "VERIFIED", "reproduces the model-selection subset"])
for n in ("any system trained on US (unseen sentences) with mT5", "predicted gloss to Arabic, US", "video to Arabic (from raw video)"):
    res.append([n, "", "", "", "", "", "", "", "", "", "", "", "MISSING", "see 19_MISSING_EVIDENCE_REGISTER.md"])
with open(out / "11_TRANSLATION_RESULTS.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(header); w.writerows(res + keep)
with open(out / "12_TRANSLATION_PREDICTIONS.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
    f.writelines(oldp)
