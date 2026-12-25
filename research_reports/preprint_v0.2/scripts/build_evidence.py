"""Build the machine-readable evidence from files committed to this repository.

Run from the project root:  PYTHONPATH=. python research_reports/preprint_v0.2/scripts/build_evidence.py
Needs torch, numpy, pandas, pyyaml, jiwer, sacrebleu. Nothing here reads the pose data.
"""
import collections, csv, hashlib, json, platform, re, resource, statistics, subprocess, time
from pathlib import Path

import jiwer, numpy as np, sacrebleu, torch

from src.features.normalize_pose import process
from src.models.factory import build_model
from src.training.decode import beam_search_decode_ids, greedy_decode_ids
from src.translation.predict import translate
from src.translation.small_transformer import load_model

OUT = Path("research_reports/preprint_v0.2")
CONF, TRANS = "models/best_conformer.pt", "models/translation_small_transformer.pt"
SETS = {"SI": "data/translation", "US": "data/manifests_us"}
SPLITS = ("train", "dev", "test")
SUBSET = "deduplicated translation subset, not the full split"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name, header, data):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def norm(t):
    """Audit-only Arabic normalization: diacritics, tatweel, punctuation, alef/ya/ta-marbuta variants."""
    t = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", t)
    t = t.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


D = {k: {s: rows(f"{d}/{s}.csv") for s in SPLITS} for k, d in SETS.items()}
conf = torch.load(CONF, map_location="cpu", weights_only=False)
vocab = set(conf["vocab"])

# ---------------------------------------------------------------- statistics, manifests, leakage
stats, leak = [], {"scope": SUBSET, "arabic_normalization": norm.__doc__, "pose_duplicate_check": "MISSING (no pose data)"}
for track, sp in D.items():
    leak[track] = {"manifest_sha256": {s: sha(Path(f"{SETS[track]}/{s}.csv").read_bytes()) for s in SPLITS}, "pairs": {}}
    train_tok = {t for r in sp["train"] for t in r["gloss_text"].split()}
    for s, rs in sp.items():
        def add(metric, value):
            stats.append([track, s, metric, value, "VERIFIED", f"{SETS[track]}/{s}.csv", SUBSET])
        add("rows", len(rs))
        add("signer_prefixes", len({r["sample_id"].split("_")[0] for r in rs}))
        add("sentence_numbers", len({r["sample_id"].split("_")[1] for r in rs}))
        add("unique_gloss_sequences", len({r["gloss_text"] for r in rs}))
        add("unique_arabic_sentences", len({r["arabic_text"] for r in rs}))
        add("unique_gloss_tokens", len({t for r in rs for t in r["gloss_text"].split()}))
        toks = [t for r in rs for t in r["gloss_text"].split()]
        add("gloss_tokens", len(toks))
        add("oov_tokens_vs_conformer_vocab", sum(t not in vocab for t in toks))
        add("oov_tokens_vs_train_subset", sum(t not in train_tok for t in toks))
        for col in ("gloss_text", "arabic_text"):
            L = [len(r[col].split()) for r in rs]
            for n, v in (("min", min(L)), ("mean", round(statistics.mean(L), 3)), ("median", statistics.median(L)), ("max", max(L))):
                add(f"{col.split('_')[0]}_length_{n}", v)
        write_csv(f"manifests/{track.lower()}_{s}.csv",
                  ["sample_id", "signer_prefix", "sentence_number", "gloss_sha256_16", "arabic_sha256_16"],
                  [[r["sample_id"], *r["sample_id"].split("_"), sha(r["gloss_text"].encode())[:16],
                    sha(r["arabic_text"].encode())[:16]] for r in rs])
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        A, B = sp[a], sp[b]
        res = {}
        for n, key in {"sample_id": lambda r: r["sample_id"], "signer_prefix": lambda r: r["sample_id"].split("_")[0],
                       "sentence_number": lambda r: r["sample_id"].split("_")[1], "gloss_sequence": lambda r: r["gloss_text"],
                       "normalized_arabic": lambda r: norm(r["arabic_text"])}.items():
            ka = {key(r) for r in A}
            kb = {key(r) for r in B}
            res[n] = {"shared_unique": len(ka & kb),
                      f"{b}_rows_matching_{a}_pct": round(100 * sum(key(r) in ka for r in B) / len(B), 2)}
        leak[track]["pairs"][f"{a}_vs_{b}"] = res

# Documented full-corpus figures that this repository states but cannot recompute.
for metric, value, src in [("source_clips", 30000, "docs notebook output"), ("labelled_clips_isharah1000", 15000, "README_DATA_MIGRATION.md"),
                           ("si_train", 10000, "README_DATA_MIGRATION.md; notebook 03 log"), ("si_dev", 1000, "README_DATA_MIGRATION.md; notebook 03 log"),
                           ("si_test", 4000, "README_DATA_MIGRATION.md"), ("pose_frames_min", 29, "README_DATA_MIGRATION.md"),
                           ("pose_frames_mean_approx", 187, "README_DATA_MIGRATION.md"), ("pose_frames_max", 843, "README_DATA_MIGRATION.md")]:
    stats.append(["full_corpus", "-", metric, value, "HISTORICAL UNVERIFIED", src, "recorded in the repo; data not present"])
write_csv("03_DATASET_STATISTICS.csv", ["track", "split", "metric", "value", "status", "source", "note"], stats)
dump("05_LEAKAGE_AUDIT.json", leak)

# ---------------------------------------------------------------- translation
tm, sv, tv, tck = load_model(TRANS, torch.device("cpu"))


def lookup(train, gloss, nearest):
    table = collections.defaultdict(collections.Counter)
    for r in train:
        table[r["gloss_text"]][r["arabic_text"]] += 1
    out = []
    for g in gloss:
        if g not in table and nearest:
            q = g.split()
            g = min(table, key=lambda k: (jiwer.wer(g, k) * len(q), k))
        out.append(table[g].most_common(1)[0][0] if g in table else "")
    return out


bleu_m, chrf_m = sacrebleu.BLEU(), sacrebleu.CHRF()


def score(ref, hyp):
    b, c = bleu_m.corpus_score(hyp, [ref]).score, chrf_m.corpus_score(hyp, [ref]).score
    ex = np.array([r.strip() == h.strip() for r, h in zip(ref, hyp)], float)
    rng = np.random.default_rng(42)
    boot = ex[rng.integers(0, len(ex), (2000, len(ex)))].mean(1)
    return [len(ref), round(b, 4), round(c, 4), round(jiwer.cer(ref, hyp), 6), round(ex.mean(), 6),
            round(np.quantile(boot, .025), 4), round(np.quantile(boot, .975), 4)]


res, preds = [], []


def record(system, track, split, hyp, note, stratify=True):
    rs = D[track][split]
    ref = [r["arabic_text"] for r in rs]
    res.append([system, track, split, "reference gloss", "all", *score(ref, hyp), "VERIFIED", note])
    seen = {(r["gloss_text"], r["arabic_text"]) for r in D[track]["train"]}
    for label, keep in (("pair_in_train", True), ("pair_not_in_train", False)):
        idx = [i for i, r in enumerate(rs) if ((r["gloss_text"], r["arabic_text"]) in seen) == keep]
        if stratify and idx and len(idx) < len(rs):
            res.append([system, track, split, "reference gloss", label,
                        *score([ref[i] for i in idx], [hyp[i] for i in idx]), "VERIFIED", note])
    for r, h in zip(rs, hyp):
        preds.append({"system": system, "track": track, "split": split, "sample_id": r["sample_id"],
                      "input": "reference_gloss", "gloss": r["gloss_text"], "reference": r["arabic_text"], "prediction": h})


dev = torch.device("cpu")
for split in ("dev", "test"):
    record("small_transformer (committed checkpoint)", "SI", split,
           [translate(r["gloss_text"], tm, sv, tv, dev, 64) for r in D["SI"][split]], "closed-phrase; 98% of pairs seen in train")
    old = {r["gloss"]: r["prediction"] for r in csv.DictReader(open(f"reports/I14_us_{split}_predictions.csv", encoding="utf-8"))}
    record("small_transformer (retrained on US train)", "US", split, [old[r["gloss_text"]] for r in D["US"][split]],
           "predictions from reports/I14; checkpoint not kept; n=50")
    for track in ("SI", "US"):
        for name, nearest in (("phrase_lookup_exact", False), ("phrase_lookup_nearest_gloss", True)):
            record(name, track, split, lookup(D[track]["train"], [r["gloss_text"] for r in D[track][split]], nearest),
                   "added in this audit; no training, no tuning")
for n in ("mT5-small on SI (reference gloss)", "mT5-small on US (reference gloss)", "predicted gloss to Arabic, SI",
          "predicted gloss to Arabic, US", "video to Arabic end to end"):
    res.append([n, "", "", "", "", "", "", "", "", "", "", "", "MISSING", "see 19_MISSING_EVIDENCE_REGISTER.md"])
write_csv("11_TRANSLATION_RESULTS.csv", ["system", "track", "split", "input", "subset", "n", "bleu", "chrf", "arabic_char_error_rate",
                                         "exact_match", "exact_ci95_low", "exact_ci95_high", "status", "note"], res)
with open(OUT / "12_TRANSLATION_PREDICTIONS.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)

# Word-level error analysis of the committed translator on SI test
mine = [p for p in preds if p["system"].startswith("small_transformer (committed") and p["split"] == "test"]
al = jiwer.process_words([p["reference"] for p in mine], [p["prediction"] for p in mine])
subs, ins, dels = collections.Counter(), collections.Counter(), collections.Counter()
for i, chunks in enumerate(al.alignments):
    r, h = al.references[i], al.hypotheses[i]
    for c in chunks:
        a, b = r[c.ref_start_idx:c.ref_end_idx], h[c.hyp_start_idx:c.hyp_end_idx]
        if c.type == "substitute": subs.update(zip(a, b))
        elif c.type == "insert": ins.update(b)
        elif c.type == "delete": dels.update(a)


def grouped(key):
    g = collections.defaultdict(list)
    for p in mine:
        g[key(p)].append(p["reference"] == p["prediction"])
    return {k: {"n": len(v), "exact_match": round(sum(v) / len(v), 4)} for k, v in sorted(g.items())}


dump("translation_error_analysis.json", {
    "system": "committed small_transformer, SI test, reference gloss", "word_error_rate": al.wer,
    "substitutions": al.substitutions, "deletions": al.deletions, "insertions": al.insertions,
    "reference_words": sum(map(len, al.references)),
    "top_substitutions": [[a, b, n] for (a, b), n in subs.most_common(20)],
    "top_insertions": ins.most_common(10), "top_deletions": dels.most_common(10),
    "by_signer_prefix": grouped(lambda p: p["sample_id"][:2]), "by_gloss_length": grouped(lambda p: len(p["gloss"].split())),
    "first_correct": [p for p in mine if p["reference"] == p["prediction"]][:3],
    "first_incorrect": [p for p in mine if p["reference"] != p["prediction"]][:5]})

# ---------------------------------------------------------------- checkpoints and architecture checks
F, V = conf["input_dim"], len(conf["vocab"])
cm = build_model(conf["config"]["model"], F, V); cm.load_state_dict(conf["model"]); cm.eval()
bm = build_model({"name": "bilstm_ctc"}, F, V).eval()
st = sorted({int(v["step"]) for v in conf["optimizer"]["state"].values()})
pad = []
for seed in range(5):
    torch.manual_seed(seed)
    x = torch.randn(1, 100, F)
    with torch.no_grad():
        for n, m in (("conformer", cm), ("bilstm", bm)):
            a = m(x, torch.tensor([100])).exp()
            b = m(torch.cat([x, torch.zeros(1, 100, F)], 1), torch.tensor([100]))[:100].exp()
            pad.append((n, float((a - b).abs().max()), int((a.argmax(-1) != b.argmax(-1)).sum())))
dump("checkpoint_inspection.json", {
    "files": {p: {"bytes": Path(p).stat().st_size, "sha256": sha(Path(p).read_bytes())} for p in (CONF, TRANS)},
    "conformer": {"epoch": conf["epoch"], "dev_wer": conf["dev_wer"], "optimizer_steps": st,
                  "steps_per_epoch": st[0] / conf["epoch"],
                  "optimizer": {k: v for k, v in conf["optimizer"]["param_groups"][0].items() if k != "params"},
                  "input_dim": F, "vocab_size": V, "model_config": conf["config"]["model"]},
    "translator": {"epoch": tck["epoch"], "dev_loss": tck["dev_loss"], "model_config": tck["model_config"],
                   "src_vocab": len(sv), "tgt_vocab": len(tv)},
    "parameters": {"conformer": sum(p.numel() for p in cm.parameters()), "bilstm_defaults": sum(p.numel() for p in bm.parameters()),
                   "translator": sum(p.numel() for p in tm.parameters())},
    "padding_invariance_test": {"method": "random 100-frame input, alone vs with 100 padded frames, eval mode, 5 seeds",
                                **{n: {"max_abs_probability_change": max(p[1] for p in pad if p[0] == n),
                                       "argmax_frames_changed_of_500": sum(p[2] for p in pad if p[0] == n)} for n in ("conformer", "bilstm")}}})

# ---------------------------------------------------------------- performance
perf = []


def bench(name, fn, note, n=100, warm=10):
    for _ in range(warm): fn()
    ms = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ms.append((time.perf_counter() - t) * 1000)
    q = np.percentile(ms, [50, 95])
    perf.append([name, "latency_ms", round(statistics.mean(ms), 3), round(q[0], 3), round(q[1], 3),
                 round(statistics.stdev(ms), 3), n, warm, "VERIFIED", note])


torch.manual_seed(0)
for T in (64, 187, 400):
    x, lens = torch.randn(1, T, F), torch.tensor([T])
    with torch.no_grad():
        bench(f"conformer_forward_T{T}", lambda: cm(x, lens), "random input; trained weights")
        bench(f"bilstm_forward_T{T}", lambda: bm(x, lens), "random input; UNTRAINED default architecture")
        lp = cm(x, lens)
    bench(f"ctc_greedy_T{T}", lambda: greedy_decode_ids(lp, lens, blank=0), "Python decoder on Conformer output for random input")
    bench(f"ctc_beam10_top25_T{T}", lambda: beam_search_decode_ids(lp, lens, beam_width=10, topk=25),
          "Python decoder on Conformer output for random input; cost depends on the distribution", n=10, warm=2)
    raw = np.random.default_rng(0).random((T, F)).astype(np.float32)
    bench(f"normalize_smooth_T{T}", lambda: process(raw, num_dims=2, left_idx=72, right_idx=73), "synthetic pose array")
g = [r["gloss_text"] for r in D["SI"]["test"][:100]]
it = iter(g * 3)
bench("translator_greedy_one_sentence", lambda: translate(next(it), tm, sv, tv, dev, 64), "real SI test glosses")
for k, m in (("conformer", cm), ("bilstm_defaults", bm), ("translator", tm)):
    perf.append([k, "trainable_parameters", sum(p.numel() for p in m.parameters()), "", "", "", "", "", "VERIFIED", ""])
for p in (CONF, TRANS):
    perf.append([p, "checkpoint_bytes", Path(p).stat().st_size, "", "", "", "", "", "VERIFIED", "includes optimizer state" if p == CONF else ""])
perf.append(["benchmark_process", "peak_rss_mb", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "", "", "", "", "", "VERIFIED", "all models loaded"])
for k, v in (("bilstm_training_minutes", 22.67), ("conformer_training_minutes", 39.20), ("translation_training_minutes", 46.36)):
    perf.append([k, "training_time_min", v, "", "", "", "", "", "HISTORICAL UNVERIFIED", "reported by the author; no source file in the repo"])
for k in ("landmark_extraction", "gpu_inference", "end_to_end"):
    perf.append([k, "latency_ms", "", "", "", "", "", "", "MISSING", ""])
write_csv("15_COMPUTATIONAL_PERFORMANCE.csv", ["component", "measure", "value_or_mean", "median", "p95", "std", "repeats", "warmup", "status", "note"], perf)
dump("environment.json", {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                          "threads": torch.get_num_threads(), "numpy": np.__version__, "sacrebleu": sacrebleu.__version__,
                          "bleu_signature": str(bleu_m.get_signature()), "chrf_signature": str(chrf_m.get_signature()),
                          "git_commit_of_code_and_models": subprocess.run(["git", "rev-parse", "fb9af83"], capture_output=True, text=True).stdout.strip(),
                          "cpu": next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))})
