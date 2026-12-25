"""Audit the full training bundle: split integrity, dataset statistics, ID-only manifests, recognition errors.

  PYTHONPATH=. python .../audit_full_data.py --data DIR_WITH_data/ --out-dir research_reports/preprint_v0.2
Needs 10_RECOGNITION_PREDICTIONS.jsonl (from evaluate_recognition.py) in the out dir. Writes no sentence text
to the manifests; recognition error analysis contains single glosses and counts only.
"""
import argparse, collections, csv, hashlib, json, re, unicodedata
from pathlib import Path

import jiwer, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
base, out = Path(a.data), Path(a.out_dir)
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
sha = lambda b: hashlib.sha256(b).hexdigest()
BLOCKS = {"right_hand": (0, 21), "left_hand": (21, 42), "lips": (42, 61), "body": (61, 86)}

def norm(t):
    t = "".join(c for c in unicodedata.normalize("NFKC", t) if not unicodedata.combining(c))
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())

SI = {s: rows(base / f"data/manifests/{s}.csv") for s in ("train", "dev", "test")}
US = {s: rows(base / f"data/manifests_us/{s}.csv") for s in ("train", "dev", "test")}
info = {}
for v in SI.values():
    for r in v:
        x = np.load(base / r["pose_file"], allow_pickle=False)
        z = {k: ~x[:, 2 * i:2 * j].any(1) for k, (i, j) in BLOCKS.items()}
        info[r["sample_id"]] = {"frames": len(x), "dim": x.shape[1], "finite": bool(np.isfinite(x).all()),
                                "hash": sha(str(x.shape).encode() + x.tobytes()),
                                "both_hands_missing": float((z["right_hand"] & z["left_hand"]).mean()),
                                **{f"{k}_missing_frames": int(v_.sum()) for k, v_ in z.items()}}
signer = lambda r: r["sample_id"].split("_")[0]
KEYS = {"sample_id": lambda r: r["sample_id"], "signer_prefix": signer,
        "sentence_number": lambda r: r["sample_id"].split("_")[1],
        "gloss_sequence": lambda r: " ".join(r["gloss_text"].split()), "normalized_arabic": lambda r: norm(r["arabic_text"]),
        "pose_array": lambda r: info.get(r["sample_id"], {}).get("hash")}

audit = {"scope": "full manifests from isharah_colab_bundle.tar",
         "arabic_normalization": "audit only: diacritics, tatweel, punctuation, alef/ya/ta-marbuta variants",
         "duplicate_pose_arrays_SI": len(info) - len({v["hash"] for v in info.values()})}
(out / "manifests").mkdir(exist_ok=True)
for track, D in (("SI", SI), ("US", US)):
    audit[track] = {"manifest_sha256": {s: sha((base / f"data/manifests{'_us' if track == 'US' else ''}/{s}.csv").read_bytes()) for s in D},
                    "rows": {s: len(v) for s, v in D.items()},
                    "signers": {s: dict(sorted(collections.Counter(map(signer, v)).items())) for s, v in D.items()}, "pairs": {}}
    for x, y in (("train", "dev"), ("train", "test"), ("dev", "test")):
        res = {}
        for name, key in KEYS.items():
            if name == "pose_array" and track == "US":
                continue  # US manifests carry no pose paths
            left = {key(r) for r in D[x]}
            res[name] = {"shared_unique": len(left & {key(r) for r in D[y]}),
                         f"{y}_rows_matching_{x}_pct": round(100 * sum(key(r) in left for r in D[y]) / len(D[y]), 2)}
        audit[track]["pairs"][f"{x}_vs_{y}"] = res
    vocab = {t for r in D["train"] for t in r["gloss_text"].split()}
    audit[track]["gloss_oov"] = {s: sum(t not in vocab for r in D[s] for t in r["gloss_text"].split()) for s in ("dev", "test")}
    for s, v in D.items():
        with open(out / "manifests" / f"{track.lower()}_{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "signer_prefix", "gloss_sha256_16", "arabic_sha256_16", "frames", "pose_sha256_16"])
            for r in v:
                i = info.get(r["sample_id"]) if track == "SI" else None
                w.writerow([r["sample_id"], signer(r), sha(r["gloss_text"].encode())[:16], sha(r["arabic_text"].encode())[:16],
                            i["frames"] if i else "", i["hash"][:16] if i else ""])
(out / "05_LEAKAGE_AUDIT.json").write_text(json.dumps(audit, indent=1))

stats = [["track", "split", "metric", "value", "status", "source"]]
for track, D in (("SI", SI), ("US", US)):
    for s, v in D.items():
        L = [len(r["gloss_text"].split()) for r in v]
        m = {"rows": len(v), "signer_prefixes": len({signer(r) for r in v}),
             "sentence_numbers": len({KEYS["sentence_number"](r) for r in v}),
             "unique_gloss_sequences": len({r["gloss_text"] for r in v}), "unique_arabic_sentences": len({r["arabic_text"] for r in v}),
             "unique_gloss_tokens": len({t for r in v for t in r["gloss_text"].split()}), "gloss_tokens": sum(L),
             "gloss_length_min": min(L), "gloss_length_mean": round(float(np.mean(L)), 3), "gloss_length_max": max(L)}
        if track == "SI":
            T = [info[r["sample_id"]]["frames"] for r in v]
            m.update({"frames_total": sum(T), "frames_min": min(T), "frames_mean": round(float(np.mean(T)), 2),
                      "frames_median": float(np.median(T)), "frames_p95": float(np.percentile(T, 95)), "frames_max": max(T),
                      "clips_over_400_frames": sum(t > 400 for t in T),
                      "non_finite_arrays": sum(not info[r["sample_id"]]["finite"] for r in v),
                      "arrays_not_172_wide": sum(info[r["sample_id"]]["dim"] != 172 for r in v),
                      "missing_labels": sum(not r["gloss_text"].strip() or not r["arabic_text"].strip() for r in v)})
            for k in BLOCKS:
                m[f"{k}_missing_frames_pct"] = round(100 * sum(info[r["sample_id"]][f"{k}_missing_frames"] for r in v) / sum(T), 2)
        stats += [[track, s, k, val, "VERIFIED", "bundle manifests and pose arrays"] for k, val in m.items()]
csv.writer(open(out / "03_DATASET_STATISTICS.csv", "w", newline="")).writerows(stats)

preds = collections.defaultdict(dict)
for line in open(out / "10_RECOGNITION_PREDICTIONS.jsonl", encoding="utf-8"):
    p = json.loads(line)
    preds[p["model"], p["decoder"]][p["sample_id"]] = p
err = {}
for (model, dec), P in preds.items():
    P = list(P.values())
    al = jiwer.process_words([p["reference"] for p in P], [p["prediction"] for p in P])
    sub, ins, dele = collections.Counter(), collections.Counter(), collections.Counter()
    for ref, hyp, chunks in zip(al.references, al.hypotheses, al.alignments):
        for c in chunks:
            if c.type == "substitute":
                sub.update(f"{r} -> {h}" for r, h in zip(ref[c.ref_start_idx:c.ref_end_idx], hyp[c.hyp_start_idx:c.hyp_end_idx]))
            elif c.type == "insert":
                ins.update(hyp[c.hyp_start_idx:c.hyp_end_idx])
            elif c.type == "delete":
                dele.update(ref[c.ref_start_idx:c.ref_end_idx])
    miss = np.array([info[p["sample_id"]]["both_hands_missing"] for p in P])
    groups = []
    for label, lo, hi in (("none", -1, 0), ("up to 10%", 0, .1), ("10-30%", .1, .3), ("over 30%", .3, 1)):
        idx = np.where((miss > lo) & (miss <= hi))[0]
        if len(idx):
            groups.append({"frames_without_either_hand": label, "n": len(idx),
                           "signers": dict(collections.Counter(P[i]["sample_id"][:2] for i in idx)),
                           "wer": jiwer.wer([P[i]["reference"] for i in idx], [P[i]["prediction"] for i in idx])})
    err[f"{model}/{dec}"] = {"substitutions": al.substitutions, "deletions": al.deletions, "insertions": al.insertions,
                             "top_substitutions": sub.most_common(20), "top_insertions": ins.most_common(10),
                             "top_deletions": dele.most_common(10), "wer_by_missing_hands": groups}
(out / "recognition_error_analysis.json").write_text(json.dumps(err, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in audit.items() if k != "US"}, ensure_ascii=False)[:1500])
for k, v in err.items():
    print(k, v["substitutions"], v["deletions"], v["insertions"], v["top_substitutions"][:6], v["wer_by_missing_hands"])
