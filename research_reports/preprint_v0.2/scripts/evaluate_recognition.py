"""Matched, test-once evaluation of CTC recognizers on one held-out manifest.

  PYTHONPATH=. python research_reports/preprint_v0.2/scripts/evaluate_recognition.py \
      --manifest data/manifests/test.csv --train-manifest data/manifests/train.csv \
      --checkpoint bilstm=PATH/runs/checkpoints/best.pt \
      --checkpoint conformer=models/best_conformer.pt --out-dir research_reports/preprint_v0.2

Decoding is fixed in advance: greedy, and beam (width 10, top-k 25) as in the Colab notebooks.
Frames are capped at 400, matching the notebooks' evaluation transform. Do not tune on the result.
--zero blanks a landmark block at inference time: a sensitivity probe, NOT a retrained ablation.
"""
import argparse, collections, csv, hashlib, json
from pathlib import Path

import jiwer, numpy as np, torch

from src.features.normalize_pose import subsample
from src.models.factory import build_model
from src.training.decode import beam_search_decode_strings, greedy_decode_strings
from src.utils.vocab import Vocab

BLOCKS = {"none": [], "lips": [(42, 61)], "body": [(61, 86)], "hands_only": [(42, 86)]}


def metrics(refs, hyps):
    w = jiwer.process_words(refs, hyps)
    return {"n": len(refs), "wer": w.wer, "cer": jiwer.cer(refs, hyps),
            "exact_match": sum(r == h for r, h in zip(refs, hyps)) / len(refs), "substitutions": w.substitutions,
            "deletions": w.deletions, "insertions": w.insertions,
            "reference_tokens": w.substitutions + w.deletions + w.hits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="name=path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-len", type=int, default=400)
    ap.add_argument("--no-beam", action="store_true")
    ap.add_argument("--zero", choices=BLOCKS, default="none")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    train = list(csv.DictReader(open(a.train_manifest, encoding="utf-8")))
    signer = lambda r: r["sample_id"].split("_")[0]
    shared = {signer(r) for r in rows} & {signer(r) for r in train}
    ids_shared = {r["sample_id"] for r in rows} & {r["sample_id"] for r in train}
    missing = [r["sample_id"] for r in rows if not Path(r["pose_file"]).exists()]
    if missing or ids_shared:
        raise SystemExit(f"Refusing to run: {len(missing)} pose files missing, {len(ids_shared)} IDs shared with train.")
    train_tokens = {t for r in train for t in r["gloss_text"].split()}
    ref_tokens = [t for r in rows for t in r["gloss_text"].split()]
    audit = {"manifest_sha256": hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(), "samples": len(rows),
             "signers_shared_with_train": sorted(shared), "oov_reference_tokens": sum(t not in train_tokens for t in ref_tokens),
             "reference_tokens": len(ref_tokens), "max_len": a.max_len, "zeroed_block": a.zero, "checkpoints": {}}
    refs = [" ".join(r["gloss_text"].split()) for r in rows]
    table, preds = [], []
    torch.set_grad_enabled(False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for spec in a.checkpoint:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=dev)
        vocab = Vocab(ck["vocab"])
        model = build_model(ck["config"]["model"], ck["input_dim"], len(vocab)).to(dev)
        model.load_state_dict(ck["model"])
        model.eval()
        audit["checkpoints"][name] = {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                      "epoch": ck.get("epoch"), "dev_wer": ck.get("dev_wer")}
        hyp = {"greedy": [], "beam10": []}
        lengths = []
        for r in rows:  # one sample at a time: no padding, so no batch-dependent Conformer outputs
            x = subsample(np.load(r["pose_file"]).astype(np.float32), 1, a.max_len).copy()
            for lo, hi in BLOCKS[a.zero]:
                x[:, lo * 2:hi * 2] = 0
            lengths.append(len(x))
            n = torch.tensor([len(x)])
            lp = model(torch.from_numpy(x)[None].to(dev), n.to(dev))
            hyp["greedy"] += greedy_decode_strings(lp, n, vocab)
            if not a.no_beam:
                hyp["beam10"] += beam_search_decode_strings(lp, n, vocab, beam_width=10, topk=25)
        for dec, h in ((k, v) for k, v in hyp.items() if v):
            def add(group, value, idx):
                m = metrics([refs[i] for i in idx], [h[i] for i in idx])
                table.append({"model": name, "decoder": dec, "group": group, "value": value, **m})
            add("all", "all", range(len(rows)))
            groups = collections.defaultdict(list)
            for i, r in enumerate(rows):
                groups["signer", signer(r)].append(i)
                k = len(refs[i].split())
                groups["gloss_length", "1-3" if k <= 3 else "4-6" if k <= 6 else "7+"].append(i)
                t = lengths[i]
                groups["frames", "<=100" if t <= 100 else "101-200" if t <= 200 else "201-400"].append(i)
            for (g, v), idx in sorted(groups.items()):
                add(g, v, idx)
            preds += [{"model": name, "decoder": dec, "sample_id": r["sample_id"], "frames": t, "reference": ref, "prediction": p}
                      for r, t, ref, p in zip(rows, lengths, refs, h)]
    suffix = "" if a.zero == "none" else f"_zero_{a.zero}"
    with open(out / f"09_RECOGNITION_RESULTS{suffix}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(out / f"10_RECOGNITION_PREDICTIONS{suffix}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
    (out / f"recognition_audit{suffix}.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
