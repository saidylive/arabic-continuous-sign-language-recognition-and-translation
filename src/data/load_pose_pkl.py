"""Load the Isharah-2000 pose PKL, inspect schema, and standardize it.

Replaces the deprecated Hugging Face loader. The data source is now a local pickle
(`pose_data_isharah2000_hands_lips_body.pkl`) — see docs/dataset_schema.md, derived
from the official reader notebook.

KNOWN PRIMARY SCHEMA (from the notebook):
    pose_dict: dict[sample_id -> {"keypoints": ndarray(T, J, 2)}]
    poses ONLY — no gloss / Arabic / split inside the PKL.

This loader is schema-adaptive and also handles other plausible layouts:
    CASE A: list[dict]               (each row a sample dict)
    CASE B: dict[id -> array|dict]   (the known case)
    CASE C: nested dict[split -> dict[id -> ...]]
    CASE D: numpy object array of dicts

It extracts standardized fields per sample:
    sample_id, pose ([T, F] float32, F = J*2), gloss_text, arabic_text, split, sequence_length

Labels (gloss/Arabic/split) are NOT in the pose PKL. Supply them via --labels <csv>
(columns: sample_id, gloss_text, arabic_text, split); missing labels stay empty.

Outputs:
    data/processed/standardized.pkl   (list of standardized records, poses inline)
    data/manifests/pose_metadata.csv  (one row per sample, no pose arrays)

CLI:
    python src/data/load_pose_pkl.py --input data/raw/pose_data.pkl --limit 20
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Candidate field names (lowercased) for schema-adaptive extraction.
POSE_KEYS = ["keypoints", "pose", "poses", "landmarks", "keypoint", "skeleton", "data"]
ID_KEYS = ["sample_id", "id", "video_id", "name", "file_name", "key"]
GLOSS_KEYS = ["gloss_text", "gloss", "glosses", "label", "annotation", "sign"]
ARABIC_KEYS = ["arabic_text", "translation", "arabic", "text_ar", "text", "sentence"]
SPLIT_KEYS = ["split", "subset", "partition", "set"]

# Known split names, used to detect CASE C (top-level keyed by split).
SPLIT_NAMES = {"train", "training", "dev", "val", "valid", "validation", "test", "eval"}


# --------------------------------------------------------------------------- IO
def load_pickle(path: str | Path):
    """Open a PKL safely with a clear error if it is missing/corrupt."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"PKL not found: {p}. Place the pose pickle there "
            "(e.g. data/raw/pose_data_isharah2000_hands_lips_body.pkl)."
        )
    try:
        with open(p, "rb") as f:
            return pickle.load(f)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to unpickle {p}: {e}") from e


# ------------------------------------------------------------------ extraction
def _first_present(d: Dict, candidates: List[str]):
    lower = {str(k).lower(): k for k in d.keys()}
    for c in candidates:
        if c in lower:
            return d[lower[c]]
    return None


def _to_pose_TF(value) -> Optional[np.ndarray]:
    """Coerce a pose value to a 2-D [T, F] float32 array.

    Handles (T, J, 2) / (T, J, D) -> (T, J*D), already-2-D (T, F), and 1-D (-> [1, F]).
    """
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.dtype == object:
        try:
            arr = np.asarray(arr.tolist(), dtype=np.float32)
        except Exception:  # noqa: BLE001
            return None
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 2:
        pass  # already [T, F]
    elif arr.ndim >= 3:
        arr = arr.reshape(arr.shape[0], -1)  # (T, J, D...) -> (T, J*D...)
    return arr


def _extract_pose_from_value(value) -> Optional[np.ndarray]:
    """A sample value may be the pose array directly, or a dict wrapping it."""
    if isinstance(value, dict):
        raw = _first_present(value, POSE_KEYS)
        if raw is None:
            # dict but no recognizable pose key -> maybe the dict IS already coords
            return None
        return _to_pose_TF(raw)
    return _to_pose_TF(value)


def _record_from_dict(sample_id: str, value, split_hint: Optional[str]) -> Optional[Dict]:
    pose = _extract_pose_from_value(value)
    if pose is None or pose.size == 0:
        return None
    gloss = arabic = split = None
    if isinstance(value, dict):
        g = _first_present(value, GLOSS_KEYS)
        a = _first_present(value, ARABIC_KEYS)
        s = _first_present(value, SPLIT_KEYS)
        gloss = None if g is None else str(g)
        arabic = None if a is None else str(a)
        split = None if s is None else str(s)
    return {
        "sample_id": str(sample_id),
        "pose": pose,
        "gloss_text": gloss,
        "arabic_text": arabic,
        "split": split or split_hint,
        "sequence_length": int(pose.shape[0]),
    }


def standardize(obj, limit: Optional[int] = None) -> Tuple[List[Dict], str]:
    """Convert an arbitrary PKL object into a list of standardized records.

    Returns (records, detected_case).
    """
    records: List[Dict] = []

    def maybe_stop() -> bool:
        return limit is not None and len(records) >= limit

    # CASE D: numpy object array -> treat as a sequence of items.
    if isinstance(obj, np.ndarray):
        obj = list(obj.tolist()) if obj.dtype == object else list(obj)

    # CASE A: list/tuple of dicts (or arrays).
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            if maybe_stop():
                break
            if isinstance(item, dict):
                sid = _first_present(item, ID_KEYS)
                rec = _record_from_dict(sid if sid is not None else f"sample_{i:06d}", item, None)
            else:
                pose = _to_pose_TF(item)
                rec = None if pose is None else {
                    "sample_id": f"sample_{i:06d}", "pose": pose, "gloss_text": None,
                    "arabic_text": None, "split": None, "sequence_length": int(pose.shape[0]),
                }
            if rec:
                records.append(rec)
        return records, "A:list"

    if isinstance(obj, dict):
        keys = list(obj.keys())
        # CASE C: nested dict keyed by split name -> {split: {id: ...}}
        lowered = {str(k).lower() for k in keys}
        if keys and lowered <= SPLIT_NAMES and all(isinstance(obj[k], dict) for k in keys):
            for split_key in keys:
                for sid, value in obj[split_key].items():
                    if maybe_stop():
                        break
                    rec = _record_from_dict(sid, value, split_hint=str(split_key).lower())
                    if rec:
                        records.append(rec)
            return records, "C:nested-by-split"

        # CASE B: dict[id -> array|dict]  (the known Isharah-2000 layout)
        for sid, value in obj.items():
            if maybe_stop():
                break
            rec = _record_from_dict(sid, value, None)
            if rec:
                records.append(rec)
        return records, "B:dict"

    raise TypeError(f"Unsupported PKL top-level type: {type(obj)}")


# ------------------------------------------------------------------- labels
def merge_labels(records: List[Dict], labels_csv: str | Path) -> int:
    """Merge external gloss/arabic/split keyed by sample_id. Returns #matched."""
    df = pd.read_csv(labels_csv, dtype=str)
    if "sample_id" not in df.columns:
        raise KeyError(f"{labels_csv} must have a 'sample_id' column. Found: {list(df.columns)}")
    by_id = {str(r["sample_id"]): r for _, r in df.iterrows()}
    matched = 0
    for rec in records:
        row = by_id.get(rec["sample_id"])
        if row is None:
            continue
        matched += 1
        for col in ("gloss_text", "arabic_text", "split"):
            if col in row and pd.notna(row[col]) and str(row[col]).strip():
                rec[col] = str(row[col])
    return matched


# -------------------------------------------------------------------- summary
def print_summary(obj, records: List[Dict], case: str) -> None:
    print("=" * 60)
    print("PKL inspection")
    print("=" * 60)
    print(f"Top-level type : {type(obj)}")
    if hasattr(obj, "__len__"):
        try:
            print(f"Top-level size : {len(obj)}")
        except TypeError:
            pass
    print(f"Detected case  : {case}")
    print(f"Standardized   : {len(records)} samples")
    if not records:
        print("WARNING: no samples extracted — check the schema vs docs/dataset_schema.md.")
        return
    r0 = records[0]
    print("\nFirst standardized record:")
    print(f"  sample_id       : {r0['sample_id']}")
    print(f"  pose shape [T,F]: {r0['pose'].shape}  (F = J*2)")
    print(f"  sequence_length : {r0['sequence_length']}")
    print(f"  gloss_text      : {r0['gloss_text']}")
    print(f"  arabic_text     : {r0['arabic_text']}")
    print(f"  split           : {r0['split']}")

    feat_dims = {r["pose"].shape[1] for r in records}
    n_gloss = sum(1 for r in records if r["gloss_text"])
    n_split = sum(1 for r in records if r["split"])
    print(f"\nFeature dim(s) F : {sorted(feat_dims)}")
    print(f"Have gloss labels: {n_gloss}/{len(records)}")
    print(f"Have split labels: {n_split}/{len(records)}")
    if n_gloss == 0:
        print("\nNOTE: no gloss labels present. CTC training needs targets — supply --labels <csv>")
        print("      with columns: sample_id, gloss_text, arabic_text, split.  (TODO)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load & standardize the Isharah pose PKL.")
    parser.add_argument("--input", required=True, help="Path to the pose .pkl file.")
    parser.add_argument("--labels", default=None, help="Optional CSV of gloss/arabic/split keyed by sample_id.")
    parser.add_argument("--limit", type=int, default=None, help="Max samples (quick runs).")
    parser.add_argument("--standardized-out", default="data/processed/standardized.pkl")
    parser.add_argument("--metadata-out", default="data/manifests/pose_metadata.csv")
    args = parser.parse_args()

    obj = load_pickle(args.input)
    records, case = standardize(obj, limit=args.limit)

    if args.labels:
        matched = merge_labels(records, args.labels)
        print(f"Merged labels for {matched}/{len(records)} samples from {args.labels}")

    print_summary(obj, records, case)

    # Save standardized records (poses inline).
    std_out = Path(args.standardized_out)
    std_out.parent.mkdir(parents=True, exist_ok=True)
    with open(std_out, "wb") as f:
        pickle.dump(records, f)

    # Save metadata (no pose arrays).
    meta_out = Path(args.metadata_out)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{k: r[k] for k in ("sample_id", "split", "gloss_text", "arabic_text", "sequence_length")} for r in records]
    ).to_csv(meta_out, index=False)

    print(f"\nSaved standardized records -> {std_out}  ({len(records)} samples)")
    print(f"Saved metadata             -> {meta_out}")


if __name__ == "__main__":
    main()
