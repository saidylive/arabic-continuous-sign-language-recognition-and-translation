"""DEPRECATED — Hugging Face Isharah Pose loader.

The data source changed: pose sequences now ship as a local PKL
(`pose_data_isharah2000_hands_lips_body.pkl`), not a Hugging Face dataset. Use
`src/data/load_pose_pkl.py` instead. This module is kept for reference only and will
refuse to run as a script.

----------------------------------------------------------------------------------
Load the Isharah **Pose** dataset from Hugging Face and write a pose manifest.

This is the pose-pipeline replacement for the old `download_isharah.py` (video).
It makes NO schema assumptions: it loads the dataset, prints configs / splits /
columns / a sample record / pose dimensions, then auto-resolves the key fields
(sample id, pose sequence, gloss, Arabic) and:

  * materializes each pose sequence to data/processed/poses/<sample_id>.npy  (shape [T, F])
  * writes data/manifests/pose_metadata.csv

It NEVER downloads raw video files.

Authentication:
    export HF_TOKEN=hf_xxx   (or HUGGING_FACE_HUB_TOKEN) or `huggingface-cli login`,
    or pass --token. A project-root `.env` is auto-loaded.

Usage:
    python src/data/download_pose_dataset.py --subset Isharah-1000 --limit 20
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# DEPRECATED module: `datasets` is no longer a project dependency. Import lazily so the
# deprecation redirect in main() works even when Hugging Face libs are absent.
try:
    from datasets import get_dataset_config_names, load_dataset
except ImportError:  # pragma: no cover
    get_dataset_config_names = load_dataset = None

# TODO: confirm the correct Pose dataset repo id after inspection. Isharah ships pose
# keypoints; the repo may be the same id with a pose config, or a dedicated pose repo.
HF_REPO = os.environ.get("ISHARAH_POSE_REPO", "snalyami/Isharah")

# Heuristic candidate column names. The real Isharah Pose schema may differ; these are
# only used to auto-resolve fields and are printed for verification.
# TODO: verify against the actual Isharah Pose schema once inspected.
SAMPLE_ID_CANDIDATES = ["id", "sample_id", "video_id", "file_name", "filename", "name"]
POSE_CANDIDATES = ["pose", "poses", "keypoints", "keypoint", "skeleton", "landmarks", "pose_sequence"]
GLOSS_CANDIDATES = ["gloss", "glosses", "gloss_text", "annotation", "label", "sign", "signs"]
ARABIC_CANDIDATES = ["translation", "text", "text_ar", "arabic", "arabic_text", "sentence"]


def _load_dotenv() -> None:
    """Load a project-root `.env` into os.environ without overriding existing vars."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


def resolve_token(cli_token: Optional[str] = None) -> Optional[str]:
    """Resolve a HF token from --token, then .env / env vars, else None."""
    _load_dotenv()
    token = cli_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        print("Using Hugging Face token from", "--token" if cli_token else "environment.")
    else:
        print(
            "No HF token set (HF_TOKEN / HUGGING_FACE_HUB_TOKEN / --token). "
            "Proceeding with public access; a cached `huggingface-cli login` will still apply."
        )
    return token


def _resolve(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    for c in columns:
        cl = c.lower()
        if any(cand in cl for cand in candidates):
            return c
    return None


def list_configs(token: Optional[str] = None) -> List[str]:
    try:
        configs = get_dataset_config_names(HF_REPO, token=token)
        print(f"Available configs for {HF_REPO}: {configs}")
        return configs
    except Exception as e:  # noqa: BLE001
        print(f"Could not list configs ({e}); will try default load.")
        return []


def load_pose_dataset(subset: Optional[str], split: Optional[str] = None, token: Optional[str] = None):
    """Load the dataset, preferring `subset` as a HF config name if it exists."""
    configs = list_configs(token)
    name = None
    if subset and configs:
        for c in configs:
            if c == subset or c.lower() == subset.lower() or subset.lower() in c.lower():
                name = c
                break
        if name is None:
            print(f"Subset '{subset}' not found in configs {configs}; loading default.")

    kwargs: Dict = {}
    if name:
        kwargs["name"] = name
    if split:
        kwargs["split"] = split
    if token:
        kwargs["token"] = token

    printable = {k: v for k, v in kwargs.items() if k != "token"}
    print(f"Loading {HF_REPO} with {printable or '(defaults)'} ...")
    try:
        ds = load_dataset(HF_REPO, **kwargs)
    except Exception as e:  # noqa: BLE001
        msg = str(e).lower()
        if any(code in msg for code in ("401", "403", "gated", "unauthorized", "access")):
            raise RuntimeError(
                f"Access to {HF_REPO} was denied ({e}). The dataset may be gated: open "
                f"https://huggingface.co/datasets/{HF_REPO} while logged in, accept the terms, "
                "then set HF_TOKEN (or run `huggingface-cli login`) and retry."
            ) from e
        raise
    return ds, name


def _to_pose_array(value) -> Optional[np.ndarray]:
    """Best-effort conversion of a dataset pose field to a 2-D float32 array [T, F].

    Handles: nested lists / np arrays of shape [T, F] or [T, J, D] (flattened to
    [T, J*D]); dicts that wrap the array under common keys; and a path string to a
    .npy file. Returns None if it cannot be interpreted.
    """
    # dict wrapper, e.g. {"keypoints": [...]} or {"path": "...npy"}
    if isinstance(value, dict):
        for k in ("keypoints", "pose", "data", "array"):
            if k in value:
                return _to_pose_array(value[k])
        if "path" in value and isinstance(value["path"], str):
            return _to_pose_array(value["path"])
        return None
    # path to an .npy on disk
    if isinstance(value, str):
        p = Path(value)
        if p.suffix == ".npy" and p.exists():
            return _to_pose_array(np.load(p))
        return None  # TODO: handle other on-disk pose formats (.json/.pkl) if Isharah uses them
    if value is None:
        return None

    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 3:  # [T, J, D] -> [T, J*D]
        arr = arr.reshape(arr.shape[0], -1)
    elif arr.ndim > 3:
        arr = arr.reshape(arr.shape[0], -1)
    return arr.astype(np.float32)


def inspect_and_collect(
    ds, subset_name: Optional[str], limit: Optional[int], poses_dir: Path
) -> pd.DataFrame:
    """Print schema, materialize pose .npy files, and build the metadata DataFrame."""
    if hasattr(ds, "keys"):
        splits = list(ds.keys())
    else:
        ds = {"train": ds}
        splits = ["train"]

    print(f"\nSplits available: {splits}")
    first = ds[splits[0]]
    columns = list(first.column_names)
    print(f"Columns: {columns}")
    print(f"Features: {first.features}")

    sid = _resolve(columns, SAMPLE_ID_CANDIDATES)
    pose_col = _resolve(columns, POSE_CANDIDATES)
    gloss = _resolve(columns, GLOSS_CANDIDATES)
    arabic = _resolve(columns, ARABIC_CANDIDATES)
    print("\nResolved fields (verify these!):")
    print(f"  sample_id  -> {sid}")
    print(f"  pose       -> {pose_col}")
    print(f"  gloss_text -> {gloss}")
    print(f"  arabic     -> {arabic}")

    if len(first):
        print("\nSample record (first row, pose elided):")
        sample = {k: (f"<pose {pose_col}>" if k == pose_col else first[0].get(k)) for k in columns}
        print(f"  {sample}")
        probe = _to_pose_array(first[0].get(pose_col)) if pose_col else None
        if probe is not None:
            print(f"  Pose dimensions: T={probe.shape[0]} frames, F={probe.shape[1]} features/frame")
        else:
            print("  WARNING: could not interpret the pose field. Check POSE_CANDIDATES / schema.")

    poses_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    for split in splits:
        d = ds[split]
        n = len(d) if limit is None else min(limit, len(d))
        print(f"\nCollecting {n}/{len(d)} rows from split '{split}'")
        for i in range(n):
            ex = d[i]
            sample_id = ex.get(sid) if sid else f"{split}_{i}"
            sample_id = str(sample_id)
            pose = _to_pose_array(ex.get(pose_col)) if pose_col else None

            pose_path = ""
            seq_len = 0
            if pose is not None and pose.size:
                pose_path = str(poses_dir / f"{sample_id}.npy")
                np.save(pose_path, pose)
                seq_len = int(pose.shape[0])

            rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "pose_path": pose_path,
                    "gloss_text": ex.get(gloss) if gloss else None,
                    "arabic_text": ex.get(arabic) if arabic else None,
                    "sequence_length": seq_len,
                    "subset": subset_name or "default",
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    print(
        "DEPRECATED: the Isharah pose data now ships as a local PKL. "
        "Use `python src/data/load_pose_pkl.py --input <pose.pkl>` instead."
    )
    raise SystemExit(2)


def _legacy_main() -> None:
    parser = argparse.ArgumentParser(description="Download & inspect the Isharah Pose dataset.")
    parser.add_argument("--subset", default="Isharah-1000", help="HF config / subset name to prefer.")
    parser.add_argument("--split", default=None, help="Optional single split to load.")
    parser.add_argument("--limit", type=int, default=None, help="Max rows per split (quick runs).")
    parser.add_argument("--out", default="data/manifests/pose_metadata.csv")
    parser.add_argument("--poses-dir", default="data/processed/poses")
    parser.add_argument("--token", default=None, help="HF token (else HF_TOKEN / .env).")
    args = parser.parse_args()

    token = resolve_token(args.token)
    ds, subset_name = load_pose_dataset(args.subset, args.split, token=token)
    df = inspect_and_collect(ds, subset_name, args.limit, Path(args.poses_dir))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved pose metadata with {len(df)} rows -> {out}")
    print(f"Pose arrays saved under {args.poses_dir}/")
    print("\nSample (first 5 rows):")
    print(df.head().to_string())


if __name__ == "__main__":
    main()
