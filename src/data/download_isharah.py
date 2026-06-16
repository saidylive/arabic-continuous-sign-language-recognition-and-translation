"""Download / load the Isharah dataset from Hugging Face and write a raw manifest.

This script makes NO assumptions about the schema. It first loads the dataset,
prints the available configs/splits and column names, then heuristically resolves
the key fields (video id / path, gloss, Arabic translation) and saves a raw CSV.

Authentication:
    Public access works without a token but is rate-limited. Set a Hugging Face
    token to raise limits / access gated repos, via either:
        export HF_TOKEN=hf_xxx          # or HUGGING_FACE_HUB_TOKEN
        huggingface-cli login           # cached credential
    or pass --token on the command line.

Usage:
    python src/data/download_isharah.py --subset Isharah-1000 --limit 20
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

try:
    from datasets import get_dataset_config_names, load_dataset
except ImportError:  # pragma: no cover
    print("ERROR: `datasets` not installed. Run `pip install -r requirements.txt`.", file=sys.stderr)
    raise

HF_REPO = "snalyami/Isharah"

# Heuristic candidate column names. The real Isharah schema may differ; these are
# only used to auto-resolve fields. Adjust in configs/baseline.yaml if wrong.
# TODO: verify against the actual Isharah-1000 schema once inspected.
VIDEO_ID_CANDIDATES = ["id", "video_id", "file_name", "filename", "name", "sample_id"]
VIDEO_PATH_CANDIDATES = ["video", "video_path", "path", "url", "file", "filepath", "clip"]
GLOSS_CANDIDATES = ["gloss", "glosses", "gloss_text", "annotation", "label", "sign", "signs"]
ARABIC_CANDIDATES = ["translation", "text", "text_ar", "arabic", "arabic_text", "sentence"]


def _load_dotenv() -> None:
    """Load a project-root `.env` into os.environ without overriding existing vars.

    Uses python-dotenv if available; otherwise falls back to a minimal parser so the
    script works even before dependencies are installed.
    """
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    # Minimal fallback parser: KEY=VALUE lines, ignores comments/blank lines.
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


def resolve_token(cli_token: Optional[str] = None) -> Optional[str]:
    """Resolve a HF token from --token, then .env / env vars, else None (cached login still works)."""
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
    # loose contains-match fallback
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


def load_isharah(subset: Optional[str], split: Optional[str] = None, token: Optional[str] = None):
    """Load the dataset, preferring `subset` as a HF config name if it exists."""
    configs = list_configs(token)

    name = None
    if subset and configs:
        # Try exact, then case-insensitive / fuzzy match against config names.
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

    print(f"Loading {HF_REPO} with {({k: v for k, v in kwargs.items() if k != 'token'}) or '(defaults)'} ...")
    try:
        ds = load_dataset(HF_REPO, **kwargs)
    except Exception as e:  # noqa: BLE001
        msg = str(e).lower()
        if any(code in msg for code in ("401", "403", "gated", "unauthorized", "access")):
            raise RuntimeError(
                f"Access to {HF_REPO} was denied ({e}). This dataset may be gated: open "
                f"https://huggingface.co/datasets/{HF_REPO} while logged in, accept the terms, "
                "then set HF_TOKEN (or run `huggingface-cli login`) and retry."
            ) from e
        raise
    return ds, name


def inspect_and_collect(ds, subset_name: Optional[str], limit: Optional[int]) -> pd.DataFrame:
    """Print schema info and collect a flat manifest DataFrame across splits."""
    # ds may be a DatasetDict (splits) or a single Dataset.
    if hasattr(ds, "keys"):
        splits = list(ds.keys())
    else:
        ds = {"train": ds}
        splits = ["train"]

    print(f"\nSplits available: {splits}")
    first = ds[splits[0]]
    columns = list(first.column_names)
    print(f"Columns: {columns}")
    print(f"Features: {first.features}\n")

    vid_id = _resolve(columns, VIDEO_ID_CANDIDATES)
    vid_path = _resolve(columns, VIDEO_PATH_CANDIDATES)
    gloss = _resolve(columns, GLOSS_CANDIDATES)
    arabic = _resolve(columns, ARABIC_CANDIDATES)
    print("Resolved fields (verify these!):")
    print(f"  video_id   -> {vid_id}")
    print(f"  video_path -> {vid_path}")
    print(f"  gloss_text -> {gloss}")
    print(f"  arabic     -> {arabic}\n")

    rows: List[Dict] = []
    for split in splits:
        d = ds[split]
        n = len(d) if limit is None else min(limit, len(d))
        print(f"Collecting {n}/{len(d)} rows from split '{split}'")
        for i in range(n):
            ex = d[i]
            video_value = ex.get(vid_path) if vid_path else None
            # Video features may be dicts ({'path': ...}) or path strings.
            if isinstance(video_value, dict):
                video_value = video_value.get("path") or video_value.get("bytes") or str(video_value)
            rows.append(
                {
                    "video_id": ex.get(vid_id) if vid_id else f"{split}_{i}",
                    "split": split,
                    "video_path_or_url": video_value,
                    "gloss_text": ex.get(gloss) if gloss else None,
                    "arabic_text": ex.get(arabic) if arabic else None,
                    "subset": subset_name or "default",
                }
            )

    df = pd.DataFrame(rows)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & inspect Isharah from Hugging Face.")
    parser.add_argument("--subset", default="Isharah-1000", help="HF config / subset name to prefer.")
    parser.add_argument("--split", default=None, help="Optional single split to load.")
    parser.add_argument("--limit", type=int, default=None, help="Max rows per split (for quick runs).")
    parser.add_argument("--out", default="data/manifests/isharah_1000_raw.csv")
    parser.add_argument(
        "--token", default=None,
        help="HF access token. Falls back to HF_TOKEN / HUGGING_FACE_HUB_TOKEN env vars.",
    )
    args = parser.parse_args()

    token = resolve_token(args.token)
    ds, subset_name = load_isharah(args.subset, args.split, token=token)
    df = inspect_and_collect(ds, subset_name, args.limit)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved raw manifest with {len(df)} rows -> {out}")
    print("\nSample (first 5 rows):")
    print(df.head().to_string())


if __name__ == "__main__":
    main()
