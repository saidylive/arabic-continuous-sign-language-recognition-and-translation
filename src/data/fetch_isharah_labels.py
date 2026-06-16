"""Fetch Isharah gloss/translation labels and write a labels CSV.

The pose PKL has no labels. Two annotation sources are supported, both with tracks
SI (Signer-Independent) and US (Unseen-Sentences):

  * LOCAL dir (preferred):  <dir>/<track>/{train,dev,test}.txt, format `id|gloss|text`
      -> richer: includes the fluent Arabic translation (`text`) AND a test split.
        e.g. data/raw/isharah1000/SI/train.txt:  `00_0001|سوال هو|من هو`
  * HF dataset `GufranSabri/isharah-selfi`:  <track>/{train,dev}.txt, format `id|gloss`
      -> gloss only, no translation, no public test split.

`id` matches the pose `sample_id` exactly. The gloss is the Arabic gloss sequence (CTC
target); `text`, when present, is the fluent Arabic translation -> `arabic_text`.

Output: labels CSV with columns `sample_id, gloss_text, arabic_text, split`, ready for
`build_manifest.py --labels` (or `load_pose_pkl.py --labels`).

CLI:
    # local 3-column source (recommended)
    python src/data/fetch_isharah_labels.py --dir data/raw/isharah1000 --track SI --out data/raw/labels.csv
    # Hugging Face gloss-only source
    python src/data/fetch_isharah_labels.py --track SI --out data/raw/labels.csv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

DEFAULT_REPO = "GufranSabri/isharah-selfi"
LOCAL_SPLITS = ["train", "dev", "test"]   # local files include a test split
HF_SPLITS = ["train", "dev"]              # HF repo withholds public test labels


def _load_dotenv_token(cli_token: Optional[str]) -> Optional[str]:
    if cli_token:
        return cli_token
    env = Path(__file__).resolve().parents[2] / ".env"
    if env.exists():
        for raw in env.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s.startswith("HF_TOKEN=") and "HF_TOKEN" not in os.environ:
                os.environ["HF_TOKEN"] = s.split("=", 1)[1].strip()
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _parse_annotation(text: str, split: str) -> List[Dict]:
    """Parse `id|gloss` or `id|gloss|text` lines into label rows."""
    rows: List[Dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("id|"):
            continue
        if "|" not in line:
            continue
        parts = line.split("|")
        sample_id = parts[0].strip()
        gloss = parts[1].strip() if len(parts) > 1 else ""
        arabic = parts[2].strip() if len(parts) > 2 else ""  # fluent translation, if present
        if not sample_id or not gloss:
            continue
        rows.append(
            {"sample_id": sample_id, "gloss_text": gloss, "arabic_text": arabic, "split": split}
        )
    return rows


def _read_local(base: Path, track: str, split: str) -> Optional[str]:
    p = base / track / f"{split}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else None


def _read_hf(repo: str, track: str, split: str, token: Optional[str]) -> Optional[str]:
    from huggingface_hub import hf_hub_download

    try:
        local = hf_hub_download(repo, f"{track}/{split}.txt", repo_type="dataset", token=token)
        return Path(local).read_text(encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        print(f"  WARN: could not fetch {track}/{split}.txt ({str(e)[:100]})")
        return None


def fetch(tracks: List[str], local_dir: Optional[Path], repo: str, token: Optional[str]) -> pd.DataFrame:
    splits = LOCAL_SPLITS if local_dir else HF_SPLITS
    all_rows: List[Dict] = []
    for track in tracks:
        for split in splits:
            text = _read_local(local_dir, track, split) if local_dir else _read_hf(repo, track, split, token)
            if text is None:
                continue
            rows = _parse_annotation(text, split)
            n_trans = sum(1 for r in rows if r["arabic_text"])
            print(f"  {track}/{split}.txt: {len(rows)} labels ({n_trans} with translation)")
            all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df
    # If an id appears in multiple files, keep the first (train precedence).
    before = len(df)
    df = df.drop_duplicates(subset="sample_id", keep="first").reset_index(drop=True)
    if len(df) != before:
        print(f"  de-duplicated {before - len(df)} repeated sample_ids across files")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Isharah gloss/translation labels -> labels CSV.")
    parser.add_argument("--dir", default=None,
                        help="Local annotation dir (e.g. data/raw/isharah1000). 3-column id|gloss|text "
                             "with a test split. If omitted, downloads gloss-only files from --repo.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="HF dataset repo (used when --dir is omitted).")
    parser.add_argument("--track", default="SI", choices=["SI", "US", "both"],
                        help="Benchmark track: SI (signer-independent) or US (unseen sentences).")
    parser.add_argument("--out", default="data/raw/labels.csv")
    parser.add_argument("--token", default=None, help="HF token (else HF_TOKEN / .env).")
    args = parser.parse_args()

    local_dir = Path(args.dir) if args.dir else None
    if local_dir and not local_dir.exists():
        raise FileNotFoundError(f"Local annotation dir not found: {local_dir}")
    token = None if local_dir else _load_dotenv_token(args.token)
    tracks = ["SI", "US"] if args.track == "both" else [args.track]
    src = f"local {local_dir}" if local_dir else f"HF {args.repo}"
    print(f"Fetching labels from {src} (tracks: {tracks})")

    df = fetch(tracks, local_dir, args.repo, token)
    if df.empty:
        raise RuntimeError("No labels fetched. Check --dir / repo access / track names.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    counts = df["split"].value_counts().to_dict()
    n_trans = int((df["arabic_text"].astype(str).str.strip() != "").sum())
    print(f"\nSaved {len(df)} labels -> {out}")
    print(f"Per-split counts: {counts} | with Arabic translation: {n_trans}/{len(df)}")
    print("Columns: sample_id, gloss_text (Arabic gloss), arabic_text (fluent translation), split")
    print("\nNext: python src/data/build_manifest.py --labels", out)


if __name__ == "__main__":
    main()
