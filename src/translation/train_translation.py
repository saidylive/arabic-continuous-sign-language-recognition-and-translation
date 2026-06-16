"""Fine-tune mT5-small for gloss -> Arabic translation.

Trains on the (gloss_text, arabic_text) pairs in the train/dev manifests and saves a
Hugging Face model directory that GlossToArabicTranslator can load directly: point
`translation.model_name` in configs/baseline.yaml (or --model in inference) at the
output directory.

The same PROMPT_PREFIX is used here and at inference time (imported from
gloss_to_arabic) so the two stages stay in sync.

Usage:
    python src/translation/train_translation.py --config configs/baseline.yaml
    python src/translation/train_translation.py --limit 200 --epochs 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.translation.gloss_to_arabic import DEFAULT_MODEL, PROMPT_PREFIX
from src.utils.seed import set_seed


def _import_transformers():
    """Lazy import so the dataset/collate utilities are usable without transformers."""
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        return AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "transformers is required to fine-tune the translator. "
            "Install with `pip install transformers sentencepiece`."
        ) from e


def load_config(path: Optional[str]) -> Dict:
    if not path or not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


class GlossArabicDataset(Dataset):
    """Reads (gloss_text, arabic_text) pairs from a manifest CSV."""

    def __init__(self, manifest_csv: str | Path, limit: Optional[int] = None):
        df = pd.read_csv(manifest_csv)
        for col in ("gloss_text", "arabic_text"):
            if col not in df.columns:
                raise KeyError(f"Column '{col}' missing in {manifest_csv}. Found: {list(df.columns)}")
        df = df[
            df["gloss_text"].notna()
            & df["arabic_text"].notna()
            & (df["gloss_text"].astype(str).str.strip() != "")
            & (df["arabic_text"].astype(str).str.strip() != "")
        ]
        if limit:
            df = df.head(limit)
        self.pairs: List[Tuple[str, str]] = list(
            zip(df["gloss_text"].astype(str), df["arabic_text"].astype(str))
        )
        if not self.pairs:
            raise RuntimeError(f"No usable (gloss, arabic) pairs in {manifest_csv}.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        gloss, arabic = self.pairs[idx]
        return PROMPT_PREFIX + gloss, arabic


def make_collate(tokenizer, max_source_len: int, max_target_len: int):
    def collate(batch: List[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        sources = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        model_inputs = tokenizer(
            sources, max_length=max_source_len, truncation=True, padding=True, return_tensors="pt"
        )
        labels = tokenizer(
            text_target=targets, max_length=max_target_len, truncation=True, padding=True, return_tensors="pt"
        )["input_ids"]
        # Ignore pad tokens in the loss.
        labels[labels == tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels
        return model_inputs

    return collate


@torch.no_grad()
def evaluate_loss(model, loader, device) -> float:
    if loader is None:
        return float("nan")
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += float(model(**batch).loss.item())
        n += 1
    return total / max(1, n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune mT5-small: gloss -> Arabic.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--train", default=None, help="Train manifest (default from config paths).")
    parser.add_argument("--dev", default=None, help="Dev manifest (default from config paths).")
    parser.add_argument("--model", default=None, help="Base model (default: config translation.model_name).")
    parser.add_argument("--output-dir", default="checkpoints/translation")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-source-len", type=int, default=64)
    parser.add_argument("--max-target-len", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg.get("paths", {})
    trans_cfg = cfg.get("translation", {})

    train_manifest = args.train or paths.get("train_manifest", "data/manifests/train.csv")
    dev_manifest = args.dev or paths.get("dev_manifest", "data/manifests/dev.csv")
    base_model = args.model or trans_cfg.get("model_name", DEFAULT_MODEL)

    set_seed(cfg.get("seed", 42))
    device = resolve_device(args.device)
    print(f"Device: {device} | base model: {base_model}")

    AutoModelForSeq2SeqLM, AutoTokenizer = _import_transformers()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model).to(device)

    collate = make_collate(tokenizer, args.max_source_len, args.max_target_len)
    train_ds = GlossArabicDataset(train_manifest, limit=args.limit)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=args.num_workers
    )

    dev_loader = None
    if Path(dev_manifest).exists():
        try:
            dev_ds = GlossArabicDataset(dev_manifest)
            dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
        except RuntimeError:
            print(f"[translation] no usable dev pairs in {dev_manifest}; skipping eval.")
    print(f"Train pairs: {len(train_ds)}" + (f" | Dev pairs: {len(dev_loader.dataset)}" if dev_loader else ""))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_dev = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            running += loss.item()

        avg = running / max(1, len(train_loader))
        dev_loss = evaluate_loss(model, dev_loader, device)
        msg = f"[epoch {epoch}] train_loss={avg:.4f}"
        if dev_loader is not None:
            msg += f" dev_loss={dev_loss:.4f}"
        print(msg)

        # Save best (by dev loss if available, else latest each epoch).
        is_best = dev_loader is None or dev_loss < best_dev
        if is_best:
            best_dev = dev_loss if dev_loader is not None else best_dev
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    # Ensure a model is always written even if no improvement was detected.
    if not (out_dir / "config.json").exists():
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)

    print(f"\nDone. Saved fine-tuned translator -> {out_dir}")
    print(f"Use it by setting translation.model_name: {out_dir}  (or --model {out_dir} at inference).")


if __name__ == "__main__":
    main()
