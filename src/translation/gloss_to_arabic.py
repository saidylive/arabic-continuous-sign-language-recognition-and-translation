"""Gloss -> Arabic translation stage (mT5-small).

Preserved from the original pipeline and kept model-agnostic at the call site.
The translator takes a predicted **gloss string** and returns an **Arabic sentence**.

By default this lazily loads `google/mt5-small`. Without a fine-tuned checkpoint the
raw model is not meaningful for SL gloss->Arabic, so a non-fatal fallback returns the
gloss unchanged and logs a warning. Fine-tune on (gloss_text, arabic_text) pairs from
the manifests, then point `--model` / `model_name` at the checkpoint.

Fine-tune with:
    python src/translation/train_translation.py --config configs/baseline.yaml
then set `translation.model_name: checkpoints/translation` in the config.
"""
from __future__ import annotations

from typing import List, Optional

DEFAULT_MODEL = "google/mt5-small"
# Task prefix prepended to the gloss at both fine-tuning and inference time.
# train_translation.py imports this so the two stages stay in sync.
PROMPT_PREFIX = "translate gloss to Arabic: "


class GlossToArabicTranslator:
    """Thin wrapper around an mT5 seq2seq model for gloss -> Arabic."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None, max_new_tokens: int = 64):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        self._device = device
        self._available = False
        self._load()

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self._device)
            self._model.eval()
            self._available = True
        except Exception as e:  # noqa: BLE001 — keep inference usable without transformers
            print(f"[translation] mT5 unavailable ({e}); falling back to identity (gloss passthrough).")
            self._available = False

    def translate(self, gloss: str) -> str:
        if not self._available or not gloss.strip():
            return gloss
        import torch

        prompt = f"{PROMPT_PREFIX}{gloss}"
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True).to(self._device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self._tokenizer.decode(out[0], skip_special_tokens=True)

    def translate_batch(self, glosses: List[str]) -> List[str]:
        return [self.translate(g) for g in glosses]


SMALL_TF_DEFAULT_CKPT = "checkpoints/translation_small_transformer.pt"


class SmallTransformerTranslator:
    """Wraps the from-scratch SmallTransformerSeq2Seq (src/translation) — no Hugging Face.

    Falls back to gloss passthrough (non-fatal) if the checkpoint is missing or torch is
    unavailable, mirroring GlossToArabicTranslator's behavior.
    """

    def __init__(self, checkpoint: str = SMALL_TF_DEFAULT_CKPT, device: Optional[str] = None):
        self.checkpoint = checkpoint
        self._translate_fn = None
        self._available = False
        self._load(device)

    def _load(self, device: Optional[str]) -> None:
        try:
            from pathlib import Path

            import torch

            from src.translation.predict import translate as _translate
            from src.translation.small_transformer import load_model

            if not Path(self.checkpoint).exists():
                raise FileNotFoundError(self.checkpoint)
            dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            model, src_vocab, tgt_vocab, meta = load_model(self.checkpoint, dev)
            max_len = meta["model_config"]["max_len"]
            self._translate_fn = lambda g: _translate(g, model, src_vocab, tgt_vocab, dev, max_len)
            self._available = True
        except Exception as e:  # noqa: BLE001
            print(f"[translation] small transformer unavailable ({e}); falling back to passthrough.")
            self._available = False

    def translate(self, gloss: str) -> str:
        if not self._available or not gloss.strip():
            return gloss
        return self._translate_fn(gloss)

    def translate_batch(self, glosses: List[str]) -> List[str]:
        return [self.translate(g) for g in glosses]


# Module-level singletons so callers (e.g. real-time inference) don't reload per call.
_TRANSLATOR: Optional[GlossToArabicTranslator] = None
_SMALL_TF: Optional[SmallTransformerTranslator] = None


def gloss_to_arabic(gloss: str, model_name: str = DEFAULT_MODEL) -> str:
    """Translate a single gloss string to Arabic with the mT5 backend."""
    global _TRANSLATOR
    if _TRANSLATOR is None or _TRANSLATOR.model_name != model_name:
        _TRANSLATOR = GlossToArabicTranslator(model_name)
    return _TRANSLATOR.translate(gloss)


def gloss_to_arabic_small(gloss: str, checkpoint: str = SMALL_TF_DEFAULT_CKPT) -> str:
    """Translate a single gloss string to Arabic with the from-scratch small Transformer."""
    global _SMALL_TF
    if _SMALL_TF is None or _SMALL_TF.checkpoint != checkpoint:
        _SMALL_TF = SmallTransformerTranslator(checkpoint)
    return _SMALL_TF.translate(gloss)


def translate(
    gloss: str, backend: str = "mt5",
    model_name: str = DEFAULT_MODEL, checkpoint: str = SMALL_TF_DEFAULT_CKPT,
) -> str:
    """Unified entry point: backend = 'mt5' or 'small_transformer'."""
    if backend == "small_transformer":
        return gloss_to_arabic_small(gloss, checkpoint)
    return gloss_to_arabic(gloss, model_name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gloss -> Arabic translation.")
    parser.add_argument("--gloss", required=True)
    parser.add_argument("--backend", default="mt5", choices=["mt5", "small_transformer"])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="mT5 model name/path.")
    parser.add_argument("--checkpoint", default=SMALL_TF_DEFAULT_CKPT, help="Small-transformer checkpoint.")
    args = parser.parse_args()
    print(translate(args.gloss, args.backend, args.model, args.checkpoint))
