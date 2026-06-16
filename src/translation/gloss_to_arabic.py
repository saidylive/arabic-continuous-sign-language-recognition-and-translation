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


# Module-level singleton so callers (e.g. real-time inference) don't reload per call.
_TRANSLATOR: Optional[GlossToArabicTranslator] = None


def gloss_to_arabic(gloss: str, model_name: str = DEFAULT_MODEL) -> str:
    """Convenience function: translate a single gloss string to Arabic."""
    global _TRANSLATOR
    if _TRANSLATOR is None or _TRANSLATOR.model_name != model_name:
        _TRANSLATOR = GlossToArabicTranslator(model_name)
    return _TRANSLATOR.translate(gloss)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gloss -> Arabic translation (mT5-small).")
    parser.add_argument("--gloss", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(gloss_to_arabic(args.gloss, args.model))
