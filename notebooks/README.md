# Notebooks

Local exploration notebooks plus a GPU Colab suite for training. The pipeline is two
stages: **pose → gloss** (CTC recognizer) then **gloss → Arabic** (mT5 translator).

## Local (CPU) notebooks

| Notebook | Purpose |
|---|---|
| `01_dataset_inspection.ipynb` | Inspect the Isharah-2000 pose PKL schema (see `docs/dataset_schema.md`). |
| `02_pose_extraction.ipynb` | Inspect normalized pose `.npy` and the `normalize_pose` chain. |
| `03_train_bilstm_ctc.ipynb` | Train BiLSTM+CTC locally with live loss/WER tracking. |

> macOS: CTC is unsupported on Apple MPS, so local training runs on CPU and is slow
> (~5 min/epoch, and laptops thermally throttle on long runs). Use Colab for real runs.

## Colab (GPU) suite

All three Colab notebooks share **one data bundle** and write results to your Drive.

| Notebook | Trains | Output (Drive) |
|---|---|---|
| `colab_train_gpu.ipynb` | BiLSTM + CTC (pose → gloss) | `runs/` |
| `colab_train_conformer_gpu.ipynb` | Conformer + CTC (pose → gloss) | `runs_conformer/` |
| `colab_train_translation_gpu.ipynb` | mT5-small (gloss → Arabic) | `runs_translation/` |

> **Recognizer vs. translator splits.** The recognizer uses the **SI (signer-independent)**
> manifests (`data/manifests/`) — its test set is unseen signers. The translator is
> **closed-set** (`USE_US_SPLIT=False`): it learns the fixed ~1,000-sentence phrase set, and
> its BLEU/chrF reflect in-set performance — the intended deployment. Translation is
> signer-agnostic, so the SI split shares sentences across train/dev (≈98%); that's
> *memorization by design* for a fixed phrase set, not a bug. To instead measure open-set
> generalization to new sentences, set `USE_US_SPLIT=True` (unseen-sentence split,
> `data/manifests_us/`) — expect a much lower, honest BLEU.

### 1. Build the data bundle (once, locally)

```bash
cd isharah-realtime-translator
tar -cf isharah_colab_bundle.tar --exclude='__pycache__' \
  src configs/baseline.yaml \
  data/manifests/train.csv data/manifests/dev.csv data/manifests/test.csv \
  data/processed/pose data/processed/gloss_vocab.json
```

The bundle (~2.2 GB) holds the code, configs, manifests (with gloss **and** Arabic
labels), the 15k normalized pose `.npy`, and the vocab. **Rebuild it whenever `src/`,
the manifests, or the poses change** (e.g. switching label track SI ↔ US).

### 2. Upload it to Google Drive (once)

Put `isharah_colab_bundle.tar` at `MyDrive/isharah/`. All three notebooks default to that
path; edit the `BUNDLE` variable in the Setup cell if you use another location.

### 3. Run a notebook

1. Colab → **File → Upload notebook** → pick one of the `colab_*.ipynb`.
2. **Runtime → Change runtime type → GPU (T4)**.
3. Run top to bottom. Each notebook: checks the GPU, mounts Drive, extracts the bundle to
   local disk, installs its extra deps, trains with **live curves**, and writes
   checkpoints + `*_history.csv` to its Drive folder. Re-running a notebook **resumes**
   from `last.pt` if a session dropped.

### 4. Bring models back to the repo

Checkpoints are repo-compatible (they record `model.name`, so `evaluate.py` /
`inference.py` rebuild the right architecture automatically):

```bash
# recognizer (BiLSTM or Conformer)
cp <drive>/runs[_conformer]/checkpoints/best.pt checkpoints/best.pt
python src/training/evaluate.py --checkpoint checkpoints/best.pt --split test

# translator
cp -r <drive>/runs_translation/mt5_gloss2arabic ./mt5_gloss2arabic
# then in configs/baseline.yaml:  translation.model_name: mt5_gloss2arabic
```

### 5. Assemble the cascade

```bash
python src/app/inference.py --pose data/processed/pose/sample_000000.npy --translate
```

runs **pose → gloss (CTC) → Arabic (mT5)**. For live use, `src/inference/realtime_pose_stream.py`.

> Tip: train BiLSTM and Conformer recognizers, compare their `runs*/training_history.csv`
> on the same dev/test splits, and feed the better one's gloss into the translator.
