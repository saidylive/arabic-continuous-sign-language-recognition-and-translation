# isharah-realtime-translator

MVP pipeline for **Arabic Continuous Sign Language Recognition & Translation** on the
[`snalyami/Isharah`](https://huggingface.co/datasets/snalyami/Isharah) **Pose** dataset
(first target subset: **Isharah-1000**).

Pipeline: **Pose sequence → BiLSTM + CTC → Gloss → Arabic (mT5-small) → real-time stream**, evaluated with **WER / CER / gloss accuracy**.

> This project was migrated from a raw-video pipeline to a pose-sequence pipeline — see
> [`README_MIGRATION.md`](README_MIGRATION.md) and [`migration_report.md`](migration_report.md).
> The model consumes **pre-extracted pose sequences** `[T, F]`; there is no video decode
> or MediaPipe step.

> ⚠️ The exact Isharah Pose schema (field names, pose dimension `F`, split layout) is
> **not hard-coded**. `download_pose_dataset.py` inspects the schema and auto-resolves
> fields; search the code for `TODO` for the few spots to adjust after inspecting the real dataset.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -r requirements.txt
export PYTHONPATH=.                                  # `src.*` imports + relative paths
```

Run everything **from the project root**.

## 2. Download & inspect the pose dataset

```bash
bash scripts/download_pose.sh                 # or:
python src/data/download_pose_dataset.py --subset Isharah-1000 --limit 20
```

Prints configs/splits, **columns**, a sample record, and the **pose dimensions**; saves
pose arrays to `data/processed/poses/<sample_id>.npy` and `data/manifests/pose_metadata.csv`.
No raw video is downloaded. Interactive: `notebooks/01_dataset_inspection.ipynb`.

## 3. Build manifests + vocabulary

```bash
bash scripts/build_manifest.sh                # or:
python src/data/build_manifest.py --limit 20
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json
```

Produces `data/manifests/{train,dev,test}.csv` with schema:

```
sample_id, split, pose_path, gloss_text, arabic_text, sequence_length
```

and `data/processed/gloss_vocab.json` (**id 0 = `<blank>`** for CTC, id 1 = `<unk>`).

## 4. (Optional) cache normalized poses

```bash
bash scripts/normalize_pose.sh train          # or:
python src/features/normalize_pose.py --split train --limit 20
```

`normalize_pose.py` provides `fill_missing / normalize / smooth / subsample` over `[T, F]`.
Training applies the same normalization on-the-fly, so this step is for caching/inspection.
See `notebooks/02_pose_extraction.ipynb`.

## 5. Train the baseline

```bash
bash scripts/train_baseline.sh                # or:
python src/training/train_ctc.py --config configs/baseline.yaml
```

Trains `BiLSTMCTC` (`Linear(F→256) → 2× BiLSTM → Linear→C`) with `nn.CTCLoss(blank=0)`,
AdamW, gradient clipping, and **pose augmentation** (temporal jitter, frame drop, gaussian
noise). Logs epoch loss + **dev WER**; saves `checkpoints/best.pt` and `last.pt`.
Notebook: `notebooks/03_train_bilstm_ctc.ipynb`.

> macOS: CTC loss is unsupported on Apple MPS, so `device: auto` uses CPU/CUDA. To force
> MPS set `device: mps` and `export PYTORCH_ENABLE_MPS_FALLBACK=1`.

## 6. Evaluate

```bash
python src/training/evaluate.py --config configs/baseline.yaml --split test
```

Prints **WER / CER / gloss accuracy**, writes `outputs/predictions_test.csv` and
`outputs/evaluation.json`.

## 7. Single-sample inference

```bash
python src/app/inference.py --pose data/processed/poses/<id>.npy --checkpoint checkpoints/best.pt --translate
```

## 8. Real-time mode

```bash
python src/inference/realtime_pose_stream.py --checkpoint checkpoints/best.pt \
    --replay data/processed/poses/<id>.npy
```

`camera → live pose stream → 64-frame window → CSLR → gloss → Arabic`, showing partial
gloss, Arabic subtitle, and confidence. Plug a live pose source into
`PoseStreamer.from_camera()`.

## 9. Gloss → Arabic translation

`src/translation/gloss_to_arabic.py` wraps **mT5-small**. Without a fine-tuned checkpoint
it falls back to gloss passthrough. Fine-tune on the `(gloss_text, arabic_text)` manifest
pairs, then set `translation.model_name` to the output dir:

```bash
python src/translation/train_translation.py --config configs/baseline.yaml
# -> saves to checkpoints/translation/ ; set translation.model_name: checkpoints/translation
```

## Quick smoke test (tiny sample)

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python src/data/download_pose_dataset.py --subset Isharah-1000 --limit 20
python src/data/build_manifest.py
python src/training/train_ctc.py --config configs/baseline.yaml
```

## Project structure

```
isharah-realtime-translator/
├── README.md / README_MIGRATION.md / migration_report.md
├── requirements.txt
├── configs/baseline.yaml
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_pose_extraction.ipynb
│   └── 03_train_bilstm_ctc.ipynb
├── data/
│   ├── raw/            # (gitignored)
│   ├── processed/      # poses/, normalized/, gloss_vocab.json
│   └── manifests/      # pose_metadata + train/dev/test CSVs
├── src/
│   ├── data/           # download_pose_dataset, build_manifest, dataset
│   ├── features/       # normalize_pose
│   ├── models/         # bilstm_ctc, conformer_ctc
│   ├── training/       # train_ctc, evaluate, decode, augment_pose
│   ├── translation/    # gloss_to_arabic (mT5-small)
│   ├── inference/      # realtime_pose_stream
│   ├── utils/          # vocab, metrics, seed
│   └── app/            # inference
└── scripts/            # download_pose, build_manifest, normalize_pose, train_baseline
```

## Pose tensor shapes

`pose .npy [T, F]` → dataset `[T, F]` → `collate_fn` `[B, T, F]` → model → `[T, B, C]` (CTC).
`F` is auto-inferred from the pose files; `T` is variable (zero-padded with `input_lengths`).

## Notes & constraints

- Field names + pose dimension are auto-detected — adjust `TODO`s if detection is wrong.
- Every stage handles missing poses / labels gracefully and supports `--limit`.
- Designed to run first on a small sample (`--limit 20`), then scale up.
```
