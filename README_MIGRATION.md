# README — Video → Pose Migration

The project was migrated from a **raw-video** pipeline to an **Isharah Pose** pipeline.
The repository, structure, checkpoint format, and the gloss→Arabic translation stage are
unchanged. See `migration_report.md` for the full file-by-file changelog.

## What changed

**New architecture**

```
Pose sequence [T, F]
  → (normalize / augment)
  → BiLSTM (or Conformer) + CTC
  → Gloss
  → Arabic translation (mT5-small)
  → Real-time pose-stream inference
```

**Removed** (raw-video preprocessing):
- `src/features/extract_frames.py`, `src/features/extract_pose.py` (OpenCV + MediaPipe)
- `src/features/normalize_keypoints.py` (→ `normalize_pose.py`)
- `src/data/download_isharah.py` (→ `download_pose_dataset.py`)
- `scripts/download_data.sh`, `scripts/extract_pose.sh`
- `opencv-python` / `mediapipe` dependencies

**Added**:
- `src/data/download_pose_dataset.py` — loads the Isharah **Pose** dataset, auto-detects
  schema, materializes `data/processed/poses/<id>.npy`, writes `data/manifests/pose_metadata.csv`.
- `src/features/normalize_pose.py` — `normalize() / smooth() / fill_missing() / subsample()`.
- `src/training/augment_pose.py` — temporal jitter, frame drop, gaussian noise.
- `src/translation/gloss_to_arabic.py` — mT5-small gloss→Arabic stage.
- `src/inference/realtime_pose_stream.py` — 64-frame sliding-window live CSLR + Arabic.
- `scripts/download_pose.sh`, `scripts/normalize_pose.sh`.

**Changed**: `build_manifest.py`, `dataset.py`, `train_ctc.py`, `evaluate.py`,
`metrics.py`, `app/inference.py`, `configs/baseline.yaml`, `requirements.txt`.

## New manifest schema

```
sample_id, split, pose_path, gloss_text, arabic_text, sequence_length
```
(was: `video_id, video_path_or_url, gloss_text, arabic_text, num_gloss_tokens`)

## Expected pose tensor shapes

| Stage | Shape |
|---|---|
| Per-sample pose file (`.npy`) | `[T, F]` |
| Dataset `__getitem__` → `pose` | `[T, F]` |
| `collate_fn` → batched `pose` | `[B, T, F]` |
| Model input | `[B, T, F]` |
| Model output (log-probs for CTC) | `[T, B, C]` |
| Real-time window | `[64, F]` |

`F` = pose features per frame (`num_landmarks × num_dims`) and is **auto-inferred** from
the pose files at train time. `T` is variable; batches are zero-padded with per-sample
`input_lengths`.

## New commands

```bash
pip install -r requirements.txt
export PYTHONPATH=.

# 1. Download the pose dataset (no raw video), inspect schema, write metadata + poses
python src/data/download_pose_dataset.py --subset Isharah-1000 --limit 20

# 2. Build train/dev/test manifests + gloss vocab
python src/data/build_manifest.py
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json

# 3. (optional) cache normalized poses for inspection
python src/features/normalize_pose.py --split train --limit 20

# 4. Train the BiLSTM+CTC baseline (normalization + pose augmentation built in)
python src/training/train_ctc.py --config configs/baseline.yaml

# 5. Evaluate -> WER / CER / gloss accuracy + outputs/evaluation.json
python src/training/evaluate.py --config configs/baseline.yaml --split test

# 6. Single-sample inference (pose .npy -> gloss [-> Arabic])
python src/app/inference.py --pose data/processed/poses/<id>.npy --translate

# 7. Real-time mode (replay a pose file as a live stream)
python src/inference/realtime_pose_stream.py --checkpoint checkpoints/best.pt \
    --replay data/processed/poses/<id>.npy
```

Shell wrappers: `scripts/download_pose.sh`, `scripts/build_manifest.sh`,
`scripts/normalize_pose.sh`, `scripts/train_baseline.sh`.

## Validation performed

Validated end-to-end on a synthetic pose fixture (no network needed):
- ✓ manifest builds with the new schema
- ✓ dataset returns `{pose, labels, input_length, target_length}`; `collate_fn` pads to `[B, T, F]`
- ✓ one batch trains; **CTC loss computes and decreases** (BiLSTM, blank=0)
- ✓ evaluate writes WER/CER/gloss-accuracy to `outputs/evaluation.json`
- ✓ single-sample inference and the 64-frame real-time replay run

> macOS note: `aten::_ctc_loss` is **not implemented on Apple MPS**, so `device: auto`
> resolves to CPU (or CUDA) for training. To force MPS, set `device: mps` and export
> `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Next steps / TODOs (real-dataset wiring)

1. **Confirm the pose schema.** Run step 1 and verify the printed `sample_id / pose /
   gloss / arabic` field resolution and the **pose dimensions** (`F`). Adjust
   `POSE_CANDIDATES` in `download_pose_dataset.py` or the `source.fields` / `features`
   blocks in `configs/baseline.yaml` if needed.
2. **Confirm `shoulder_left_idx` / `shoulder_right_idx`** in `configs/baseline.yaml` match
   the real landmark ordering (used for pose normalization).
3. **Fine-tune the translator.** Run `python src/translation/train_translation.py
   --config configs/baseline.yaml` (mT5-small on the `(gloss_text, arabic_text)` manifest
   pairs); it saves to `checkpoints/translation/`. Point `translation.model_name` there.
4. **Wire a live pose source** into `PoseStreamer.from_camera()` for true real-time use.
