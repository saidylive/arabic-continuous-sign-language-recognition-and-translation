# Migration Report — Raw Video → Isharah Pose Pipeline

Scope: refactor the existing skeleton from a **video → frame/pose extraction → CTC**
pipeline to a **pose-sequence → CTC** pipeline. The project structure, checkpoints
format, and the gloss→Arabic translation stage are preserved.

## Old vs new architecture

| | OLD | NEW |
|---|---|---|
| Input | raw `.mp4` video | pose sequence `[T, F]` |
| Preprocessing | OpenCV frame decode + MediaPipe Holistic | none (poses come from the HF dataset) |
| Encoder | BiLSTM / Conformer + CTC | unchanged (BiLSTM / Conformer + CTC) |
| Output | gloss → Arabic | gloss → Arabic → real-time stream |

## Step-1 inspection findings — dependencies on raw video

| File | Video dependency found |
|---|---|
| `src/features/extract_frames.py` | OpenCV `VideoCapture`, frame decode/resize → image tensors |
| `src/features/extract_pose.py` | OpenCV + MediaPipe Holistic; reads `.mp4`, writes keypoint `.npy` |
| `src/features/normalize_keypoints.py` | pose-based but tied to the extraction layout; superseded |
| `src/data/download_isharah.py` | resolved `video_path` / `video_id`, materialized video paths into the manifest |
| `src/data/build_manifest.py` | emitted `video_id, video_path_or_url` columns |
| `src/data/dataset.py` | located `.npy` via `video_id`; returned a tuple, not a dict |
| `src/app/inference.py` | imported `extract_pose.extract_video`, ran MediaPipe on a clip |
| `configs/baseline.yaml` | `features:` block describing MediaPipe landmark slices |

No code assumed 4-D image tensors `[B,T,H,W,C]` at the model level — the encoder was
already `[B,T,F]`. The migration is therefore concentrated in the **data** and
**preprocessing** layers, not the model.

## Files REMOVED

- `src/features/extract_frames.py` — raw-frame decoding, no longer needed.
- `src/features/extract_pose.py` — MediaPipe/OpenCV extraction stage; poses are now provided by the dataset.
- `src/features/normalize_keypoints.py` — replaced by `src/features/normalize_pose.py`.
- `src/data/download_isharah.py` — renamed to `src/data/download_pose_dataset.py`.
- `scripts/extract_pose.sh` — replaced by `scripts/normalize_pose.sh`.

## Files ADDED

- `src/data/download_pose_dataset.py` — loads the Isharah **Pose** dataset, detects pose schema, materializes `.npy`, writes `data/manifests/pose_metadata.csv`.
- `src/features/normalize_pose.py` — `normalize() / smooth() / fill_missing() / subsample()` over `[T,F]`.
- `src/training/augment_pose.py` — temporal jitter, frame drop, gaussian noise.
- `src/translation/gloss_to_arabic.py` — mT5-small gloss→Arabic stage (scaffold, preserved behavior).
- `src/inference/realtime_pose_stream.py` — 64-frame sliding-window live pose CSLR + Arabic.
- `scripts/download_pose.sh`, `scripts/normalize_pose.sh`.
- `README_MIGRATION.md`.

## Files MODIFIED

- `src/data/build_manifest.py` — new schema `sample_id, pose_path, gloss_text, arabic_text, sequence_length`.
- `src/data/dataset.py` — loads `pose_path` `.npy`, returns a **dict** `{pose, labels, input_length, target_length}`; pads variable length.
- `src/models/bilstm_ctc.py` — docstring/contract clarified as pose `[B,T,F] → [T,B,C]` (architecture unchanged).
- `src/models/conformer_ctc.py` — same contract note.
- `src/training/train_ctc.py` — removed any frame/image assumptions; added pose augmentation; dict-batch handling.
- `src/training/evaluate.py` — adds WER + CER + gloss accuracy; writes `outputs/evaluation.json`.
- `src/utils/metrics.py` — adds `cer()` and `gloss_accuracy()`.
- `src/app/inference.py` — consumes a pose `.npy`/array directly; no MediaPipe.
- `configs/baseline.yaml` — `dataset: IsharahPose`, `input_type: pose`, pose paths, augmentation block.

## Files PRESERVED (unchanged behavior / format)

- `src/models/bilstm_ctc.py`, `conformer_ctc.py` core layers and `[T,B,C]` output.
- `src/training/decode.py` — greedy CTC decoding.
- `src/utils/vocab.py`, `src/utils/seed.py`.
- Checkpoint format (`{model, config, input_dim, vocab}`) — backward compatible.
- Translation stage contract (`gloss → Arabic`).

## TODOs gating real-dataset wiring

- Confirm the Isharah Pose pose column name and per-frame feature dimension `F`
  (see `download_pose_dataset.py` `POSE_CANDIDATES` and the printed schema).
- Confirm split names and whether poses are inline arrays or referenced files.
