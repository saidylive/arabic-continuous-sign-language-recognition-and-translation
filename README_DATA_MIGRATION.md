# README — Data Migration: Hugging Face → Local Pose PKL

The **data ingestion layer only** was refactored. Models, training loop, translation,
and real-time inference are unchanged. Architecture is identical:

```
Pose sequence → Normalize → BiLSTM/Conformer + CTC → Gloss → Arabic (mT5-small) → Real-time
```

## Dataset structure (the new source)

The pose data is now a **local pickle**, `pose_data_isharah2000_hands_lips_body.pkl`
(Isharah-2000). Full schema in [`docs/dataset_schema.md`](docs/dataset_schema.md),
derived from the official reader notebook ([`docs/guide_isharah_pose_pkl_reader_visualizer.ipynb`](docs/guide_isharah_pose_pkl_reader_visualizer.ipynb)).

```
pose_dict: dict[sample_id -> {"keypoints": ndarray(T, J, 2)}]   # 30,000 samples
  J = 86 = 21 right hand + 21 left hand + 19 lips + 25 body
  flattened per frame to (T, F), F = J*2 = 172
```

**The PKL contains poses only — no gloss, no Arabic, no split.** Labels/splits must come
from a separate annotation CSV (keyed by `sample_id`), passed via `--labels`.

## What changed

**Deprecated** (kept, refuses to run): `src/data/download_pose_dataset.py` (Hugging Face).

**Added:**
- `src/data/load_pose_pkl.py` — safe PKL open, schema-adaptive parsing (list / dict /
  nested-by-split / numpy object array), standardization, optional label merge. Writes
  `data/processed/standardized.pkl` + `data/manifests/pose_metadata.csv`.
- `src/data/validate_pose.py` — sequence/feature/missing/invalid/label checks → `outputs/data_report.json`.
- `docs/dataset_schema.md`, `scripts/load_pose.sh`.

**Modified (data layer only):**
- `src/data/build_manifest.py` — reads `standardized.pkl`, **normalizes** each pose,
  saves `data/processed/pose/sample_NNNNNN.npy`, emits manifests with schema
  `sample_id, pose_file, gloss_text, arabic_text, sequence_length`.
- `src/data/dataset.py` — pose column renamed `pose_path` → `pose_file`.
- `src/features/normalize_pose.py` — CLI defaults for 2-D `(x,y)` data and shoulder joints 72/73.
- `configs/baseline.yaml` — `source.pkl_path` / `source.labels_csv`; `features.num_dims: 2`,
  shoulder indices 72/73, `normalize: false` (poses pre-normalized at build).
- `src/app/inference.py`, `src/inference/realtime_pose_stream.py` — always normalize raw
  live input (train-time `normalize` flag only governs dataset re-normalization).

**Unchanged:** `bilstm_ctc.py`, `conformer_ctc.py`, `train_ctc.py` (logic), `evaluate.py`,
`decode.py`, translation stage, checkpoint format.

## Preprocessing pipeline

1. `load_pose_pkl.py`: PKL → standardized records `{sample_id, pose[T,F], gloss_text,
   arabic_text, split, sequence_length}` (+ optional label merge).
2. `build_manifest.py`: per sample → `fill_missing → center/scale normalize → smooth →
   subsample` (`normalize_pose.process`) → `data/processed/pose/sample_NNNNNN.npy`; splits.
3. Training reads the normalized `.npy` (pose augmentation applied on-the-fly; no re-normalization).

## Commands

```bash
export PYTHONPATH=.

# 1. Load & standardize the PKL (attach labels if you have them)
python src/data/load_pose_pkl.py \
  --input data/raw/pose_data_isharah2000_hands_lips_body.pkl \
  --labels data/raw/labels.csv          # optional; columns: sample_id,gloss_text,arabic_text,split

# 2. Build normalized manifests + vocab
python src/data/build_manifest.py
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json

# 3. Validate the data
python src/data/validate_pose.py        # -> outputs/data_report.json

# 4. Train (unchanged)
python src/training/train_ctc.py --config configs/baseline.yaml

# 5. Evaluate / infer / realtime — unchanged
python src/training/evaluate.py --config configs/baseline.yaml --split test
python src/app/inference.py --pose data/processed/pose/sample_000000.npy --translate
python src/inference/realtime_pose_stream.py --replay data/processed/pose/sample_000000.npy
```

Shell wrappers: `scripts/load_pose.sh`, `scripts/build_manifest.sh`,
`scripts/normalize_pose.sh`, `scripts/train_baseline.sh`.

## Validation performed

End-to-end on a synthetic PKL matching the exact notebook schema
(`dict[sample_id] -> {"keypoints": (T, 86, 2)}`):

- ✓ **schema parsed** — `load_pose_pkl` detected CASE B, `F = 172` consistent
- ✓ **shapes valid** — manifests with `pose_file`; `validate_pose` → `ok: true`, no NaN/Inf, F consistent
- ✓ **one batch / one epoch trains** — `feature_dim=172` auto-inferred, **CTC loss computes**
- ✓ deprecated HF loader refuses to run and points to `load_pose_pkl.py`

## Assumptions & TODOs

- **Labels are external.** The pose PKL has no gloss/Arabic/split — supply `--labels` (and
  set `source.labels_csv`). Without gloss targets, CTC training has nothing to learn;
  `build_manifest` and `validate_pose` warn rather than crash.
- **`J = 86` assumed constant** (body = 25). Shoulder anchors are global joints **72 / 73**.
  If `J` differs, update `features.shoulder_left_idx/right_idx`; `validate_pose.py` flags
  feature-dim inconsistency.
- **Place the PKL** at `data/raw/pose_data_isharah2000_hands_lips_body.pkl` (or pass `--input`).

## Next steps

1. Obtain/point at the real PKL + the Isharah CSLR annotation CSV (gloss + Arabic + official split).
2. Run the commands above on the full 30k set; check `outputs/data_report.json`.
3. Train the BiLSTM baseline, then fine-tune the translator
   (`python src/translation/train_translation.py`).
