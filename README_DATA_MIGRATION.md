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

## Labels source

Labels are NOT in the pose PKL. Two sources, both with `SI` (Signer-Independent) and
`US` (Unseen-Sentences) tracks; `id` == pose `sample_id`:

| Source | Format | Translation | Test split | Poses covered (of 30k) |
|---|---|---|---|---|
| **Local `data/raw/isharah1000/` (preferred)** | `id\|gloss\|text` | ✅ | ✅ | **15,000** |
| HF `GufranSabri/isharah-selfi` | `id\|gloss` | ❌ | ❌ | 4,949 (SI) |

**Local SI** = `SI/{train,dev,test}.txt` (10,000 / 1,000 / 4,000), and the `text` column
gives the fluent Arabic translation (→ `arabic_text`, enabling the gloss→Arabic stage). SI
and US locally are the **same 15,000 ids** under different splits. `fetch_isharah_labels.py`
parses either source into a labels CSV.

> Coverage: the local annotations cover **15,000 / 30,000** poses (the first 1,000
> sentences). The remaining 15,000 are isharah-2000's extra sentences — labeling them needs
> the isharah-2000 annotation files (not present). Adding the HF SI set nets only +1,722.

## Commands

```bash
export PYTHONPATH=.

# 1. Load & standardize the PKL (poses only)
python src/data/load_pose_pkl.py --input data/raw/pose_data_isharah2000_hands_lips_body.pkl

# 2. Fetch labels. Preferred: local 3-column source (gloss + Arabic translation + test).
python src/data/fetch_isharah_labels.py --dir data/raw/isharah1000 --track SI --out data/raw/labels.csv
#   (or HF gloss-only:  python src/data/fetch_isharah_labels.py --track SI --out data/raw/labels.csv)

# 3. Build manifests: merge labels, keep labeled samples, honor benchmark split, normalize
python src/data/build_manifest.py --labels data/raw/labels.csv
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json

# 4. Validate (structure_ok + labels_ok)
python src/data/validate_pose.py        # -> outputs/data_report.json

# 5. Train / evaluate / infer / realtime (unchanged)
python src/training/train_ctc.py --config configs/baseline.yaml
python src/training/evaluate.py --config configs/baseline.yaml --split dev   # no public test labels
python src/app/inference.py --pose data/processed/pose/sample_000000.npy --translate
python src/inference/realtime_pose_stream.py --replay data/processed/pose/sample_000000.npy
```

`build_manifest.py --labels` merges onto the existing `standardized.pkl` (no need to
re-read the multi-GB source PKL). Pass `--keep-unlabeled` to retain pose-only samples.

Shell wrappers: `scripts/load_pose.sh`, `scripts/build_manifest.sh`,
`scripts/normalize_pose.sh`, `scripts/train_baseline.sh`.

## Validation performed (real data)

On the **real 30,000-sample PKL** + **SI** labels from `GufranSabri/isharah-selfi`:

- ✓ **schema parsed** — `load_pose_pkl` CASE B, `F = 172` consistent across all 30k
- ✓ **structure valid** — `validate_pose` `structure_ok: true` (no NaN/Inf, no missing files/frames, F consistent); seq len 29–843, mean ~187
- ✓ **labels merged** — 4,949/7,497 SI ids matched; benchmark split honored (train 3,449 / dev 1,500); `labels_ok: true` → `ok: true`
- ✓ **vocab** — 962 Arabic glosses (+ `<blank>`, `<unk>`)
- ✓ **training runs** — one epoch on real labeled poses, `feature_dim=172`, **CTC loss computes** (~177)
- ✓ deprecated HF loader refuses to run and redirects

## Assumptions & TODOs

- **Labels come from `GufranSabri/isharah-selfi`** (`fetch_isharah_labels.py`), keyed by
  `sample_id`. Gloss only — no fluent-Arabic translation, so the gloss→Arabic translator
  has no supervised pairs from this source yet (the gloss is already Arabic).
- **No public test split** — evaluate on `dev`.
- **`J = 86` assumed constant** (body = 25). Shoulder anchors are global joints **72 / 73**.
  If `J` differs, update `features.shoulder_left_idx/right_idx`; `validate_pose.py` flags
  feature-dim inconsistency.
- **Place the PKL** at `data/raw/pose_data_isharah2000_hands_lips_body.pkl` (or pass `--input`).

## Next steps

1. Train the BiLSTM baseline on the SI track (or `--track US` / `both` for more coverage).
2. Evaluate on `dev`; inspect `outputs/predictions_dev.csv`.
3. Source fluent-Arabic references if you want to train the gloss→Arabic translator
   (`python src/translation/train_translation.py`); otherwise the gloss output is already Arabic.
