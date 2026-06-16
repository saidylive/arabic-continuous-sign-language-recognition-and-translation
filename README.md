# isharah-realtime-translator

MVP pipeline for **Arabic Continuous Sign Language Recognition & Translation** on the
[`snalyami/Isharah`](https://huggingface.co/datasets/snalyami/Isharah) dataset
(first target subset: **Isharah-1000**).

Pipeline: **Video → Pose keypoints (MediaPipe Holistic) → BiLSTM + CTC → Gloss**, evaluated with **WER**.
A `Gloss → Arabic` translation stage is scaffolded for later work.

> ⚠️ The exact Isharah schema (column names, split layout, whether videos ship as
> files or URLs) is **not hard-coded**. `download_isharah.py` inspects the schema and
> auto-resolves fields; search the code for `TODO` to find the few spots you may need
> to adjust after inspecting the real dataset.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -r requirements.txt
```

Run everything **from the project root** so relative paths resolve. The `src` package is
imported as `src.*`, so set:

```bash
export PYTHONPATH=.
```

## 2. Download & inspect the dataset

```bash
bash scripts/download_data.sh                 # or:
python src/data/download_isharah.py --subset Isharah-1000 --limit 20
```

This prints the available configs/splits, the **column names**, sample rows, the
auto-resolved key fields, and writes `data/manifests/isharah_1000_raw.csv`.

Interactive inspection:

```bash
jupyter notebook notebooks/01_dataset_inspection.ipynb
```

## 3. Build manifests + vocabulary

```bash
bash scripts/build_manifest.sh                # or:
python src/data/build_manifest.py --limit 20
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json
```

Produces `data/manifests/{train,dev,test}.csv` with schema:

```
video_id, split, video_path_or_url, gloss_text, arabic_text, num_gloss_tokens
```

and `data/processed/gloss_vocab.json` (**id 0 = `<blank>`** for CTC, id 1 = `<unk>`).

## 4. Extract pose keypoints

```bash
bash scripts/extract_pose.sh train            # or:
python src/features/extract_pose.py --split train --limit 20
```

Writes one `data/processed/keypoints/<video_id>.npy` of shape `[T, F]` per video
(upper-body pose + left hand + right hand; missing landmarks → zeros) and an
extraction log under `logs/`. See `notebooks/02_pose_extraction.ipynb` for a visual walk-through.

## 5. Train the baseline

```bash
bash scripts/train_baseline.sh                # or:
python src/training/train_ctc.py --config configs/baseline.yaml
```

Trains `BiLSTMCTC` with `nn.CTCLoss(blank=0)` + AdamW + gradient clipping, logs epoch
loss and **dev WER**, and saves `checkpoints/best.pt` (best dev WER) and `last.pt`.
Notebook: `notebooks/03_train_bilstm_ctc.ipynb`.

## 6. Evaluate

```bash
python src/training/evaluate.py --config configs/baseline.yaml --split test
```

Prints WER and writes `outputs/predictions_test.csv` (`reference,hypothesis`).

## 7. Single-clip inference

```bash
python src/app/inference.py --video path/to/clip.mp4 --checkpoint checkpoints/best.pt
```

## 8. Gloss → Arabic (next step)

`arabic_text` is carried through every manifest so a seq2seq translator can be trained
later. `src/app/inference.py::gloss_to_arabic` is the integration point (currently a
pass-through placeholder). Suggested: fine-tune a small Transformer / MarianMT / mBART
on `(gloss_text, arabic_text)` pairs.

## Quick smoke test (tiny sample)

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python src/data/download_isharah.py --subset Isharah-1000 --limit 20
python src/data/build_manifest.py --limit 20
python src/features/extract_pose.py --split train --limit 20
python src/training/train_ctc.py --config configs/baseline.yaml
```

## Project structure

```
isharah-realtime-translator/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/baseline.yaml
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_pose_extraction.ipynb
│   └── 03_train_bilstm_ctc.ipynb
├── data/
│   ├── raw/            # downloaded videos (gitignored)
│   ├── processed/      # keypoints/, gloss_vocab.json
│   └── manifests/      # raw + train/dev/test CSVs
├── src/
│   ├── data/           # download_isharah, build_manifest, dataset
│   ├── features/       # extract_frames, extract_pose, normalize_keypoints
│   ├── models/         # bilstm_ctc, conformer_ctc
│   ├── training/       # train_ctc, evaluate, decode
│   ├── utils/          # vocab, metrics, seed
│   └── app/            # inference
└── scripts/            # download_data, build_manifest, extract_pose, train_baseline
```

## Notes & constraints

- Dataset column names are auto-detected, not assumed — adjust `TODO`s if detection is wrong.
- Every stage handles missing videos / labels / keypoints gracefully and supports `--limit`.
- Designed to run first on a small sample (`--limit 20`), then scale up.
- If Isharah serves videos as remote URLs, download them into `data/raw/` and point
  `video_path_or_url` at the local files before pose extraction (see `TODO` in `extract_pose.py`).
```
