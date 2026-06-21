# isharah-realtime-translator

MVP pipeline for **Arabic Continuous Sign Language Recognition & Translation** on the
**Isharah-2000 pose** dataset (local pose PKL).

Pipeline: **Pose sequence → Normalize → BiLSTM / Conformer + CTC → Gloss → Arabic (mT5 or custom Transformer) → real-time stream**, evaluated with **WER / CER / gloss accuracy** (recognition) and **BLEU / chrF / CER / exact-match** (translation).

> Data source: a local pickle `pose_data_isharah2000_hands_lips_body.pkl`
> (`dict[sample_id -> {"keypoints": (T, J, 2)}]`, 30k samples, J=86 → F=172). Schema in
> [`docs/dataset_schema.md`](docs/dataset_schema.md); ingestion details in
> [`README_DATA_MIGRATION.md`](README_DATA_MIGRATION.md). Earlier pipeline history:
> [`README_MIGRATION.md`](README_MIGRATION.md).

> ⚠️ The PKL has **poses only** — gloss/Arabic/split come from a separate `--labels` CSV
> keyed by `sample_id`. The model consumes pose sequences `[T, F]`; no video / MediaPipe.

## Results

Isharah-1000 (15k labeled samples). **Recognition** = signer-independent (SI) test, *unseen
signers*. **Translation** = closed-set (fixed ~1,000 sentences).

**Recognition — pose → gloss (test WER ↓ better)**

| Model | WER | CER | Gloss acc |
|---|---|---|---|
| BiLSTM + CTC (baseline) | ~0.79 (dev) | — | ~0.02 |
| **Conformer + CTC** | **0.259** | 0.228 | 0.472 |

**Translation — gloss → Arabic (test, ↑ better)**

| Model | BLEU | chrF | CER ↓ | Exact-match |
|---|---|---|---|---|
| Small Transformer (from scratch) | 71.2 | 87.8 | 0.199 | 0.765 |
| mT5-small (closed-set) | ~95 | ~97 | — | — |

> Caveats: recognition WER 0.26 is genuine unseen-signer generalization. Translation is
> **closed-set** (in-set sentences); on an open *unseen-sentence* split the honest BLEU is
> much lower (see [README_DATA_MIGRATION.md](README_DATA_MIGRATION.md)). Greedy decoding;
> beam search (`--decode beam`) shifts WER slightly.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -r requirements.txt
export PYTHONPATH=.                                  # `src.*` imports + relative paths
```

Run everything **from the project root**. Place the PKL at
`data/raw/pose_data_isharah2000_hands_lips_body.pkl`.

## 2. Load & inspect the pose PKL

```bash
bash scripts/load_pose.sh                      # or:
python src/data/load_pose_pkl.py \
  --input data/raw/pose_data_isharah2000_hands_lips_body.pkl \
  --labels data/raw/labels.csv --limit 20      # --labels optional
```

Prints top-level type, sample count, detected case, a standardized record, and **pose
dimensions** (F); writes `data/processed/standardized.pkl` + `data/manifests/pose_metadata.csv`.
Interactive: `notebooks/01_dataset_inspection.ipynb`.

## 3. Fetch gloss labels + build manifests + vocabulary

Labels aren't in the pose PKL. Preferred source is the local `isharah1000` annotations
(`id|gloss|text` → gloss + Arabic translation + test split, covering 15k poses); fetch them,
then merge at build time:

```bash
python src/data/fetch_isharah_labels.py --dir data/raw/isharah1000 --track SI --out data/raw/labels.csv
#   (HF gloss-only fallback:  python src/data/fetch_isharah_labels.py --track SI ...)

bash scripts/build_manifest.sh                # or:
python src/data/build_manifest.py --labels data/raw/labels.csv
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json
```

Normalizes each pose to `data/processed/pose/sample_NNNNNN.npy` and writes
`data/manifests/{train,dev,test}.csv` with schema:

```
sample_id, pose_file, gloss_text, arabic_text, sequence_length
```

plus `data/processed/gloss_vocab.json` (**id 0 = `<blank>`** for CTC, id 1 = `<unk>`).

## 4. Validate the data

```bash
python src/data/validate_pose.py              # -> outputs/data_report.json
```

Checks sequence lengths, feature-dim consistency, missing frames, NaN/Inf, label coverage.
`normalize_pose.py` (`fill_missing / normalize / smooth / subsample`) is reused at build time;
run its CLI (`scripts/normalize_pose.sh`) only for ad-hoc re-normalization.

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

### Train on a GPU (Colab) — recommended

Local CPU training is slow and throttles. The [`notebooks/`](notebooks/README.md) Colab
suite trains on a free GPU from one shared data bundle: **BiLSTM+CTC**, **Conformer+CTC**
(pose→gloss), and **mT5** (gloss→Arabic), each with live curves and checkpoints saved to
Drive. See [notebooks/README.md](notebooks/README.md) for the full workflow.

## 6. Evaluate

```bash
python src/training/evaluate.py --config configs/baseline.yaml --split test
# beam-search decoding (slower, usually lower WER than greedy):
python src/training/evaluate.py --checkpoint checkpoints/best_conformer.pt --split test \
    --decode beam --beam-width 10
```

`--decode` selects the CTC decoder: `greedy` (default, fast) or `beam` (prefix beam
search, no LM — slower but typically a few WER points better). Tune with `--beam-width`
and `--beam-topk` (per-frame symbol pruning). Prints **WER / CER / gloss accuracy**, writes `outputs/predictions_test.csv` and
`outputs/evaluation.json`.

## 7. Inference from a pose file or a video

```bash
# pre-extracted pose .npy
python src/app/inference.py --pose data/processed/pose/sample_000000.npy --translate

# straight from a video file (poses extracted live via MediaPipe Holistic)
pip install opencv-python mediapipe          # only needed for video/webcam
python src/app/inference.py --video clip.mp4 --translate
```

## 8. Real-time mode (webcam / video stream)

```bash
# webcam (default), live rolling gloss + Arabic + confidence
python src/inference/realtime_pose_stream.py --checkpoint checkpoints/best.pt

# a video file as a live stream, or replay a saved pose .npy
python src/inference/realtime_pose_stream.py --video clip.mp4
python src/inference/realtime_pose_stream.py --replay data/processed/pose/sample_000000.npy
```

`video → MediaPipe Holistic pose → 64-frame window → CTC gloss → mT5 Arabic`. The live
extractor ([src/features/extract_pose_live.py](src/features/extract_pose_live.py)) reproduces the
training 86-joint layout — hands and body match exactly; the **19 lip indices are a
best-effort guess** (use `--no-lips` to zero them). Expect live accuracy below the test-set
number due to this and webcam domain shift; the shoulder-based normalization cancels
camera scale/position differences.

## 9. Gloss → Arabic translation

`src/translation/gloss_to_arabic.py` wraps **mT5-small**. Without a fine-tuned checkpoint
it falls back to gloss passthrough. Fine-tune on the `(gloss_text, arabic_text)` manifest
pairs, then set `translation.model_name` to the output dir:

```bash
python src/translation/train_translation.py --config configs/baseline.yaml
# -> saves to checkpoints/translation/ ; set translation.model_name: checkpoints/translation
```

### 9b. Small custom Transformer (from scratch, CPU-friendly)

A self-contained gloss→Arabic translator with **no pretrained models / no Hugging Face** —
just a small PyTorch `nn.Transformer` seq2seq (encoder 2 / decoder 2, `d_model=192`,
`nhead=4`, ~2.8M params). Word-level whitespace tokenization with `<PAD>/<BOS>/<EOS>/<UNK>`
= `0/1/2/3`, separate source/target vocabularies, teacher forcing, greedy decoding.

```bash
# 1. prepare data + vocabs from the manifests -> data/translation/
python src/translation/build_translation_data.py            # add --dedup for unique pairs (faster)
# 2. train (CrossEntropyLoss(ignore_index=PAD), AdamW, 50 epochs) -> checkpoints/translation_small_transformer.pt
python src/translation/train_transformer.py --epochs 50 --device cpu
# 3. evaluate -> BLEU / chrF / CER / Exact-Match + outputs/translation_eval.json, translation_predictions.csv
python src/translation/evaluate_transformer.py --split test
# 4. translate one gloss sequence
python src/translation/predict.py --gloss "أنا جامعة يذهب"
```

Module files (`src/translation/`): `build_translation_data.py`, `vocab.py`, `dataset.py`,
`small_transformer.py`, `train_transformer.py`, `evaluate_transformer.py`, `predict.py`.
The checkpoint embeds its own config + vocabs, so eval/predict need no extra files. Notebook:
`notebooks/04_train_small_transformer.ipynb` (local, live loss curves). This is an MVP —
word-level tokenization means unseen words become `<UNK>`; for the closed ~1,000-sentence
set it learns the mappings well (swap in SentencePiece later).

**Use it in the cascade** instead of mT5 — both the single-clip and real-time entry points
take `--translator {mt5,small_transformer}`:

```bash
python src/app/inference.py --pose <id>.npy --translate --translator small_transformer
python src/inference/realtime_pose_stream.py --video clip.mp4 --translator small_transformer
```

If the small-transformer checkpoint is missing, the cascade prints a note and passes the
gloss through unchanged (non-fatal).

## 10. Web UI (webcam + video upload)

A browser page for the live cascade: **video → pose (MediaPipe) → gloss (Conformer/BiLSTM
CTC) → Arabic (small Transformer / mT5)**. Pose extraction runs **server-side in Python**
(same 86-joint layout as training), so the browser only uploads video.

```bash
pip install -r requirements.txt                 # adds fastapi, uvicorn, python-multipart (+ opencv, mediapipe)
cp <your>/runs_conformer/checkpoints/best.pt checkpoints/best_conformer.pt   # the recognizer
export PYTHONPATH=.
RECOG_CKPT=checkpoints/best_conformer.pt TRANSLATOR=small_transformer bash scripts/run_web.sh
# open http://127.0.0.1:8000
```

- **Webcam tab** — enable camera, then *Start live* (records ~3 s clips in a loop and shows
  rolling gloss + Arabic) or *Translate one clip*.
- **Upload tab** — pick a video file and translate it.
- Translator backend (`small_transformer` / `mt5`) and clip length are selectable in the UI;
  the recognizer architecture is auto-detected from the checkpoint.

Files: `src/web/app.py` (FastAPI), `src/web/static/index.html`, `scripts/run_web.sh`. Env:
`RECOG_CKPT`, `TRANSLATOR`, `TRANSLATOR_CKPT`, `USE_LIPS`. It's **chunked near-real-time**
(CTC needs a window, so output lags one clip); webcam clips are sent as WebM — decoding
relies on OpenCV's ffmpeg, so if a clip yields no frames, use the upload tab (mp4).

**MediaPipe API:** the extractor auto-picks the available API — legacy `solutions.Holistic`
(best fidelity, matches training) when present, else the **Tasks API** (HandLandmarker +
PoseLandmarker + FaceLandmarker) for newer mediapipe (≥ ~0.10.30 / Python 3.13, which
removed the legacy solutions). Tasks `.task` models auto-download once to
`data/models/mediapipe/`. The Tasks landmarkers differ slightly from the legacy Holistic
used to build the training data, so expect a little extra accuracy loss; if hands look
swapped, set `ISHARAH_SWAP_HANDS=1`.

### Deploy with Docker

A CPU container ([`Dockerfile`](Dockerfile)) bakes in the MediaPipe Tasks models (so it runs
offline) and serves the app with uvicorn. **Checkpoints are mounted at runtime**, not baked
into the image.

```bash
# 1. put your trained checkpoints where compose expects them:
#    checkpoints/best_conformer.pt                  (recognizer; arch auto-detected)
#    checkpoints/translation_small_transformer.pt   (translator)
mkdir -p checkpoints && cp <...>/best.pt checkpoints/best_conformer.pt

# 2. build + run
docker compose up --build -d          # -> http://<server>:8000
docker compose logs -f                # watch startup
docker compose down                   # stop
```

Or plain Docker:

```bash
docker build -t isharah-web .
docker run -d -p 8000:8000 \
  -e RECOG_CKPT=checkpoints/best_conformer.pt \
  -e TRANSLATOR=small_transformer \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  isharah-web
```

Config is via env (`RECOG_CKPT`, `TRANSLATOR`, `TRANSLATOR_CKPT`, `USE_LIPS`, `ISHARAH_SWAP_HANDS`).
`GET /api/health` reports the loaded recognizer + arch.

> ⚠️ **Webcam needs HTTPS.** Browsers only allow `getUserMedia` on a **secure context**
> (`https://` or `localhost`). Over `http://<server-ip>` the **Upload** tab works but the live
> webcam will not. For production, terminate TLS in front of the container — e.g. Caddy:
> ```
> your.domain { reverse_proxy localhost:8000 }   # auto HTTPS via Let's Encrypt
> ```
> or nginx/Traefik with a cert. CPU note: MediaPipe + CTC per clip is the latency cost;
> for GPU, switch the base image to a CUDA one and install the CUDA torch wheel.

## Quick smoke test (tiny sample)

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python src/data/load_pose_pkl.py --input data/raw/pose_data_isharah2000_hands_lips_body.pkl --labels data/raw/labels.csv --limit 20
python src/data/build_manifest.py
python src/data/validate_pose.py
python src/training/train_ctc.py --config configs/baseline.yaml
```

## Project structure

```
isharah-realtime-translator/
├── README.md / README_DATA_MIGRATION.md / README_MIGRATION.md / migration_report.md
├── requirements.txt
├── configs/baseline.yaml
├── docs/               # dataset_schema.md, reference reader notebook
├── notebooks/          # local 01–03 + Colab GPU suite (see notebooks/README.md)
├── data/
│   ├── raw/            # pose PKL + labels.csv (gitignored)
│   ├── processed/      # standardized.pkl, pose/ (normalized .npy), gloss_vocab.json
│   └── manifests/      # pose_metadata + train/dev/test CSVs
├── src/
│   ├── data/           # load_pose_pkl, build_manifest, dataset, validate_pose, download_pose_dataset (deprecated)
│   ├── features/       # normalize_pose
│   ├── models/         # bilstm_ctc, conformer_ctc
│   ├── training/       # train_ctc, evaluate, decode, augment_pose
│   ├── translation/    # gloss_to_arabic, train_translation (mT5-small)
│   ├── inference/      # realtime_pose_stream
│   ├── utils/          # vocab, metrics, seed
│   └── app/            # inference
└── scripts/            # load_pose, build_manifest, normalize_pose, train_baseline
```

## Pose tensor shapes

`pose .npy [T, F]` → dataset `[T, F]` → `collate_fn` `[B, T, F]` → model → `[T, B, C]` (CTC).
`F` is auto-inferred from the pose files; `T` is variable (zero-padded with `input_lengths`).

## Notes & constraints

- Field names + pose dimension are auto-detected — adjust `TODO`s if detection is wrong.
- Every stage handles missing poses / labels gracefully and supports `--limit`.
- Designed to run first on a small sample (`--limit 20`), then scale up.
```
