# Isharah-2000 Pose PKL — Dataset Schema

Source of truth: [`docs/guide_isharah_pose_pkl_reader_visualizer.ipynb`](guide_isharah_pose_pkl_reader_visualizer.ipynb)
(the official reader/visualizer notebook). This document records what the notebook
**actually shows** — nothing here is guessed. File:
`pose_data_isharah2000_hands_lips_body.pkl`.

## Exact structure

```python
import pickle
with open("pose_data_isharah2000_hands_lips_body.pkl", "rb") as f:
    pose_dict = pickle.load(f)
```

| Property | Observed value |
|---|---|
| Top-level type | `dict` |
| Number of samples | `30000` |
| Keys | `sample_id` strings, e.g. `'00_0001'`, `'00_0002'`, … |
| `pose_dict[sample_id]` | `dict` with keys `['keypoints']` |
| `pose_dict[sample_id]['keypoints']` | `numpy.ndarray`, shape `(T, J, 2)`, dtype `float64` |

So the mapping is:

```
pose_dict[sample_id]["keypoints"]  ->  ndarray (T, J, 2)
```

### Keypoint layout (per frame, J joints)

Example sample `'00_0001'`: shape `(55, 86, 2)` → `T=55` frames, `J=86` joints, `2` coords (x, y).

| Slice | Region | Count |
|---|---|---|
| `0:21`   | right hand | 21 |
| `21:42`  | left hand  | 21 |
| `42:61`  | lips       | **19** (old PKL uses 19 lip landmarks) |
| `61:`    | body       | `J - 61` (= 25 in the example) |

The 25-joint body block follows the MediaPipe upper-body subset ordering
(`UPPER_BODY_IDXS` in the notebook). Within that block, **left shoulder = local index 11,
right shoulder = local index 12** → global joint indices **72** and **73**
(`61 + 11`, `61 + 12`). These are the anchors used for pose normalization.

### Example record

```python
sample_id = "00_0001"
sample    = pose_dict[sample_id]          # {'keypoints': ndarray}
keypoints = sample["keypoints"]           # shape (55, 86, 2), float64
right_hand_seq = keypoints[:, 0:21, :]    # (55, 21, 2)
left_hand_seq  = keypoints[:, 21:42, :]   # (55, 21, 2)
lips_seq       = keypoints[:, 42:61, :]   # (55, 19, 2)
body_seq       = keypoints[:, 61:, :]     # (55, 25, 2)
```

## What the PKL does **NOT** contain

The notebook shows `Sample keys: ['keypoints']` — i.e. **poses only**. There is:

- ❌ **no gloss label** (`gloss_text`)
- ❌ **no Arabic translation** (`arabic_text`)
- ❌ **no train/dev/test split** field

> **Consequence:** gloss/Arabic labels and the official split must come from a
> **separate annotation source** (the Isharah CSLR annotation CSV/TSV). The ingestion
> tooling therefore accepts an optional `--labels <csv>` keyed by `sample_id`, and
> leaves `gloss_text` / `arabic_text` / `split` empty (with a warning) when no labels
> are supplied. CTC training requires gloss targets, so a labels file is mandatory for
> real training — see TODOs in `src/data/load_pose_pkl.py`.

## Derived feature representation (for the model)

Each `(T, J, 2)` sample is flattened per frame to `(T, F)` with `F = J * 2`
(= **172** when `J = 86`). `F` is auto-inferred downstream; `J` is assumed constant
across samples but validated by `src/data/validate_pose.py`.

| Stage | Shape |
|---|---|
| Raw PKL keypoints | `(T, J, 2)` |
| Flattened pose | `(T, F)` where `F = J*2` |
| Normalized `.npy` (`data/processed/pose/`) | `(T, F)` |
| Batched model input | `(B, T, F)` |

## Assumptions (flagged as TODO in code where they matter)

1. `J` (joint count, 86) is **constant** across all 30k samples. Validated; a mismatch
   is reported by `validate_pose.py` rather than silently reshaped.
2. Shoulder anchors are global joints **72 / 73** (body-block local 11 / 12). Confirm if
   `J ≠ 86`.
3. Coordinates are 2-D image-space `(x, y)` (notebook calls `ax.invert_yaxis()`),
   already roughly pixel-scaled — normalization centers + scales them.
4. The `'00_'` prefix in `sample_id` may encode signer/session; **not** assumed to be the
   split. Splits come from the labels file or a deterministic random split.
