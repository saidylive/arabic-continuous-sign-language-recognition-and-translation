# Experiment reports

Regenerate with `PYTHONPATH=. python reports/generate_reports.py` (CPU, a few minutes).

| ID | Item | Status | File / finding |
|---|---|---|---|
| I02 | Signer IDs per partition | Partial | `I02_signer_ids.json`. No signer is shared between train, dev and test in `data/translation`, but those files are a reduced set, not the full recognition split. |
| I03 | Dataset statistics | **Blocked** | Needs the pose PKL and manifests, then `src/data/validate_pose.py`. |
| I04 | Gloss vocabulary | Done | `I04_gloss_vocab.json`, 682 entries including `<blank>` and `<unk>`, read from the Conformer checkpoint. |
| I05 | BiLSTM test evaluation | **Blocked** | Needs the BiLSTM `best.pt` (Drive `runs/checkpoints/`), test manifest and poses. |
| I06 | Conformer test WER 25.9% | **Blocked, unverified** | Needs test manifest and poses. The checkpoint records dev WER 13.2% (epoch 28), which is not a test result. |
| I07 | Translation test results | Done | `I07_translation_eval.json`: BLEU 71.2, chrF 87.8, CER 0.199, exact match 76.5%. |
| I08 | Sentence overlap | Done | `I08_sentence_overlap.json`: 97.85% of SI test pairs are in train; 0% for the US split. |
| I09 | GPU model and VRAM | **Not recorded** | The Colab notebooks ask for a T4 and print `nvidia-smi -L`, but the committed copies have no output. |
| I10 | Parameter counts | Done | `I10_parameter_counts.json`: Conformer 6.29M, BiLSTM 3.02M, translator 2.78M. |
| I11 | Latency and throughput | Partial | `I11_latency.json`: model forward pass on a cloud CPU only. No GPU, pose extraction or end-to-end timing. |
| I12 | Recognition predictions | **Blocked** | Same inputs as I06, then `src/training/evaluate.py`. |
| I13 | Translation predictions | Done | `I13_translation_predictions.csv` (input is the reference gloss, not recognizer output). |
| I14 | Unseen-sentence evaluation | Translation only | `I14_us_translation_eval.json`: test BLEU 4.1, exact match 0% (n=50), using a model retrained on the US train split. |
| I15 | Configuration and seeds | Partial | `I15_training_configuration.json`: stored configs and code defaults. Training library versions are not recorded. |

## Inputs needed for the blocked items

- `isharah_colab_bundle.tar` (Drive `MyDrive/isharah/`, about 2.2 GB): manifests and normalized poses (I03, I05, I06, I12; full I02).
  I03 on raw data also needs the pose PKL.
- BiLSTM `best.pt` from Drive `MyDrive/isharah/runs/checkpoints/` (I05).
- `training_history.csv` files from the Drive run folders.
