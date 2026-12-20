# Scores behind the article

The evaluation outputs behind the numbers, tables and figures of the article, written by the scoring and analysis
jobs of this package (`score`, `analyze`, `overlap`, `speed`; see `../REPRODUCE.md`) on the test splits of STEAD and
INSTANCE published with the SeisBench pick benchmark. With them the article's numbers can be checked without running
the models. From the repository root,

```bash
timesfm-picker tables results/scores > article_tables.md
```

prints them from `scores/`; the rows of the fine-tuned SeisLM are in `scores_seislm/`.

## Contents

| Path | Content |
|---|---|
| `scores/picks_summary.csv` | pick-based scores of every model on every train/test combination, phase and tolerance (0.5 s, 0.1 s): threshold, precision, recall, F1, false-alarm rate on noise records, pick-time errors; `rule = dev_best` uses the threshold chosen on the development split |
| `scores/picks_full.csv` | the same scores at every threshold (0.05 to 0.95) and on both splits |
| `scores/benchmark.csv` | SeisBench pick benchmark tasks: detection AUC, P/S identification MCC, onset errors |
| `scores/bootstrap.csv` | F1 differences between TimesFM-Picker and each baseline with 95% intervals (records resampled) |
| `scores/bootstrap_clustered.csv` | the same, with events or stations resampled |
| `scores/subsets_scores.csv`, `subsets_bootstrap.csv`, `subsets_counts.csv` | scores and F1 differences on test records without station or event overlap with the training data |
| `scores/threshold_transfer.csv` | scores with the thresholds of the training dataset's development split |
| `scores/strata.csv` | recall and pick-time errors by signal-to-noise ratio, magnitude, distance and channel type |
| `scores/paired.csv` | pick-time errors on the onsets found by both models of a pair |
| `scores/speed.json` | parameter counts and inference speed on one NVIDIA L4 GPU |
| `scores_seislm/` | the same files for SeisLM-base fine-tuned on the same records (`SeisLMBaseFT`, and `SeisLMBaseFT_n<N>` for the training subsets); its `speed.json` was measured with a separate script (fp32 and tf32, one NVIDIA L4) |
| `records/` | SeisBench trace names of the records of each split: `<dataset>_train.txt` (the 50,000 training records), `<dataset>_train_n<N>.txt` (the nested subsets), `<dataset>_dev.txt`, `<dataset>_test.txt` |

The per-pick errors (`residuals.parquet` of the `analyze` job, 81 MB) are not included; `strata.csv` and
`paired.csv` summarize them.

## Model names

`TimesFMPicker` (the article's model), `PhaseNet` (retrained on the same records),
`PhaseNet_ft` (pretrained PhaseNet fine-tuned on the same records), `PhaseNetPretrained` and `EQTransformerPretrained`
(SeisBench's pretrained models), `RawWaveformHead` (the same head on the raw waveform), `RandomTimesFMHead` (the same
head on TimesFM with random weights), `PhaseNet_g20b256` (PhaseNet with the label width and batch size chosen on the
development splits), `_n<N>` (trained on the first N records), `_s1`, `_s2` (other random seeds).
`trained_on` and `evaluated_on` are `stead` or `instance`.

## Where each result comes from

| Article | File |
|---|---|
| Table 1; Tables S2 and S3 | `picks_summary.csv` (SeisLM: `scores_seislm/picks_summary.csv`); intervals in `bootstrap.csv` |
| Table 2; Table S4 | `benchmark.csv` (SeisLM in Table S4: `scores_seislm/benchmark.csv`) |
| Table S1 | `records/`; arrivals and noise records: `n_true`, `n_noise_rec` in `picks_summary.csv` |
| Figure 2 | `picks_summary.csv`, models `_n5000`, `_n10000`, `_n25000` and the full models |
| Figures 3 and 4 | `picks_summary.csv` |
| Figure 5; Figure S1 | `strata.csv` |
| Section 3.5 (pick timing) | `picks_summary.csv` (`res_mae_s`), `paired.csv`, `strata.csv` |
| Section 3.6 (speed) | `speed.json` (SeisLM: `scores_seislm/speed.json`) |
| Text S2 | `bootstrap_clustered.csv`, `subsets_*.csv`, `threshold_transfer.csv`; seeds `_s1`, `_s2` and `PhaseNet_g20b256` in `picks_summary.csv` |

STEAD and INSTANCE themselves are not included; they are available through SeisBench under their own licenses.
