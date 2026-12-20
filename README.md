# TimesFM-Picker

TimesFM-Picker picks seismic P and S phases with a general time-series foundation model. It keeps Google's
forecasting model TimesFM 3.0 frozen (the model was not trained on seismograms), reads out its internal
representations and trains only a small head (245,376 parameters, fewer than PhaseNet) that turns them into P, S and
noise probabilities for every sample.

On STEAD and INSTANCE, tested within and across datasets, it reaches a higher F1 score than PhaseNet retrained on the
same records. The gain is largest for arrivals with a low signal-to-noise ratio and on the dataset it was not trained
on. With a tenth of the training data it comes close to PhaseNet trained on all of it. Its computational cost is much
higher than PhaseNet's. The table gives F1 at 0.5 s tolerance on the test splits, averaged over the two train/test
combinations within datasets and the two across them (Table 1 of the article).

| Model | P, within | S, within | P, across | S, across |
|---|---|---|---|---|
| TimesFM-Picker | 0.941 | 0.875 | 0.887 | 0.814 |
| PhaseNet, retrained on the same 50,000 records | 0.912 | 0.832 | 0.826 | 0.763 |
| SeisLM, fine-tuned on the same records | 0.923 | 0.849 | 0.879 | 0.784 |
| Same head on the raw waveform instead of TimesFM | 0.892 | 0.830 | 0.828 | 0.783 |
| Same head on TimesFM with random weights | 0.881 | 0.847 | 0.770 | 0.789 |

## Install

```bash
pip install .                       # the picker: TimesFM 3.0 (PyTorch), numpy, scipy, pandas
pip install ".[reproduce]"          # adds SeisBench, ObsPy and scikit-learn (reproducing the article,
                                    # reading miniSEED in `timesfm-picker pick`)
uv sync --frozen --extra reproduce  # or the tested versions in uv.lock
```

Python 3.11 or later; tested with Python 3.11 to 3.14 and the versions in `uv.lock` (PyTorch 2.15). The versions used
for the article are listed in [`REPRODUCE.md`](REPRODUCE.md).

A CUDA GPU is recommended: one NVIDIA L4 processes about 240 s of three-component data per second. Without a GPU the
picker runs on the CPU, slowly. TimesFM's weights (`google/timesfm-3.0-pytorch`) are downloaded by the `timesfm`
package on first use.

## Pick phases

The trained model (heads and PCA, 8.3 MB) is in `weights/TimesFM-Picker/` of this repository and described in
[`weights/README.md`](weights/README.md); the paths below are relative to the repository root.

```python
from timesfm_picker import TimesFMPicker

picker = TimesFMPicker.from_pretrained("weights/TimesFM-Picker", trained_on="instance")
probs = picker.predict_proba(records)  # records: (B, 3, L) or (3, L), components Z, N, E, 100 Hz -> (B, L, 3)
picks = picker.pick(records)  # [[{"phase": "P", "sample": 1003, "probability": 0.97}, ...], ...]
```

```bash
timesfm-picker pick weights/TimesFM-Picker event.mseed --trained-on instance --out picks.csv
```

The picker was evaluated on event records of 60 and 120 s and does not accept longer input. Continuous data must be
cut into windows of at most 120 s; how to place and combine such windows has not been evaluated. Each component is
scaled by the standard deviation of its first 2 s, so a window should start with noise, not inside an arrival or a
coda.

## Reproduce the article

The whole study (data, PCA, features, training, the PhaseNet and SeisLM baselines, the raw-waveform and random-weights
controls, seed runs, inference, scoring and analyses) is one job graph in `timesfm_picker/pipeline/`.
`timesfm-picker run --run-dir <dir>` runs all of it and `timesfm-picker step <job> --run-dir <dir>` runs one job.
[`REPRODUCE.md`](REPRODUCE.md) maps every table and figure to the job that produces it. The score files of the
article's run are in `results/`; `timesfm-picker tables results/scores` prints the article's numbers from them.

## Contents

```
timesfm_picker/
  config.py              PickerConfig: the model and its training settings
  cli.py                 timesfm-picker pick / run / jobs / step / tables
  model/                 input preparation, TimesFM 3.0 features and PCA, the head, peak picking, TimesFMPicker
  training/              training targets and losses, stored features, the training loop
  data/                  STEAD and INSTANCE through SeisBench, the benchmark targets, the record shards
  baselines/             PhaseNet and EQTransformer (SeisBench), the fine-tuned SeisLM
  evaluation/            pick-based scores and the SeisBench benchmark tasks
  analysis/              threshold transfer, bootstrap, strata, dataset overlap, speed, the article's tables
  pipeline/              the article's run: settings (RunSpec), job graph, steps, prediction, scoring
weights/TimesFM-Picker/  the trained model: PCA and heads (weights/README.md)
results/                 the scores of the article's run and the records of every split (results/README.md)
REPRODUCE.md             how to reproduce the article
```

## License

MIT (see `LICENSE`). TimesFM's code is released by Google under Apache 2.0. The TimesFM 3.0 checkpoint
(`google/timesfm-3.0-pytorch`) is released under the TimesFM Non-Commercial License v1.0, which applies to any use of
the picker.
