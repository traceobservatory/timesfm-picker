# Reproducing the article

The experiments behind the article run as one list of jobs (`timesfm_picker/pipeline/graph.py`). Each job reads and
writes files in the run directory. `PickerConfig` (`timesfm_picker/config.py`) holds the article's model, and the
default `RunSpec` (`timesfm_picker/pipeline/spec.py`) the article's run.

## How to run

```bash
pip install ".[reproduce]"
export SEISBENCH_CACHE_ROOT=/data/seisbench  # where SeisBench keeps STEAD and INSTANCE
timesfm-picker run --run-dir /data/run       # every job, in order; run it again to continue after a stop
```

The run directory holds everything the jobs write: the settings (`spec.json`), the prepared data (`data/`), features,
models (`model/`), checkpoints, predictions, scores (`scores/`) and a marker per finished job (`done/<job>`). The jobs
can also be run one by one, e.g. on several machines that share the directory:

```bash
timesfm-picker jobs --run-dir /data/run --deps      # every job, after its dependencies
timesfm-picker step pca-stead --run-dir /data/run   # one job
```

Other settings than the article's are given as JSON on first use (`--spec spec.json`) and kept in `spec.json` of the
run directory. In the default run,
`train_crop = ("stead",)` lets every STEAD training record start at a random sample (its P onsets lie on a grid of
whole seconds), `train_shifts = (11, 21)` are the two extra sub-patch offsets of the training records (features of the
records shifted by 11 and 21 samples), and `shift_eval = 16` averages the predictions on a record and on its copy
shifted by half a patch. `{"pca_from": "weights/TimesFM-Picker"}` reuses the released projections (`pca_<ds>.npz`)
instead of fitting them.

A small test in a separate run directory is worth running first. This spec runs every job type except the
fine-tuned SeisLM on four training shards and three evaluation shards:

```json
{"n_train": 8000, "data_sizes": [2000], "seeds": [1], "eval_shards": {"stead": [15, 20], "instance": [0]},
 "allow_missing_targets": true, "phasenet_epochs": 2, "config": {"max_epochs": 1, "patience": 1}}
```

## Jobs

| Job | What | Needs |
|---|---|---|
| `prepare-<ds>` | SeisBench dataset → published targets, 50,000-record training subset (fixed seed), record shards, metadata of the evaluation records | dataset download (STEAD ~80 GB, INSTANCE ~200 GB) |
| `pca-<ds>` | per-layer PCA of TimesFM hidden states on unlabeled records of the training dataset `<ds>` only (first 300 records of training shard 3), or a copy of an existing projection (`pca_from`) | GPU |
| `extract-<ds>-<i>[-sh<k>]` | TimesFM features of training shard *i* (2,000 records), projected with `pca_<ds>`; `-sh<k>`: of the records shifted by *k* samples (`train_shifts`) | GPU, minutes per shard |
| `train-<ds>[-n<N>]` | the head on all (or the first *N*) training records | GPU, all feature shards of `<ds>` |
| `train-<ds>-s<k>` | the same head with random seed *k* (`seeds`; run-to-run variation) | GPU |
| `train-<ds>-raw` | the raw-waveform control: the same head on raw 32-sample patches | GPU, the training shards |
| `pca-<ds>-random`, `extract-<ds>-<i>-random`, `train-<ds>-random` | the pretraining control: PCA, features and head with TimesFM's weights replaced by random ones (same architecture, seed 0) | GPU |
| `phasenet-<ds>[-n<N>\|-s<k>]` | PhaseNet retrained on the same records, benchmark recipe | GPU, the dataset |
| `phasenet-<ds>-g<σ>b<B>` | PhaseNet with label width σ (samples) and batch size B, for the baseline tuned on the development splits (Text S2; chosen: `g20b256`) | GPU, the dataset |
| `phasenet-<ds>-ft` | SeisBench's pretrained PhaseNet of another dataset (`phasenet_finetune`), fine-tuned on the records of `<ds>` with the same recipe (model `PhaseNet_ft`) | GPU, the dataset |
| `seislmft-<ds>-base[-n<N>]` | SeisLM-base fine-tuned on the same records with its authors' picking recipe (`"seislm_finetune": ["base"]`) | GPU, the SeisLM code |
| `predict-<ds>-<i>` | every model on evaluation shard *i*: picks on complete records, benchmark predictions on steered windows, record table | GPU |
| `score` | coverage checks, pick-based and benchmark scores, thresholds written into the heads, manifest, `scores/report.md` | CPU, much RAM |
| `analyze` | threshold transfer, bootstrap intervals, recall and error by SNR / magnitude / distance / channel, residuals, picked by both (on the scorer's one-to-one matched pairs) | CPU, much RAM |
| `overlap` | F1 differences resampled by event and station; scores on test records without station or event overlap with the training data | CPU, much RAM, SeisBench metadata |
| `speed` | model size and inference speed | GPU |

`phasenet_max_missing` allows the 218 INSTANCE training records that are not in SeisBench's INSTANCE training split
(Text S1). The fine-tuned SeisLM is not in the default spec: add `{"seislm_finetune": ["base"]}` (it needs the SeisLM
code).

## Where each result comes from

All outputs are under `scores/` of the run directory; those of the article's run are in `results/`
(`results/README.md`). The article's means are means over the two combinations within datasets (domain `in`) or the
two across datasets (`cross`) in `scores/picks_summary.csv`, with the thresholds chosen on the development split
(rule `dev_best`). `timesfm-picker tables <run dir>/scores` prints the article's numbers from these files.

| Article | Output | Notes |
|---|---|---|
| Table S1 | `data/<ds>/PREPARED.json`, `scores/manifest.json`, `n_true` and `n_noise_rec` in `scores/picks_summary.csv` | |
| Table 1; Tables S2 and S3 | `scores/picks_summary.csv`: models `TimesFMPicker`, `PhaseNet`, `RawWaveformHead`, `RandomTimesFMHead`, `SeisLMBaseFT`, tolerance 0.5 s / 0.1 s | the pretraining control has pick-based scores only |
| Tables S2 and S3, F1 differences and their intervals | `scores/bootstrap.csv` (`analyze`) | resampling records |
| Table 2; Table S4 | `scores/benchmark.csv` | steered windows as in pick-benchmark (`timesfm_picker/evaluation/benchmark.py`) |
| Figure 2 | `scores/picks_summary.csv` with `data_sizes`: `TimesFMPicker_n5000`, `PhaseNet_n5000`, `SeisLMBaseFT_n5000`, ... | |
| Figures 3 and 4 | `scores/picks_summary.csv`: the models of Table 1 and `PhaseNetPretrained`, `EQTransformerPretrained` | |
| Section 3.3, fine-tuned PhaseNet | `scores/picks_summary.csv`: `PhaseNet_ft` | |
| Figure 5; Figure S1 | `scores/strata.csv` (`analyze`) | SNR, magnitude and distance from the SeisBench metadata |
| Section 3.5, pick timing | `scores/picks_summary.csv` (`res_mae_s`), `scores/paired.csv`, `scores/strata.csv` (channel type) | |
| Section 3.6 | `scores/speed.json` (`speed`) | |
| Text S2, random seeds | `scores/picks_summary.csv`: `TimesFMPicker_s1`, `_s2`, `PhaseNet_s1`, `_s2` | run 1 is the main model: TimesFM-Picker seed 0, PhaseNet seed 42 (the benchmark's) |
| Text S2, clustered bootstrap and dataset overlap | `scores/bootstrap_clustered.csv`, `scores/subsets_scores.csv`, `subsets_bootstrap.csv`, `subsets_counts.csv` (`overlap`) | |
| Text S2, thresholds and PhaseNet tuning | `scores/threshold_transfer.csv` (`analyze`); `scores/picks_summary.csv`: `PhaseNet_g20b256` | |

The package does not reproduce Figure 1, the plotting of the other figures (the numbers behind each figure are in the
outputs above), the benchmark tasks and the speed of the fine-tuned SeisLM (Table S4 and Section 3.6; their
results are in `results/scores_seislm/`) or the development experiments that chose the model (Text S1, "Model
selection"). `PickerConfig` exposes the settings those experiments varied (`feature_sets`, `pca_dim`, `label_sigma`,
`seed`, head size).

## Environment

- The article's numbers were computed with Python 3.10.12, PyTorch 2.9.1 (CUDA 12.9), TimesFM 3.0.2, numpy 2.2.6,
  pandas 2.3.3, scipy 1.15.3, pyarrow 25.0.1, SeisBench 0.12.6, ObsPy 1.5.1 and scikit-learn 1.7.2, on NVIDIA L4 GPUs.
  `uv.lock` holds newer versions (Python 3.11 to 3.14, PyTorch 2.15), which `uv sync --frozen --extra reproduce`
  installs. With these, the released model gives the same picks on 400 test records of STEAD and INSTANCE (both heads):
  1,450 of 1,457 picks within one sample (0.01 s), none lost; the probabilities differ by at most 0.016.
- TimesFM: `google/timesfm-3.0-pytorch` at the Hugging Face revision `43046b85ec22d584a13f8098c2ed39c889e129c2`
  (`timesfm_picker.model.features.TIMESFM_REVISION`), used for every run of the article.
- The fine-tuned SeisLM needs the SeisLM code, which is not on PyPI, and its dependency `ml_collections`.

## Notes

- A retrained head is not identical to the released one. The released heads were trained by this pipeline with seed 0
  (`PickerConfig.seed`) and deterministic convolutions, but GPU kernels and bfloat16 TimesFM features can make a
  retrained head differ slightly, within run-to-run variation (Text S2).
- The same holds for the PCA. The released projections were fitted by the `pca-<ds>` job with the default `RunSpec`
  (`pca_shard`, `pca_records`, `pca_vectors`), and the names of the records used are stored in each file. A fresh fit
  comes very close but is not guaranteed to be identical, because TimesFM runs in bfloat16 on the GPU.
  `pca_from = "weights/TimesFM-Picker"` uses the released files.
- The benchmark predictions come from steered windows: 60 s centered on each target for TimesFM-Picker, SeisBench's
  SteeredWindow of the input length for PhaseNet and EQTransformer, as in pick-benchmark.
- Picks and analyst onsets are matched one to one per record (`match` in `timesfm_picker/evaluation/picks.py`): the
  largest number of pairs within the tolerance, then the smallest total |pick - onset|
  (`scipy.optimize.linear_sum_assignment`). The analyses (`analyze`) use the same pairs.
- In the article's run, the PhaseNet baselines were trained once and their predictions reused for the final head; a
  run of this package trains them again.
