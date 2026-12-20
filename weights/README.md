# Trained model: TimesFM-Picker

The directory `TimesFM-Picker/` (8.3 MB) holds the article's model: one PCA projection and one head per training
dataset.

| File | Content |
|---|---|
| `pca_stead.npz` | per-layer PCA fitted on STEAD training records: `sets` (f1 f5 f10 f15 f20 r1 r5 r10 r15 r20), `mean` (10, 1280), `comps` (10, 1280, 64), `explained_variance`, `records` |
| `pca_instance.npz` | the same, fitted on INSTANCE training records |
| `head_stead.pt` | head (245,376 parameters) trained on 50,000 STEAD training records (random crops, below) |
| `head_instance.pt` | head trained on 50,000 INSTANCE training records |
| `README.json` | provenance and sha256 of every file |

`TimesFMPicker.from_pretrained(dir, trained_on)` loads `head_<trained_on>.pt` with `pca_<trained_on>.npz`. Each head
file is `{"state_dict", "config", "meta"}`. `config` holds the settings of `timesfm_picker.PickerConfig` as a dict
(`PickerConfig.from_dict`); `meta.thresholds` are the decision thresholds chosen on the development split of the
training dataset (F1-best at 0.5 s tolerance): STEAD P 0.25, S 0.30; INSTANCE P 0.25, S 0.25.

TimesFM itself is not included: the `timesfm` package downloads `google/timesfm-3.0-pytorch` from Hugging Face on
first use, at the revision pinned in `timesfm_picker.model.features.TIMESFM_REVISION`
(`43046b85ec22d584a13f8098c2ed39c889e129c2`, used for every run of the article). The TimesFM 3.0 checkpoint is released
under the TimesFM Non-Commercial License v1.0, which applies to any use of these heads with it.

## Provenance

All files come from the `model/` folder of the article's run of the `timesfm_picker` pipeline (`../REPRODUCE.md`):
the PCA of the `pca-<ds>` jobs and the heads of the `train-<ds>` jobs, with the thresholds that the `score` job wrote
into them.

- PCA (`pca_<dataset>.npz`): fitted only on the training dataset of the head that uses it, on the first 300
  records of its training shard 3 (records 6,000–6,299 of the 50,000-record training subset; inside every nested data
  subset and outside the records held out for early stopping). No labels and no development or test records are used,
  and a picker tested on the other dataset has seen no record of it. About 12,000 hidden-state vectors
  (1,280 values: one patch of one component) per feature set are sampled in batches of 16 records (one random
  generator, seed 0), and the 64 leading eigenvectors of their covariance kept. The names of the 300 records are
  stored in `records`.
- Heads: trained with seed 0 on the features of 45,000 of the 50,000 training records at three sub-patch offsets
  (0, 11 and 21 samples); of the other 5,000 records, at most 3,000 are used for early stopping. Each STEAD training
  record starts at a random sample that leaves at least 2 s before its first arrival and is zero-padded at the end
  (`RunSpec.train_crop = ("stead",)`), because STEAD's P onsets lie on a grid of whole seconds.
