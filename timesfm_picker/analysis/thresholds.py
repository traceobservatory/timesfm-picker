"""Scores across datasets when the decision threshold comes from the development split of the training dataset, as
for a picker used in a new region without labeled data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from timesfm_picker.evaluation.picks import markdown

KEY = ["model", "trained_on", "phase", "tol"]


def source_thresholds(full: pd.DataFrame) -> pd.DataFrame:
    """Test-split rows of every combination across datasets at the training dataset's development-split threshold
    (rule 'source_dev'), with the target-dataset threshold of the same combination (thr_target) for comparison."""
    dev_in = full[(full["split"] == "dev") & (full["trained_on"] == full["evaluated_on"])]
    src = dev_in.loc[dev_in.groupby(KEY)["f1"].idxmax(), KEY + ["thr"]]
    cross = full[full["trained_on"] != full["evaluated_on"]]
    dev_x = cross[cross["split"] == "dev"]
    tgt = dev_x.loc[dev_x.groupby(KEY + ["evaluated_on"])["f1"].idxmax(), KEY + ["evaluated_on", "thr"]]
    test = cross[cross["split"] == "test"]
    out = src.merge(test, on=KEY + ["thr"]).assign(rule="source_dev")
    out = out.merge(tgt.rename(columns={"thr": "thr_target"}), on=KEY + ["evaluated_on"], how="left")
    out["fp_noise_rate"] = out["fp_noise_rec"] / out["n_noise_rec"].replace(0, np.nan)
    return out.reset_index(drop=True)


def report(t: pd.DataFrame) -> str:
    cols = ["precision", "recall", "f1", "fp_noise_rate"]
    agg = t.groupby(["tol", "phase", "model"])[cols].mean().round(3).reset_index()
    return (
        "## Across datasets, threshold from the training dataset's development split (means over the two "
        "combinations)\n\n" + markdown(agg)
    )
