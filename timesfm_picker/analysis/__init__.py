"""Analyses on the scored predictions (pipeline steps `analyze`, `overlap` and `speed`) and the article's numbers.

thresholds  scores across datasets with the threshold taken from the training dataset
bootstrap   paired bootstrap interval of the F1 difference between two pickers
strata      recall and pick error by SNR, magnitude, distance and channel type
overlap     F1 differences resampled by event and station, and on records without overlap with the training data
speed       model size and inference speed on one GPU
tables      the article's tables and numbers from the score files (`timesfm-picker tables`)
"""
