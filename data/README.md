# Dataset and prediction provenance

training_data.csv is the supplied assignment training dataset, included for reproducibility. split_ids.json fixes the internal 80/20 split.

predictions_pseudo_test.csv is an **internal holdout example** on 21,682 rows scored by model_80pct.joblib. It is not official test predictions. predictions_training.csv (excluded from the submission archive) is full-data scoring and is not holdout evaluation.

No official holdout input or prescribed submission-column template is available in this project. Official output remains pending; see reports/prediction_validation.md. Do not rename an internal example as official predictions.
