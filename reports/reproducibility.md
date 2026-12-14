# Reproduce the frozen model recipe

The released website loads the full-data LightGBM fit from `models/model.joblib`. The separate `models/model_80pct.joblib` supplies the saved metrics on the stratified internal holdout. Both retain the original fitted preprocessing and 0.07 decision threshold. Keep the pinned `imbalanced-learn` dependency to deserialize the pipeline container.

The default `bash run_all.sh` verifies the frozen release. The following optional commands reproduce the two fits using the original supplied CSV, existing `data/split_ids.json`, frozen parameters and seed. Each output directory must be new. Scratch fits never replace the released artifacts.

```powershell
& '.\.venv\Scripts\python.exe' -B src/train.py --output-dir (Join-Path $env:TEMP 'abc-internal-fit')
& '.\.venv\Scripts\python.exe' -B src/retrain_full.py --output-dir (Join-Path $env:TEMP 'abc-website-fit')
```

Use the 80% fit on the saved 21,682 internal evaluation rows if checking model agreement. Use the full-data fit only for website parity on the supplied demo cases. Future challenger comparisons require separate approval and identical evaluation rows, labels and operating criteria.
