# Official predictions status

The [assignment brief](../docs/PGAI%20Project_ABC%20Credit%20Loan%20Approval%20Chatbot.docx) says the reserved test set was withheld and asks for predictions in the required format. The project contains the supplied training CSV. The official test CSV and output specification were absent in the project, Downloads, Desktop and the local ChatGPT documents folder on 20 November 2026. The prepared examiner message requests both files and the benchmark criteria or confirmation of private scoring. Official metrics require ground-truth labels or examiner scores.

The saved internal example is `data/predictions_pseudo_test.csv`. It contains predictions from the 80% fit on its separate 21,682-row internal holdout. Keep that evaluation separate from the official deliverable and the website's full-data model.

## When the examiner supplies the files

1. Confirm the exact column names, order, types, decision labels, probability precision and identifier rules from the examiner's instructions or sample submission.
2. Use the frozen full-data model and fitted preprocessing in `src/predict.py` with the 0.07 cutoff for binary decisions. Score a private copy of the official input. The current provisional export is `ID, probability_declined, Decision` with labels `APPROVED` and `DECLINED`. If the confirmed schema differs, adapt the export and validation for those specifications before submitting.
3. Verify the exact ordered columns, row count and ordered IDs against the official input and template. Resolve any blank rows, missing identifiers, duplicate identifiers or generated-ID collisions according to the examiner's rules. Check the unrounded score where the six-decimal output rounds across 0.07. Investigate any fallback before using the output.
4. Save the reconciled predictions and validation record. Then explicitly add those verified outputs to the submission allowlist, update the manifest status and rerun the clean ZIP verification. Keep the official input private.

## Dry run on a label-free sample (2026-11-21)

`src/prediction_dry_run.py` took 50 supplied training rows (random_state 42), removed the `Decision` column and injected four edge cases, then ran `src/predict.py` and `src/validate_predictions.py` exactly as below. Result: **passed**. Exit code 0 for both scripts; 50 rows in, 50 out; IDs in input order; 0 generated IDs; 0 fallbacks; columns `ID, probability_declined, Decision`; all probabilities in [0, 1]; 37 APPROVED and 13 DECLINED.

| Injected edge case | Scored without error | probability_declined | Decision |
|---|---|---|---|
| Unseen Make_Code and model name (`ZZNEWMAKE`) | yes | 0.157296 | DECLINED |
| Unseen pincode (`999999`) | yes | 0.053248 | APPROVED |
| Blank Age | yes | 0.007794 | APPROVED |
| LTV = 0 | yes | 0.022429 | APPROVED |

These rows are a robustness check, not an accuracy estimate. Re-run: `& '.\.venv\Scripts\python.exe' -B src/prediction_dry_run.py --workdir (Join-Path $env:TEMP 'abc-dry-run')`.

## Commands for the day the examiner sends the file

Paste this block into PowerShell at the project root. Change only the first line. It scores the file with the frozen full-data model at t = 0.07, validates the ordered one-row-per-input mapping, prints the first rows and writes a SHA-256 for the output. The official input stays where it is, so it is never added to the ZIP.

```powershell
$Official = 'C:\path\to\official_test.csv'          # <- the examiner's file
$OutDir   = Join-Path (Get-Location) 'submission\official'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$Pred = Join-Path $OutDir 'predictions_official.csv'
& '.\.venv\Scripts\python.exe' -B src/predict.py --input $Official --output $Pred
if ($LASTEXITCODE -ne 0) { throw 'predict.py failed' }
& '.\.venv\Scripts\python.exe' -B src/validate_predictions.py --input $Official --output $Pred --report (Join-Path $OutDir 'prediction_validation.json')
if ($LASTEXITCODE -ne 0) { throw 'validation failed - read the message above before submitting' }
Import-Csv $Pred | Select-Object -First 5 | Format-Table
(Import-Csv $Pred | Measure-Object).Count
Get-FileHash $Pred -Algorithm SHA256 | Format-List
```

Then confirm the examiner's required column names and labels. If they differ from `ID, probability_declined, Decision`, rename them to match before sending, and rerun the validation. The output in `submission/official/` is not in the ZIP allowlist; add it on purpose only after these checks.
