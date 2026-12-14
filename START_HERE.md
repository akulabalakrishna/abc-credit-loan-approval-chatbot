# Start here for ABC Credit

Extract the ZIP to a local folder. The release uses Python 3.11, Streamlit and SQLite.

## Open the chatbot

In PowerShell at the extracted root, create the environment once. Replace the example path with your installed Python 3.11 executable.

```powershell
& 'C:\path\to\Python311\python.exe' -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-lock.txt
& '.\.venv\Scripts\python.exe' -m streamlit run 'app/app.py' --server.address 127.0.0.1 --server.port 8501
```

Open [the local chatbot](http://127.0.0.1:8501). Leave PowerShell open. An existing project environment only needs the final command.

## Review a decision

| Masked case | Expected result |
|---|---|
| Approve | Approve in principle |
| Decline | Decline |
| Approve with verification | Approve in principle with a separate amber affordability panel |

Follow the [two-minute viva](reports/viva_practice.md), the [full demo script](reports/demo_script.md) or the [masked recording](submission/demo.webm). Use case aliases. Vehicle price and down payment are reconstructed from source loan amount and LTV. For an audit demonstration, configure a private Admin password using the [README](README.md), then follow the [audit field guide](reports/logging_schema.md).

## Evidence at a glance

| Item | Evidence |
|---|---|
| Final report and model trade-off | [Examiner report](reports/report_final.docx) ([PDF](reports/report_final.pdf)) and [saved internal evaluation](reports/evaluation.md) |
| Presentation | [11-slide deck](reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx) with the masked demo video embedded |
| Accuracy vs approve-all (94.7%) | [Accuracy benchmark](reports/accuracy_benchmark.md): balanced accuracy 69.5% vs 50.0%, PR-AUC 0.184 = 3.5x random, DECLINED recall 61.1% vs 0% |
| Raw accuracy above approve-all | [Accuracy push](reports/accuracy_push.md): pre-registered challenger in accuracy mode 94.756% vs 94.742% (+3 rows, McNemar p = 0.375, not significant; recall 0.4%). Reproduce with `src/predict.py --model challenger --mode accuracy`; the website keeps the frozen model at t = 0.07 |
| Low DECLINED precision (13.3%) | [Precision trade-off](reports/precision_tradeoff.md): per 10,000, 321 historical declines identified vs 2,095 historical approvals flagged; three-band option gives 17.0% decline-band precision |
| Browser timing at two seconds | **36/36 passed** with the source watcher disabled. The workspace and clean ZIP alongside pytest each passed 18/18. [Timing evidence](reports/browser_timing_method.md) |
| Human timing | The 102-second completion estimate awaits five first-time participants. Human sample n = 0 for both targets. [Pilot worksheet](reports/user_timing.md) |
| Official predictions | The official CSV, exact output format and benchmarks are pending. The examiner can alternatively confirm private scoring. [Scoring status](reports/prediction_validation.md) |

See the [reproduction instructions](reports/reproducibility.md) for the frozen model and the [README](README.md) for verification commands.
