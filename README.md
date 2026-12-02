# AAVAIL Revenue Forecasting

Forecast the total revenue for the next 30 calendar days for any of the 43
training countries, or for all countries combined. This project follows the
[official IBM AI Enterprise Workflow capstone](https://github.com/aavail/ai-workflow-capstone).
The implementation is independent of the example solution.

## What a forecast means

A request dated `2019-08-01` uses transactions through `2019-07-31` and predicts
one total covering August 1–30, inclusive. `all` includes every transaction,
including countries outside the top ten. Revenue is the sum of the source
`price` / `total_price` field; there is no quantity field to multiply by.
Amounts retain the source units. No currency conversion is assumed.

## Run locally

Use Python 3.12. Run these commands from this folder. On this machine, Python
was found at `C:\Users\Hii\AppData\Local\Programs\Python\Python312\python.exe`;
the launcher and the `python` command did not locate it correctly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe run_tests.py
.\.venv\Scripts\python.exe pipeline.py
.\.venv\Scripts\python.exe app.py
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.
The download script pins the official data to commit
`fd6182c4458bccb56024047a1a85f506a90caf98`. Raw data are excluded from Git.
If you have the original ZIP, use `python pipeline.py --train path/to/cs-train.zip`.
The production folder is still required for replay. The original uploaded ZIP
was unavailable in the recovered chat; its equality to the official files has
not been established. File hashes are recorded in `reports/data-audit.json`.

In a second PowerShell window:

```powershell
Invoke-RestMethod http://localhost:5000/health
Invoke-RestMethod -Method Post http://localhost:5000/predict -ContentType 'application/json' -Body '{"country":"all","date":"2019-08-01"}'
Invoke-RestMethod -Method Post http://localhost:5000/predict -ContentType 'application/json' -Body '{"country":"United Kingdom","date":"2019-08-01"}'
Invoke-RestMethod -Method Post http://localhost:5000/train -ContentType 'application/json' -Body '{}'
Invoke-WebRequest 'http://localhost:5000/logfile?type=predictions' -OutFile predictions.jsonl
```

## Work through the phases

1. **Inspect and ingest.** `aavail/data.py` accepts a folder or ZIP, checks schema,
   dates and numeric values, normalizes aliases and records SHA-256 hashes.
   Read `reports/data-audit.json` before changing cleaning rules.
2. **Understand the data.** `pipeline.py` produces `reports/eda.png`.
   Read [the analysis](reports/analysis.md) for assumptions and limitations.
3. **Compare models.** The pipeline compares previous-30-day revenue, fixed-alpha
   simple exponential smoothing, Ridge, Random Forest and Gradient Boosting.
   Two expanding validation blocks choose a model for each country. A separate
   final test block measures the frozen choice. All models share evaluation dates.
4. **Serve and log.** The app exposes health, train, predict and allowlisted
   logfile endpoints. Model versions, information cutoffs and latency accompany
   predictions. `/train` refits the frozen selections using available observations.
5. **Test and package.** Run `python run_tests.py`. All writable fixtures use
   pytest temporary directories. The Docker image includes code, tests, a trained
   model and its historical daily observations.
6. **Replay production.** Run `python simulate.py`. This starts a real local HTTP
   server, releases observations one day at a time, refits every seven days, and
   requests every supported country plus `all`. Outputs go to a separate runtime.
   For another run, use `--output reports/replay-2`; existing runs are preserved.
   Use `--retrain-every 0` for a frozen-model replay.
7. **Review and submit.** Read the evidence files, create your GitHub repository,
   push the source and reports, then check that a reviewer can access it without
   signing in. See [the rubric map](reports/peer-review.md).

## Information boundaries

Features use only revenue strictly before the requested date, with 7, 14, 30
and 90-day windows, recent variability, a smoothed level and calendar features.
The target is a direct 30-day total. It does not recursively use future actuals.
Training accepts a label only when its entire horizon has been observed.

Validation origins are November 6, 2018–January 4, 2019 and February 3–April 3,
2019. Their labels finish before the next block. Test origins are May 3–July 1,
2019; all test labels finish by July 30. The final observed day is retained
for deployment training. Each evaluation block keeps its fitted models fixed
and updates features as new history becomes available.

The initial deployed model is fitted through July 31, 2019, so it accepts August 1
when only training history is present. Later dates need observed history through
the previous day. To replay an earlier date, refit using an earlier cutoff;
the API rejects a model trained on that date or later. It does not silently
use a final fitted model to make historical predictions.

## Docker

Run the pipeline first so that `runtime/` contains the initial model and history.

```powershell
docker build -t aavail-api:capstone .
docker run --rm aavail-api:capstone python run_tests.py
docker run --rm -p 5000:5000 aavail-api:capstone
```

For persistent model updates and logs, mount a copy of `runtime/`:

```powershell
docker run --rm -p 5000:5000 --mount "type=bind,source=$((Get-Location).Path)/runtime,target=/app/runtime" aavail-api:capstone
```

To run the full workflow inside Docker, mount `data/` at `/app/data` and
`reports/` at `/app/reports`, then override the command with `python pipeline.py`
or `python simulate.py`. The image contains both scripts. Use a single serving
process; JSONL locking is process-local.

## Monitoring and limits

`aavail/monitoring.py` joins forecasts to complete 30-day labels, calculates MAE,
RMSE and WAPE, and flags performance worse than the baseline. The replay also
reports latency and a standardized revenue mean-shift heuristic. These flags
are review signals, not statistical proof of drift. Pending labels remain
unscored. Zero total absolute actual revenue yields an undefined WAPE, stored
as a missing value, rather than a made-up percentage.

Country models and the independent aggregate model are not reconciled; country
forecasts need not sum to the `all` forecast. Signed predictions are retained
because source revenue can be negative. No prediction intervals are provided.
The app is a local capstone service with no authentication, not a public hosting
configuration. The replay is sequential; it is not a concurrent load benchmark.

This folder has no fabricated commit history. GitHub publishing and Coursera
submission have not been performed. Actual run evidence is listed in
`reports/verification.md`; workflow configuration alone does not prove a CI run.
