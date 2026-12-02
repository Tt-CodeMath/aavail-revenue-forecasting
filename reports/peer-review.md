# Peer review evidence map

| Criterion | Implementation | Evidence / command |
|---|---|---|
| API unit tests | `tests/test_api.py` | `python run_tests.py` |
| Model unit tests | `tests/test_model.py` | Targets, purging, future perturbation, persistence and predictions |
| Logging unit tests | `tests/test_logging.py` | Append, readback, timestamps and invalid numeric values |
| One script runs all tests | `run_tests.py` | `unit-tests.xml`, `docker-tests.txt` |
| Performance monitoring | `aavail/monitoring.py`, `simulate.py` | `final-replay/monitoring.csv`, `drift.csv`, `summary.json` |
| Tests isolated from production | App factory with injected root; pytest `tmp_path` | Every model/log write in tests goes to temporary paths |
| Country and all-country API | `aavail/api.py`, `aavail/model.py` | `docker-smoke.json`, HTTP replay logs for 43 countries plus `all` |
| Automated ingestion | `aavail/data.py`, `download_data.py`, `pipeline.py` | `data-audit.json` with schema checks and source hashes |
| Multiple models compared | `aavail/model.py` | Five methods, two validation blocks and one test block in `model-comparison.csv` |
| EDA visualizations | `pipeline.py` | `eda.png` and `analysis.md` |
| Working Docker image | `Dockerfile`, `verify_docker.py` | `docker-build.txt`, `docker-tests.txt`, `docker-smoke.json` |
| Model versus baseline visualization | `pipeline.py`, `simulate.py` | `model-vs-baseline.png`, `final-replay/production-vs-baseline.png` |

The source README asks for train, predict and logfile endpoints and production
simulation. All three are exercised through real HTTP in the saved runs.
Daily observations advance through production without exposing future values
to the server. Weekly retraining is demonstrated, even though the assignment
describes automatic retraining as optional.

The test fixtures are intentionally small generated examples with known answers.
They are unit-test inputs, not experimental revenue results. Reported model
scores and figures use the actual official dataset.

## Submission steps

Suggested title: **AAVAIL Revenue Forecasting: An End-to-End AI Enterprise Workflow**.

Create a GitHub repository under your account. Add this source folder and the
reports, respecting `.gitignore`. Raw data, virtual environments, runtime models
and operational logs are excluded from Git and can be regenerated. Run the
commands in the README from a fresh checkout before submitting the repository
URL. Verify public/read access as required by your course. No repository has
been published and no Coursera submission has been made by this local workflow.

The project retains unfavorable scores. A working workflow and passing tests
do not imply the selected model beats its baseline or is ready for a business
rollout. Please read `analysis.md` and `verification.md` alongside the rubric.
