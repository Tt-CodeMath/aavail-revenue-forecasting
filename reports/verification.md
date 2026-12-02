# Verification record

These checks were actually executed on December 2, 2026 (Asia/Bangkok). There
are no simulated test outputs, fabricated metrics or invented commits.

| Check | Observed result | Saved evidence |
|---|---|---|
| Original uploaded `cs-train.zip` | Not available in the recovered attachments or searched workspace locations | Official source files used instead; ZIP equivalence remains unverified |
| Official repository | Downloaded successfully, pinned commit `fd6182c4458bccb56024047a1a85f506a90caf98` | `data-audit.json` contains hashes for all 26 files |
| Python | 3.12.2 found by absolute path; separate project environment created | `local-environment.txt` |
| Local unit tests | 38 passed, exit code 0 | `local-tests.txt`, `unit-tests.xml` |
| Test write isolation | Model, observed history, selections and existing log files unchanged byte for byte | `test-isolation.json` |
| EDA and model comparison | Completed on actual official data; 44 scopes and five methods | `eda.png`, `model-comparison.csv`, `evaluation-predictions.csv` |
| Docker build | Successful with code, tests, initial trained models and daily history | `docker-build.txt` |
| Docker unit tests | 38 passed, exit code 0, Linux Python 3.12.2 | `docker-tests.txt` |
| Docker HTTP smoke | Health ready; all, UK and Germany predictions; training and log retrieval successful | `docker-smoke.json` |
| Production replay | 5,676 successful HTTP predictions, 19 training events, no HTTP errors | `final-replay/summary.json`, `predictions.csv`, runtime JSONL logs |
| Delayed-label scoring | 4,356 scored, 1,320 pending | `final-replay/mature-predictions.csv`, `monitoring.csv` |
| Figures | EDA, held-out comparison and production comparison generated and visually inspected | Three PNG files |
| GitHub Actions | Workflow added; no remote run claimed | `.github/workflows/tests.yml` |
| Publication | Local Git repository initialized, no commits or remote created | User must create/publish the GitHub repository |

## Environment issues and their resolution

The Python launcher initially reported no installed versions. A usable Python
3.12.2 executable was found in the installed Programs directory. Dependencies
were installed into the project's own virtual environment.

Initial network and local HTTP calls were restricted. Approved network access
allowed the official clone, package downloads and HTTP replay. Docker Desktop
was installed but its engine was stopped. It was started with approval; the
final image was built and tested. Temporary HTTP servers and check containers
were stopped after verification. The Docker image remains available locally.

An interrupted replay that reloaded all models on every request was replaced
with a completed run using file-change-aware caching. The completed evidence is
under `final-replay/`. Tests verify that updated models and history invalidate
the cache. The earlier partial runs are not counted in the results.

The managed environment reports a Git ownership mismatch. Inspection used a
command-scoped safe-directory setting; global Git settings were not modified.
A fresh user-owned clone should not inherit this machine-specific condition.

## Limits of this evidence

The uploaded ZIP itself was not recovered. Source hashes make the official
download auditable, but do not prove equality to that ZIP. The complete upstream
README and all five recoverable conversation turns were read; there were no
older turns available through the returned cursor, and the referenced images
were not needed to implement the supplied rubric.

Tests exercise small synthetic fixtures with known answers. Model comparisons
and replay use real case-study transactions. Unit tests do not establish high
forecast accuracy. The held-out aggregate result is worse than baseline, while
the production aggregate result is better; country results vary. Labels overlap
within evaluation blocks and are correlated. Missing-delivery uncertainty,
refund semantics, unknown currency conversion, sparse countries and partial
months remain data limitations.

This project has not been published, peer reviewed or submitted to Coursera.
The supplied evidence supports local functionality against the 12 criteria;
the course reviewer makes the final grading decision.
