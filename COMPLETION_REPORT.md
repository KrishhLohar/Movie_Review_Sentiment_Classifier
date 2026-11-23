# Actual completion and handover — Review Lens

Prepared 23 November 2026. Local release 1.0.0. Implemented and verified; final owner acceptance pending.

## Delivered

Python/scikit-learn TF-IDF + logistic regression, deterministic train/test split, duplicate audit, majority baseline, persisted pipeline, inference CLI, local FastAPI backend and responsive browser frontend. UI shows predictions, uncalibrated model scores, matched signed feature contributions, metrics, confusion matrix, actual error examples, attribution and limitations. Original handbook is retained unchanged; the owner requested a frontend, superseding the earlier “no serving endpoint” recommendation with a localhost API.

## Data and experiment evidence

UCI Sentiment Labelled Sentences, IMDb subset, CC BY 4.0 (official terms checked 23 November 2026). Original archive/source hashes in data/provenance.json and artifacts/report.json. Source 1,000 records; 3 same-label normalized duplicates removed; 997 unique records, 0 conflicting rows. Train 797, test 200, stratified seed 42. Preprocessing fits on train only; no parameter search was performed against this holdout.

Measured accuracy 0.815, positive precision 0.783784, recall 0.870, F1 0.824645. Majority baseline accuracy 0.500 (always negative), positive precision/recall/F1 0. Confusion matrix [[76,24],[13,87]]. Split IDs, class counts, exact configuration, package versions and first six errors are in the saved report.

## Actual verification

Python 3.12 on macOS. Twelve pytest cases passed with zero failures; includes parametrized invalid-data cases, physical newline/Unicode separator handling, duplicate/conflicting-label filtering, disjoint/reproducible split, train-only vocabulary, deterministic metrics/baseline support, saved/load equivalence, input boundaries, absent vocabulary, corruption checks and API validation/unavailability/report payload. Dependency audit found no known vulnerabilities at execution time. Evidence: verification/tests.xml and dependency-audit.json.

Browser walkthrough in Chrome: positive example returned positive (80.6% positive score), negative example returned negative (82.6% negative score), unfamiliar text returned insufficient-signal. The UI displayed the actual held-out metrics, baseline and confusion matrix. Mobile width 390px: content width 390px, no horizontal overflow. No console errors observed in final session. Screenshot: docs/preview.jpg.

Report download is a direct link to /api/report. HTTP retrieval returned 200, JSON content, attachment filename and full payload; automated API tests verify equality with the experiment report. Browser automation timed out while capturing download events; successful browser save-to-disk is not claimed. Prediction and evaluation UI were directly observed working.

## Reproduction, operation and maintenance

README gives clean installation, run.sh, training and prediction commands, APIs, reset/backup and upgrade steps. The parent Project Files folder includes Launch Review Lens.command. Keep data, provenance, pinned dependencies and trusted artifacts together. Retraining is explicit and uses the fixed experiment; do not tune against this published holdout. No review history or submitted text is stored. Joblib artifacts are pickle-based and must be trusted; checksum/version checks detect corruption or mismatch but do not authenticate a maliciously replaced manifest.

## Limitations and acceptance

Small selected English sentence corpus; no neutral class; no guarantee for full reviews, sarcasm, negation, mixed opinions or new domains. Exact duplicate control does not prove removal of near-duplicates or shared source-review/movie dependence (IDs unavailable). Scores are not calibrated. The UI is local-only, no auth/public production deployment. Software license selection remains with owner; dataset retains CC BY 4.0 attribution. Owner should independently run the frontend and record explicit acceptance; no automatic owner acceptance is claimed.
