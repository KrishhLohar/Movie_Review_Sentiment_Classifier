# Review Lens — Movie Review Sentiment Classifier

A complete local Python application with a browser frontend. Train a reproducible TF-IDF/logistic-regression model, compare it with a majority baseline, load the saved pipeline, analyze review text and inspect the measured evaluation and real errors.

## Install and run

Python 3.12 is the verified runtime. From this directory:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
./run.sh
```

Windows: use `py -3.12 -m venv .venv` and `.venv\Scripts\python` in place of `.venv/bin/python`; start with `python -m uvicorn sentiment.web:app --host 127.0.0.1 --port 8087 --no-access-log` from the activated environment. Windows has not been tested.

Open **http://127.0.0.1:8087**. Stop with Ctrl-C. The Project Files folder also contains `Launch Review Lens.command`. Do not start two servers on this port. Dependencies require internet on first installation; training and inference work offline with the included source data. No account or API key is needed.

## Use the frontend

Enter a movie review (1–5,000 characters), or choose a positive, negative or mixed example, then Analyze. The page displays the binary prediction, uncalibrated model scores and strongest matched linear-feature contributions. Contributions are TF-IDF values multiplied by model coefficients; they do not establish a person's intentions or feelings. Unrecognized vocabulary produces an insufficient-signal response. Empty/oversized/invalid input is rejected. Reviews are not stored or sent to a third-party service; server access logging is disabled.

Below the prediction: actual held-out metrics, baseline, confusion matrix, training/split audit, the first six errors in test-order, limitations and attribution. Download evaluation uses `/api/report` to retrieve the complete JSON report. Interactive local API docs are at `/docs`.

## Training and reproducibility

```sh
.venv/bin/python -m sentiment.training
.venv/bin/python -m sentiment.predict "The movie was wonderful with excellent acting."
```

The source `data/imdb_labelled.txt` has 1,000 rows. The experiment removes three same-label case/whitespace duplicates, leaving 997 unique sentences (499 negative, 498 positive). Physical newline records are used so Unicode line separators within a review do not split a row. Conflicting-label duplicate groups would be removed in full. The sorted records undergo stratified 80/20 split, seed 42: 797 train and 200 test (100 per class). Exact normalized duplicate IDs are disjoint across partitions.

The fixed configuration uses TF-IDF unigrams/bigrams, min_df=2, sublinear_tf=True and LogisticRegression(C=2, solver=liblinear, max_iter=1000, random_state=42). Preprocessing fits only inside the training pipeline. No parameter search or model tuning used the held-out result. Re-running the same experiment is for reproducibility, not iterative test-set selection. Source hashes, row IDs, class counts, configuration and package versions are in `artifacts/report.json`.

**Actual held-out results:** accuracy 81.5%; precision 78.4%; recall 87.0%; F1 82.5% (positive class). Confusion matrix (actual rows negative/positive, predicted columns negative/positive): `[[76,24],[13,87]]`. The most-frequent-training-label baseline always predicts negative: accuracy 50%, positive precision/recall/F1 0. This is a small educational sentence-level experiment, not evidence of production/general full-review performance. Original movie/review identity groups are unavailable; near-duplicate/source dependence may remain. Sarcasm, mixed opinions, negation and out-of-domain text can be wrong. There is no neutral class or calibrated confidence guarantee.

## Architecture and persistence

`training.py`: load/validate/deduplicate, deterministic split, train-only Pipeline fit, fixed held-out evaluation and majority baseline. `inference.py`: checksum/version validation, trusted pipeline load and consistent prediction. `web.py`: FastAPI validation, local endpoints and static UI. `static/`: buildless HTML/CSS/JavaScript with escaped dynamic text. Tests use synthetic fixtures, plus the published artifact audit.

`artifacts/pipeline.joblib` is the saved vectorizer and classifier. `report.json` is the experiment manifest/evidence. Only load artifacts from a trusted checkout or your own training. Joblib is pickle-based and can execute code; a matching checksum detects corruption but does not authenticate a maliciously replaced manifest. No model-upload endpoint exists. Exact sklearn versions must match. If artifacts are missing/corrupt/incompatible, prediction is unavailable with HTTP 503 and clear instructions. Restore trusted artifacts or retrain with the pinned environment.

## API and CLI

- `GET /health`: readiness status.
- `GET /api/model`: summary evaluation and metadata (omits row ID lists).
- `GET /api/report`: downloadable complete evaluation JSON.
- `POST /api/analyze`, JSON `{"text":"A wonderful film."}`: predicted label, positive/negative scores and matched terms; or `insufficient_signal` when no training vocabulary matches.
- Invalid input/malformed JSON: 422. Missing model: 503.
- `python -m sentiment.training --data path.tsv --output directory`: train a new trusted artifact with validated binary labels.
- `python -m sentiment.predict "review"`: inference without retraining; invalid input exits 2.

The handbook's original “no serving endpoint” recommendation was superseded by the owner's explicit request for a working frontend. The added API binds to localhost; public hosting/authentication are outside this release. The original handbook remains unchanged.

## Verification, maintenance and attribution

Run `python -m pytest -q` and `python -m pip_audit -r requirements.txt`. Actual evidence is in `verification/`; tests cover leakage, duplicates, invalid data, deterministic metrics, persistence, inference, corrupt artifacts and HTTP contracts. CI repeats clean install, tests, training reproduction and dependency audit. Only macOS/Python 3.12 and the recorded CI environment are verified.

See `DATA_ATTRIBUTION.md` for UCI CC BY 4.0 source/terms and modifications. Source data and first error examples are redistributed under those attributed terms. Owner-written software has no selected open-source license yet. See `SECURITY.md` and `COMPLETION_REPORT.md` for operations and actual handover status.

To back up: retain source, requirements, source data/provenance and trusted artifacts/report. Update dependencies in a new environment, retrain, test and publish a new release; do not load old serialized models into an incompatible environment. Input reviews have no on-disk history to restore.

![Actual frontend](docs/preview.jpg)
