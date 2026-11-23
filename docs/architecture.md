# Architecture

Source data + attribution -> validation/deduplication -> fixed stratified split -> train-only TF-IDF/logistic regression pipeline -> held-out model and baseline evaluation -> trusted serialized pipeline + version/hash manifest.

Browser -> local JSON validation -> saved pipeline inference -> prediction/signed feature contributions. Read-only evaluation and report endpoints expose actual experiment evidence. No inference request triggers training, external calls or review storage. FastAPI serves static buildless HTML/CSS/JS; dynamic output text is escaped.

Training time is proportional to processed text/features and solver iterations; inference vectorizes one bounded text and computes a sparse linear score. Model scores are uncalibrated. The UI’s linear contributions are signed TF-IDF × coefficients, not causal explanations. See README for trust boundaries, paths, API schema and operational limits.
