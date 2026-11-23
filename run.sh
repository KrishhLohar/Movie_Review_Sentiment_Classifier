#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3.12 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
if [ ! -f artifacts/pipeline.joblib ]; then .venv/bin/python -m sentiment.training; fi
exec .venv/bin/python -m uvicorn sentiment.web:app --host 127.0.0.1 --port 8087 --no-access-log
