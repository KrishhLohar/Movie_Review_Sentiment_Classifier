"""Fixed experiment: deduplicate, split, fit on train only, evaluate once."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"seed": 42, "test_size": 0.2, "ngram_range": [1, 2], "min_df": 2, "C": 2.0, "max_iter": 1000}

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()

def load_data(path: Path):
    groups = defaultdict(list)
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            text, raw_label = line.rsplit("\t", 1)
        except ValueError as e:
            raise ValueError(f"Missing tab-separated label at line {number}") from e
        if raw_label.strip() not in {"0", "1"} or not normalize(text):
            raise ValueError(f"Invalid text or binary label at line {number}")
        groups[normalize(text)].append({"text": text.strip(), "label": int(raw_label), "source_line": number})
    if not groups:
        raise ValueError("Dataset is empty")
    clean, conflicts, duplicate_count = [], 0, 0
    for key, rows in sorted(groups.items()):
        if len({row["label"] for row in rows}) > 1:
            conflicts += len(rows)
            continue
        row = rows[0]
        row["id"] = hashlib.sha256(key.encode()).hexdigest()
        clean.append(row)
        duplicate_count += len(rows) - 1
    counts = {label: sum(r["label"] == label for r in clean) for label in [0, 1]}
    if min(counts.values()) < 5:
        raise ValueError("Need at least five unique rows in each class")
    return clean, {"raw_rows": sum(map(len, groups.values())), "unique_rows": len(clean), "duplicate_rows_removed": duplicate_count, "conflicting_rows_removed": conflicts, "class_counts": counts}

def partition(rows):
    train, test = train_test_split(rows, test_size=CONFIG["test_size"], random_state=CONFIG["seed"], stratify=[r["label"] for r in rows])
    if {r["id"] for r in train} & {r["id"] for r in test}:
        raise ValueError("Train/test overlap")
    return train, test

def make_pipeline():
    return Pipeline([("tfidf", TfidfVectorizer(lowercase=True, ngram_range=tuple(CONFIG["ngram_range"]), min_df=CONFIG["min_df"], sublinear_tf=True)), ("classifier", LogisticRegression(C=CONFIG["C"], max_iter=CONFIG["max_iter"], random_state=CONFIG["seed"], solver="liblinear"))])

def metrics(actual, predicted):
    return {"accuracy": float(accuracy_score(actual, predicted)), "precision": float(precision_score(actual, predicted, pos_label=1, zero_division=0)), "recall": float(recall_score(actual, predicted, pos_label=1, zero_division=0)), "f1": float(f1_score(actual, predicted, pos_label=1, zero_division=0)), "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist()}

def train(data_path: Path, output: Path):
    rows, audit = load_data(data_path)
    train_rows, test_rows = partition(rows)
    model = make_pipeline()
    model.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])
    truth = [r["label"] for r in test_rows]
    predicted = model.predict([r["text"] for r in test_rows])
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(train_rows), 1)), [r["label"] for r in train_rows])
    baseline_pred = baseline.predict(np.zeros((len(test_rows), 1)))
    output.mkdir(parents=True, exist_ok=True)
    model_file = output / "pipeline.joblib"
    joblib.dump(model, model_file)
    report = {
        "schema_version": 1, "trained_at": datetime.now(timezone.utc).isoformat(),
        "model": "TF-IDF + logistic regression", "configuration": CONFIG,
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "dataset": {"name": "UCI Sentiment Labelled Sentences — IMDb subset", "source": "https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences", "license": "CC BY 4.0", "citation": "Kotzias, D. (2015). Sentiment Labelled Sentences. UCI Machine Learning Repository. DOI: 10.24432/C57604", "sha256": digest(data_path), **audit},
        "split": {"train_count": len(train_rows), "test_count": len(test_rows), "train_ids": [r["id"] for r in train_rows], "test_ids": [r["id"] for r in test_rows], "train_class_counts": {str(i): sum(r["label"] == i for r in train_rows) for i in [0,1]}, "test_class_counts": {str(i): truth.count(i) for i in [0,1]}},
        "evaluation": metrics(truth, predicted), "baseline": metrics(truth, baseline_pred),
        "baseline_description": "Always predict the most frequent training label (ties select negative).",
        "error_examples": [{"text": r["text"], "actual": "positive" if r["label"] else "negative", "predicted": "positive" if int(p) else "negative"} for r,p in zip(test_rows,predicted) if r["label"] != int(p)][:6],
        "limitations": ["Small, selected, balanced English sentence dataset; results do not establish performance on full reviews or naturally occurring sentiment.", "Sentence-level split; original movie/review identities are unavailable, so broader source dependence cannot be ruled out.", "Exact case/whitespace-normalized duplicates are removed; near-duplicate and semantic leakage may remain.", "Sarcasm, mixed opinions, negation and unfamiliar wording can be wrong. No neutral class.", "Probability scores are model outputs, not calibrated confidence or factual judgments."],
        "model_sha256": digest(model_file)
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/imdb_labelled.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    result = train(args.data, args.output)
    print(json.dumps({"audit": result["dataset"], "evaluation": result["evaluation"], "baseline": result["baseline"]}, indent=2))
