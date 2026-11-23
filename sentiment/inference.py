from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import sklearn
from .training import digest, ROOT

class Predictor:
    def __init__(self, directory: Path = ROOT / "artifacts"):
        self.report = json.loads((directory / "report.json").read_text())
        if self.report.get("schema_version") != 1:
            raise ValueError("Unsupported report schema; retrain with this release.")
        if self.report["versions"]["scikit_learn"] != sklearn.__version__:
            raise ValueError("Model and scikit-learn versions differ; use locked dependencies or retrain.")
        model_path = directory / "pipeline.joblib"
        if digest(model_path) != self.report["model_sha256"]:
            raise ValueError("Model checksum mismatch; restore trusted artifacts or retrain.")
        # Only load the application's own locally trained, versioned artifact.
        # joblib is pickle-based: never accept an uploaded/untrusted model.
        self.model = joblib.load(model_path)

    def predict(self, text: str):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a movie review before analyzing.")
        if len(text) > 5000:
            raise ValueError("Keep your review within 5,000 characters.")
        vectorizer = self.model.named_steps["tfidf"]
        vector = vectorizer.transform([text])
        if vector.nnz == 0:
            return {"status": "insufficient_signal", "label": None, "message": "No vocabulary matched the training data. Try a longer English movie review.", "terms": []}
        probability = float(self.model.predict_proba([text])[0, 1])
        weights = self.model.named_steps["classifier"].coef_[0]
        names = vectorizer.get_feature_names_out()
        terms = [{"term": str(names[i]), "contribution": float(vector[0, i] * weights[i])} for i in vector.indices]
        terms.sort(key=lambda item: -abs(item["contribution"]))
        return {"status": "ok", "label": "positive" if probability > 0.5 else "negative", "positive_score": probability, "negative_score": 1-probability, "terms": terms[:8], "matched_features": int(vector.nnz), "message": "Scores are uncalibrated model outputs. Mixed opinions or sarcasm may be misclassified."}
