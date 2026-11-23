from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from .inference import Predictor
from .training import ROOT

def create_app(directory: Path = ROOT / "artifacts"):
    app = FastAPI(title="Review Lens API", version="1.0.0", description="Local movie-review sentiment exploration. Reviews are not stored.")
    error = None
    try:
        predictor = Predictor(directory)
    except Exception as exc:
        predictor = None
        error = str(exc)
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "static/index.html")
    @app.get("/health")
    def health():
        return {"ready": predictor is not None, "message": "Model ready" if predictor else "Model unavailable. Restore trusted artifacts or run training."}
    @app.get("/api/model")
    def info():
        if predictor is None:
            raise HTTPException(503, "Model unavailable. Run python -m sentiment.training.")
        report = predictor.report
        return {k:v for k,v in report.items() if k != "split"} | {"split": {k:v for k,v in report["split"].items() if not k.endswith("_ids")}}
    @app.get("/api/report")
    def download_report():
        if predictor is None:
            raise HTTPException(503, "Evaluation report unavailable. Train or restore the model.")
        import json
        return Response(content=json.dumps(predictor.report, indent=2), media_type="application/json", headers={"Content-Disposition": 'attachment; filename="sentiment-evaluation.json"'})
    class Review(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        text: str = Field(min_length=1, max_length=5000)
    @app.post("/api/analyze")
    def analyze(review: Review):
        if predictor is None:
            raise HTTPException(503, "Model unavailable. Restore trusted artifacts or retrain.")
        try:
            return predictor.predict(review.text)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return app
app = create_app()
