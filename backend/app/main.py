from __future__ import annotations

import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse

from .model_service import get_model_service
from .preprocessing import FEATURE_ORDER
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplanationResponse,
    HealthResponse,
    ModelMetrics,
    PredictionResponse,
    Transaction,
)

app = FastAPI(
    title="AI-Powered Financial Fraud Detection API",
    description="Serves fraud predictions from the trained LGBM model.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # MVP only; lock down before real production use
    allow_methods=["*"],
    allow_headers=["*"],
)

# Compress JSON/CSV responses over ~1KB (comparison tables, CSV previews,
# full-dataset CSV downloads) -- meaningfully cuts transfer time on anything
# but localhost, at negligible CPU cost.
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.get("/health", response_model=HealthResponse)
def health():
    service = get_model_service()
    return HealthResponse(
        status="ok",
        model_loaded=service.model is not None,
        model_name=service.model_name,
        demo_mode=service.demo_mode,
    )


@app.get("/model/metrics", response_model=ModelMetrics)
def model_metrics(response: Response):
    # Model + metadata only change on a server restart (after retraining),
    # so this is safe to cache client-side rather than re-fetched every load.
    response.headers["Cache-Control"] = "public, max-age=300"
    service = get_model_service()
    shipped = service.metadata.get("shipped_model", {})
    metrics = shipped.get("metrics", {})
    notes = shipped.get("known_bug")
    return ModelMetrics(
        model_name=service.model_name,
        precision=metrics.get("precision"),
        recall=metrics.get("recall"),
        f1_score=metrics.get("f1_score"),
        auc=metrics.get("auc"),
        notes=notes,
    )


@app.get("/model/comparison")
def model_comparison(response: Response):
    """Full comparison table extracted from the training notebook, so the
    dashboard can show why the shipped model isn't the best available one."""
    response.headers["Cache-Control"] = "public, max-age=300"
    service = get_model_service()
    return service.metadata.get("notebook_comparison_table", [])


@app.get("/model/feature-importance")
def model_feature_importance(response: Response):
    """LightGBM's own split-based feature importances (not SHAP -- see
    /predict/explain for real per-transaction SHAP values)."""
    response.headers["Cache-Control"] = "public, max-age=300"
    service = get_model_service()
    return service.feature_importance()


@app.post("/predict/explain", response_model=ExplanationResponse)
def predict_explain(transaction: Transaction):
    """Real SHAP (TreeExplainer) values for a single transaction. The
    TreeExplainer is built lazily on first call, so this endpoint is slower
    the very first time it's hit and fast after that."""
    service = get_model_service()
    try:
        result = service.explain_one(transaction.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ExplanationResponse(**result)


@app.post("/predict/csv/download")
async def predict_csv_download(file: UploadFile = File(...)):
    """Same scoring as /predict/csv, but streams back the FULL scored CSV
    (all rows, not just a 50-row preview) for download."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    missing = set(FEATURE_ORDER) - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {sorted(missing)}",
        )

    service = get_model_service()
    try:
        out = service.predict_dataframe(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)

    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="scored_{file.filename}"'
        },
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    service = get_model_service()
    try:
        result = service.predict_one(transaction.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    service = get_model_service()
    rows = [t.model_dump() for t in request.transactions]
    try:
        results = service.predict_batch(rows)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    fraud_count = sum(r["is_fraud"] for r in results)
    total = len(results)
    return BatchPredictionResponse(
        results=[PredictionResponse(**r) for r in results],
        fraud_count=fraud_count,
        total_count=total,
        fraud_percentage=(fraud_count / total * 100) if total else 0.0,
    )


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    missing = set(FEATURE_ORDER) - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {sorted(missing)}",
        )

    service = get_model_service()
    try:
        out = service.predict_dataframe(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    fraud_count = int(out["is_fraud"].sum())
    total = len(out)

    return {
        "total_count": total,
        "fraud_count": fraud_count,
        "safe_count": total - fraud_count,
        "fraud_percentage": (fraud_count / total * 100) if total else 0.0,
        "probability_histogram": _histogram(out["fraud_probability"].tolist()),
        "preview": out.head(50).to_dict(orient="records"),
        "demo_mode": service.demo_mode,
    }


def _histogram(values: list[float], bins: int = 10) -> list[dict]:
    if not values:
        return []
    import numpy as np

    counts, edges = np.histogram(values, bins=bins, range=(0, 1))
    return [
        {"bucket": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "count": int(counts[i])}
        for i in range(len(counts))
    ]


@app.get("/")
def root():
    return {
        "message": "AI-Powered Financial Fraud Detection API",
        "docs": "/docs",
        "health": "/health",
    }
