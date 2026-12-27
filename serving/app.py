"""FastAPI scoring service for the CRL detection model.

Endpoints:
- GET  /health         Liveness + model_version
- GET  /model/info     Model card (features, thresholds, training stats)
- POST /predict        Single-account scoring with reason codes
- POST /predict/batch  Batch scoring (max 1000 accounts per request)

Design notes:
- Model loads once at startup (lifespan handler), not per request.
- Every request gets a UUID that appears in logs and the response, so
  ops can trace a specific score end-to-end.
- Structured JSON logging so this drops into any log platform without
  parsing regex.
- Latency measured server-side and returned in the response for
  observability downstream.
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from . import config, model
from .logging_config import configure_logging
from .schemas import (
    AccountFeatures, BatchRequest, BatchResponse,
    HealthResponse, ModelInfoResponse,
    PredictionResponse, ReasonCode,
)

configure_logging(config.LOG_LEVEL)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup, unload on shutdown."""
    logger.info("Loading model at startup...")
    m = model.load_model()
    logger.info("Ready to serve", extra={"model_version": m.version})
    yield
    model.unload_model()
    logger.info("Model unloaded on shutdown")


app = FastAPI(
    title="CRL Scoring Service",
    version="0.2.0",
    description="Serves the CatBoost customer-risk-lifecycle detection model.",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Attach a request_id, log start/finish, measure server-side latency."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error", extra={"request_id": request_id})
        raise
    latency_ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = request_id
    response.headers["x-latency-ms"] = f"{latency_ms:.2f}"
    logger.info(
        f"{request.method} {request.url.path} -> {response.status_code}",
        extra={"request_id": request_id, "latency_ms": round(latency_ms, 2)},
    )
    return response


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        m = model.get_model()
        return HealthResponse(status="ok", model_version=m.version, model_loaded=True)
    except RuntimeError:
        return JSONResponse(
            status_code=503,
            content=HealthResponse(status="unhealthy", model_loaded=False).model_dump(),
        )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    m = model.get_model()
    md = m.metadata
    return ModelInfoResponse(
        model_version=md["model_version"],
        trained_at=md["trained_at"],
        algorithm=md["algorithm"],
        features=md["features"],
        training_data=md["training_data"],
        thresholds=md["thresholds"],
        oof_metrics=md["oof_metrics"],
    )


def _to_response(pred: dict, model_version: str, request_id: str, latency_ms: float) -> PredictionResponse:
    return PredictionResponse(
        account_id=pred["account_id"],
        risk_score=pred["risk_score"],
        risk_band=pred["risk_band"],
        action=pred["action"],
        reason_codes=pred["reason_codes"],
        model_version=model_version,
        request_id=request_id,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: AccountFeatures, request: Request):
    m = model.get_model()
    t0 = time.perf_counter()
    try:
        pred = m.predict([features])[0]
    except Exception as e:
        logger.exception("Prediction failed", extra={
            "request_id": request.state.request_id,
            "account_id": features.account_id,
        })
        raise HTTPException(status_code=500, detail=f"prediction failed: {e}")
    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        "Scored account",
        extra={
            "request_id": request.state.request_id,
            "account_id": features.account_id,
            "model_version": m.version,
            "risk_score": round(pred["risk_score"], 4),
            "risk_band": pred["risk_band"],
            "latency_ms": round(latency_ms, 2),
        },
    )
    return _to_response(pred, m.version, request.state.request_id, latency_ms)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest, request: Request):
    m = model.get_model()
    t0 = time.perf_counter()
    try:
        preds = m.predict(payload.accounts)
    except Exception as e:
        logger.exception("Batch prediction failed", extra={
            "request_id": request.state.request_id,
            "n_scored": len(payload.accounts),
        })
        raise HTTPException(status_code=500, detail=f"batch prediction failed: {e}")
    latency_ms = (time.perf_counter() - t0) * 1000

    responses = [
        _to_response(p, m.version, request.state.request_id, latency_ms / len(preds))
        for p in preds
    ]
    logger.info(
        "Batch scored",
        extra={
            "request_id": request.state.request_id,
            "model_version": m.version,
            "n_scored": len(preds),
            "latency_ms": round(latency_ms, 2),
        },
    )
    return BatchResponse(
        predictions=responses,
        n_scored=len(preds),
        total_latency_ms=round(latency_ms, 3),
    )
