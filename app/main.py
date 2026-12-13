
from __future__ import annotations

import json
import logging
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer
from starlette.responses import JSONResponse

from guardrails.input_guardrails import inspect_input
from guardrails.output_guardrails import validate_output


ROOT = Path(__file__).resolve().parents[1]
ETA_MODEL_PATH = ROOT / "models" / "eta_model.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancellation_model.joblib"
HELP_CENTER_PATH = ROOT / "data" / "help_center.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORT_SIMILARITY_THRESHOLD = 0.48

FALLBACK_ANSWER = (
    "I could not find a sufficiently relevant policy in the help center. "
    "Please contact customer support for further assistance."
)

STATE: dict[str, Any] = {}


# --------------------------------------------------
# Structured logging
# --------------------------------------------------

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if hasattr(record, "request_id"):
            log_entry["request_id"] = record.request_id

        if hasattr(record, "method"):
            log_entry["method"] = record.method

        if hasattr(record, "path"):
            log_entry["path"] = record.path

        if hasattr(record, "status_code"):
            log_entry["status_code"] = record.status_code

        if hasattr(record, "duration_ms"):
            log_entry["duration_ms"] = record.duration_ms

        return json.dumps(log_entry)


logger = logging.getLogger("zomato_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)


# --------------------------------------------------
# Request metrics
# --------------------------------------------------

METRICS: dict[str, Any] = {
    "total_requests": 0,
    "total_errors": 0,
    "status_codes": Counter(),
    "endpoints": Counter(),
    "total_response_time_ms": 0.0,
    "max_response_time_ms": 0.0,
}

METRICS_LOCK = Lock()


def record_request(method, path, status_code, duration_ms):
    with METRICS_LOCK:
        METRICS["total_requests"] += 1

        if status_code >= 400:
            METRICS["total_errors"] += 1

        METRICS["status_codes"][str(status_code)] += 1
        METRICS["endpoints"][f"{method} {path}"] += 1

        METRICS["total_response_time_ms"] += duration_ms
        METRICS["max_response_time_ms"] = max(
            METRICS["max_response_time_ms"],
            duration_ms,
        )


def get_metrics():
    with METRICS_LOCK:
        total = METRICS["total_requests"]

        average = (
            METRICS["total_response_time_ms"] / total
            if total else 0.0
        )

        return {
            "total_requests": total,
            "total_errors": METRICS["total_errors"],
            "status_codes": dict(METRICS["status_codes"]),
            "endpoints": dict(METRICS["endpoints"]),
            "average_response_time_ms": round(average, 3),
            "max_response_time_ms": round(
                METRICS["max_response_time_ms"], 3
            ),
        }


# --------------------------------------------------
# Request and response models
# --------------------------------------------------

class OrderFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str = Field(min_length=1, max_length=80)
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(ge=0, le=1000000)
    distance_km: float | None = Field(default=None, ge=0, le=500)
    prep_time_min: float | None = Field(default=None, ge=0, le=1000)
    rider_load: float | None = Field(default=None, ge=0, le=100)
    weather: str | None = Field(default=None, max_length=50)
    payment_mode: str = Field(min_length=1, max_length=40)
    promo_used: bool
    order_ts: datetime


class SupportQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str


# --------------------------------------------------
# Feature engineering
# --------------------------------------------------

def build_feature_frame(
    request: OrderFeatures,
    features: list[str],
) -> pd.DataFrame:

    timestamp = pd.Timestamp(request.order_ts)

    city = request.city.strip().title()

    if city == "Bangalore":
        city = "Bengaluru"

    weather = (
        request.weather.strip().lower()
        if request.weather else None
    )

    row = {
        "city": city,
        "items": request.items,
        "order_value_inr": request.order_value_inr,
        "distance_km": request.distance_km,
        "prep_time_min": request.prep_time_min,
        "rider_load": request.rider_load,
        "weather": weather,
        "payment_mode": request.payment_mode.strip(),
        "promo_used": int(request.promo_used),
        "order_hour": timestamp.hour,
        "order_dayofweek": timestamp.dayofweek,
        "order_month": timestamp.month,
        "is_weekend": float(timestamp.dayofweek >= 5),
        "is_peak_hour": float(
            timestamp.hour in [12, 13, 19, 20, 21]
        ),
    }

    frame = pd.DataFrame([row])

    missing = [
        feature for feature in features
        if feature not in frame.columns
    ]

    if missing:
        raise RuntimeError(
            f"API feature builder is missing model features: {missing}"
        )

    return frame[features]


# --------------------------------------------------
# Application lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    for path in (
        ETA_MODEL_PATH,
        CANCEL_MODEL_PATH,
        HELP_CENTER_PATH,
    ):
        if not path.exists():
            raise RuntimeError(
                f"Required application file not found: {path}"
            )

    eta_artifact = joblib.load(ETA_MODEL_PATH)
    cancel_artifact = joblib.load(CANCEL_MODEL_PATH)

    documents = json.loads(
        HELP_CENTER_PATH.read_text(encoding="utf-8")
    )

    if len(documents) != 18:
        raise RuntimeError(
            f"Expected 18 help-center documents; found {len(documents)}"
        )

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    document_vectors = embedding_model.encode(
        [doc["text"] for doc in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    STATE.update({
        "eta": eta_artifact,
        "cancellation": cancel_artifact,
        "documents": documents,
        "embedding_model": embedding_model,
        "document_vectors": document_vectors,
    })

    logger.info("Application startup completed")

    yield

    STATE.clear()
    logger.info("Application shutdown completed")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Zomato Order Intelligence API",
    description=(
        "Delivery-time prediction, cancellation-risk scoring, "
        "and policy-grounded customer support."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# Request logging middleware
# --------------------------------------------------

@app.middleware("http")
async def observability_middleware(request: Request, call_next):

    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    request.state.request_id = request_id

    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code

    except Exception:
        logger.exception(
            "Unhandled request exception",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
            },
        )
        raise

    finally:
        duration_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_request(
            request.method,
            request.url.path,
            status_code,
            duration_ms,
        )

        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": round(duration_ms, 3),
            },
        )

    response.headers["X-Request-ID"] = request_id
    return response


# --------------------------------------------------
# API endpoints
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Zomato Order Intelligence API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    loaded = all(
        key in STATE
        for key in (
            "eta",
            "cancellation",
            "documents",
            "embedding_model",
        )
    )

    return {
        "status": "ok" if loaded else "not_ready",
        "models_loaded": loaded,
        "support_documents": len(
            STATE.get("documents", [])
        ),
    }


@app.get("/info")
def info():

    if "eta" not in STATE or "cancellation" not in STATE:
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded",
        )

    eta = STATE["eta"]
    cancellation = STATE["cancellation"]

    return {
        "api": "Zomato Order Intelligence API",
        "version": app.version,
        "eta_model": {
            "algorithm": type(eta["model"]).__name__,
            "selected_by": eta.get("selected_by_validation"),
            "target": eta.get("target"),
            "features": eta["features"],
            "test_metrics": eta.get("test_metrics", {}),
        },
        "cancellation_model": {
            "algorithm": type(cancellation["model"]).__name__,
            "model_name": cancellation.get("model_name"),
            "decision_threshold": float(
                cancellation["threshold"]
            ),
            "features": cancellation["features"],
        },
        "support": {
            "documents": len(STATE["documents"]),
            "embedding_model": EMBEDDING_MODEL_NAME,
            "similarity_threshold": SUPPORT_SIMILARITY_THRESHOLD,
            "answer_method": "extractive policy-grounded response",
        },
    }


@app.get("/metrics")
def metrics():
    return get_metrics()


@app.post("/predict/eta")
def predict_eta(request: OrderFeatures):

    if "eta" not in STATE:
        raise HTTPException(
            status_code=503,
            detail="ETA model is not loaded",
        )

    artifact = STATE["eta"]

    frame = build_feature_frame(
        request,
        artifact["features"],
    )

    transformed = artifact["preprocessor"].transform(frame)

    prediction = float(
        artifact["model"].predict(transformed)[0]
    )

    if not np.isfinite(prediction):
        raise HTTPException(
            status_code=500,
            detail="ETA model returned an invalid prediction",
        )

    return {
        "predicted_delivery_time_min": round(
            max(0.0, prediction), 2
        ),
        "unit": "minutes",
        "model": type(artifact["model"]).__name__,
    }


@app.post("/predict/cancel-risk")
def predict_cancellation_risk(request: OrderFeatures):

    if "cancellation" not in STATE:
        raise HTTPException(
            status_code=503,
            detail="Cancellation model is not loaded",
        )

    artifact = STATE["cancellation"]

    frame = build_feature_frame(
        request,
        artifact["features"],
    )

    transformed = artifact["preprocessor"].transform(frame)

    probability = float(
        artifact["model"].predict_proba(transformed)[0, 1]
    )

    if not np.isfinite(probability):
        raise HTTPException(
            status_code=500,
            detail="Cancellation model returned an invalid probability",
        )

    threshold = float(artifact["threshold"])
    prediction = int(probability >= threshold)

    return {
        "cancellation_probability": round(probability, 4),
        "cancellation_probability_percent": round(
            probability * 100, 2
        ),
        "decision_threshold": threshold,
        "predicted_cancellation": bool(prediction),
        "risk_label": (
            "high" if prediction else "below_threshold"
        ),
        "model": artifact.get(
            "model_name",
            type(artifact["model"]).__name__,
        ),
        "note": (
            "This is a model estimate, not a guarantee "
            "that an order will be cancelled."
        ),
    }


@app.post("/support/ask")
def ask_support(request: SupportQuestion):

    if "embedding_model" not in STATE:
        raise HTTPException(
            status_code=503,
            detail="Support assistant is not loaded",
        )

    input_check = inspect_input(request.question)

    if not input_check.allowed:
        raise HTTPException(
            status_code=400,
            detail={
                "reason": input_check.reason,
                "message": (
                    "The support question was rejected "
                    "by the input safety check."
                ),
            },
        )

    safe_question = input_check.sanitized_text

    query_vector = STATE["embedding_model"].encode(
        [safe_question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    similarities = STATE["document_vectors"] @ query_vector

    best_index = int(np.argmax(similarities))
    similarity = float(similarities[best_index])

    if similarity >= SUPPORT_SIMILARITY_THRESHOLD:

        document = STATE["documents"][best_index]

        answer = document["text"]
        source_doc_ids = [document["doc_id"]]
        abstained = False
        source_doc_id = document["doc_id"]

    else:
        answer = FALLBACK_ANSWER
        source_doc_ids = []
        abstained = True
        source_doc_id = None

    output_check = validate_output(
        answer=answer,
        source_doc_ids=source_doc_ids,
        documents=STATE["documents"],
        is_abstention=abstained,
    )

    if not output_check.allowed:
        raise HTTPException(
            status_code=500,
            detail={
                "reason": output_check.reason,
                "message": (
                    "The response did not pass "
                    "the output safety check."
                ),
            },
        )

    return {
        "answer": output_check.sanitized_text,
        "status": "abstained" if abstained else "answered",
        "source_doc_id": source_doc_id,
        "similarity": round(similarity, 4),
        "similarity_threshold": SUPPORT_SIMILARITY_THRESHOLD,
        "input_personal_data_detected": (
            input_check.contains_personal_data
        ),
        "output_personal_data_detected": (
            output_check.contains_personal_data
        ),
        "grounded": output_check.grounded,
        "output_guardrail": output_check.reason,
    }
