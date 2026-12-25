"""Инференс-сервис предсказания оттока на FastAPI с метриками Prometheus и canary-маршрутизацией."""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.config import feature_columns, load_params
from src.logging_setup import setup_logging
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Customer,
    Explanation,
    FeatureContribution,
    HealthResponse,
    Prediction,
    ReloadResponse,
)

log = setup_logging()

REQUESTS = Counter(
    "prediction_requests_total",
    "Число запросов предсказания",
    ["endpoint", "status"],
)
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса",
    ["endpoint", "variant"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.5),
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение предсказанных вероятностей",
    ["variant"],
    buckets=[i / 10 for i in range(11)],
)
MODEL_LOADED = Gauge("model_loaded", "1 — модель загружена, 0 — нет")
BASELINE_MEDIAN_PROBA = Gauge(
    "prediction_baseline_median_probability",
    "Эталонная медиана предсказанной вероятности оттока из params.yaml",
)
PROBA_SHIFT_THRESHOLD = Gauge(
    "prediction_probability_shift_threshold",
    "Допустимое отклонение медианы вероятности от эталона из params.yaml",
)


def sync_monitoring_gauges() -> None:
    """Синхронизирует эталонные пороги мониторинга из params.yaml в метрики Prometheus."""
    mon_cfg = load_params().get("monitoring", {})
    BASELINE_MEDIAN_PROBA.set(float(mon_cfg.get("baseline_median_probability", 0.16)))
    PROBA_SHIFT_THRESHOLD.set(float(mon_cfg.get("probability_shift_threshold", 0.15)))


def get_canary_share() -> float:
    raw = os.getenv("CANARY_SHARE", "0")
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.0


def pick_model(customer_key: str) -> tuple[Any, str, str]:
    """Детерминированно выбирает champion или canary по хешу клиента."""
    canary_share = get_canary_share()
    if canary_share > 0.0 and holder.challenger_model is not None:
        bucket = int(hashlib.md5(customer_key.encode("utf-8")).hexdigest(), 16) % 100
        if bucket < canary_share * 100:
            return (
                holder.challenger_model,
                holder.challenger_version or "challenger",
                "canary",
            )
    return holder.model, holder.version, "champion"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    sync_monitoring_gauges()
    try:
        if not holder.loaded:
            holder.load()
        MODEL_LOADED.set(1 if holder.loaded else 0)
    except Exception as exc:
        MODEL_LOADED.set(0)
        log.error("не удалось загрузить модель на старте: %s", exc)
    yield


app = FastAPI(
    title="Churn Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def access_log_and_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    log.info(
        "request_id=%s %s %s -> %s за %.1f мс",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Жив ли процесс и загружена ли модель."""
    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
        canary_share=get_canary_share(),
    )


@app.get("/ready", response_model=HealthResponse, tags=["service"])
def ready() -> HealthResponse:
    """Готовность принимать трафик: 503 если модель не загружена."""
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return health()


@app.post("/reload", response_model=ReloadResponse, tags=["service"])
def reload_model() -> ReloadResponse:
    """Перезагружает модель из Registry/диска без рестарта процесса."""
    try:
        sync_monitoring_gauges()
        holder.load()
        MODEL_LOADED.set(1 if holder.loaded else 0)
        return ReloadResponse(
            status="reloaded",
            model_loaded=holder.loaded,
            model_version=holder.version,
        )
    except Exception as exc:
        MODEL_LOADED.set(0)
        log.error("ошибка перезагрузки модели: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ошибка перезагрузки модели: {exc}") from exc


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:
    start = time.perf_counter()
    variant = "champion"
    try:
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        cols = feature_columns(params)

        payload = customer.model_dump()
        key = payload.get("customer_id") or f"{payload['tenure_months']}:{payload['monthly_charges']}"
        model, version, variant = pick_model(str(key))

        df = pd.DataFrame([payload])[cols]
        proba = float(model.predict_proba(df)[0, 1])

        PROBA.labels(variant=variant).observe(proba)
        REQUESTS.labels(endpoint="predict", status="ok").inc()
        return Prediction(
            churn_probability=round(proba, 6),
            churn=int(proba >= threshold),
            threshold=threshold,
            model_version=version,
            model_variant=variant,
        )
    except HTTPException:
        REQUESTS.labels(endpoint="predict", status="error").inc()
        raise
    except Exception as exc:
        REQUESTS.labels(endpoint="predict", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        LATENCY.labels(endpoint="predict", variant=variant).observe(time.perf_counter() - start)


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(batch: BatchRequest) -> BatchPrediction:
    start = time.perf_counter()
    try:
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        params = load_params()
        threshold = float(params["evaluate"]["threshold"])
        cols = feature_columns(params)

        rows = [item.model_dump() for item in batch.items]
        df = pd.DataFrame(rows)[cols]
        probas = holder.model.predict_proba(df)[:, 1]

        predictions: list[Prediction] = []
        for p in probas:
            val = float(p)
            PROBA.labels(variant="champion").observe(val)
            predictions.append(
                Prediction(
                    churn_probability=round(val, 6),
                    churn=int(val >= threshold),
                    threshold=threshold,
                    model_version=holder.version,
                    model_variant="champion",
                )
            )
        REQUESTS.labels(endpoint="predict_batch", status="ok").inc()
        return BatchPrediction(predictions=predictions, count=len(predictions))
    except HTTPException:
        REQUESTS.labels(endpoint="predict_batch", status="error").inc()
        raise
    except Exception as exc:
        REQUESTS.labels(endpoint="predict_batch", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        LATENCY.labels(endpoint="predict_batch", variant="champion").observe(time.perf_counter() - start)


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    """Возвращает топ-5 признаков с наибольшим вкладом в предсказание."""
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    cols = feature_columns(params)
    df = pd.DataFrame([customer.model_dump()])[cols]

    proba = float(holder.model.predict_proba(df)[0, 1])
    preprocess = holder.model.named_steps["preprocess"]
    estimator = holder.model.named_steps["model"]
    x_trans = preprocess.transform(df)
    if hasattr(x_trans, "toarray"):
        x_trans = x_trans.toarray()
    x_vec = np.asarray(x_trans)[0]
    feature_names = list(preprocess.get_feature_names_out())

    if hasattr(estimator, "coef_"):
        weights = np.asarray(estimator.coef_).ravel()
        contribs = weights * x_vec
        method = "linear_contribution"
    elif hasattr(estimator, "feature_importances_"):
        contribs = np.asarray(estimator.feature_importances_).ravel()
        method = "global_importance"
    else:
        raise HTTPException(status_code=501, detail="Объяснение для данного типа модели не поддерживается")

    ranked = sorted(
        zip(feature_names, contribs),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )[:5]

    return Explanation(
        churn_probability=round(proba, 6),
        churn=int(proba >= threshold),
        threshold=threshold,
        method=method,
        top_features=[
            FeatureContribution(feature=name, contribution=round(float(val), 6)) for name, val in ranked
        ],
        model_version=holder.version,
    )


@app.get("/metrics", tags=["monitoring"])
def metrics() -> Response:
    """Отдаёт метрики сервиса в формате Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
