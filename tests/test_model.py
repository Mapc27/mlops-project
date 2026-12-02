"""Поведенческие, метаморфные и производительностные тесты модели."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import TARGET
from src.data.generate import generate
from src.data.prepare import clean
from src.train import build_pipeline


def test_more_support_calls_increase_churn_risk(trained_pipeline, raw_df, cols):
    """Направленный тест: больше обращений в поддержку -> выше риск оттока."""
    base = clean(raw_df)[cols].head(200).copy()
    calm, angry = base.copy(), base.copy()
    calm.loc[:, "num_support_calls"] = 0
    angry.loc[:, "num_support_calls"] = 8

    assert (
        trained_pipeline.predict_proba(angry)[:, 1].mean() > trained_pipeline.predict_proba(calm)[:, 1].mean()
    )


def test_longer_contract_decreases_churn_risk(trained_pipeline, raw_df, cols):
    """Направленный тест: двухлетний контракт снижает риск оттока относительно помесячного."""
    base = clean(raw_df)[cols].head(200).copy()
    monthly, two_year = base.copy(), base.copy()
    monthly.loc[:, "contract_type"] = "month-to-month"
    two_year.loc[:, "contract_type"] = "two_year"

    assert (
        trained_pipeline.predict_proba(two_year)[:, 1].mean()
        < trained_pipeline.predict_proba(monthly)[:, 1].mean()
    )


def test_tech_support_decreases_churn_risk(trained_pipeline, raw_df, cols):
    """Собственный поведенческий тест: наличие техподдержки снижает риск оттока.

    Ловит поломки вида инверсии бинарного признака has_tech_support, сдвига таргета
    или потери passthrough-колонок в ColumnTransformer.
    """
    base = clean(raw_df)[cols].head(200).copy()
    without_support, with_support = base.copy(), base.copy()
    without_support.loc[:, "has_tech_support"] = 0
    with_support.loc[:, "has_tech_support"] = 1

    assert (
        trained_pipeline.predict_proba(with_support)[:, 1].mean()
        < trained_pipeline.predict_proba(without_support)[:, 1].mean()
    )


def test_probabilities_are_valid(trained_pipeline, raw_df, cols):
    """Вероятности лежат в [0, 1] и не вырождены в константу."""
    proba = trained_pipeline.predict_proba(clean(raw_df).tail(400)[cols])[:, 1]
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert proba.std() > 0.01, "модель выдаёт почти константу"


def test_prediction_is_row_independent(trained_pipeline, raw_df, cols):
    """Предсказание для строки не зависит от соседей в батче."""
    x_data = clean(raw_df).tail(400)[cols]
    single = trained_pipeline.predict_proba(x_data.head(1))[:, 1][0]
    batched = trained_pipeline.predict_proba(x_data.head(50))[:, 1][0]
    assert abs(single - batched) < 1e-9


def test_model_passes_quality_threshold(trained_pipeline, cols):
    """Модель держит ROC-AUC > 0.70 на независимой проверочной выборке."""
    holdout = clean(generate(n=1000, seed=99))
    proba = trained_pipeline.predict_proba(holdout[cols])[:, 1]
    auc = float(roc_auc_score(holdout[TARGET], proba))
    assert auc > 0.70, f"ROC-AUC слишком низкий: {auc:.4f}"


def test_duplicate_row_does_not_change_prediction(trained_pipeline, raw_df, cols):
    """Метаморфный тест 1: дублирование строки даёт идентичные вероятности."""
    row = clean(raw_df)[cols].head(1)
    doubled = pd.concat([row, row], ignore_index=True)
    proba = trained_pipeline.predict_proba(doubled)[:, 1]
    assert abs(proba[0] - proba[1]) < 1e-12


def test_extra_unused_column_does_not_change_prediction(trained_pipeline, raw_df, cols):
    """Метаморфный тест 2: добавление посторонней колонки не влияет на ответ (remainder='drop')."""
    sample = clean(raw_df)[cols].head(20).copy()
    with_extra = sample.copy()
    with_extra["promo_banner_id"] = "SPRING_2026"
    np.testing.assert_allclose(
        trained_pipeline.predict_proba(sample)[:, 1],
        trained_pipeline.predict_proba(with_extra)[:, 1],
        atol=1e-12,
    )


@pytest.mark.slow
def test_training_is_deterministic(params, raw_df, cols):
    """Повторное обучение на тех же данных даёт идентичные предсказания."""
    df = clean(raw_df)
    pipe_a = build_pipeline(params).fit(df[cols], df[TARGET])
    pipe_b = build_pipeline(params).fit(df[cols], df[TARGET])
    np.testing.assert_allclose(
        pipe_a.predict_proba(df[cols].head(50))[:, 1],
        pipe_b.predict_proba(df[cols].head(50))[:, 1],
        atol=1e-12,
    )


@pytest.mark.slow
def test_batch_inference_is_fast_enough(trained_pipeline, raw_df, cols):
    """Инференс батча из 1000 клиентов укладывается в 1.0 секунду."""
    batch = clean(raw_df)[cols].sample(1000, replace=True, random_state=0)
    start = time.perf_counter()
    trained_pipeline.predict_proba(batch)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"инференс 1000 строк занял {elapsed:.2f} с"
