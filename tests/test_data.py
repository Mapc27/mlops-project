"""Тесты данных: схема, диапазоны, детерминизм, отсутствие утечки и дубликатов."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import clean


def test_schema_is_complete(raw_df, params):
    """Все признаки из params.yaml и целевая переменная присутствуют в датасете."""
    missing = set(feature_columns(params) + [TARGET]) - set(raw_df.columns)
    assert not missing, f"в датасете нет колонок: {missing}"


def test_target_is_not_degenerate(raw_df):
    """Доля положительного класса не вырождена (защита от 'все нули' / 'все единицы')."""
    rate = float(raw_df[TARGET].mean())
    assert 0.05 < rate < 0.60, f"подозрительный churn rate: {rate:.3f}"


def test_generation_is_reproducible():
    """Одинаковый seed даёт побитово идентичный DataFrame."""
    a = generate(n=500, seed=123)
    b = generate(n=500, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_value_ranges_are_valid(raw_df):
    """Числовые признаки лежат в предметных границах."""
    assert raw_df["tenure_months"].between(1, 72).all()
    assert raw_df["monthly_charges"].between(15.0, 180.0).all()
    assert (raw_df["num_support_calls"] >= 0).all()


def test_clean_removes_missing_total_charges(raw_df):
    """clean() заполняет пропуски в total_charges без удаления строк."""
    assert raw_df["total_charges"].isna().any()
    cleaned = clean(raw_df)
    assert len(cleaned) == len(raw_df)
    assert not cleaned["total_charges"].isna().any()


def test_no_duplicate_customer_ids(raw_df):
    """Идентификаторы клиентов уникальны."""
    assert not raw_df["customer_id"].duplicated().any()


def test_target_and_id_not_in_features(params):
    """Целевая переменная и идентификатор клиента не попадают в список признаков."""
    cols = set(feature_columns(params))
    assert TARGET not in cols
    assert "customer_id" not in cols


def test_split_is_deterministic(raw_df, params):
    """Стратифицированное разбиение с фиксированным seed воспроизводимо."""
    df = clean(raw_df)
    seed = params["seed"]
    tr1, te1 = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])
    tr2, te2 = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(te1, te2)
