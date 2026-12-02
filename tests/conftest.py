"""Общие фикстуры pytest: тесты не зависят от заранее запущенного пайплайна."""

from __future__ import annotations

import pytest

from src.config import TARGET, feature_columns, load_params
from src.data.generate import generate
from src.data.prepare import clean
from src.train import build_pipeline


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture(scope="session")
def cols(params):
    return feature_columns(params)


@pytest.fixture(scope="session")
def raw_df():
    return generate(n=2000, seed=7)


@pytest.fixture(scope="session")
def trained_pipeline(params, raw_df, cols):
    """Обучаем пайплайн один раз на сессию ради скорости прогона тестов."""
    df = clean(raw_df)
    pipe = build_pipeline(params)
    pipe.fit(df[cols], df[TARGET])
    return pipe
