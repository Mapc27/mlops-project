"""Тесты препроцессинга признаков."""

from __future__ import annotations

import numpy as np

from src.data.prepare import clean
from src.features import build_preprocessor


def test_unknown_category_does_not_crash(params, raw_df, cols):
    """Неизвестная категория на инференсе не роняет препроцессор."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    unseen = df.head(1).copy()
    unseen.loc[:, "contract_type"] = "lifetime"
    transformed = pre.transform(unseen)
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()


def test_column_order_does_not_matter(params, raw_df, cols):
    """Перестановка колонок во входном DataFrame не меняет результат трансформации."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    sample = df.head(10)
    shuffled = sample[list(reversed(cols))]
    np.testing.assert_allclose(pre.transform(sample), pre.transform(shuffled))


def test_single_row_transform_with_missing_total_charges(params, raw_df, cols):
    """Препроцессор корректно обрабатывает DataFrame из одной строки даже с NaN."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    one = df.head(1).copy()
    one.loc[:, "total_charges"] = np.nan
    transformed = pre.transform(one)
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()
