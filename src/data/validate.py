"""Стадия validate: автоматическая проверка качества подготовленных данных."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

import pandas as pd

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()

CheckFn = Callable[[pd.DataFrame, dict[str, Any]], bool]

CHECKS: dict[str, CheckFn] = {
    "min_rows": lambda df, p: len(df) >= int(p["min_rows"]),
    "max_missing_share": lambda df, p: float(df.isna().mean().max()) <= float(p["max_missing_share"]),
    "target_rate": lambda df, p: (
        float(p["target_rate"][0]) < float(df[TARGET].mean()) < float(p["target_rate"][1])
    ),
    "no_duplicate_customers": lambda df, _p: not bool(df["customer_id"].duplicated().any()),
    "tenure_range": lambda df, p: bool(
        df["tenure_months"].between(int(p.get("min_tenure", 0)), int(p.get("max_tenure", 200))).all()
    ),
}


def validate_dataframe(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Прогоняет все проверки и возвращает структурированный отчёт."""
    results: dict[str, bool] = {}
    passed: list[str] = []
    failed: list[str] = []

    for name, fn in CHECKS.items():
        ok = bool(fn(df, cfg))
        results[name] = ok
        if ok:
            passed.append(name)
            log.info("validate [OK] %s", name)
        else:
            failed.append(name)
            log.error("validate [FAIL] %s", name)

    return {
        "rows": int(len(df)),
        "churn_rate": round(float(df[TARGET].mean()), 6),
        "max_missing_share": round(float(df.isna().mean().max()), 6),
        "passed": passed,
        "failed": failed,
        "all_passed": len(failed) == 0,
        "checks": results,
    }


def main() -> None:
    params = load_params()
    train_path = resolve(params["data"]["processed_dir"]) / "train.csv"
    df = pd.read_csv(train_path)

    report = validate_dataframe(df, params["validate"])
    out_path = resolve("reports/validation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not report["all_passed"]:
        log.error("Валидация данных провалена: %s", report["failed"])
        sys.exit(1)

    log.info("Валидация данных успешно пройдена (%d проверок)", len(report["passed"]))


if __name__ == "__main__":
    main()
