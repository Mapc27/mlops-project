"""Мониторинг дрейфа данных и таргета с помощью Evidently (HTML + JSON)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.prepare import clean
from src.logging_setup import setup_logging

log = setup_logging()


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]):
    """Строит Evidently Report по признакам и (если есть) целевой переменной."""
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    presets: list[Any] = [DataDriftPreset(drift_share=0.3)]
    if TARGET in reference.columns and TARGET in current.columns:
        presets.append(TargetDriftPreset())

    keep = [c for c in columns + [TARGET] if c in reference.columns and c in current.columns]
    report = Report(metrics=presets)
    report.run(reference_data=reference[keep], current_data=current[keep])
    return report


def summarize(report) -> dict[str, Any]:
    """Извлекает компактную JSON-сводку дрейфа для автоматического пайплайна."""
    payload = report.as_dict()
    result = payload["metrics"][0]["result"]
    by_column: dict[str, Any] = {}
    for metric in payload.get("metrics", []):
        metric_result = metric.get("result", {})
        if "drift_by_columns" in metric_result:
            by_column = metric_result["drift_by_columns"]
            break
    return {
        "dataset_drift": bool(result.get("dataset_drift", False)),
        "share_of_drifted_columns": round(float(result.get("share_of_drifted_columns", 0.0)), 4),
        "n_drifted_columns": int(result.get("number_of_drifted_columns", 0)),
        "drifted_columns": sorted(name for name, info in by_column.items() if info.get("drift_detected")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Построить отчёт о дрейфе данных (Evidently)")
    parser.add_argument("--reference", default="data/processed/train.csv", help="reference CSV")
    parser.add_argument("--current", required=True, help="current CSV")
    parser.add_argument("--html-out", default="reports/drift.html", help="куда сохранить HTML")
    parser.add_argument("--json-out", default="reports/drift.json", help="куда сохранить JSON")
    args = parser.parse_args()

    params = load_params()
    cols = feature_columns(params)

    ref_df = clean(pd.read_csv(resolve(args.reference)))
    cur_df = clean(pd.read_csv(resolve(args.current)))

    report = build_report(ref_df, cur_df, cols)
    html_path = Path(resolve(args.html_out))
    json_path = Path(resolve(args.json_out))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    report.save_html(str(html_path))
    summary = summarize(report)

    model_path = resolve("models/model.joblib")
    if model_path.exists() and TARGET in cur_df.columns and cur_df[TARGET].nunique() == 2:
        pipe = joblib.load(model_path)
        proba = pipe.predict_proba(cur_df[cols])[:, 1]
        summary["current_roc_auc"] = round(float(roc_auc_score(cur_df[TARGET], proba)), 6)

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(
        "drift=%s drifted_cols=%d (%s) -> %s",
        summary["dataset_drift"],
        summary["n_drifted_columns"],
        ", ".join(summary["drifted_columns"]),
        json_path,
    )


if __name__ == "__main__":
    main()
