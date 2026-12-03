"""Стадия evaluate: оценка модели на test.csv, ROC-кривая, сегменты и порог качества."""

from __future__ import annotations

import json
import sys
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def evaluate_segments(
    df: pd.DataFrame,
    proba,
    min_segment_size: int = 200,
) -> list[dict[str, Any]]:
    """Считает ROC-AUC по сегментам contract_type, internet_service и tenure_bin."""
    work = df.copy()
    work["_proba"] = proba
    work["tenure_bin"] = pd.cut(
        work["tenure_months"],
        bins=[0, 12, 36, 200],
        labels=["0-12m", "13-36m", "37m+"],
        include_lowest=True,
    )

    overall_auc = float(roc_auc_score(work[TARGET], work["_proba"]))
    rows: list[dict[str, Any]] = []
    for col in ("contract_type", "internet_service", "tenure_bin"):
        for seg, group in work.groupby(col, observed=False):
            if group[TARGET].nunique() < 2:
                continue
            seg_auc = float(roc_auc_score(group[TARGET], group["_proba"]))
            rows.append(
                {
                    "slice": col,
                    "segment": str(seg),
                    "size": int(len(group)),
                    "roc_auc": round(seg_auc, 4),
                    "delta_from_overall": round(seg_auc - overall_auc, 4),
                    "eligible_for_gate": len(group) >= min_segment_size,
                }
            )
    return rows


def main() -> None:
    params = load_params()
    eval_cfg = params["evaluate"]
    threshold = float(eval_cfg["threshold"])
    gate = float(eval_cfg["min_roc_auc"])
    seg_gate = float(eval_cfg.get("min_roc_auc_segment", 0.0))

    model_path = resolve("models/model.joblib")
    pipe = joblib.load(model_path)

    test_df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    cols = feature_columns(params)
    y_test = test_df[TARGET]
    proba = pipe.predict_proba(test_df[cols])[:, 1]
    preds = (proba >= threshold).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 6),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 6),
        "f1": round(float(f1_score(y_test, preds)), 6),
    }

    payload = {
        "model": params["train"]["model"],
        "threshold": threshold,
        "min_roc_auc": gate,
        "metrics": metrics,
    }
    eval_path = resolve("reports/eval_metrics.json")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ROC-кривая для dvc plots show (занятие 5)
    fpr, tpr, _ = roc_curve(y_test, proba)
    step = max(1, len(fpr) // 200)
    points = [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step])]
    resolve("reports/roc.json").write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8")

    log.info(
        "test roc_auc=%.4f pr_auc=%.4f f1=%.4f (gate=%.4f)",
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
        gate,
    )

    if metrics["roc_auc"] < gate:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
        sys.exit(1)

    if seg_gate > 0.0:
        segments = evaluate_segments(test_df, proba)
        for seg in segments:
            if seg["eligible_for_gate"] and seg["roc_auc"] < seg_gate:
                log.error(
                    "Сегмент %s=%s (n=%d): ROC-AUC %.4f ниже порога %.4f",
                    seg["slice"],
                    seg["segment"],
                    seg["size"],
                    seg["roc_auc"],
                    seg_gate,
                )
                sys.exit(1)


if __name__ == "__main__":
    main()
