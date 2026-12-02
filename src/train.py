"""Стадия train: обучение пайплайна, сохранение артефактов и логирование в MLflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, resolve
from src.features import build_preprocessor
from src.logging_setup import setup_logging

log = setup_logging()


def build_model(params: dict[str, Any]):
    """Создаёт классификатор по имени и гиперпараметрам из params.yaml."""
    seed = params["seed"]
    train_cfg = params["train"]
    name = train_cfg["model"]
    cfg = dict(train_cfg.get(name, {}))

    if name == "logreg":
        return LogisticRegression(random_state=seed, **cfg)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **cfg)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **cfg)
    raise ValueError(f"Неизвестная модель: {name}")


def build_pipeline(params: dict[str, Any]) -> Pipeline:
    """Собирает единый sklearn Pipeline: препроцессор + классификатор."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )


def git_sha() -> str:
    """Короткий хеш текущего коммита. В копии без .git обучение не падает."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def data_md5(path: str = "data/raw/churn.csv") -> str:
    """Возвращает MD5-хеш сырого датасета из dvc.lock или напрямую по файлу."""
    lock_path = resolve("dvc.lock")
    if lock_path.exists():
        try:
            lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
            for out in lock.get("stages", {}).get("generate", {}).get("outs", []):
                if out.get("path") == path and out.get("md5"):
                    return str(out["md5"])
        except Exception:
            pass
    raw_file = resolve(path)
    if raw_file.exists():
        return hashlib.md5(raw_file.read_bytes()).hexdigest()
    return "unknown"


def compute_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Вычисляет roc_auc, pr_auc и f1 при заданном пороге."""
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 6),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 6),
        "f1": round(float(f1_score(y_true, preds)), 6),
    }


def log_to_mlflow(
    params: dict[str, Any],
    pipe: Pipeline,
    metrics: dict[str, float],
    input_example: pd.DataFrame,
    y_val: pd.Series,
    val_proba: np.ndarray,
    register: bool = True,
) -> str:
    """Логирует параметры, метрики, графики, теги и модель в MLflow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

    cfg = params["mlflow"]
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or cfg["tracking_uri"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["experiment_name"])

    name = params["train"]["model"]
    threshold = float(params["evaluate"]["threshold"])
    val_preds = (val_proba >= threshold).astype(int)

    roc_path = resolve("reports/roc_curve.png")
    cm_path = resolve("reports/confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_val, val_proba, ax=ax)
    ax.set_title(f"ROC curve ({name})")
    fig.savefig(roc_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_val, val_preds, ax=ax)
    ax.set_title(f"Confusion Matrix (thr={threshold})")
    fig.savefig(cm_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    with mlflow.start_run() as run:
        mlflow.log_params({"model": name, "seed": params["seed"], "threshold": threshold})
        mlflow.log_params({f"{name}.{k}": v for k, v in params["train"].get(name, {}).items()})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("git_sha", git_sha())
        mlflow.set_tag("data_md5", data_md5(params["data"]["raw_path"]))
        mlflow.log_artifact(str(resolve("params.yaml")))
        mlflow.log_artifact(str(roc_path))
        mlflow.log_artifact(str(cm_path))
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=cfg["registered_model_name"] if register else None,
        )
        return str(run.info.run_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучить модель предсказания оттока")
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="обучить без логирования в MLflow",
    )
    args = parser.parse_args()

    params = load_params()
    np.random.seed(params["seed"])

    processed_dir = resolve(params["data"]["processed_dir"])
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    cols = feature_columns(params)
    pipe = build_pipeline(params)
    pipe.fit(train_df[cols], train_df[TARGET])

    val_proba = pipe.predict_proba(val_df[cols])[:, 1]
    threshold = float(params["evaluate"]["threshold"])
    metrics = compute_metrics(val_df[TARGET], val_proba, threshold)

    model_path = resolve("models/model.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    metrics_path = resolve("reports/train_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    meta = {
        "model_name": params["train"]["model"],
        "model_params": params["train"].get(params["train"]["model"], {}),
        "git_sha": git_sha(),
        "data_md5": data_md5(params["data"]["raw_path"]),
        "python_version": platform.python_version(),
        "features": cols,
        "val_metrics": metrics,
    }
    meta_path = resolve("models/model_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if params.get("mlflow", {}).get("enabled", False) and not args.no_mlflow:
        run_id = log_to_mlflow(
            params=params,
            pipe=pipe,
            metrics=metrics,
            input_example=train_df[cols].head(5),
            y_val=val_df[TARGET],
            val_proba=val_proba,
        )
        log.info("прогон залогирован в MLflow: run_id=%s", run_id)

    log.info(
        "model=%s val roc_auc=%.4f pr_auc=%.4f f1=%.4f -> %s",
        params["train"]["model"],
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
        model_path,
    )


if __name__ == "__main__":
    main()
