"""Стадия train: обучение пайплайна (препроцессор + модель) и сохранение артефактов."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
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


def file_md5(path: Path) -> str:
    """MD5-хеш файла, совпадающий с хешем DVC."""
    if not path.exists():
        return "unknown"
    return hashlib.md5(path.read_bytes()).hexdigest()


def compute_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Вычисляет roc_auc, pr_auc и f1 при заданном пороге."""
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 6),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 6),
        "f1": round(float(f1_score(y_true, preds)), 6),
    }


def main() -> None:
    params = load_params()
    np.random.seed(params["seed"])

    processed_dir = resolve(params["data"]["processed_dir"])
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    cols = feature_columns(params)
    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )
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
        "data_md5": file_md5(resolve(params["data"]["raw_path"])),
        "python_version": platform.python_version(),
        "features": cols,
        "val_metrics": metrics,
    }
    meta_path = resolve("models/model_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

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
