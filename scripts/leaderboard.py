"""Сбор таблицы лидеров (топ-5 прогонов) из MLflow в reports/LEADERBOARD.md."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
from mlflow import MlflowClient

from src.config import load_params, resolve


def main() -> None:
    params = load_params()
    cfg = params["mlflow"]
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or cfg["tracking_uri"]
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    champion_run_id: str | None = None
    try:
        mv = client.get_model_version_by_alias(cfg["registered_model_name"], "champion")
        champion_run_id = mv.run_id
    except Exception:
        pass

    runs = mlflow.search_runs(
        experiment_names=[cfg["experiment_name"]],
        order_by=["metrics.roc_auc DESC"],
        max_results=5,
    )

    lines = [
        "# Таблица лидеров MLflow (Top-5)",
        "",
        "| Статус | Модель | Ключевые параметры | ROC-AUC | PR-AUC | `git_sha` | Дата (UTC) |",
        "|---|---|---|---|---|---|---|",
    ]

    for _, row in runs.iterrows():
        run_id = str(row["run_id"])
        status = "🏆 `@champion`" if run_id == champion_run_id else "—"
        model_name = str(row.get("params.model", "—"))
        param_items = [
            f"{k.removeprefix(f'params.{model_name}.')}={v}"
            for k, v in row.items()
            if k.startswith(f"params.{model_name}.") and str(v) not in ("None", "nan", "")
        ]
        param_str = ", ".join(sorted(param_items)) or "—"
        roc_auc = float(row.get("metrics.roc_auc", 0.0))
        pr_auc = float(row.get("metrics.pr_auc", 0.0))
        sha = row.get("tags.git_sha")
        sha_str = f"`{sha}`" if sha and str(sha) not in ("None", "nan", "") else "—"
        start_time = row.get("start_time")
        if hasattr(start_time, "to_pydatetime"):
            dt_str = start_time.to_pydatetime().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
        else:
            dt_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")

        lines.append(
            f"| {status} | `{model_name}` | `{param_str}` | {roc_auc:.4f} | {pr_auc:.4f} | {sha_str} | {dt_str} |"
        )

    out_path = resolve("reports/LEADERBOARD.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Сохранено: {out_path} ({len(runs)} прогонов)")


if __name__ == "__main__":
    main()
