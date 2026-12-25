"""Prefect-flow автопереобучения по дрейфу с проверками безопасности и канареечным этапом."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import joblib
import pandas as pd
from prefect import flow, get_run_logger, task
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.prepare import clean
from src.train import build_pipeline


@task(retries=2, retry_delay_seconds=30)
def collect_fresh_data(out: str = "data/raw/fresh.csv", drift: bool = True, n: int = 5000) -> str:
    """Генерирует свежую выгрузку (в проде — загрузка из DWH/S3)."""
    cmd = [sys.executable, "-m", "src.data.generate", "--out", out, "--n", str(n)]
    if drift:
        cmd.append("--drift")
    subprocess.run(cmd, check=True, cwd=resolve("."))
    return out


@task
def check_data_safety(
    csv_path: str,
    min_rows: int = 1000,
    max_missing_share: float = 0.05,
) -> bool:
    """Ограничение безопасности: не переобучаем на слишком малых или битых данных."""
    log = get_run_logger()
    df = pd.read_csv(resolve(csv_path))
    if len(df) < min_rows:
        log.warning("Слишком мало строк (%d < %d) — переобучение отменено", len(df), min_rows)
        return False
    missing_share = float(df.isna().mean().max())
    if missing_share > max_missing_share:
        log.warning("Доля пропусков %.3f > %.3f — переобучение отменено", missing_share, max_missing_share)
        return False
    return True


@task
def check_drift(current_csv: str) -> dict[str, Any]:
    """Запускает Evidently и возвращает JSON-сводку дрейфа."""
    subprocess.run(
        [sys.executable, "-m", "src.monitoring.drift", "--current", current_csv],
        check=True,
        cwd=resolve("."),
    )
    return json.loads(resolve("reports/drift.json").read_text(encoding="utf-8"))


@task
def retrain_and_compare(current_csv: str) -> tuple[dict[str, float], dict[str, float], Any]:
    """Обучает кандидата на свежих данных и сравнивает с текущим @champion на ОДНОМ тесте."""
    params = load_params()
    cols = feature_columns(params)
    threshold = float(params["evaluate"]["threshold"])
    seed = int(params["seed"])

    fresh_df = clean(pd.read_csv(resolve(current_csv)))
    train_fresh, test_fresh = train_test_split(
        fresh_df, test_size=0.2, random_state=seed, stratify=fresh_df[TARGET]
    )

    candidate = build_pipeline(params)
    candidate.fit(train_fresh[cols], train_fresh[TARGET])

    cand_proba = candidate.predict_proba(test_fresh[cols])[:, 1]
    new_metrics = {
        "roc_auc": round(float(roc_auc_score(test_fresh[TARGET], cand_proba)), 6),
        "pr_auc": round(float(average_precision_score(test_fresh[TARGET], cand_proba)), 6),
        "f1": round(float(f1_score(test_fresh[TARGET], (cand_proba >= threshold).astype(int))), 6),
    }

    model_path = resolve("models/model.joblib")
    if model_path.exists():
        current_model = joblib.load(model_path)
        old_proba = current_model.predict_proba(test_fresh[cols])[:, 1]
        old_metrics = {
            "roc_auc": round(float(roc_auc_score(test_fresh[TARGET], old_proba)), 6),
            "pr_auc": round(float(average_precision_score(test_fresh[TARGET], old_proba)), 6),
            "f1": round(float(f1_score(test_fresh[TARGET], (old_proba >= threshold).astype(int))), 6),
        }
    else:
        old_metrics = {"roc_auc": 0.0, "pr_auc": 0.0, "f1": 0.0}

    return old_metrics, new_metrics, candidate


@task
def run_canary_check(
    candidate: Any,
    current_csv: str,
    canary_share: float = 0.05,
    max_proba_shift: float = 0.15,
) -> bool:
    """Канареечная проверка кандидата на подвыборке свежего трафика перед полным промоутом."""
    log = get_run_logger()
    params = load_params()
    cols = feature_columns(params)
    seed = int(params["seed"])

    df = clean(pd.read_csv(resolve(current_csv)))
    sample_n = max(50, int(len(df) * canary_share))
    canary_df = df.sample(n=min(sample_n, len(df)), random_state=seed)
    cand_proba = candidate.predict_proba(canary_df[cols])[:, 1]

    if not pd.Series(cand_proba).between(0.0, 1.0).all():
        log.warning("Канареечная проверка не пройдена: некорректные вероятности")
        return False

    model_path = resolve("models/model.joblib")
    if model_path.exists():
        current_model = joblib.load(model_path)
        champ_proba = current_model.predict_proba(canary_df[cols])[:, 1]
        median_shift = abs(float(pd.Series(cand_proba).median() - pd.Series(champ_proba).median()))
        if median_shift > max_proba_shift:
            log.warning(
                "Канареечная проверка не пройдена: сдвиг медианы вероятностей %.4f > %.4f — откат",
                median_shift,
                max_proba_shift,
            )
            return False
    log.info("Канареечная проверка пройдена (n=%d, share=%.0f%%)", len(canary_df), canary_share * 100)
    return True


@task
def promote_and_reload(
    candidate: Any,
    metrics: dict[str, float],
    service_url: str,
    save_model: bool = True,
) -> None:
    """Фиксирует метрики нового чемпиона и (при наличии сервиса) инициирует /reload."""
    log = get_run_logger()
    if save_model:
        joblib.dump(candidate, resolve("models/model.joblib"))

    resolve("reports/production_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    try:
        resp = httpx.post(f"{service_url}/reload", timeout=10.0)
        resp.raise_for_status()
        log.info("Сервис успешно перезагрузил модель: %s", resp.json())
    except Exception as exc:
        log.warning("Сервис %s не ответил на /reload (%s) — модель обновлена локально", service_url, exc)


@task
def log_outcome(
    outcome: str,
    drift: dict[str, Any],
    old_metrics: dict[str, float] | None = None,
    new_metrics: dict[str, float] | None = None,
) -> None:
    """Записывает строку аудита в reports/retrain_log.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "outcome": outcome,
        "dataset_drift": drift.get("dataset_drift", False),
        "drifted_columns": drift.get("drifted_columns", []),
        "old_metrics": old_metrics,
        "new_metrics": new_metrics,
    }
    log_path = Path(resolve("reports/retrain_log.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@flow(name="churn-retrain")
def retrain_flow(
    service_url: str = "http://localhost:8000",
    min_gain: float = 0.005,
    drift_data: bool = True,
    n_samples: int = 5000,
    save_model: bool = True,
) -> str:
    """Сквозной цикл: сбор данных -> safety -> drift -> сравнение -> canary -> promote."""
    log = get_run_logger()

    fresh = collect_fresh_data(drift=drift_data, n=n_samples)
    if not check_data_safety(fresh):
        log_outcome("skipped", {"dataset_drift": False, "drifted_columns": []})
        return "skipped"

    drift = check_drift(fresh)
    if not drift["dataset_drift"]:
        log.info("Дрейф не обнаружен — переобучение не требуется")
        log_outcome("skipped", drift)
        return "skipped"

    log.info(
        "Обнаружен дрейф в %d признаках: %s",
        drift["n_drifted_columns"],
        drift["drifted_columns"],
    )
    old_metrics, new_metrics, candidate = retrain_and_compare(fresh)
    gain = new_metrics["roc_auc"] - old_metrics.get("roc_auc", 0.0)

    if gain < min_gain:
        log.warning(
            "Кандидат не лучше чемпиона (прирост ROC-AUC %+.4f < %.4f) — прод не трогаем",
            gain,
            min_gain,
        )
        log_outcome("rejected", drift, old_metrics, new_metrics)
        return "rejected"

    if not run_canary_check(candidate, fresh):
        log_outcome("rolled_back", drift, old_metrics, new_metrics)
        return "rolled_back"

    promote_and_reload(candidate, new_metrics, service_url, save_model=save_model)
    log.info("Кандидат промоутнут, прирост ROC-AUC %+.4f", gain)
    log_outcome("promoted", drift, old_metrics, new_metrics)
    return "promoted"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefect flow автопереобучения по дрейфу")
    parser.add_argument(
        "--no-drift", action="store_true", help="сгенерировать данные без дрейфа (сценарий skipped)"
    )
    parser.add_argument("--min-gain", type=float, default=0.005, help="минимальный прирост ROC-AUC")
    parser.add_argument("--service-url", default="http://localhost:8000", help="URL инференс-сервиса")
    parser.add_argument("--dry-run", action="store_true", help="не перезаписывать models/model.joblib")
    parser.add_argument("--serve", action="store_true", help="запустить по расписанию (cron 0 3 * * *)")
    args = parser.parse_args()

    if args.serve:
        retrain_flow.serve(name="nightly-retrain", cron="0 3 * * *")
    else:
        outcome = retrain_flow(
            service_url=args.service_url,
            min_gain=args.min_gain,
            drift_data=not args.no_drift,
            save_model=not args.dry_run,
        )
        print(f"retrain_flow outcome: {outcome}")


if __name__ == "__main__":
    main()
