"""Автоматический промоут кандидата в @champion при приросте ROC-AUC >= min_gain."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить кандидата с @champion и промоутнуть")
    parser.add_argument("--candidate-version", required=True, help="номер версии кандидата в Registry")
    parser.add_argument("--min-gain", type=float, default=0.005, help="минимальный прирост ROC-AUC")
    args = parser.parse_args()

    params = load_params()
    cfg = params["mlflow"]
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or cfg["tracking_uri"]
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    name = cfg["registered_model_name"]

    test_df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    cols = feature_columns(params)
    y_test = test_df[TARGET]

    cand_uri = f"models:/{name}/{args.candidate_version}"
    cand_model = mlflow.sklearn.load_model(cand_uri)
    cand_auc = float(roc_auc_score(y_test, cand_model.predict_proba(test_df[cols])[:, 1]))

    try:
        champ_mv = client.get_model_version_by_alias(name, "champion")
        champ_model = mlflow.sklearn.load_model(f"models:/{name}@champion")
        champ_auc = float(roc_auc_score(y_test, champ_model.predict_proba(test_df[cols])[:, 1]))
    except Exception:
        champ_mv = None
        champ_auc = 0.0

    gain = cand_auc - champ_auc
    log.info(
        "candidate v%s ROC-AUC=%.4f vs champion ROC-AUC=%.4f (gain=%+.4f)",
        args.candidate_version,
        cand_auc,
        champ_auc,
        gain,
    )

    if gain < args.min_gain:
        log.warning("Прирост %.4f ниже порога %.4f — промоут отклонён", gain, args.min_gain)
        sys.exit(1)

    client.set_registered_model_alias(name, "champion", args.candidate_version)
    if champ_mv is not None and str(champ_mv.version) != str(args.candidate_version):
        client.set_registered_model_alias(name, "challenger", str(champ_mv.version))
    log.info("Версия %s переведена в @champion", args.candidate_version)


if __name__ == "__main__":
    main()
