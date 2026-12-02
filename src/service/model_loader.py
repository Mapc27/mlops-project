"""Загрузка модели из MLflow Model Registry (по алиасу) с фолбэком на локальный файл."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

import joblib

from src.config import feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


class ModelHolder:
    """Хранит основную (@champion) и опциональную канареечную (@challenger) модель."""

    def __init__(self) -> None:
        self.model: Any = None
        self.version: str = "not-loaded"
        self.challenger_model: Any = None
        self.challenger_version: Optional[str] = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        params = load_params()
        if params.get("mlflow", {}).get("enabled", False) and self._try_registry(params):
            self._try_load_challenger(params)
            return
        self._load_local(params)

    def check_signature(self, model_uri: str, params: dict[str, Any]) -> None:
        """Сверяет входную сигнатуру модели в MLflow с признаками из params.yaml."""
        import mlflow

        signature = mlflow.models.get_model_info(model_uri).signature
        if signature is None:
            log.warning("у модели %s нет сигнатуры — обучите с input_example", model_uri)
            return

        expected = set(feature_columns(params))
        actual = {col.name for col in signature.inputs.inputs}
        if actual != expected:
            raise RuntimeError(
                "сигнатура модели разошлась с params.yaml: "
                f"лишние {sorted(actual - expected)}, "
                f"недостающие {sorted(expected - actual)}"
            )

    def _tracking_uri(self, params: dict[str, Any]) -> str:
        return os.getenv("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"]

    def _try_registry(self, params: dict[str, Any]) -> bool:
        try:
            import mlflow

            mlflow.set_tracking_uri(self._tracking_uri(params))
            name = params["mlflow"]["registered_model_name"]
            alias = params["service"].get("model_alias", "champion")
            model_uri = f"models:/{name}@{alias}"
            self.check_signature(model_uri, params)
            self.model = mlflow.sklearn.load_model(model_uri)
            self.version = f"registry:{name}@{alias}"
            log.info("загружена модель из Registry: %s", self.version)
            return True
        except RuntimeError:
            raise
        except Exception as exc:
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", exc)
            return False

    def _try_load_challenger(self, params: dict[str, Any]) -> None:
        try:
            import mlflow

            name = params["mlflow"]["registered_model_name"]
            alias = params["service"].get("challenger_alias", "challenger")
            model_uri = f"models:/{name}@{alias}"
            self.check_signature(model_uri, params)
            self.challenger_model = mlflow.sklearn.load_model(model_uri)
            self.challenger_version = f"registry:{name}@{alias}"
            log.info("загружена канареечная модель: %s", self.challenger_version)
        except Exception:
            self.challenger_model = None
            self.challenger_version = None

    def _load_local(self, params: dict[str, Any]) -> None:
        model_path = resolve(params["service"]["model_path"])
        self.model = joblib.load(model_path)
        meta_path = resolve("models/model_meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.version = f"local:{meta.get('model_name', 'unknown')}@{meta.get('git_sha', 'unknown')}"
        else:
            self.version = f"local:{model_path.name}"
        log.info("загружена локальная модель: %s", self.version)

    def get_version_details(self) -> dict[str, Any]:
        """Возвращает подробности версии (@champion): номер, дату регистрации и git_sha."""
        params = load_params()
        try:
            import mlflow
            from mlflow import MlflowClient

            mlflow.set_tracking_uri(self._tracking_uri(params))
            client = MlflowClient()
            name = params["mlflow"]["registered_model_name"]
            alias = params["service"].get("model_alias", "champion")
            mv = client.get_model_version_by_alias(name, alias)
            run = client.get_run(mv.run_id)
            created_ts = datetime.fromtimestamp(mv.creation_timestamp / 1000, tz=timezone.utc)
            return {
                "source": "registry",
                "name": name,
                "alias": alias,
                "version": str(mv.version),
                "registered_at": created_ts.isoformat(),
                "git_sha": run.data.tags.get("git_sha", "unknown"),
                "run_id": mv.run_id,
            }
        except Exception:
            meta_path = resolve("models/model_meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            return {
                "source": "local",
                "version": self.version,
                "model_name": meta.get("model_name", "unknown"),
                "git_sha": meta.get("git_sha", "unknown"),
            }


holder = ModelHolder()
