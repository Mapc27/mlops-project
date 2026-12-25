# Churn Prediction MLOps Platform

![CI](https://github.com/Mapc27/mlops-project/actions/workflows/ci.yml/badge.svg)

Сквозной MLOps-проект предсказания оттока клиентов телеком-оператора: от генерации и версионирования данных (DVC) до трекинга экспериментов (MLflow), автотестов, CI/CD, контейнеризованного REST-сервиса (FastAPI), мониторинга (Prometheus + Grafana + Evidently) и автопереобучения (Prefect).

## Задача

Сервис оценивает вероятность ухода клиента в ближайшем периоде (`churn_probability` и бинарное решение `churn` с порогом `0.25`) для CRM колл-центра и отдела удержания. Приложение включает онлайн-предсказания (`/predict`), пакетный инференс (`/predict/batch`), объяснение вклада признаков (`/explain`), горячую перезагрузку модели (`/reload`) и канареечную маршрутизацию (`CANARY_SHARE`).

## Архитектура

```mermaid
flowchart LR
    Client["CRM / Клиент"] -->|"HTTP :8000 (/predict, /explain)"| API["FastAPI Service (churn-api)"]
    API -->|"models:/churn-classifier@champion"| MLflow["MLflow Server (:5001 -> 5000)"]
    API -.->|"fallback (если MLflow недоступен)"| LocalModel["models/model.joblib"]
    MLflow --> PG[("PostgreSQL 16 (pgdata)")]
    MLflow --> MinIO[("MinIO S3 :9000/:9001 (miniodata)")]
    DVC["DVC Pipeline (dvc repro)"] -->|"артефакты данных/моделей"| MinIO
    Prom["Prometheus :9090"] -->|"scrape /metrics (10s)"| API
    Grafana["Grafana :3000"] -->|"PromQL"| Prom
    Prefect["Prefect Flow (retrain.py)"] -->|"Evidently drift + dvc/retrain"| API
```

## Быстрый старт

### Вариант 1. Полный локальный прод-стенд (одной командой)

```bash
cp .env.example .env
docker compose up -d
# или явно: docker compose -f docker/docker-compose.yml up -d
```

Сервисы после старта:
- **FastAPI + Swagger UI:** http://localhost:8000/docs
- **MLflow UI:** http://localhost:5001
- **MinIO Console:** http://localhost:9001 (`minioadmin` / `minioadmin`, бакеты `mlflow` и `mlops` создаются автоматически сервисом `minio-init`)
- **Prometheus:** http://localhost:9090 (`/targets`, `/alerts`)
- **Grafana:** http://localhost:3000 (`admin` / `admin`, дашборд предзагружен автоматически)

Проверка сервиса:
```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @examples/request.json
```

### Вариант 2. Запуск опубликованного образа одной строкой (GHCR)

```bash
docker run --rm -p 8000:8000 ghcr.io/mapc27/mlops-project:1.0.0
```

## Данные и DVC

- **Паспорт датасета:** [`data/README.md`](data/README.md) (20 000 строк, 10 признаков, ~1 % пропусков в `total_charges`, доля оттока `20.6 %`).
- **Хранилище (remote):** по умолчанию настроен S3-совместимый remote `minio` (`s3://mlops/churn`, `endpointurl: http://localhost:9000`). Учётные данные S3 хранятся **только** в `.dvc/config.local` (в `.gitignore`), не в Git.
- **Как новому участнику получить данные:**
  ```bash
  git clone https://github.com/Mapc27/mlops-project.git && cd mlops-project
  dvc remote modify --local minio url s3://mlops/churn
  dvc remote modify --local minio endpointurl http://localhost:9000
  dvc remote modify --local minio access_key_id minioadmin
  dvc remote modify --local minio secret_access_key minioadmin
  dvc pull          # или make pipeline для полной воспроизводимой генерации
  ```
- **Почему в Git коммитится `.dvc` / `dvc.lock`, а сам датасет — нет:** Git хранит полную историю каждого бинарного файла, и повторные обновления CSV раздувают репозиторий навсегда. `.dvc` и `dvc.lock` содержат только компактные MD5-хеши и пути, связывая конкретный коммит кода с конкретной версией данных в хранилище. Если сделать наоборот (закоммитить CSV и игнорировать метаданные DVC), репозиторий станет тяжёлым, а `dvc pull`/`dvc checkout` перестанут знать, какую версию данных восстанавливать.

## Пайплайн DVC

Граф `dvc.yaml`: `generate → prepare → validate → train → evaluate`.

```bash
make pipeline    # эквивалент: dvc repro
dvc dag          # визуализация графа
dvc metrics show # текущие метрики
dvc plots show   # ROC-кривая (reports/roc.json)
```

- **Что произойдёт, если убрать `src/features.py` из `deps` стадии `train`:** при правке препроцессинга DVC не увидит изменений в зависимостях и пропустит стадию `train` (`Stage 'train' didn't change, skipping`). Скрипт не упадёт — в проде и отчётах останется устаревшая модель со старой логикой признаков. Такая тихая ошибка опаснее падения, потому что CI остаётся зелёным, а метрики перестают соответствовать коду.

## Выбор модели и MLflow

Проведено 10 прогонов в MLflow по трём семействам (`logreg`, `random_forest`, `gradient_boosting`), топ-5 зафиксированы в [`reports/LEADERBOARD.md`](reports/LEADERBOARD.md), полная история ручных экспериментов — в [`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md).

- **Выбранная модель (`@champion`):** `LogisticRegression(C=0.01, max_iter=1000)` — **Val ROC-AUC = 0.8093**, **Val PR-AUC = 0.5216**, **Test ROC-AUC = 0.8073**.
- **Порог классификации:** `evaluate.threshold = 0.25` (подобран по PR-кривой на валидации, поднимает F1 с `0.38` до `~0.54` при дисбалансе классов `20.6 %`). Обоснование — [`docs/adr/ADR-002-classification-threshold.md`](docs/adr/ADR-002-classification-threshold.md).
- **Зачем логировать `data_md5` при наличии `git_sha`:** `git_sha` фиксирует код и `dvc.lock`, но если прогон выполнен локально на изменённом/незакоммиченном датасете, `git_sha` останется прежним, а `data_md5` явно покажет, на каких именно байтах данных обучена модель.
- **Карточка модели:** [`docs/model-card.md`](docs/model-card.md).
- **Регламент промоута и отката:** [`docs/model-promotion.md`](docs/model-promotion.md).

## Тестирование и CI

Запуск локально:
```bash
make lint
pytest --cov=src --cov-report=term-missing
```

- **33 автотеста** (`tests/test_smoke.py`, `test_data.py`, `test_features.py`, `test_model.py`, `test_api.py`): проверка схемы данных, диапазонов, отсутствия утечки (`churn`, `customer_id`), неизвестных категорий, перестановки колонок, направленных поведенческих инвариантов (звонки в поддержку, длительность контракта, техподдержка), двух метаморфных тестов, производительности инференса (1000 строк < 1 с) и контракта API (`422` на некорректный вход, `/explain`, `/metrics`, `X-Request-ID`).
- **Покрытие кода:** ~47 % в юнит/API-тестах (`features.py` 100 %, `schemas.py` 100 %, `app.py` 75 %). Гнаться за 100 % нецелесообразно: CLI-обёртки (`main()` в `train.py`, `evaluate.py`, `smoke_check.py`) и сетевой интеграционный слой MLflow проверяются отдельным job `pipeline` в CI и интеграционными запусками стенда.
- **Почему `pytest` в CI полезнее, чем в `pre-commit`:** `pre-commit` работает на машине разработчика (с локальными данными, неучтёнными пакетами и возможностью пропустить через `--no-verify`), а CI запускается на чистой виртуалке автоматически на каждый PR и физически блокирует мерж в защищённую ветку `main`.

## Контракт API

| Метод и путь | Назначение | Коды ответов |
|---|---|---|
| `GET /health` | Статус процесса, `model_loaded`, `model_version`, `canary_share` | `200` |
| `GET /ready` | Готовность принимать трафик | `200`, `503` |
| `POST /predict` | Предсказание для одного клиента (`Customer` → `Prediction`) | `200`, `422`, `503` |
| `POST /predict/batch` | Пакетный инференс (`1..1000` записей) | `200`, `422`, `503` |
| `POST /explain` | Топ-5 вкладов признаков (`linear_contribution` / `global_importance`) | `200`, `422`, `503` |
| `POST /reload` | Горячая перезагрузка модели из Registry/диска | `200`, `500` |
| `GET /metrics` | Метрики в формате Prometheus | `200` |

Каждый ответ содержит сквозной заголовок `X-Request-ID`.

- **Бенчмарк `/predict` vs `/predict/batch` (100 объектов):** 100 одиночных запросов `POST /predict` заняли **378.8 мс** (~3.8 мс/объект), тогда как один батч `POST /predict/batch` на 100 объектов — **6.3 мс** (ускорение **~60×**). Разница вызвана накладными расходами на HTTP-сериализацию, Pydantic-валидацию и создание 100 однострочных `DataFrame` против одного векторизованного прохода через `ColumnTransformer` и BLAS.

## Контейнеризация, CD и релизы

- **Dockerfile (`docker/Dockerfile`):** multi-stage сборка на `python:3.11-slim`, отдельные inference-зависимости (`docker/requirements-service.txt`), непривилегированный пользователь `appuser` (UID `10001`), встроенный `HEALTHCHECK`.
- **Оптимизация образа:** `.dockerignore` исключает `.git`, `.venv`, `data/`, `mlruns/`; multi-stage убирает `build-essential`; отдельные requirements исключают `mlflow`, `dvc`, `evidently`, `prefect` — итоговый образ < 500 МБ (проверяется автоматическим гейтом в `.github/workflows/cd.yml`).
- **Воспроизводимость базового образа:** фиксация базового образа по `sha256` digest гарантирует побитовую повторяемость сборки, но требует регулярного обновления digest ради патчей безопасности (размен воспроизводимости на своевременность обновлений).
- **Релизы (SemVer):** `MAJOR` — ломающее изменение контракта API, `MINOR` — обратно совместимое расширение (например, добавление `/explain`), `PATCH` — багфиксы. Workflow `.github/workflows/cd.yml` по тегу `v*` проверяет quality gate, тестирует собранный контейнер, проверяет размер `< 500 МБ`, публикует образ в GHCR и прикладывает SBOM (`sbom.spdx.json`).
- **Откат модели vs сервиса:** если в проде образ `v1.2.0` и модель `v7`, и деградировала именно **модель**, откатывается версия модели в MLflow Registry (`@champion → v6` + `POST /reload`), а не Docker-образ — контракт сервиса и веса модели версионируются по независимым осям.

## Мониторинг, SLO и дрейф

- **Prometheus + Grafana:** `monitoring/prometheus.yml`, `monitoring/alerts.yml` (5 правил: `ModelNotLoaded`, `HighLatencyP95`, `HighErrorRate`, `ErrorBudgetBurningFast`, `PredictionDistributionShift`), преднастроенный дашборд `monitoring/grafana/dashboards/churn-service.json` (6 панелей, включая остаток бюджета ошибок SLO и сравнение `champion` vs `canary`).
- **SLO и бюджет ошибок:** [`docs/slo.md`](docs/slo.md) (99 % запросов `/predict` < 300 мс за 30 дней).
- **Runbook дежурного:** [`docs/runbook.md`](docs/runbook.md).
- **Дрейф данных (Evidently):** `make drift` формирует [`reports/drift.html`](reports/drift.html) и [`reports/drift.json`](reports/drift.json). Сводка по срезам — [`reports/DRIFT.md`](reports/DRIFT.md), посегментное качество — [`reports/SEGMENTS.md`](reports/SEGMENTS.md).
- **Автопереобучение (Prefect):** `make retrain` (`src/flows/retrain.py`) с тремя проверенными исходами (`skipped`, `rejected`, `promoted`) и журналом [`reports/retrain_log.jsonl`](reports/retrain_log.jsonl).

## Архитектурные решения (ADR) и подготовка к защите

- [`docs/adr/ADR-001-model-loading-fallback.md`](docs/adr/ADR-001-model-loading-fallback.md)
- [`docs/adr/ADR-002-classification-threshold.md`](docs/adr/ADR-002-classification-threshold.md)
- [`docs/adr/ADR-003-inference-only-docker-image.md`](docs/adr/ADR-003-inference-only-docker-image.md)
- [`docs/EXAM_CHEATSHEET.md`](docs/EXAM_CHEATSHEET.md) — шпаргалка с ответами на все 18 вопросов к зачёту.
