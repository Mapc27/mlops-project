# ADR-003. Отдельные inference-only зависимости и multi-stage Docker-образ

## Статус
Принято

## Контекст
Полный `requirements.txt` проекта содержит инструменты обучения, экспериментов и оркестрации (`mlflow`, `dvc`, `dvc-s3`, `evidently`, `prefect`, `matplotlib`, `plotly`). Их установка в продакшен-контейнер раздувает образ свыше 1.5 ГБ и увеличивает поверхность уязвимостей (CVE).

## Решение
Выделить минимальный список `docker/requirements-service.txt` (только `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `PyYAML`, `fastapi`, `uvicorn`, `pydantic`, `prometheus-client`, `httpx` и лёгкий клиент `mlflow-skinny` без UI/серверных зависимостей) и собирать образ в две стадии (`python:3.11-slim` builder с `build-essential` → чистый `python:3.11-slim` runtime без компилятора, от непривилегированного пользователя `appuser`). В CD добавлен автоматический гейт на размер образа `< 500 МБ` и генерация SBOM.

## Последствия
- `+` Размер образа составляет ~177 МБ (существенно ниже лимита 500 МБ), быстрое скачивание и старт контейнера.
- `+` Сервис внутри Docker напрямую загружает `@champion` и `@challenger` из MLflow Model Registry с проверкой сигнатуры, а при недоступности MLflow откатывается на `models/model.joblib` (ADR-001).
- `+` Минимальная поверхность атаки и запуск не от `root`.
- `−` Нужно синхронно поддерживать верхние границы версий `scikit-learn`/`numpy`/`pandas` в `requirements.txt` и `docker/requirements-service.txt`, чтобы сериализованный артефакт всегда был совместим.

## Альтернативы
1. Использовать общий `requirements.txt` в одностадийном образе — образ > 1.5 ГБ, компилятор и dev-инструменты попадают в прод.
