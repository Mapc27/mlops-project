# Будет расти по ходу курса. Правило: команду, которую приходится
# вспоминать по истории терминала, оформляем целью здесь.
.PHONY: help install check data prepare validate train eval pipeline leaderboard test lint serve docker-build docker-run up down drift retrain

PY := python

help:            ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install:         ## Установить зависимости
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

check:           ## Проверить окружение
	$(PY) -m src.smoke_check

data:            ## Сгенерировать сырой датасет
	$(PY) -m src.data.generate

prepare:         ## Подготовить train/val/test
	$(PY) -m src.data.prepare

validate:        ## Проверить качество данных
	$(PY) -m src.data.validate

train:           ## Обучить модель
	$(PY) -m src.train

eval:            ## Проверить модель на тесте и применить порог качества
	$(PY) -m src.evaluate

pipeline:        ## Воспроизвести пайплайн DVC
	dvc repro

leaderboard:     ## Собрать таблицу лидеров из MLflow
	$(PY) scripts/leaderboard.py

test:            ## Прогнать тесты
	pytest

lint:            ## Проверить стиль и форматирование
	ruff check src tests scripts
	ruff format --check src tests scripts

serve:           ## Запустить FastAPI сервис локально
	uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:    ## Собрать Docker-образ сервиса
	docker build -f docker/Dockerfile -t churn-service:local .

docker-run:      ## Запустить контейнер сервиса
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro churn-service:local

up:              ## Поднять локальный прод-стенд
	docker compose -f docker/docker-compose.yml up -d

down:            ## Погасить локальный прод-стенд
	docker compose -f docker/docker-compose.yml down

drift:           ## Построить отчёт о дрейфе (Evidently)
	$(PY) -m src.data.generate --drift --out data/raw/fresh.csv --n 5000
	$(PY) -m src.monitoring.drift --current data/raw/fresh.csv

retrain:         ## Запустить Prefect flow автопереобучения
	$(PY) -m src.flows.retrain
