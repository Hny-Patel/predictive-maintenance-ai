.PHONY: help setup data train serve test lint format type up down logs clean docs

PYTHON := poetry run python
PYTEST := poetry run pytest
COMPOSE := docker compose -f deployment/docker-compose.yml

help:
	@echo "Targets:"
	@echo "  setup    Install Poetry env + pre-commit hooks"
	@echo "  data     Download NASA IMS + C-MAPSS datasets"
	@echo "  train    Train hybrid model, log to MLflow"
	@echo "  serve    Run Flask API locally (Gunicorn)"
	@echo "  test     Run pytest with coverage gate"
	@echo "  lint     ruff + black --check + mypy"
	@echo "  format   ruff --fix + black"
	@echo "  type     mypy strict on src/pdm"
	@echo "  up       docker-compose up (full stack)"
	@echo "  down     docker-compose down -v"
	@echo "  logs     tail compose logs"
	@echo "  clean    remove caches and artifacts"

setup:
	poetry install --with dev
	poetry run pre-commit install

data:
	bash scripts/download_datasets.sh

train:
	$(PYTHON) -m pdm.training.train --config configs/training/default.yaml

serve:
	poetry run gunicorn -w 4 -b 0.0.0.0:8000 'pdm.api.app:create_app()'

test:
	$(PYTEST) -m "not integration" --cov=src/pdm --cov-report=term-missing --cov-fail-under=80

test-integration:
	$(PYTEST) -m integration

lint:
	poetry run ruff check src tests
	poetry run black --check src tests
	poetry run mypy src/pdm

format:
	poetry run ruff check --fix src tests
	poetry run black src tests

type:
	poetry run mypy src/pdm

up:
	$(COMPOSE) up -d --build
	@echo "API:        http://localhost:8000"
	@echo "Swagger:    http://localhost:8000/docs"
	@echo "MLflow:     http://localhost:5000"
	@echo "Airflow:    http://localhost:8080"
	@echo "Prometheus: http://localhost:9090"
	@echo "Grafana:    http://localhost:3000  (admin/admin)"

down:
	$(COMPOSE) down -v

logs:
	$(COMPOSE) logs -f --tail=100

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docs:
	@echo "Static docs live in docs/. OpenAPI: docs/openapi.yaml"
