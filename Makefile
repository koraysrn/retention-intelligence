# =============================================================================
# Retention Intelligence — frequently used commands
# Environment: environment.yml (Python 3.15), created by `make setup`.
# =============================================================================
SHELL := /bin/bash
ENV_NAME ?= retention-intelligence
MAMBA_ROOT ?= $(CURDIR)/.mamba
PYTHON ?= $(MAMBA_ROOT)/envs/$(ENV_NAME)/bin/python
DBT ?= $(MAMBA_ROOT)/envs/$(ENV_NAME)/bin/dbt
AS_OF ?=
HORIZON ?= 90

.PHONY: help setup data ingest dbt-run dbt-test dbt-build features train customer-models score \
        ab-analyze ab-experiment pipeline test test-scripts lint format typecheck run-api demo \
        drift-check infra-up infra-down agents clean-artifacts backup restore rollback-model dsar-access eval-rag eval-prompts

help: ## List commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: ## Create the Python 3.15 env, install deps, copy profiles/.env
	bash scripts/bootstrap.sh

data: ## Materialize ecommerce_data.csv from the committed synthetic fixture
	$(PYTHON) -m scripts.download_data

ingest: ## CSV + order history -> DuckDB
	$(PYTHON) -m scripts.ingest

dbt-run: ## Run dbt models
	$(DBT) run --project-dir dbt --profiles-dir dbt

dbt-test: ## Run dbt tests
	$(DBT) test --project-dir dbt --profiles-dir dbt

dbt-build: ## Run dbt models + tests
	$(DBT) build --project-dir dbt --profiles-dir dbt

features: ## Build as-of features (optional AS_OF=YYYY-MM-DD HORIZON=90)
	$(PYTHON) -m scripts.build_features \
		$(if $(AS_OF),--as-of $(AS_OF),) --horizon-days $(HORIZON)

train: ## Train the calibrated ensemble (single training path)
	$(PYTHON) -m scripts.train_ensemble

customer-models: ## Train segmentation, CLV and discount sensitivity outputs
	$(PYTHON) -m scripts.train_customer_models

score: ## Batch risk scoring (reads serving_config.json)
	$(PYTHON) -m src.serving.batch_score

ab-analyze: ## Synthetic A/B analysis demo
	$(PYTHON) -m src.experiments.analysis

ab-experiment: ## A/B assignment + CUPED/sequential analysis
	$(PYTHON) -m scripts.run_ab_experiment

pipeline: ## End-to-end: data quality -> ingest -> dbt -> features -> train -> score -> A/B
	$(PYTHON) -m scripts.faz0_data_quality
	$(PYTHON) -m scripts.ingest
	$(DBT) build --project-dir dbt --profiles-dir dbt
	$(PYTHON) -m scripts.build_features $(if $(AS_OF),--as-of $(AS_OF),) --horizon-days $(HORIZON)
	$(PYTHON) -m scripts.train_ensemble
	$(PYTHON) -m src.serving.batch_score
	$(PYTHON) -m scripts.train_customer_models
	$(PYTHON) -m scripts.run_ab_experiment

drift-check: ## Run drift detection and retrain when drift exceeds threshold
	$(PYTHON) -m scripts.check_drift --reference $(DATA_DIR)/raw/reference_features.parquet --current $(DATA_DIR)/processed/current_features.parquet

backup: ## Create checksum-verified artifact and data backup
	$(PYTHON) -m scripts.backup_artifacts --backup

restore: ## Restore a backup archive (ARCHIVE=path DEST=path)
	$(PYTHON) -m scripts.backup_artifacts --restore $(ARCHIVE) --dest $(or $(DEST),restore)

rollback-model: ## Roll back current model symlink to previous promoted version
	$(PYTHON) -m scripts.check_drift --rollback-previous

dsar-access: ## Export customer records (CUSTOMER_ID=<id>)
	$(PYTHON) -m scripts.dsar --customer-id $(CUSTOMER_ID) --access

eval-rag: ## Evaluate retrieval set (Recall@k, MRR)
	$(PYTHON) -m scripts.evaluate_rag

eval-prompts: ## Evaluate prompt/model guardrail set
	$(PYTHON) -m scripts.evaluate_prompts

test: ## Run the test suite with coverage
	$(PYTHON) -m pytest --cov=src --cov-report=term-missing

test-scripts: ## Scripts-layer tests with a dedicated coverage target
	$(PYTHON) -m pytest --cov=scripts --cov-report=term-missing --cov-fail-under=20 tests/test_scripts.py

lint: ## Ruff lint
	$(PYTHON) -m ruff check src scripts tests

format: ## Ruff format
	$(PYTHON) -m ruff format src scripts tests

typecheck: ## Mypy type check
	$(PYTHON) -m mypy src

run-api: ## Serving API on http://127.0.0.1:8010
	$(PYTHON) -m uvicorn src.serving.api:app --host $${SERVING_HOST:-127.0.0.1} --port $${SERVING_PORT:-8010} --reload

agents: ## Prototype agent workflow (not production)
	$(PYTHON) -m src.agents.orchestrator 1000

demo: data pipeline ## One-command demo (then: make run-api)
	@echo "Demo artifacts ready. Start the API with: make run-api"
	@echo "Admin key: $${API_KEY:-dev-admin-key} | Read key: $${API_READ_KEY:-dev-read-key}"

infra-up: ## Start local infrastructure (optional)
	docker compose up -d

infra-down: ## Stop local infrastructure
	docker compose down

clean-artifacts: ## Remove generated artifacts (keeps fixtures)
	rm -rf artifacts data/processed/*.parquet data/processed/*.duckdb
