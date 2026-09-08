# Makefile
.PHONY: setup setup-full check check-oracle download-models github-audit start stop clean restart logs-api logs-redis logs-worker eval-test eval-smoke eval-collect eval-run eval-release eval-text-to-sql-release

PYTHON ?= python
EVAL_DATASET ?= evaluation/datasets/release_live_run.json
EVAL_OUTPUT ?= evaluation/results/release
PROJECT_ID ?=
QUESTIONS ?= evaluation/datasets/release_questions.json

# Cross-platform setup (invoke Make with PYTHON=python3.12 on Linux/macOS).
setup:
	$(PYTHON) scripts/bootstrap.py --profile standard --models required

setup-full:
	$(PYTHON) scripts/bootstrap.py --profile full --models all

check:
	$(PYTHON) scripts/check_setup.py --services --strict

download-models:
	$(PYTHON) scripts/download_models.py embedding reranker nli

github-audit:
	$(PYTHON) scripts/github_readiness.py --history

# Verify the external Oracle database and initialize missing application tables.
check-oracle:
	@echo "Checking Oracle Database..."
	python init_oracle_db.py

# Deterministic Evaluation unit/contract tests. Evaluation tests are opt-in.
eval-test:
	$(PYTHON) -m pytest tests/test_component_evaluation_metrics.py tests/test_evaluation_reporting.py tests/test_evaluation_question_bank.py tests/test_evaluation_pipeline.py tests/test_text_to_sql_benchmark.py tests/test_deterministic_planner_evaluation.py --run-eval -q

# Lightweight offline regression benchmark.
eval-smoke:
	$(PYTHON) evaluation/scripts/run_evaluation.py --dataset evaluation/datasets/benchmark_smoke.json --output-dir evaluation/results/smoke

# Collect answers from the production-equivalent retrieval/prompt path.
eval-collect:
	$(PYTHON) evaluation/scripts/collect_data.py --project-id "$(PROJECT_ID)" --questions "$(QUESTIONS)" --output "$(EVAL_DATASET)"

# Run a configurable evaluation without activating the release profile.
eval-run:
	$(PYTHON) evaluation/scripts/run_evaluation.py --dataset "$(EVAL_DATASET)" --output-dir "$(EVAL_OUTPUT)" --require-reference

# Enforce held-out coverage, semantic quality, citations, abstention, and latency.
eval-release:
	$(PYTHON) evaluation/scripts/run_evaluation.py --dataset "$(EVAL_DATASET)" --output-dir "$(EVAL_OUTPUT)" --coverage-profile release --require-reference --local-embeddings

eval-text-to-sql-release:
	$(PYTHON) evaluation/scripts/run_text_to_sql_benchmark.py --mode deterministic --release-gate --output evaluation/results/text_to_sql_release.json

# Oracle is external to this Compose stack; run `make check-oracle` first.
start:
	@echo "Starting Docker containers..."
	@echo "Building Docker images..."
	docker-compose build
	@echo "Starting containers..."
	docker-compose up -d

# Stop all containers
stop:
	@echo "Stopping Docker containers..."
	docker-compose down

# Clean everything (containers, images, volumes)
clean:
	@echo "Cleaning all Docker resources..."
	docker-compose down -v --rmi all --remove-orphans

# Restart all containers
restart: stop start

# View API server logs
logs-api:
	@echo "Showing API server logs (Ctrl+C to exit)..."
	docker-compose logs -f api

# View API server logs
logs-redis:
	@echo "Showing Redis server logs (Ctrl+C to exit)..."
	docker-compose logs -f redis

# View Worker logs
logs-worker:
	@echo "Showing Worker logs (Ctrl+C to exit)..."
	docker-compose logs -f worker

