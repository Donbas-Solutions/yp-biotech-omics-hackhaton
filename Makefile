.DEFAULT_GOAL := help
VENV_PY := $(if $(filter Windows_NT,$(OS)),.venv/Scripts/python.exe,.venv/bin/python)
PY      ?= $(if $(CONDA_PREFIX),python,$(VENV_PY))
LINT_PATHS := src tests scripts warmup predict.py train.py
DATA_REPO := https://github.com/YP-Biotech/KSEWinOmicsHackathon2026.git
DATA_DIR  := data/raw/KSEWinOmicsHackathon2026
# Team name in file-name form: the submission is written to submission_$(TEAM).csv
TEAM    ?= Donbas_Solutions

.PHONY: help setup data lint format test cv train predict clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

setup: ## Create .venv (uv) and install the package with dev extras
	uv venv --python 3.13 .venv
	uv pip install --python $(VENV_PY) -e ".[dev,plots]"
	$(VENV_PY) -m pre_commit install

data: ## Clone the organizer dataset into data/raw (not tracked by git)
	@test -d $(DATA_DIR) || git clone --depth 1 $(DATA_REPO) $(DATA_DIR)
	@echo "data ready in $(DATA_DIR)"

lint: ## Ruff lint + format check
	$(PY) -m ruff check $(LINT_PATHS)
	$(PY) -m ruff format --check $(LINT_PATHS)

format: ## Auto-format and auto-fix
	$(PY) -m ruff check --fix $(LINT_PATHS)
	$(PY) -m ruff format $(LINT_PATHS)

test: ## Unit tests (synthetic data; real-data tests run when data/raw is present)
	$(PY) -m pytest

cv: ## Cluster-grouped cross-validation of the kernel/pool model -> reports/local/cv_metrics.json
	$(PY) -m ires_screen -v evaluate --report reports/local/cv_metrics.json

MODEL ?= ensemble

train: ## Fit on the full training table (MODEL=ensemble|base) -> models/ires_ensemble.joblib or ires_screen.joblib
	$(PY) -m ires_screen -v train --model-type $(MODEL)

predict: ## make predict INPUT=benchmark.csv [MODEL=ensemble|base]  ->  submission_$(TEAM).csv
	@test -n "$(INPUT)" || (echo "usage: make predict INPUT=path/to/input.csv [TEAM=name] [MODEL=base]" && exit 1)
	$(PY) predict.py --model-type $(MODEL) --input $(INPUT) --output submission_$(TEAM).csv

clean: ## Remove caches and build artefacts (keeps data and models)
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
