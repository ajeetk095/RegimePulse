.DEFAULT_GOAL := help
PY ?= python3
PORT ?= 8501

.PHONY: help install run dev test lint coverage audit validate figures report poster all doctor refresh train docker-build docker-run clean

help:            ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'

install:         ## Install runtime dependencies
	$(PY) -m pip install -r requirements.txt

dev:             ## Install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

run:             ## Run the app on http://localhost:8501
	$(PY) -m streamlit run app.py --server.port $(PORT)

doctor:          ## Check config, secrets, data and model health
	$(PY) scripts/doctor.py

test:            ## Run the test suite
	$(PY) -m pytest -q

lint:            ## Static checks with ruff
	$(PY) -m ruff check .

coverage:        ## Run tests and report test coverage of core/
	$(PY) -m pytest -q --cov --cov-report=term-missing

audit:           ## Check pinned dependencies for known vulnerabilities
	$(PY) -m pip install -q pip-audit==2.10.1 && $(PY) -m pip_audit -r requirements.txt

validate:        ## Recompute every validation metric -> report/assets/metrics.json
	$(PY) scripts/validate.py

figures: validate ## Rebuild report figures from metrics.json
	$(PY) scripts/make_figures.py

report: figures  ## Rebuild report/assets -> report/Model_Validation_Report.pdf
	$(PY) scripts/build_report.py

poster:          ## Rebuild the one-page infographic
	$(PY) scripts/build_infographic.py

all: report poster ## Rebuild every generated artefact

refresh:         ## Refresh the committed data CSVs from Yahoo Finance
	$(PY) scripts/refresh_data.py

train:           ## Re-estimate model/model.pkl and verify against the shipped one
	$(PY) scripts/train_model.py

docker-build:    ## Build the container image
	docker build -t btc-risk-lab:3.1.0 .

docker-run:      ## Run the container
	docker run --rm -p 8501:8501 -v "$(PWD)/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" btc-risk-lab:3.1.0

clean:           ## Remove caches and build artefacts
	rm -rf __pycache__ */__pycache__ .pytest_cache .coverage htmlcov
	find data/cache -type f ! -name .gitkeep -delete
