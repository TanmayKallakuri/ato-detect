PYTHON ?= python
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: setup data features train eval serve test lint

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

data:
	$(PY) -m ato_detect.data_loader --sample-rows 50000 --stratified

features:
	$(PY) -m ato_detect.pipeline --features

train:
	$(PY) -m ato_detect.pipeline --train

eval:
	$(PY) scripts/run_eval.py

serve:
	$(PY) -m uvicorn ato_detect.service.api:app --reload

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
