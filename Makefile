# Linux / macOS uchun. Windows buyruqlari README.md da.
VENV := .venv
PYTHON := $(VENV)/bin/python

.PHONY: setup data test lint

setup:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

data:
	$(PYTHON) -m uz_sentiment.data

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests
