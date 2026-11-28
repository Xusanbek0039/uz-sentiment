# Linux / macOS uchun. Windows buyruqlari README.md da.
VENV := .venv
PYTHON := $(VENV)/bin/python

.PHONY: setup data preprocess baseline error-analysis predict test lint

setup:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

data:
	$(PYTHON) -m uz_sentiment.data

preprocess:
	$(PYTHON) -m uz_sentiment.preprocess

baseline:
	$(PYTHON) -m uz_sentiment.baseline

error-analysis:
	$(PYTHON) -m uz_sentiment.error_analysis

# Misol: make predict TEXT="zo'r ekan, tez yetib keldi"
TEXT ?= zo'r ekan, tez yetib keldi
predict:
	$(PYTHON) -m uz_sentiment.predict "$(TEXT)"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests
