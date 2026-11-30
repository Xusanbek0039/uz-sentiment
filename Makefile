# Linux / macOS uchun. Windows buyruqlari README.md da.
VENV := .venv
PYTHON := $(VENV)/bin/python

.PHONY: setup setup-transformer data preprocess baseline error-analysis predict
.PHONY: train-transformer predict-transformer compare test lint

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

# Transformer: avval `make setup-transformer` (CUDA uchun torch'ni README bo'yicha o'rnating)
setup-transformer:
	$(PYTHON) -m pip install -e ".[dev,transformer]"

# Misol: make train-transformer MODEL=xlm-roberta-base WEIGHTING=sqrt EXTRA=--freeze-embeddings
MODEL ?= tahrirchi/tahrirchi-bert-base
WEIGHTING ?= sqrt
EPOCHS ?= 3
EXTRA ?=
train-transformer:
	$(PYTHON) -m uz_sentiment.transformer.train --model $(MODEL) --weighting $(WEIGHTING) --epochs $(EPOCHS) $(EXTRA)

# Misol: make predict-transformer RUN=tahrirchi-base_sqrt TEXT="zo'r ekan"
RUN ?= tahrirchi-base_sqrt
predict-transformer:
	$(PYTHON) -m uz_sentiment.predict --backend transformer --model models/transformer/$(RUN) "$(TEXT)"

compare:
	$(PYTHON) -m uz_sentiment.compare

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests
