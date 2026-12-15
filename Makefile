PY ?= python
RC = $(PY) -m rcpaper

.PHONY: install test test-all lint hashes smoke reproduce reproduce-gpu

install:
	$(PY) -m pip install -e .[dev,figures]

test:
	$(PY) -m pytest -q -m "not slow"

test-all:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

hashes:
	$(RC) hashes

smoke:
	$(RC) run --smoke

reproduce:
	$(RC) run --device cpu --out build/rerun

reproduce-gpu:
	$(RC) run --device gpu --out build/rerun-gpu
