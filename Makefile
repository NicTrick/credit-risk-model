GATE_SPLIT ?= holdout

.PHONY: install lint test validate gate ci
.NOTPARALLEL:

install:
	python3 -m pip install -r requirements.txt
	python3 -m pip install --no-deps -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest -q

validate:
	cr-validate

gate:
	cr-gate --split $(GATE_SPLIT)

ci: lint test validate gate
