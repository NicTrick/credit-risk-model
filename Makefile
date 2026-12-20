# One version, in one place: pyproject.toml.
VERSION := $(shell python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")

IMAGE ?= cr-model

# Each image also carries the commit it was built from.
GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)

GATE_SPLIT ?= holdout

.PHONY: install lint test validate gate train register champion build up version ci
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

build:
	docker build --build-arg APP_VERSION=$(VERSION) -t $(IMAGE):$(VERSION) -t $(IMAGE):$(VERSION)-$(GIT_SHA) .

up:
	APP_VERSION=$(VERSION) docker compose up -d --build

version:
	@echo $(VERSION)

ci: lint test validate gate


train:
	cr-train

register: train
	cr-registry register

champion:
	cr-registry alias champion $(VERSION)
	docker compose restart api