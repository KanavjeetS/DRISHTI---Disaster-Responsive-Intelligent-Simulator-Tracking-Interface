.PHONY: install install-yolo lint fmt type test cov audit check smoke

install:            ## dev environment: core + review page + tools (no PyTorch)
	uv sync --locked --extra review --group dev

install-yolo:       ## add the real YOLO backend (downloads PyTorch, several GB)
	uv sync --locked --extra review --extra yolo --group dev

fmt:
	uv run ruff format

lint:
	uv run ruff format --check
	uv run ruff check

type:
	uv run mypy

test:
	uv run pytest

cov:
	uv run pytest --cov --cov-report=term-missing --cov-fail-under=90

audit:
	uv export --locked --all-extras --no-dev --no-emit-project --format requirements-txt -o requirements-audit.txt
	uv run pip-audit -r requirements-audit.txt --no-deps --disable-pip

check: lint type cov

smoke:              ## real model over data/samples; needs `make install-yolo` and yolo11n.pt
	PYTHON=.venv/bin/python scripts/smoke_run.sh yolo11n.pt
