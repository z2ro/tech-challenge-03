.PHONY: install lint test train optimize benchmark api compose-up compose-down smoke load-test
install:
	python -m venv .venv
	.venv/bin/pip install -r requirements-dev.txt
lint:
	.venv/bin/ruff check .
test:
	.venv/bin/python -m pytest
train:
	.venv/bin/python -m src.training.train
optimize:
	.venv/bin/python -m src.training.optimize
benchmark:
	.venv/bin/python scripts/benchmark.py
api:
	.venv/bin/uvicorn app.main:app --reload
compose-up:
	docker compose up --build -d
compose-down:
	docker compose down
smoke:
	.venv/bin/python scripts/smoke_test.py
load-test:
	.venv/bin/python scripts/generate_load.py --requests 500 --include-errors
