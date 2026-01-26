.PHONY: install train test lint format run-api clean

install:
	pip install -e .
	pip install -r requirements.txt

train:
	python scripts/train_pipeline.py

test:
	pytest tests/

lint:
	ruff check .
	mypy src/

format:
	ruff format .

run-api:
	python -m src.api.main

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
