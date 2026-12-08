.PHONY: install test run lint
install:
	pip install -r requirements-dev.txt && pip install -e .
test:
	pytest -q
run:
	python -m analytics
lint:
	ruff check src tests
