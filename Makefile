.PHONY: setup lint test run-sample precommit

setup:
\tpython -m venv .venv
\t. .venv/bin/activate && pip install -U pip
\t. .venv/bin/activate && pip install -e .[vllm] pre-commit
\t. .venv/bin/activate && pre-commit install

lint:
\t. .venv/bin/activate && ruff check src tests
\t. .venv/bin/activate && ruff format --check src tests
\t. .venv/bin/activate && mypy src

test:
\t. .venv/bin/activate && pytest -q

run-sample:
\t. .venv/bin/activate && python src/elastic_kv/eval/run_sample.py --model meta-llama/Llama-3.1-8B-Instruct --max-tokens 64

precommit:
\t. .venv/bin/activate && pre-commit run --all-files
