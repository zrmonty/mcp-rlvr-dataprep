.PHONY: sync lint format test generate eval eval-bench

sync:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

test:
	uv run pytest -v

generate:
	uv run python scripts/generate_dataset.py

eval:
	uv run pytest tests/test_oracle_solvability.py tests/test_reward_hacks.py -v

eval-bench:
	uv run python scripts/eval_model.py --eval-jsonl data/eval_scenarios.jsonl --backend oracle
