set dotenv-load := false

test:
    uv run pytest

lint:
    uv run ruff check .
    uv run mypy main.py src/

validate: lint test

extract dataset="all":
    uv run python main.py extract --dataset {{dataset}}

preprocess dataset="gtzan":
    uv run python main.py preprocess --dataset {{dataset}}

train dataset="gtzan":
    uv run python main.py train --dataset {{dataset}}

evaluate dataset="gtzan":
    uv run python main.py evaluate --dataset {{dataset}}

run dataset="gtzan": (extract dataset) (preprocess dataset) (train dataset) (evaluate dataset)
