.PHONY: install dev test lint quick train generate serve

install:
	pip install -e .[serve]

dev:
	pip install -e .[dev]

test:
	pytest -q

lint:
	ruff check src tests

quick:
	lstm-textgen train --config configs/quick.yaml
	lstm-textgen generate --checkpoint checkpoints/quick/best.pt --prompt "First Citizen:" --length 200

train:
	lstm-textgen train --config configs/default.yaml

generate:
	lstm-textgen generate --checkpoint checkpoints/best.pt --prompt "ROMEO:" --length 400 --temperature 0.8

serve:
	lstm-textgen serve --checkpoint checkpoints/best.pt
