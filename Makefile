.PHONY: install train serve test up down clean

install:
	pip install -r requirements.txt

train:
	python -m src.train

train-fast:
	python -m src.train --skip-nn

serve:
	uvicorn src.api:app --reload --port 8000

test:
	pytest -q

up:
	docker compose up --build

down:
	docker compose down

clean:
	rm -rf models/*/ models/current.txt models/prediction_log.jsonl
