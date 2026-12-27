.PHONY: help install train test serve docker-build docker-run docker-stop clean

help:
	@echo "Available targets:"
	@echo "  install       Install runtime + dev dependencies"
	@echo "  train         Fit CatBoost, write artifacts/"
	@echo "  test          Run pytest suite"
	@echo "  serve         Run FastAPI locally on :8000 with reload"
	@echo "  docker-build  Build the scoring service image"
	@echo "  docker-run    Bring up the service via docker-compose"
	@echo "  docker-stop   Tear it down"

install:
	pip install -r requirements.txt -r requirements-serving.txt pytest httpx

train:
	python train_model.py

test:
	pytest tests/ -v

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t crl-scoring:latest .

docker-run:
	docker compose up -d --build
	@echo "Service up on http://localhost:8000  —  try:  curl http://localhost:8000/health"

docker-stop:
	docker compose down

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache
