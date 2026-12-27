# Serving Layer

Phase 2 of the production roadmap: wrap the CatBoost model from `BENCHMARK.md` in a real HTTP service. The goal isn't just "make it callable" — it's to build the pieces that make an ML model actually operable in an AFC pipeline.

## What runs

A FastAPI app in `serving/`, exposing four endpoints:

| Method | Path              | Purpose                                                  |
|--------|-------------------|----------------------------------------------------------|
| GET    | `/health`         | K8s liveness — 200 with model version, 503 if unloaded   |
| GET    | `/model/info`     | Model card: version, features, thresholds, training data |
| POST   | `/predict`        | Score one account, returns risk band + reason codes      |
| POST   | `/predict/batch`  | Score up to 1000 accounts in one call                    |

The model artifact (`artifacts/model.cbm`) is loaded once at startup via a lifespan handler, not per request.

## Design choices that matter

**Reason codes on every prediction.** Every `/predict` response ships with the top 5 feature contributions, computed from CatBoost's SHAP values, mapped to human-readable labels ("Fast pass-through timing", "Shared device network"). An alert without a *why* is hard to act on for an analyst working a queue.

**Thresholds derived, not guessed.** The high/medium/low band boundaries are computed from the out-of-fold precision–recall curve during training (`train_model.py`), not hand-picked in the serving code. HIGH = precision >= 0.95, MEDIUM = precision >= 0.50. Stored in `artifacts/model_metadata.json` so downstream services and dashboards agree on band boundaries.

**Model versioning.** Every artifact gets a version string (`catboost-crl-YYYYMMDD-HHMMSS`) and a 16-char SHA-256 hash of the binary. Every response includes `model_version`, so a post-hoc "which model scored this alert?" question is answerable from the logs.

**Structured JSON logging.** Every log line is a single JSON object with `request_id`, `account_id`, `risk_score`, `risk_band`, `latency_ms`, and `model_version` where applicable. Drops into Loki/ELK/Datadog without regex parsing.

**Per-request tracing.** Client can send an `x-request-id` header; server echoes it in the response and stamps it on every log line for the request. If not provided, server generates a UUID.

**Server-side latency headers.** Every response includes an `x-latency-ms` header so the caller can observe per-request performance without instrumenting itself.

**Strict input validation.** Pydantic v2 schemas with `extra="forbid"`, enum literals for categorical fields, non-negative bounds on numerics, `0 <= kyc_completeness <= 1`. Schema drift fails loud (422) instead of silently degrading model quality.

**Batch endpoint with a size cap.** 1000-account limit prevents abuse and OOMs. Real AFC has both real-time and batch workflows — supporting both from one service.

## Latency (measured, not claimed)

Full serving path, `/predict` endpoint, TestClient in-process, warmed model, 200 iterations:

| Metric | Single `/predict` | `/predict/batch` (n=100) |
|-------:|:----------------:|:------------------------:|
| p50    | **5.4 ms**       | 79 ms (0.8 ms/account)   |
| p95    | 6.4 ms           | —                        |
| p99    | **8.0 ms**       | 120 ms                   |

Note the gap versus the raw model latency in `BENCHMARK.md` (0.7 ms). The difference is SHAP computation — every prediction pays for its explanation. That's the right tradeoff for AFC: 8 ms at p99 including *reasons* still fits inline scoring. At about 5.4 ms per request, one worker handles roughly 185 single predictions per second, so higher event rates need several workers or the batch endpoint. Numbers depend on the machine.

## Running it

Local:

```bash
make install
make train           # writes artifacts/
make serve           # uvicorn on :8000 with reload
```

Then:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model/info | jq
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -H 'x-request-id: demo-1' \
  -d @examples/suspicious_account.json | jq
```

Containerised:

```bash
make docker-run      # docker compose up
curl http://localhost:8000/health
```

Tests:

```bash
make test            # 15 tests covering health, predict, batch, validation
```

## What's not here yet (Phase 3+)

- **Monitoring**: score-distribution drift, feature-distribution drift, prediction-volume alerts. Prometheus metrics endpoint.
- **Retraining automation**: a scheduled job that pulls fresh labels, retrains, and either auto-promotes or opens a PR against `artifacts/`.
- **Shadow mode / A/B**: route a fraction of traffic through a candidate model without committing to it.
- **CI**: GitHub Actions to run pytest + build the Docker image on every push.

These are Phase 3, not Phase 2 — but the versioning, logging, and metadata plumbing here is what makes them tractable rather than yak-shaves.
