# Model Benchmark: Which Model Would You Actually Serve?

Same dataset (5,000 accounts, 33 positives = 18 seeded structuring/mule clusters + 15 near-miss cases). Same evaluation protocol (stratified 5-fold out-of-fold predictions for the supervised models). Three axes: **accuracy**, **training cost**, **inference latency**.

## Headline

| Approach              | Recall@20 | Prec@20 | Recall@33 | Prec@33 | PR-AUC | Fit time | Latency p50 | Latency p99 |
|-----------------------|:---------:|:-------:|:---------:|:-------:|:------:|---------:|------------:|------------:|
| Rules-based SQL       |   100%    |   90%   |     —     |    —    |   —    |        — |           — |           — |
| Random Forest         |    61%    |  100%   |   100%    |  100%   | 1.000  |    2.5 s |     15.5 ms |     23.1 ms |
| Isolation Forest      |    61%    |  100%   |    91%    |   91%   | 0.965  |    0.4 s |     16.3 ms |     25.6 ms |
| **CatBoost**          |  **61%**  | **100%**|  **100%** |**100%** |**1.000**|  8.9 s  |   **0.7 ms**|   **1.1 ms**|

Latency measured as wall-clock time to score a single random account (one row), 1,000 iterations, on this machine. This simulates production single-event scoring, not batch.

## What the top-20 tie actually means

All three ML models find the same 20 accounts at the top of their score rankings, giving identical top-20 metrics. That's a sign the top-20 window is saturating with the easy positives, not that the models are equivalent. The differentiation shows up at top-33 (the natural cutoff, since there are 33 true positives) and in per-model handling of the near-miss cases:

- **Near-miss recall at top-33**: RF and CatBoost catch all 15 near-miss cases; Isolation Forest misses 3 of them.
- **PR-AUC**: RF and CatBoost score a perfect 1.000; Isolation Forest scores 0.965.

Isolation Forest remains valuable — it's the only method here that never sees a label — but if labels exist, the supervised methods dominate on the hardest cases.

## Verdict: CatBoost is the model to serve

**Accuracy is a tie between CatBoost and RF.** Both hit perfect top-33 recall and precision, both have PR-AUC = 1.000. The categorical signal that CatBoost consumes natively (particularly `top_channel`, where all 33 positives concentrate on `transfer`) is also recoverable by RF once `is_lower_risk` is one-hot-encoded, so the accuracy story doesn't separate them on this dataset.

**Latency doesn't tie.** CatBoost is ~22× faster than the sklearn RF at single-row inference (0.7 ms vs 15.5 ms at p50). Two caveats worth naming honestly:

1. Part of the sklearn gap is Python-wrapper overhead on `.predict_proba` — a serialized RF via ONNX or Treelite would close some of it. But that's exactly the point: CatBoost gives you production-grade inference performance out of the box, without needing a separate serving path.
2. Training is slower for CatBoost (8.9 s vs 2.5 s), but training happens on a schedule; inference happens per event.

For an AFC pipeline that has to score every transaction in-line (N26's real system runs at ~75k events/min per Stephania's public LinkedIn profile), a p99 of 1.1 ms vs 23 ms is not a rounding error. It's the difference between a model you can serve inline and a model you have to batch.

**Isolation Forest still earns its place** — as the label-free safety net for novel typologies nobody has confirmed yet. It's not the model to serve as the primary detector, but it's the model to run alongside as a discovery layer.

## Reproducing

```bash
pip install -r requirements.txt
python build_features.py       # or: python augment_features.py (categoricals only)
python ml_detection.py
```

Outputs: `model_benchmark.csv`, `ml_results.csv`.
