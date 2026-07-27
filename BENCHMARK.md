# Model Benchmark: Which Model Would You Actually Serve?

Same dataset (5,000 accounts, 33 positives = 18 seeded structuring/mule clusters + 15 near-miss cases). Same evaluation protocol (stratified 5-fold out-of-fold predictions for the supervised models). Four axes: **accuracy**, **fit cost**, **inference latency**, **native categorical handling**.

## Headline

| Approach              | R@20 | P@20 | R@33 | P@33 | PR-AUC | Fit time | p50 latency | p99 latency |
|-----------------------|:----:|:----:|:----:|:----:|:------:|---------:|------------:|------------:|
| Rules-based SQL       | 100% |  90% |   —  |   —  |    —   |        — |           — |           — |
| RF (numerics only)    |  61% | 100% | 100% | 100% |  1.000 |    2.8 s |     17.1 ms |     21.3 ms |
| RF (+ one-hot cats)   |  61% | 100% | 100% | 100% |  1.000 |    2.4 s |     17.4 ms |     21.9 ms |
| Isolation Forest      |  61% | 100% |  91% |  91% |  0.965 |    0.4 s |     16.1 ms |     22.7 ms |
| **CatBoost (iter=50)**| **61%**|**100%**|**100%**|**100%**| **1.000** | **0.95 s** | **0.7 ms** | **1.1 ms** |

Latency measured as wall-clock time to score a single random account (1 row), 1,000 iterations per model. Simulates production single-event scoring, not batch.

R@K, P@K = recall and precision when we alert on the top-K accounts by model score. K=33 is the natural cutoff since there are 33 true positives.

## What tightening the comparison changed

Three things were added after the first pass, each to close a fair-comparison gap:

**RF with one-hot-encoded categoricals.** If CatBoost's edge over RF were really "it gets to see `top_channel` and RF doesn't," then giving RF the same categoricals (via one-hot) should close the gap. It didn't move the needle: RF hits PR-AUC = 1.000 either way. On this dataset, the numerics alone saturate the accuracy ceiling. So CatBoost's native cat handling isn't providing an accuracy edge here — but importantly, it's not losing anything either, and on datasets with high-cardinality categoricals (thousands of merchant IDs, device fingerprints), the story would flip.

**Precision–recall curves** (see `pr_curves.png`). Discrete top-K metrics hide what the models actually agree on. The curves show the three supervised models tracking each other closely across most of the recall range; Isolation Forest sags noticeably at higher recall because it misses the hardest near-miss cases.

**CatBoost iterations sweep.** At `iterations` in {50, 100, 200, 300}, PR-AUC stays at the 1.000 ceiling in every setting. Picking the smallest ensemble (50 iterations) cuts fit time from 8.9 s to 0.95 s without changing accuracy. Inference latency is essentially unchanged at this scale (dominated by CatBoost's per-call overhead, not tree traversal), but training now costs a third of what RF costs — flipping what was a CatBoost disadvantage in the first pass.

## Verdict: CatBoost (iter=50) is the model to serve

**Accuracy is a three-way tie between CatBoost and both RF variants.** All hit perfect top-33 recall and precision with PR-AUC = 1.000. The tied score means the "which model" decision is decided on production-fitness axes, not accuracy.

**Latency doesn't tie.** CatBoost is ~25× faster than sklearn RF at single-row inference (0.7 ms vs 17.1 ms at p50). Two things worth naming honestly:

1. Part of sklearn's overhead is Python-wrapper cost on `.predict_proba` — a serialized RF via ONNX or Treelite would close some of it. But that's exactly the point: CatBoost gives you production-grade inference performance *out of the box*, without needing a separate serving path.
2. Training is now also faster for CatBoost (0.95 s vs 2.4 s for RF+cats). That was a CatBoost disadvantage in the first pass; the iterations sweep flipped it.

For an AFC pipeline that has to score every transaction in-line (N26's real system runs at ~75k events/min per Stephania's public profile), a p99 of 1.1 ms vs 22 ms is not a rounding error. It's the difference between a model you can serve inline and a model you have to batch.

**Isolation Forest still earns its place** — as the label-free safety net for novel typologies nobody has confirmed yet. It's not the model to serve as the primary detector, but it's the model to run alongside as a discovery layer.

## Reproducing

```bash
pip install -r requirements.txt
python build_features.py       # or: python augment_features.py (categoricals only)
python ml_detection.py
```

Outputs: `model_benchmark.csv`, `ml_results.csv`, `pr_curves.png`.
