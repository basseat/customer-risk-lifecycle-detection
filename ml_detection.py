"""
ML-based structuring/mule detection, compared honestly against the
rules-based SQL pipeline (100% recall, 90% precision in the top-20).

Three approaches, on purpose:
1. Supervised RF (class-weighted): learns the pattern from labels.
2. Unsupervised Isolation Forest: flags anomalies WITHOUT labels; the
   realistic scenario for a novel typology nobody has confirmed yet.
3. Supervised CatBoost with native categorical handling: same numerics
   the RF sees, plus raw categoricals (initial_risk_category,
   onboarding_channel, top_channel) fed in directly rather than
   pre-encoded.

Every model is benchmarked on three things, not just accuracy:
- top-20 recall/precision (same basis as the SQL pipeline)
- training / fit time (wall clock)
- per-account prediction latency, p50 and p99 (the actual production
  metric: how long does one scoring call take?)
"""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier

df = pd.read_csv("ml_features.csv")

NUM_FEATURES = [
    "max_7d_inflow_count", "avg_7d_inflow_amount", "total_inflows",
    "total_inflow_amount", "avg_hours_to_outflow", "fast_pairs",
    "counterparty_link_count", "device_link_count", "is_lower_risk",
    "kyc_documentation_completeness",
]
CAT_FEATURES = ["initial_risk_category", "onboarding_channel", "top_channel"]

X_num = df[NUM_FEATURES].fillna(0)
X_cb = df[NUM_FEATURES + CAT_FEATURES].fillna(0)  # CatBoost tolerates ints for cats via cat_features indices
y = df["label"]
cat_idx = [X_cb.columns.get_loc(c) for c in CAT_FEATURES]

print("=" * 78)
print(f"Dataset: {len(df)} accounts, {y.sum()} positive ({y.mean():.2%})")
print("Severe class imbalance, worth naming explicitly rather than hiding it.")
print("=" * 78)

def bench_latency(predict_fn, X_source, n_iter=1000, seed=42):
    """Wall-clock per-account inference latency, p50 and p99, in microseconds.
    Simulates the production case: one account scored at a time, not batched."""
    rng = np.random.default_rng(seed)
    idxs = rng.integers(0, len(X_source), size=n_iter)
    times_us = np.empty(n_iter)
    for i, idx in enumerate(idxs):
        row = X_source.iloc[[idx]]
        t0 = time.perf_counter()
        predict_fn(row)
        times_us[i] = (time.perf_counter() - t0) * 1e6
    return np.percentile(times_us, 50), np.percentile(times_us, 99)

results = {}

# ---------------- 1. Random Forest ----------------
print("\n--- Supervised: Random Forest (class_weight='balanced') ---")
rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

t0 = time.perf_counter()
rf_oof = cross_val_predict(rf, X_num, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
rf_fit_time = time.perf_counter() - t0
# Fit once on full data purely to time single-row inference (cross_val fit time is above)
rf.fit(X_num, y)
p50, p99 = bench_latency(lambda r: rf.predict_proba(r), X_num)

df["rf_proba"] = rf_oof
top20 = df.nlargest(20, "rf_proba")
results["Random Forest"] = {
    "recall": top20["label"].sum() / y.sum(),
    "precision": top20["label"].sum() / 20,
    "pr_auc": average_precision_score(y, rf_oof),
    "fit_time_s": rf_fit_time,
    "p50_us": p50, "p99_us": p99,
}
print(f"top-20 recall={results['Random Forest']['recall']:.0%}, precision={results['Random Forest']['precision']:.0%}, "
      f"PR-AUC={results['Random Forest']['pr_auc']:.3f}, fit(cv)={rf_fit_time:.2f}s, "
      f"latency p50={p50:.0f}µs p99={p99:.0f}µs")

# ---------------- 2. Isolation Forest ----------------
print("\n--- Unsupervised: Isolation Forest (no labels) ---")
iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42, n_jobs=-1)
t0 = time.perf_counter()
iso.fit(X_num)
iso_fit_time = time.perf_counter() - t0
iso_scores = -iso.score_samples(X_num)
p50, p99 = bench_latency(lambda r: -iso.score_samples(r), X_num)

df["iso_score"] = iso_scores
top20 = df.nlargest(20, "iso_score")
results["Isolation Forest"] = {
    "recall": top20["label"].sum() / y.sum(),
    "precision": top20["label"].sum() / 20,
    "pr_auc": average_precision_score(y, iso_scores),
    "fit_time_s": iso_fit_time,
    "p50_us": p50, "p99_us": p99,
}
print(f"top-20 recall={results['Isolation Forest']['recall']:.0%}, precision={results['Isolation Forest']['precision']:.0%}, "
      f"PR-AUC={results['Isolation Forest']['pr_auc']:.3f}, fit={iso_fit_time:.2f}s, "
      f"latency p50={p50:.0f}µs p99={p99:.0f}µs")

# ---------------- 3. CatBoost with raw categoricals ----------------
print("\n--- Supervised: CatBoost (raw categoricals fed natively) ---")
def make_cb():
    return CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=6,
        cat_features=cat_idx, auto_class_weights="Balanced",
        random_seed=42, verbose=False,
    )

# out-of-fold predictions, same protocol as RF
cb_oof = np.zeros(len(df))
t0 = time.perf_counter()
for tr, te in skf.split(X_cb, y):
    m = make_cb()
    m.fit(X_cb.iloc[tr], y.iloc[tr])
    cb_oof[te] = m.predict_proba(X_cb.iloc[te])[:, 1]
cb_fit_time = time.perf_counter() - t0

cb_full = make_cb()
cb_full.fit(X_cb, y)
p50, p99 = bench_latency(lambda r: cb_full.predict_proba(r), X_cb)

df["cb_proba"] = cb_oof
top20 = df.nlargest(20, "cb_proba")
results["CatBoost"] = {
    "recall": top20["label"].sum() / y.sum(),
    "precision": top20["label"].sum() / 20,
    "pr_auc": average_precision_score(y, cb_oof),
    "fit_time_s": cb_fit_time,
    "p50_us": p50, "p99_us": p99,
}
print(f"top-20 recall={results['CatBoost']['recall']:.0%}, precision={results['CatBoost']['precision']:.0%}, "
      f"PR-AUC={results['CatBoost']['pr_auc']:.3f}, fit(cv)={cb_fit_time:.2f}s, "
      f"latency p50={p50:.0f}µs p99={p99:.0f}µs")

# ---------------- Comparison table ----------------
print("\n" + "=" * 78)
print("COMPARISON: rules-based SQL vs three ML approaches")
print("=" * 78)
print(f"{'Approach':<24}{'Recall@20':>10}{'Prec@20':>10}{'PR-AUC':>9}{'Fit(s)':>10}{'p50(µs)':>10}{'p99(µs)':>10}")
print(f"{'Rules-based SQL':<24}{'100%':>10}{'90%':>10}{'—':>9}{'—':>10}{'—':>10}{'—':>10}")
for name, r in results.items():
    print(f"{name:<24}{r['recall']:>10.0%}{r['precision']:>10.0%}{r['pr_auc']:>9.3f}"
          f"{r['fit_time_s']:>10.2f}{r['p50_us']:>10.0f}{r['p99_us']:>10.0f}")

# Dump for downstream reporting / governance log
pd.DataFrame(results).T.to_csv("model_benchmark.csv")
df.to_csv("ml_results.csv", index=False)
print("\nWritten: model_benchmark.csv, ml_results.csv")
