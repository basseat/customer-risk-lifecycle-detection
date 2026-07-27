"""
ML-based structuring/mule detection, compared honestly against the
rules-based SQL pipeline (100% recall, 90% precision in the top-20).

Four approaches, on purpose:
1. Random Forest (numerics only): supervised baseline, no categorical info.
2. Random Forest + one-hot cats: same categoricals CatBoost sees, encoded.
   This isolates whether CatBoost's edge is *native* cat handling or just
   more features.
3. Isolation Forest: unsupervised, no labels; realistic scenario for a
   novel typology nobody has confirmed yet.
4. CatBoost: raw categoricals fed directly via cat_features=, with a
   light hyperparameter check to find the smallest `iterations` that
   keeps PR-AUC at its ceiling (fewer trees = faster inference).

Every model is benchmarked on:
- top-K recall/precision at K in {20, 33} (33 = total positives)
- PR-AUC over the full threshold sweep
- fit time (wall clock)
- per-account inference latency, p50 and p99, single-row scoring

Artifacts: model_benchmark.csv, pr_curves.png, ml_results.csv.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, precision_recall_curve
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
X_full = df[NUM_FEATURES + CAT_FEATURES].fillna(0)
y = df["label"]
cat_idx = [X_full.columns.get_loc(c) for c in CAT_FEATURES]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("=" * 78)
print(f"Dataset: {len(df)} accounts, {y.sum()} positive ({y.mean():.2%})")
print("Severe class imbalance, worth naming explicitly rather than hiding it.")
print("=" * 78)

def bench_latency(predict_fn, X_source, n_iter=1000, seed=42):
    """Wall-clock per-account inference latency, p50 and p99, microseconds.
    Simulates production: one account scored at a time, not batched."""
    rng = np.random.default_rng(seed)
    idxs = rng.integers(0, len(X_source), size=n_iter)
    times_us = np.empty(n_iter)
    for i, idx in enumerate(idxs):
        row = X_source.iloc[[idx]]
        t0 = time.perf_counter()
        predict_fn(row)
        times_us[i] = (time.perf_counter() - t0) * 1e6
    return np.percentile(times_us, 50), np.percentile(times_us, 99)

def top_k(scores, k):
    order = np.argsort(-scores)[:k]
    hits = y.iloc[order].sum()
    return hits / y.sum(), hits / k

results, oof_scores = {}, {}

# ---------------- 1. Random Forest (numerics only) ----------------
print("\n--- 1. Random Forest, numerics only ---")
rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                            random_state=42, n_jobs=-1)
t0 = time.perf_counter()
rf_oof = cross_val_predict(rf, X_num, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
rf_fit = time.perf_counter() - t0
rf.fit(X_num, y)
p50, p99 = bench_latency(lambda r: rf.predict_proba(r), X_num)
oof_scores["RF (numerics)"] = rf_oof
r20, p20 = top_k(rf_oof, 20); r33, p33 = top_k(rf_oof, 33)
results["RF (numerics)"] = dict(r20=r20, p20=p20, r33=r33, p33=p33,
                                 pr_auc=average_precision_score(y, rf_oof),
                                 fit_s=rf_fit, p50_us=p50, p99_us=p99)

# ---------------- 2. Random Forest + one-hot cats ----------------
print("--- 2. Random Forest + one-hot categoricals ---")
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
], remainder="passthrough")
rf_cat_pipe = Pipeline([("pre", pre),
                        ("rf", RandomForestClassifier(n_estimators=200,
                                                       class_weight="balanced",
                                                       random_state=42, n_jobs=-1))])
t0 = time.perf_counter()
rf_cat_oof = cross_val_predict(rf_cat_pipe, X_full, y, cv=skf,
                                method="predict_proba", n_jobs=-1)[:, 1]
rf_cat_fit = time.perf_counter() - t0
rf_cat_pipe.fit(X_full, y)
p50, p99 = bench_latency(lambda r: rf_cat_pipe.predict_proba(r), X_full)
oof_scores["RF (+cats)"] = rf_cat_oof
r20, p20 = top_k(rf_cat_oof, 20); r33, p33 = top_k(rf_cat_oof, 33)
results["RF (+cats)"] = dict(r20=r20, p20=p20, r33=r33, p33=p33,
                              pr_auc=average_precision_score(y, rf_cat_oof),
                              fit_s=rf_cat_fit, p50_us=p50, p99_us=p99)

# ---------------- 3. Isolation Forest (unsupervised) ----------------
print("--- 3. Isolation Forest, no labels ---")
iso = IsolationForest(n_estimators=200, contamination=0.02,
                      random_state=42, n_jobs=-1)
t0 = time.perf_counter()
iso.fit(X_num)
iso_fit = time.perf_counter() - t0
iso_scores = -iso.score_samples(X_num)
p50, p99 = bench_latency(lambda r: -iso.score_samples(r), X_num)
oof_scores["IsoForest"] = iso_scores
r20, p20 = top_k(iso_scores, 20); r33, p33 = top_k(iso_scores, 33)
results["IsoForest"] = dict(r20=r20, p20=p20, r33=r33, p33=p33,
                             pr_auc=average_precision_score(y, iso_scores),
                             fit_s=iso_fit, p50_us=p50, p99_us=p99)

# ---------------- 4. CatBoost with hyperparameter check ----------------
print("--- 4. CatBoost, iterations sweep for smallest ensemble at ceiling PR-AUC ---")
def make_cb(iterations):
    return CatBoostClassifier(
        iterations=iterations, learning_rate=0.05, depth=6,
        cat_features=cat_idx, auto_class_weights="Balanced",
        random_seed=42, verbose=False,
    )

def cv_pr_auc(iterations):
    oof = np.zeros(len(df))
    for tr, te in skf.split(X_full, y):
        m = make_cb(iterations)
        m.fit(X_full.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X_full.iloc[te])[:, 1]
    return average_precision_score(y, oof), oof

sweep = {}
for iters in [50, 100, 200, 300]:
    ap, oof = cv_pr_auc(iters)
    sweep[iters] = (ap, oof)
    print(f"    iterations={iters:>4}: PR-AUC={ap:.4f}")

ceiling = max(ap for ap, _ in sweep.values())
best_iters = min(k for k, (ap, _) in sweep.items() if ap >= ceiling - 1e-6)
print(f"    → picking iterations={best_iters} (smallest ensemble at PR-AUC ceiling {ceiling:.4f})")

cb_oof = sweep[best_iters][1]
# Timing: cross-val fit time for the chosen setting, then full fit + latency
t0 = time.perf_counter()
for tr, te in skf.split(X_full, y):
    m = make_cb(best_iters); m.fit(X_full.iloc[tr], y.iloc[tr])
cb_fit = time.perf_counter() - t0
cb_full = make_cb(best_iters); cb_full.fit(X_full, y)
p50, p99 = bench_latency(lambda r: cb_full.predict_proba(r), X_full)
oof_scores[f"CatBoost (iter={best_iters})"] = cb_oof
r20, p20 = top_k(cb_oof, 20); r33, p33 = top_k(cb_oof, 33)
results[f"CatBoost (iter={best_iters})"] = dict(
    r20=r20, p20=p20, r33=r33, p33=p33,
    pr_auc=average_precision_score(y, cb_oof),
    fit_s=cb_fit, p50_us=p50, p99_us=p99,
)

# ---------------- Comparison table ----------------
print("\n" + "=" * 90)
print("COMPARISON")
print("=" * 90)
h = f"{'Approach':<24}{'R@20':>7}{'P@20':>7}{'R@33':>7}{'P@33':>7}{'PR-AUC':>9}{'Fit(s)':>9}{'p50µs':>9}{'p99µs':>9}"
print(h); print("-" * len(h))
print(f"{'Rules-based SQL':<24}{'100%':>7}{'90%':>7}{'—':>7}{'—':>7}{'—':>9}{'—':>9}{'—':>9}{'—':>9}")
for name, r in results.items():
    print(f"{name:<24}{r['r20']:>7.0%}{r['p20']:>7.0%}{r['r33']:>7.0%}{r['p33']:>7.0%}"
          f"{r['pr_auc']:>9.3f}{r['fit_s']:>9.2f}{r['p50_us']:>9.0f}{r['p99_us']:>9.0f}")

# ---------------- PR curves ----------------
fig, ax = plt.subplots(figsize=(9, 6))
for name, scores in oof_scores.items():
    prec, rec, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)
    ax.plot(rec, prec, label=f"{name}  (AP={ap:.3f})", linewidth=2)
ax.axhline(y.mean(), linestyle="--", color="grey", alpha=0.5,
           label=f"baseline (prevalence = {y.mean():.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision–Recall curves (5-fold out-of-fold predictions)")
ax.legend(loc="lower left"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("pr_curves.png", dpi=150)
print("\nWritten: pr_curves.png")

pd.DataFrame(results).T.to_csv("model_benchmark.csv")
for name, scores in oof_scores.items():
    df[f"score__{name}"] = scores
df.to_csv("ml_results.csv", index=False)
print("Written: model_benchmark.csv, ml_results.csv")
