"""
Trains the production CatBoost model and persists a deployable artifact.

Outputs to artifacts/:
- model.cbm                — CatBoost native binary
- model_metadata.json      — version, timestamp, feature schema, thresholds
- oof_predictions.csv      — for downstream calibration / monitoring baseline

Thresholds for high/medium/low risk bands are derived from the 5-fold
out-of-fold PR curve, not hand-picked. See BENCHMARK.md for the rationale
on model choice.
"""
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, precision_recall_curve

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

NUM_FEATURES = [
    "max_7d_inflow_count", "avg_7d_inflow_amount", "total_inflows",
    "total_inflow_amount", "avg_hours_to_outflow", "fast_pairs",
    "counterparty_link_count", "device_link_count", "is_lower_risk",
    "kyc_documentation_completeness",
]
CAT_FEATURES = ["initial_risk_category", "onboarding_channel", "top_channel"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

MODEL_PARAMS = dict(
    iterations=50, learning_rate=0.05, depth=6,
    auto_class_weights="Balanced", random_seed=42, verbose=False,
)

def derive_thresholds(oof_scores, y):
    """Recommended thresholds from the OOF PR curve.

    HIGH   -> precision >= 0.95  (auto-block / immediate review)
    MEDIUM -> precision >= 0.50  (analyst review queue)
    LOW    -> everything else    (monitor only)

    These are starting points; ops teams retune them against their alert
    handling capacity. Stored in the artifact so downstream services and
    dashboards agree on band boundaries.
    """
    prec, rec, thresh = precision_recall_curve(y, oof_scores)
    # precision_recall_curve returns len(thresh) = len(prec) - 1
    prec_at_thresh, thresh_only = prec[:-1], thresh
    hi_mask = prec_at_thresh >= 0.95
    med_mask = prec_at_thresh >= 0.50
    hi = float(thresh_only[hi_mask].min()) if hi_mask.any() else 0.99
    med = float(thresh_only[med_mask].min()) if med_mask.any() else 0.90
    return {"high": hi, "medium": med}

def main():
    df = pd.read_csv("ml_features.csv")
    X = df[ALL_FEATURES].fillna(0)
    y = df["label"]
    cat_idx = [ALL_FEATURES.index(c) for c in CAT_FEATURES]

    print(f"Training data: {len(df)} accounts, {y.sum()} positive ({y.mean():.2%})")

    # OOF predictions for threshold derivation (same protocol as benchmark)
    print("Generating 5-fold OOF predictions for threshold calibration...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(df))
    for tr, te in skf.split(X, y):
        m = CatBoostClassifier(cat_features=cat_idx, **MODEL_PARAMS)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]

    thresholds = derive_thresholds(oof, y)
    print(f"Derived thresholds: HIGH >= {thresholds['high']:.4f}, MEDIUM >= {thresholds['medium']:.4f}")

    # Final model: fit on all data for serving
    print("Fitting final model on full data...")
    model = CatBoostClassifier(cat_features=cat_idx, **MODEL_PARAMS)
    model.fit(X, y)

    # Persist artifacts
    model_path = ARTIFACTS / "model.cbm"
    model.save_model(str(model_path))
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()[:16]

    metadata = {
        "model_version": f"catboost-crl-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_hash_sha256_16": model_hash,
        "algorithm": "CatBoostClassifier",
        "hyperparameters": MODEL_PARAMS,
        "features": {
            "numeric": NUM_FEATURES,
            "categorical": CAT_FEATURES,
            "order": ALL_FEATURES,
        },
        "training_data": {
            "n_rows": int(len(df)),
            "n_positive": int(y.sum()),
            "prevalence": float(y.mean()),
        },
        "thresholds": thresholds,
        "oof_metrics": {
            "pr_auc": float(average_precision_score(y, oof)),
        },
        "reason_code_mapping": {
            "max_7d_inflow_count": "High inflow velocity",
            "avg_7d_inflow_amount": "Elevated average inflow amount",
            "total_inflows": "High total inflow count",
            "total_inflow_amount": "High total inflow volume",
            "avg_hours_to_outflow": "Fast pass-through timing",
            "fast_pairs": "Many rapid in/out pairs",
            "counterparty_link_count": "Shared counterparty network",
            "device_link_count": "Shared device network",
            "is_lower_risk": "Simplified due diligence account",
            "kyc_documentation_completeness": "KYC documentation gaps",
            "initial_risk_category": "Initial CDD risk category",
            "onboarding_channel": "Onboarding channel signal",
            "top_channel": "Dominant transaction channel",
        },
    }

    with open(ARTIFACTS / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    pd.DataFrame({"account_id": df["account_id"], "oof_score": oof, "label": y}) \
        .to_csv(ARTIFACTS / "oof_predictions.csv", index=False)

    print(f"\nArtifacts written to {ARTIFACTS}/:")
    print(f"  model.cbm ({model_path.stat().st_size / 1024:.1f} KB, hash={model_hash})")
    print(f"  model_metadata.json (version={metadata['model_version']})")
    print(f"  oof_predictions.csv")

if __name__ == "__main__":
    main()
