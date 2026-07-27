"""One-off: augment existing ml_features.csv with raw categorical columns for CatBoost.
Avoids rerunning the slow pass-through loop in build_features.py.
"""
import pandas as pd

features = pd.read_csv("ml_features.csv")
accounts = pd.read_csv("accounts.csv")
tx = pd.read_csv("transactions.csv")

cp_country_mode = tx.groupby("account_id")["counterparty_country"].agg(
    lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"
).rename("top_counterparty_country")

cp_country_nunique = tx.groupby("account_id")["counterparty_country"].nunique().rename("n_unique_counterparty_countries")

channel_mode = tx.groupby("account_id")["channel"].agg(
    lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"
).rename("top_channel")

features = features.merge(accounts[["account_id", "onboarding_channel"]], on="account_id", how="left")
features = features.merge(cp_country_mode, on="account_id", how="left")
features = features.merge(cp_country_nunique, on="account_id", how="left")
features = features.merge(channel_mode, on="account_id", how="left")

features["top_counterparty_country"] = features["top_counterparty_country"].fillna("unknown")
features["top_channel"] = features["top_channel"].fillna("unknown")
features["n_unique_counterparty_countries"] = features["n_unique_counterparty_countries"].fillna(0).astype(int)
features["onboarding_channel"] = features["onboarding_channel"].fillna("unknown")

features.to_csv("ml_features.csv", index=False)
print(f"Rows: {len(features)}, columns: {len(features.columns)}")
print("New cat columns:")
print(features[["initial_risk_category", "onboarding_channel", "top_counterparty_country", "top_channel", "n_unique_counterparty_countries"]].head())
