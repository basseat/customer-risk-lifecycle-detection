"""Model loading + prediction with SHAP-based reason codes.

The model artifact is loaded once at process startup, not per request.
SHAP values are computed for every prediction so alerts always ship with
a "why"; an unexplained fraud alert is useless to an analyst on shift.
"""
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from . import config
from .schemas import AccountFeatures, ReasonCode

logger = logging.getLogger(__name__)


class ScoringModel:
    """Loaded CatBoost model + metadata, ready to score."""

    def __init__(self, model_path: Path, metadata_path: Path):
        self._model = CatBoostClassifier()
        self._model.load_model(str(model_path))
        with open(metadata_path) as f:
            self.metadata: dict[str, Any] = json.load(f)

        self.feature_order: list[str] = self.metadata["features"]["order"]
        self.cat_features: list[str] = self.metadata["features"]["categorical"]
        self.cat_indices: list[int] = [self.feature_order.index(c) for c in self.cat_features]
        self.thresholds: dict[str, float] = self.metadata["thresholds"]
        self.reason_labels: dict[str, str] = self.metadata["reason_code_mapping"]
        self.version: str = self.metadata["model_version"]

        logger.info(
            "Model loaded",
            extra={"model_version": self.version},
        )

    def _features_to_frame(self, accounts: list[AccountFeatures]) -> pd.DataFrame:
        rows = [{f: getattr(a, f) for f in self.feature_order} for a in accounts]
        return pd.DataFrame(rows, columns=self.feature_order)

    def _band(self, score: float) -> tuple[str, str]:
        if score >= self.thresholds["high"]:
            return "high", "immediate_review"
        if score >= self.thresholds["medium"]:
            return "medium", "queue_review"
        return "low", "monitor"

    def _reason_codes(self, X: pd.DataFrame, values: np.ndarray, top_k: int = 5) -> list[list[ReasonCode]]:
        """Compute SHAP contributions and return top-K per row by |contribution|.

        CatBoost's SHAP output shape: (n_rows, n_features + 1).
        The last column is the expected value (bias), which we drop.
        """
        pool = Pool(X, cat_features=self.cat_indices)
        shap = self._model.get_feature_importance(pool, type="ShapValues")
        contribs = shap[:, :-1]  # drop expected_value column

        results = []
        for i, row in enumerate(contribs):
            order = np.argsort(-np.abs(row))[:top_k]
            codes = [
                ReasonCode(
                    feature=self.feature_order[j],
                    label=self.reason_labels.get(self.feature_order[j], self.feature_order[j]),
                    value=X.iloc[i][self.feature_order[j]],
                    contribution=float(row[j]),
                )
                for j in order
            ]
            results.append(codes)
        return results

    def predict(self, accounts: list[AccountFeatures]) -> list[dict]:
        """Score a batch (of one or more) and return raw prediction dicts."""
        X = self._features_to_frame(accounts)
        pool = Pool(X, cat_features=self.cat_indices)
        scores = self._model.predict_proba(pool)[:, 1]
        reasons = self._reason_codes(X, scores)

        out = []
        for acc, score, reason_list in zip(accounts, scores, reasons):
            band, action = self._band(float(score))
            out.append({
                "account_id": acc.account_id,
                "risk_score": float(score),
                "risk_band": band,
                "action": action,
                "reason_codes": reason_list,
            })
        return out


# Module-level singleton, loaded once at app startup
_model_instance: ScoringModel | None = None


def get_model() -> ScoringModel:
    global _model_instance
    if _model_instance is None:
        raise RuntimeError("Model not loaded — call load_model() at startup")
    return _model_instance


def load_model() -> ScoringModel:
    global _model_instance
    _model_instance = ScoringModel(config.MODEL_PATH, config.METADATA_PATH)
    return _model_instance


def unload_model() -> None:
    """For test isolation."""
    global _model_instance
    _model_instance = None
