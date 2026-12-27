"""Request/response schemas for the CRL scoring service.

Pydantic v2 validators enforce type contracts at the API boundary; a fraud
model receiving unvalidated payloads is a footgun.
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


class AccountFeatures(BaseModel):
    """A single account's feature payload, matching training-time schema."""
    model_config = ConfigDict(extra="forbid")  # reject unexpected fields

    account_id: str = Field(..., description="Client-provided account identifier")

    # Numerics
    max_7d_inflow_count: float = Field(..., ge=0)
    avg_7d_inflow_amount: float = Field(..., ge=0)
    total_inflows: float = Field(..., ge=0)
    total_inflow_amount: float = Field(..., ge=0)
    avg_hours_to_outflow: float = Field(..., ge=0)
    fast_pairs: float = Field(..., ge=0)
    counterparty_link_count: float = Field(..., ge=0)
    device_link_count: float = Field(..., ge=0)
    is_lower_risk: int = Field(..., ge=0, le=1)
    kyc_documentation_completeness: float = Field(..., ge=0, le=1)

    # Categoricals
    initial_risk_category: Literal["lower_risk_sdd", "normal_risk_cdd", "higher_risk_edd"]
    onboarding_channel: Literal["app", "branch", "partner_institution"]
    top_channel: Literal["transfer", "card", "atm", "unknown"]


class ReasonCode(BaseModel):
    """One feature contribution to the score, with direction."""
    feature: str
    label: str = Field(..., description="Human-readable reason label")
    value: float | int | str = Field(..., description="Feature value for this account")
    contribution: float = Field(..., description="SHAP contribution; positive = raises risk")


class PredictionResponse(BaseModel):
    account_id: str
    risk_score: float = Field(..., ge=0, le=1, description="Model probability output")
    risk_band: Literal["high", "medium", "low"]
    action: Literal["immediate_review", "queue_review", "monitor"]
    reason_codes: list[ReasonCode] = Field(..., description="Top-5 feature contributions")
    model_version: str
    request_id: str
    latency_ms: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accounts: list[AccountFeatures] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    n_scored: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "unhealthy"]
    model_version: Optional[str] = None
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_version: str
    trained_at: str
    algorithm: str
    features: dict
    training_data: dict
    thresholds: dict
    oof_metrics: dict
