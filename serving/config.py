"""Env-variable driven configuration.

Twelve-factor: nothing hardcoded that might change between environments.
"""
import os
from pathlib import Path

# Where to load the model artifact from at startup
ARTIFACT_DIR = Path(os.getenv("CRL_ARTIFACT_DIR", "artifacts"))
MODEL_PATH = ARTIFACT_DIR / "model.cbm"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Service metadata for /health
SERVICE_NAME = "crl-scoring-service"
