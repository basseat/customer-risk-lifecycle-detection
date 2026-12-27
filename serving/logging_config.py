"""Structured JSON logging.

Every log line is a single JSON object so it can be ingested by any log
platform (Loki, ELK, Datadog) without parsing regex. Includes request_id
when set on the log record.
"""
import json
import logging
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Attach extras set via logger.info("...", extra={...})
        for key in ("request_id", "account_id", "model_version",
                    "risk_score", "risk_band", "latency_ms", "n_scored"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # Quiet down uvicorn's default access log; we log our own
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
