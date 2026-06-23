"""Shared MLflow setup so every eval run logs to the same tracking store."""
from __future__ import annotations

import mlflow

from src.config import settings


def configure_mlflow(experiment: str = "filings-reasoning-engine", tracking_uri: str | None = None) -> None:
    mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment)
