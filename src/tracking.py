"""Optional MLflow tracking. Every function is a no-op when mlflow is not installed."""

from __future__ import annotations

import contextlib
import numbers
import os
from pathlib import Path


def setup():
    """Point mlflow at the tracking store and experiment; return the module (None if absent)."""
    try:
        import mlflow
    except ImportError:
        return None
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        Path("mlruns").mkdir(exist_ok=True)
        uri = "sqlite:///mlruns/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "skin-lesion"))
    return mlflow


@contextlib.contextmanager
def start_run(run_name, params=None, tags=None):
    mlflow = setup()
    if mlflow is None:
        yield None
        return
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        mlflow.log_params({k: str(v) for k, v in (params or {}).items()})
        yield run


def log_metrics(metrics: dict, step=None) -> None:
    try:
        import mlflow
    except ImportError:
        return
    if mlflow.active_run() is None:
        return
    numeric = {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, numbers.Real) and not isinstance(v, bool)
    }
    mlflow.log_metrics(numeric, step=step)
