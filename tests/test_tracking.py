"""src/tracking.py: a no-op without mlflow, a real round-trip with it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import tracking  # noqa: E402


def test_noop_without_mlflow(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with tracking.start_run("x", params={"a": 1}, tags={"t": "v"}) as run:
        assert run is None
        tracking.log_metrics({"loss": 1.0}, step=1)


def test_round_trip(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "t-exp")
    with tracking.start_run("r1", params={"lr": 0.1}, tags={"smoke": "true"}) as run:
        tracking.log_metrics({"val_f1": 0.5, "note": "skip"}, step=1)
        tracking.log_metrics({"val_f1": 0.7}, step=2)
        run_id = run.info.run_id
    client = mlflow.MlflowClient()
    hist = client.get_metric_history(run_id, "val_f1")
    assert [(m.step, m.value) for m in hist] == [(1, 0.5), (2, 0.7)]
    assert client.get_metric_history(run_id, "note") == []
    data = client.get_run(run_id).data
    assert data.params["lr"] == "0.1" and data.tags["smoke"] == "true"
