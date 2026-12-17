"""MLflow runtime — reads real tracking data from the project's mlflow.db.

Nothing here fabricates runs or metrics: every value displayed comes from the
existing MLflow tracking store. If the store is missing, endpoints degrade to
a helpful message instead of fake information.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

BASE_DIR = Path(__file__).resolve().parent
MLFLOW_DB = BASE_DIR / "mlflow.db"
MLRUNS_DIR = BASE_DIR / "mlruns"
DEFAULT_EXPERIMENT = "Pakistan-WeatherWatch-PyTorch"


def mlflow_available() -> bool:
    return MLFLOW_DB.exists() or MLRUNS_DIR.exists()


def _tracking_uri() -> str:
    if MLFLOW_DB.exists():
        return f"sqlite:///{MLFLOW_DB.as_posix()}"
    return MLRUNS_DIR.as_posix()


@lru_cache(maxsize=1)
def get_client():
    if not mlflow_available():
        return None
    try:
        mlflow.set_tracking_uri(_tracking_uri())
        return MlflowClient(tracking_uri=_tracking_uri())
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_experiments() -> list:
    client = get_client()
    if client is None:
        return []
    experiments = []
    try:
        for exp in client.search_experiments():
            if exp.name.lower() in ("default",):
                continue
            experiments.append({
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "stage": exp.lifecycle_stage,
                "location": exp.artifact_location,
            })
    except Exception:
        return []
    return experiments


@lru_cache(maxsize=8)
def get_runs(experiment_id: str) -> list:
    client = get_client()
    if client is None:
        return []
    runs = []
    try:
        for run in client.search_runs(
            [experiment_id], order_by=["attributes.start_time DESC"]
        ):
            runs.append({
                "run_id": run.info.run_id,
                "run_name": run.data.tags.get("mlflow.runName", "—"),
                "status": run.info.status,
                "start_time": run.info.start_time,
                "duration_ms": (
                    run.info.end_time - run.info.start_time
                    if run.info.end_time else None
                ),
                "params": dict(sorted(run.data.params.items())),
                "metrics": dict(sorted(run.data.metrics.items())),
                "artifact_uri": run.info.artifact_uri,
            })
    except Exception:
        return []
    return runs


@lru_cache(maxsize=8)
def get_run_metrics_history(run_id: str) -> dict:
    """Per-step metric history (train_mse / validation_mse per epoch)."""
    client = get_client()
    if client is None:
        return {}
    history: dict = {}
    try:
        run = client.get_run(run_id)
        for metric_name in run.data.metrics.keys():
            points = client.get_metric_history(run_id, metric_name)
            history[metric_name] = [
                {"step": p.step, "value": p.value} for p in points
            ]
        # keep epoch curves small and ordered
        for name in history:
            history[name] = sorted(history[name], key=lambda p: p["step"])
    except Exception:
        return {}
    return history


@lru_cache(maxsize=4)
def get_logged_models(experiment_id: str) -> list:
    client = get_client()
    if client is None:
        return []
    models = []
    try:
        for m in client.search_logged_models(experiment_ids=[experiment_id]):
            models.append({
                "name": m.name,
                "model_id": m.model_id,
                "status": "READY" if m.status == 2 else str(m.status),
                "source_run_id": m.source_run_id,
            })
    except Exception:
        return []
    return models


def store_info() -> dict:
    db = MLFLOW_DB.exists()
    runs_dir = MLRUNS_DIR.exists()
    return {
        "available": db or runs_dir,
        "backend": "SQLite (mlflow.db)" if db else (
            "Local file store (mlruns/)" if runs_dir else "Not found"
        ),
        "tracking_uri": _tracking_uri(),
    }
