"""MLflow runtime stub — MLflow tracking store is not bundled in serverless runtime.

Preserves expected function signatures and return shapes so callers degrade
cleanly when mlflow.db / mlruns are absent or mlflow is not installed.
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MLFLOW_DB = BASE_DIR / "mlflow.db"
MLRUNS_DIR = BASE_DIR / "mlruns"
DEFAULT_EXPERIMENT = "Pakistan-WeatherWatch-PyTorch"


def mlflow_available() -> bool:
    return False


def _tracking_uri() -> str:
    if MLFLOW_DB.exists():
        return f"sqlite:///{MLFLOW_DB.as_posix()}"
    return MLRUNS_DIR.as_posix()


def get_client():
    return None


def get_experiments() -> list:
    return []


def get_runs(experiment_id: str) -> list:
    return []


def get_run_metrics_history(run_id: str) -> dict:
    return {}


def get_logged_models(experiment_id: str) -> list:
    return []


def store_info() -> dict:
    return {
        "available": False,
        "backend": "Unavailable (MLflow removed for serverless bundle)",
        "tracking_uri": _tracking_uri(),
    }
