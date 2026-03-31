"""Experiment tracking helpers (MLflow)."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


@contextmanager
def mlflow_run(
    *,
    experiment: str,
    run_name: str,
    tracking_uri: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
) -> Iterator[Any]:
    """
    Context manager that starts an MLflow run (if MLflow installed).

    If MLflow is not installed, this becomes a no-op so scripts still run.
    """
    try:
        import mlflow  # type: ignore
    except Exception:
        yield None
        return

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    elif os.environ.get("MLFLOW_TRACKING_URI") is None:
        # Default to a stable project-local store so runs show up
        # regardless of the current working directory.
        store_dir = (Path(__file__).resolve().parents[1] / "mlruns").resolve()
        store_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"file://{store_dir}")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        yield run


def log_params(params: Dict[str, Any]) -> None:
    try:
        import mlflow  # type: ignore
    except Exception:
        return

    # MLflow params must be simple (string/number/bool); coerce safely.
    safe: Dict[str, Any] = {}
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            safe[k] = v
        else:
            safe[k] = str(v)
    if safe:
        mlflow.log_params(safe)


def log_metrics(metrics: Dict[str, float]) -> None:
    try:
        import mlflow  # type: ignore
    except Exception:
        return
    if metrics:
        mlflow.log_metrics(metrics)


def log_model_artifact(model_path: Path, artifact_path: str = "model") -> None:
    try:
        import mlflow  # type: ignore
    except Exception:
        return
    if model_path.exists():
        mlflow.log_artifact(str(model_path), artifact_path=artifact_path)

