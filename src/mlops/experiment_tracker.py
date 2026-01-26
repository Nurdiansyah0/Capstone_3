from typing import Any, Dict, Optional, Protocol
from pathlib import Path
import mlflow
from src.utils.config import settings

class ExperimentTracker(Protocol):
    """Protocol for experiment tracking (strategy pattern for MLOps)."""
    
    def start_run(self, run_name: Optional[str] = None) -> Any:
        ...

    def log_params(self, params: Dict[str, Any]) -> None:
        ...

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        ...

    def log_artifact(self, local_path: str) -> None:
        ...
        
    def log_model(self, model: Any, artifact_path: str) -> None:
        ...

    def end_run(self) -> None:
        ...

class MLflowTracker:
    """Concrete implementation of ExperimentTracker using MLflow."""
    
    def __init__(self):
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.experiment_name)
        self.active_run = None

    def start_run(self, run_name: Optional[str] = None) -> Any:
        self.active_run = mlflow.start_run(run_name=run_name)
        return self.active_run

    def log_params(self, params: Dict[str, Any]) -> None:
        mlflow.log_params(params)

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        mlflow.log_metrics(metrics)

    def log_artifact(self, local_path: str) -> None:
        mlflow.log_artifact(local_path)

    def log_model(self, model: Any, artifact_path: str) -> None:
        mlflow.sklearn.log_model(model, artifact_path)

    def end_run(self) -> None:
        mlflow.end_run()
        self.active_run = None
