import mlflow
from contextlib import contextmanager
from typing import Dict, Any


def setup_mlflow(tracking_uri: str, artifact_location: str | None = None):
    mlflow.set_tracking_uri(tracking_uri)
    if artifact_location:
        # Artifact location is set when creating experiments, here we just ensure tracking uri
        pass


def get_or_create_experiment(name: str, artifact_location: str | None = None) -> str:
    exp = mlflow.get_experiment_by_name(name)
    if exp:
        return exp.experiment_id
    return mlflow.create_experiment(name=name, artifact_location=artifact_location)


@contextmanager
def mlflow_run(experiment: str, run_name: str, tags: Dict[str, str] | None = None):
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, tags=tags):
        yield


def log_params(params: Dict[str, Any]):
    mlflow.log_params(params)


def log_metrics(metrics: Dict[str, float]):
    mlflow.log_metrics(metrics)


def log_artifact(path: str):
    mlflow.log_artifact(path)
