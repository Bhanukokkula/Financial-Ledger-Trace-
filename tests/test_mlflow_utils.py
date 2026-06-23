import mlflow

from src.mlflow_utils import configure_mlflow


def test_configure_mlflow_logs_a_run(tmp_path):
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(experiment="test-experiment", tracking_uri=tracking_uri)
    with mlflow.start_run():
        mlflow.log_metric("smoke", 1.0)
    assert mlflow.get_tracking_uri() == tracking_uri
