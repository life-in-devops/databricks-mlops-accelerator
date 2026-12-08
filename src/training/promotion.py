import mlflow
from mlflow import MlflowClient

MODEL_NAME = "adb_mlops_dev.mlops.iris_classifier"

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

latest = max(
    versions,
    key=lambda v: int(v.version)
)

client.set_registered_model_alias(
    MODEL_NAME,
    "Champion",
    latest.version
)

print(
    f"Alias Champion moved to version {latest.version}"
)