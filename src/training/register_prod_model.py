import mlflow

from mlflow import MlflowClient

DEV_MODEL = "adb_mlops_dev.mlops.iris_classifier"
PROD_MODEL = "adb_mlops_prod.mlops.iris_classifier"

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

print(f"Reading Champion from {DEV_MODEL}")

champion = client.get_model_version_by_alias(
    DEV_MODEL,
    "Champion"
)

print(
    f"Champion Version: {champion.version}"
)

print(
    f"Champion Source: {champion.source}"
)

registered = mlflow.register_model(
    model_uri=champion.source,
    name=PROD_MODEL
)

print(
    f"Registered Version: {registered.version}"
)

client.set_registered_model_alias(
    PROD_MODEL,
    "Production",
    registered.version
)

print(
    f"Production Alias -> Version {registered.version}"
)