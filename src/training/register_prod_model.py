import json
import time

import mlflow
from mlflow import MlflowClient

DEV_MODEL = "adb_mlops_dev.mlops.iris_classifier"
PROD_MODEL = "adb_mlops_prod.mlops.iris_classifier"

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

champion = client.get_model_version_by_alias(DEV_MODEL, "Champion")
print(f"Champion Version: {champion.version}")

registered = mlflow.register_model(
    model_uri=champion.source,
    name=PROD_MODEL,
    await_registration_for=0,
)
version = str(registered.version)
deadline = time.monotonic() + 600
while True:
    model = client.get_model_version(PROD_MODEL, version)
    if model.status == "READY":
        break
    if model.status == "FAILED_REGISTRATION":
        raise RuntimeError(f"Registration failed: {model.status_message}")
    if time.monotonic() >= deadline:
        raise TimeoutError(f"Model {PROD_MODEL}/{version} not ready")
    time.sleep(10)

client.set_registered_model_alias(PROD_MODEL, "Production", version)
print("PROD_MODEL_RESULT=" + json.dumps({"name": PROD_MODEL, "version": version}), flush=True)
