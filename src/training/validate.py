import mlflow

from mlflow import MlflowClient
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

MODEL_NAME = "adb_mlops_dev.mlops.iris_classifier"

client = MlflowClient()

print(f"Validating model: {MODEL_NAME}")

model_versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

latest_version = max(
    model_versions,
    key=lambda mv: int(mv.version)
)

print(f"Model Version: {latest_version.version}")

model_uri = (
    f"models:/{MODEL_NAME}/{latest_version.version}"
)

model = mlflow.pyfunc.load_model(model_uri)

X, y = load_iris(return_X_y=True)

predictions = model.predict(X)

accuracy = accuracy_score(
    y,
    predictions
)

print(f"Validation Accuracy: {accuracy}")

THRESHOLD = 0.90

if accuracy < THRESHOLD:
    raise Exception(
        f"Validation failed. Accuracy={accuracy} < {THRESHOLD}"
    )

print("Validation Passed")