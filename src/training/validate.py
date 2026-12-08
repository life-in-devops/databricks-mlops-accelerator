import mlflow

from mlflow import MlflowClient
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

MODEL_NAME = "adb_mlops_dev.mlops.iris_classifier"

mlflow.set_registry_uri("databricks-uc")

print(f"Validating model: {MODEL_NAME}")

client = MlflowClient()

# Get all model versions from Unity Catalog
model_versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

if not model_versions:
    raise Exception(
        f"No model versions found for {MODEL_NAME}"
    )

latest_version = max(
    model_versions,
    key=lambda mv: int(mv.version)
)

print(f"Latest Version: {latest_version.version}")
latest_version_details = client.get_model_version(
    MODEL_NAME,
    latest_version.version
)
print(f"Current Alias: {latest_version_details.aliases}")

# Use UC model URI
model_uri = (
    f"models:/{MODEL_NAME}/{latest_version.version}"
)

print(f"Loading model from: {model_uri}")

# Load model
loaded_model = mlflow.pyfunc.load_model(
    model_uri
)

print("Model loaded successfully")

# Validation Dataset
X, y = load_iris(return_X_y=True)

# Score
predictions = loaded_model.predict(X)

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