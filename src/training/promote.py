import mlflow

from mlflow import MlflowClient

MODEL_NAME = "adb_mlops_dev.mlops.iris_classifier"

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

print(f"Evaluating model promotion for: {MODEL_NAME}")

# Get all model versions
model_versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

if not model_versions:
    raise Exception("No model versions found")

# Latest version = Challenger
challenger = max(
    model_versions,
    key=lambda mv: int(mv.version)
)

challenger_version = challenger.version

print(f"Challenger Version: {challenger_version}")

# Get challenger run metrics
challenger_run = client.get_run(
    challenger.run_id
)

challenger_accuracy = challenger_run.data.metrics.get(
    "accuracy",
    0.0
)

print(
    f"Challenger Accuracy: {challenger_accuracy}"
)

# Look for existing Champion alias
champion_version = None
champion_accuracy = None

try:
    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        "Champion"
    )

    champion_version = champion.version

    champion_run = client.get_run(
        champion.run_id
    )

    champion_accuracy = (
        champion_run.data.metrics.get(
            "accuracy",
            0.0
        )
    )

    print(
        f"Champion Version: {champion_version}"
    )

    print(
        f"Champion Accuracy: {champion_accuracy}"
    )

except Exception:

    print(
        "No Champion model exists."
    )

# First model becomes Champion
if champion_version is None:

    client.set_registered_model_alias(
        MODEL_NAME,
        "Champion",
        challenger_version
    )

    print(
        f"Version {challenger_version} promoted as initial Champion"
    )

# Challenger beats Champion
elif challenger_accuracy > champion_accuracy:

    client.set_registered_model_alias(
        MODEL_NAME,
        "Champion",
        challenger_version
    )

    print(
        f"Promoted Version {challenger_version}"
    )

# Champion stays
else:

    print(
        f"Keeping Champion Version {champion_version}"
    )

    print(
        f"{champion_accuracy} >= {challenger_accuracy}"
    )