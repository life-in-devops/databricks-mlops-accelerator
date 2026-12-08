import mlflow

from mlflow import MlflowClient

MODEL_NAME = "adb_mlops_dev.mlops.iris_classifier"

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

print("=" * 60)
print(f"Model: {MODEL_NAME}")
print("=" * 60)

#
# Fetch all model versions
#
versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

if not versions:
    raise Exception(
        f"No versions found for {MODEL_NAME}"
    )

#
# Latest model becomes Challenger
#
challenger = max(
    versions,
    key=lambda v: int(v.version)
)

challenger_version = challenger.version

challenger_run = client.get_run(
    challenger.run_id
)

challenger_accuracy = (
    challenger_run.data.metrics.get(
        "accuracy",
        0.0
    )
)

print(
    f"Challenger Version : {challenger_version}"
)

print(
    f"Challenger Accuracy: {challenger_accuracy}"
)

#
# Get current Champion
#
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
        f"Champion Version  : {champion_version}"
    )

    print(
        f"Champion Accuracy : {champion_accuracy}"
    )

except Exception:

    champion = None
    champion_version = None
    champion_accuracy = None

#
# First registration
#
if champion is None:

    client.set_registered_model_alias(
        MODEL_NAME,
        "Champion",
        challenger_version
    )

    print(
        f"Initialized Champion -> Version {challenger_version}"
    )

    exit(0)

#
# Ignore if same version
#
if str(challenger_version) == str(champion_version):

    print(
        "Latest version is already Champion"
    )

    exit(0)

#
# Assign Challenger alias
#
client.set_registered_model_alias(
    MODEL_NAME,
    "Challenger",
    challenger_version
)

print(
    f"Assigned Challenger -> Version {challenger_version}"
)

#
# Compare metrics
#
print()
print("Comparing models...")
print()

if challenger_accuracy > champion_accuracy:

    print(
        "Challenger wins."
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        "Champion",
        challenger_version
    )

    print(
        f"Champion moved to Version {challenger_version}"
    )

else:

    print(
        "Champion remains unchanged."
    )

    print(
        f"Champion Version {champion_version}"
    )

print()
print("Promotion completed.")