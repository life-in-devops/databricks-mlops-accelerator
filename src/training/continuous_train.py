"""Dev-only continuous training, exact-version validation and serving reconciliation."""
import os
import time
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import DataframeSplitInput, ServedEntityInput

MODEL = "adb_mlops_dev.mlops.iris_classifier"
ENDPOINT = "iris-serving-endpoint-dev"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def wait_ready(w, version):
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        ep = w.serving_endpoints.get(ENDPOINT).as_dict()
        state = ep.get("state", {})
        if state.get("config_update") == "UPDATE_FAILED":
            raise RuntimeError("Endpoint update failed")
        entities = ep.get("config", {}).get("served_entities", [])
        if (state.get("ready") == "READY" and state.get("config_update") == "NOT_UPDATING"
                and len(entities) == 1 and str(entities[0].get("entity_version")) == version):
            return
        time.sleep(15)
    raise TimeoutError("Endpoint not ready")


def smoke(w, X):
    result = w.serving_endpoints.query(
        name=ENDPOINT,
        dataframe_split=DataframeSplitInput(columns=FEATURES, data=X.iloc[:3].values.tolist()),
    )
    if result.predictions is None or len(result.predictions) != 3:
        raise RuntimeError("Unexpected smoke test response")


def main():
    w = WorkspaceClient()
    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient()
    # Preserve the existing experiment, deriving its owner from the run identity.
    mlflow.set_experiment(f"/Users/{w.current_user.me().user_name}/databricks-mlops-accelerator")
    X, y = load_iris(return_X_y=True)
    X = pd.DataFrame(X, columns=FEATURES)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        # Preserve the existing ndarray serving signature.
        model.fit(X_train.to_numpy(), y_train)
        mlflow.log_params({"n_estimators": 100, "random_state": 42, "test_size": 0.2})
        mlflow.log_metric("accuracy", model.score(X_test.to_numpy(), y_test))
        info = mlflow.sklearn.log_model(
            sk_model=model, artifact_path="model",
            signature=infer_signature(X_train.to_numpy(), model.predict(X_train.to_numpy())),
            input_example=X_train.iloc[:5])
        registered = mlflow.register_model(info.model_uri, MODEL)
        version = str(registered.version)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            status = client.get_model_version(MODEL, version).status
            if status == "READY":
                break
            if status == "FAILED_REGISTRATION":
                raise RuntimeError("Candidate registration failed")
            time.sleep(10)
        else:
            raise TimeoutError("Candidate not ready")
        candidate = mlflow.pyfunc.load_model(f"models:/{MODEL}/{version}")
        score = accuracy_score(y_test, candidate.predict(X_test.to_numpy()))
        mlflow.log_metric("validation_accuracy", score)
        if score < 0.90:
            raise RuntimeError(f"Candidate failed quality gate: {score}")
        try:
            champion = client.get_model_version_by_alias(MODEL, "Champion")
        except MlflowException as exc:
            # Existing deployment is expected to have a Champion. Never bootstrap on an error.
            raise RuntimeError("Cannot resolve existing Champion; inspect registry") from exc
        old_version = str(champion.version)
        old_model = mlflow.pyfunc.load_model(f"models:/{MODEL}/{old_version}")
        old_score = accuracy_score(y_test, old_model.predict(X_test.to_numpy()))
        mlflow.log_metric("champion_validation_accuracy", old_score)
        client.set_registered_model_alias(MODEL, "Challenger", version)
        approved = version if score > old_score else old_version
        ep = w.serving_endpoints.get(ENDPOINT).as_dict()
        entities = ep.get("config", {}).get("served_entities", [])
        if len(entities) != 1 or entities[0].get("entity_name") != MODEL:
            raise RuntimeError("Unexpected serving configuration; refusing to overwrite")
        entity = entities[0]
        if ep.get("state", {}).get("config_update") != "NOT_UPDATING":
            raise RuntimeError("Endpoint update already in progress")
        if str(entity["entity_version"]) != approved:
            # Only change the model version; preserve entity name and compute settings.
            fields = {k: entity[k] for k in ("name", "entity_name", "workload_size",
                      "scale_to_zero_enabled", "workload_type", "environment_vars",
                      "instance_profile_arn", "min_provisioned_concurrency",
                      "max_provisioned_concurrency") if entity.get(k) is not None}
            fields["entity_version"] = approved
            w.serving_endpoints.update_config(
                name=ENDPOINT, served_entities=[ServedEntityInput.from_dict(fields)])
        wait_ready(w, approved)
        smoke(w, X_test)
        if approved != old_version:
            if str(client.get_model_version_by_alias(MODEL, "Champion").version) != old_version:
                raise RuntimeError("Champion changed concurrently; inspect endpoint")
            client.set_registered_model_alias(MODEL, "Champion", approved)
        print(f"Candidate={version}, candidate_accuracy={score}, champion_accuracy={old_score}, approved={approved}")


if __name__ == "__main__":
    main()
