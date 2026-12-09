"""Production-only deployment checks and exact promotion-run output."""
import json
import os
import re
import subprocess
import sys
import time
from datetime import timedelta

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

ENDPOINT = "iris-serving-endpoint-prod"


def state_endpoints(client, root):
    try:
        with client.workspace.download(root + "/state/terraform.tfstate") as stream:
            state = json.load(stream)
    except NotFound:
        return []
    if not isinstance(state.get("resources"), list):
        raise RuntimeError("Unrecognized bundle state; inspect manually")
    return [
        instance.get("attributes", {})
        for resource in state["resources"]
        if resource.get("type") == "databricks_model_serving_endpoint"
        for instance in resource.get("instances", [])
    ]


def guard(client):
    user = client.current_user.me().user_name
    base = f"/Workspace/Users/{user}/.bundle/"
    old = state_endpoints(client, base + "databricks-mlops-accelerator/prod")
    new = state_endpoints(client, base + "databricks-mlops-accelerator-serving/prod")
    if old:
        raise RuntimeError("Legacy bundle owns a serving endpoint. Stop and migrate state manually before deploying.")
    try:
        endpoint = client.serving_endpoints.get(ENDPOINT)
    except NotFound:
        endpoint = None
    if endpoint and not any(item.get("name") == ENDPOINT for item in new):
        raise RuntimeError("Existing endpoint is not owned by the serving bundle. Stop and inspect ownership.")


def register(client):
    summary = json.loads(subprocess.check_output(
        ["databricks", "bundle", "summary", "--target", "prod", "--output", "json"],
        text=True,
    ))
    job_id = int(summary["resources"]["jobs"]["production_promotion_job"]["id"])
    run = client.jobs.run_now(job_id=job_id).result(timeout=timedelta(minutes=30))
    task = next(task for task in run.tasks if task.task_key == "promote_prod")
    output = client.jobs.get_run_output(task.run_id)
    matches = re.findall(r"^PROD_MODEL_RESULT=(.+)$", output.logs or "", re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one model result from successful promotion task")
    result = json.loads(matches[0])
    name, version = result["name"], str(result["version"])
    if not re.fullmatch(r"[\w-]+\.[\w-]+\.[\w-]+", name) or not re.fullmatch(r"[1-9][0-9]*", version):
        raise RuntimeError("Invalid registered model identity")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        stream.write(f"model_name={name}\nmodel_version={version}\n")


def verify(client):
    deadline = time.monotonic() + 1200
    while True:
        endpoint = client.serving_endpoints.get(ENDPOINT).as_dict()
        state = endpoint.get("state", {})
        entities = endpoint.get("config", {}).get("served_entities", [])
        if state.get("config_update") == "UPDATE_FAILED":
            raise RuntimeError("Serving endpoint configuration update failed")
        if (state.get("ready") == "READY"
                and state.get("config_update") == "NOT_UPDATING"
                and any(entity.get("entity_name") == os.environ["BUNDLE_VAR_model_name"]
                        and str(entity.get("entity_version")) == os.environ["BUNDLE_VAR_model_version"]
                        for entity in entities)):
            print("Serving endpoint is ready with the registered model version")
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("Serving endpoint did not become ready with expected model")
        time.sleep(15)


if __name__ == "__main__":
    {"guard": guard, "register": register, "verify": verify}[sys.argv[1]](WorkspaceClient())
