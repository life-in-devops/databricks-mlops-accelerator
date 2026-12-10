"""Preserve live Dev serving version and AI Gateway settings in bundle variables."""
import json
import sys
from pathlib import Path


def resolve(endpoint):
    entities = endpoint["config"]["served_entities"]
    if len(entities) != 1 or entities[0]["entity_name"] != "adb_mlops_dev.mlops.iris_classifier":
        raise ValueError("Unexpected Dev serving configuration")
    version = str(entities[0]["entity_version"])
    if not version.isdigit() or int(version) < 1:
        raise ValueError("Invalid model version")
    gateway = endpoint.get("ai_gateway")
    if not isinstance(gateway, dict) or not gateway:
        raise ValueError("Live AI Gateway configuration missing; refusing to deploy")
    # The GET response may include read-only inference table status fields.
    gateway = dict(gateway)
    if isinstance(gateway.get("inference_table_config"), dict):
        table = dict(gateway["inference_table_config"])
        for key in ("status", "state", "error_message"):
            table.pop(key, None)
        gateway["inference_table_config"] = table
    return {"model_version": version, "ai_gateway": gateway}


def main():
    endpoint = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    values = resolve(endpoint)
    path = Path(".databricks/bundle/dev/variable-overrides.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values), encoding="utf-8")
    print("Resolved Dev model version and existing AI Gateway configuration")


if __name__ == "__main__":
    main()
