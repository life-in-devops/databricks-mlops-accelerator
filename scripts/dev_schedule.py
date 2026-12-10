"""Coordinate the existing Dev training schedule with bundle deployments."""
import json
import subprocess
import sys
import time

JOB_NAME = "training-job-dev"


def cli(*args):
    return json.loads(subprocess.check_output(
        ["databricks", *args, "--output", "json"], text=True))


def job_id():
    # List by exact name, reject ambiguous identities rather than modify another job.
    result = cli("jobs", "list", "--name", JOB_NAME)
    jobs = result if isinstance(result, list) else result.get("jobs", [])
    matches = [j for j in jobs if j.get("settings", {}).get("name") == JOB_NAME]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one existing Dev training job")
    return str(matches[0]["job_id"])


def set_status(jid, status):
    job = cli("jobs", "get", jid)
    schedule = job["settings"]["schedule"]
    if schedule["quartz_cron_expression"] != "0 0 2 * * ?" or schedule["timezone_id"] != "Asia/Kolkata":
        raise RuntimeError("Unexpected training schedule; refusing to modify")
    schedule = dict(schedule, pause_status=status)
    subprocess.run(["databricks", "jobs", "update", "--json",
                    json.dumps({"job_id": int(jid), "new_settings": {"schedule": schedule}})], check=True)
    if cli("jobs", "get", jid)["settings"]["schedule"]["pause_status"] != status:
        raise RuntimeError("Schedule update not confirmed")


def drain(jid):
    deadline = time.monotonic() + 3600
    # Require two consecutive empty observations to allow in-flight triggers to appear.
    empty = 0
    while time.monotonic() < deadline:
        result = cli("jobs", "list-runs", "--job-id", jid, "--active-only")
        runs = result if isinstance(result, list) else result.get("runs", [])
        empty = 0 if runs else empty + 1
        if empty >= 2:
            return
        time.sleep(15)
    raise TimeoutError("Active training runs did not drain; schedule remains paused")


if __name__ == "__main__":
    jid = job_id()
    if sys.argv[1] == "pause":
        set_status(jid, "PAUSED")
        drain(jid)
    elif sys.argv[1] == "enable":
        set_status(jid, "UNPAUSED")
    else:
        raise ValueError("Unknown action")
