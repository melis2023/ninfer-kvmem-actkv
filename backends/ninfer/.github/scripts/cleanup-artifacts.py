"""Remove temporary Actions transfers after all consumers of a run have stopped."""
import json
import os
from pathlib import Path
import re
import subprocess


PACKAGES = r"native-(linux|windows)-(cuda-\d+\.\d+\.\d+|universal)"


def api(path, *options):
    return subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/{path}", *options])


def items(run, kind):
    pages = json.loads(api(f"runs/{run}/{kind}?per_page=100", "--paginate", "--slurp"))
    return [item for page in pages for item in page[kind]]


def cleanup(event):
    run = event["id"]
    workflow = event["path"]
    if event["head_branch"] != "master" or event["conclusion"] not in ("success", "cancelled"):
        return
    if workflow == ".github/workflows/docs.yml" and event["event"] in ("push", "workflow_dispatch"):
        pattern = r"github-pages"
    elif workflow == ".github/workflows/master.yml" and event["event"] == "push":
        pattern = PACKAGES
    elif workflow == ".github/workflows/native-release.yml" and event["event"] == "workflow_dispatch":
        # A manual build without publication delivers its packages through Actions.
        if not any(j["name"] == "publish" and j["conclusion"] == "success" for j in items(run, "jobs")):
            return
        pattern = PACKAGES
    else:
        return

    artifacts = [a for a in items(run, "artifacts") if not a["expired"] and re.fullmatch(pattern, a["name"])]
    if not artifacts:
        return
    # A delayed completion event must not delete inputs of a retry.
    current = json.loads(api(f"runs/{run}"))
    if (current["status"] != "completed" or current["run_attempt"] != event["run_attempt"]
            or current["conclusion"] != event["conclusion"]):
        return
    for artifact in artifacts:
        api(f"artifacts/{artifact['id']}", "--method", "DELETE")
    size = sum(a["size_in_bytes"] for a in artifacts)
    print(f"Removed {len(artifacts)} transfers ({size / 2**20:.1f} MiB) from run {run}.")


if __name__ == "__main__":
    cleanup(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"])
