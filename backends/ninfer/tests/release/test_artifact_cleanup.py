"""Check which Actions artifacts can be removed after a workflow ends."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / ".github/scripts/cleanup-artifacts.py"
SPEC = importlib.util.spec_from_file_location("cleanup_artifacts", SCRIPT)
CLEANUP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLEANUP)


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.event = dict(id=45, run_attempt=2, path=".github/workflows/master.yml",
                          event="push", head_branch="master", conclusion="success")
        self.current = dict(status="completed", run_attempt=2, conclusion="success")
        self.jobs = []
        self.deleted = []
        names = [f"native-{os}-{variant}" for os in ("linux", "windows")
                 for variant in ("cuda-12.9.2", "cuda-13.4.3", "universal")]
        names.extend(["github-pages", "linux-logs-12.9.2-package", "native-other", "native-linux-universal.old"])
        self.artifacts = [dict(id=i, name=name, size_in_bytes=100, expired=False) for i, name in enumerate(names)]
        self.enterContext(patch.object(CLEANUP, "api", self.api))

    def api(self, path, *args):
        if path == "runs/45":
            return json.dumps(self.current)
        if path == "runs/45/jobs?per_page=100":
            return json.dumps([{"jobs": self.jobs}])
        if path == "runs/45/artifacts?per_page=100":
            return json.dumps([{"artifacts": self.artifacts[:2]}, {"artifacts": self.artifacts[2:]}])
        self.assertEqual(args, ("--method", "DELETE"))
        self.assertTrue(path.startswith("artifacts/"))
        self.deleted.append(int(path.split("/")[1]))

    def test_release_removes_only_six_transfers(self):
        CLEANUP.cleanup(self.event)
        self.assertEqual(self.deleted, list(range(6)))

    def test_cancelled_run_removes_partial_set(self):
        self.current["conclusion"] = "cancelled"
        self.artifacts = self.artifacts[:2]
        self.artifacts[0]["expired"] = True
        CLEANUP.cleanup(self.event | {"conclusion": "cancelled"})
        self.assertEqual(self.deleted, [1])

    def test_docs_only_remove_the_site(self):
        CLEANUP.cleanup(self.event | {"path": ".github/workflows/docs.yml"})
        self.assertEqual(self.deleted, [6])

    def test_failure_retry_and_unrelated_runs_keep_their_files(self):
        for change in (dict(conclusion="failure"), dict(event="pull_request"), dict(head_branch="dev/test"),
                       dict(path=".github/workflows/ci.yml"), dict(run_attempt=1)):
            CLEANUP.cleanup(self.event | change)
        self.current["status"] = "in_progress"
        CLEANUP.cleanup(self.event)
        self.assertEqual(self.deleted, [])

    def test_manual_packages_remain_unless_published(self):
        event = self.event | dict(path=".github/workflows/native-release.yml", event="workflow_dispatch")
        self.jobs = [dict(name="publish", conclusion="skipped")]
        CLEANUP.cleanup(event)
        self.assertEqual(self.deleted, [])
        self.jobs[0]["conclusion"] = "success"
        CLEANUP.cleanup(event)
        self.assertEqual(self.deleted, list(range(6)))
