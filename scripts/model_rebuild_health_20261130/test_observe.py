"""Offline checks; no SSH, model loading or GPU use."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("rebuild_health", Path(__file__).with_name("observe.py"))
observe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observe)


class HealthTests(unittest.TestCase):
    def test_stall_uses_elapsed_observations_not_remote_epoch(self):
        watch = observe.HeartbeatWatch()
        remote = {"controller_pid": 7, "started_at": 9e12, "heartbeat_at": 9e12 + 50}
        self.assertFalse(watch.observe(remote, 10)["stalled"])
        self.assertFalse(watch.observe(remote, 189.9)["stalled"])
        self.assertTrue(watch.observe(remote, 190)["stalled"])
        remote["heartbeat_at"] += 5
        self.assertFalse(watch.observe(remote, 200)["stalled"])
        self.assertEqual(watch.observe(remote, 230)["heartbeat_unchanged_seconds"], 30)

    def test_missing_controller_and_new_process(self):
        watch = observe.HeartbeatWatch()
        watch.observe(None, 0)
        self.assertTrue(watch.observe(None, 180)["stalled"])
        state = {"controller_pid": 1, "started_at": 1, "heartbeat_at": 1}
        self.assertFalse(watch.observe(state, 181)["stalled"])
        state["controller_pid"] = 2
        self.assertEqual(watch.observe(state, 400)["heartbeat_unchanged_seconds"], 0)

    def test_path_traversal_and_symlinks_rejected(self):
        for value in ("../escape", "/absolute", "foo/../../bar", ""):
            with self.assertRaises(ValueError):
                observe.relative_path(value)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "link").symlink_to(root / "target")
            with self.assertRaises(ValueError):
                observe.safe_local(root / "link" / "file", root)
            with self.assertRaises(ValueError):
                observe.safe_local(root.parent / "escape", root)
            self.assertEqual(observe.safe_local(root / "safe", root), root / "safe")

    def test_current_frozen_plan_paths_are_accepted(self):
        plan = json.loads(Path("results/agent_feedback/rebuild_20261130_v1/plan.json").read_text())
        self.assertEqual(set(observe.validate_plan(plan)), {"smoke", "I", "A1", "C1", "A2", "C2"})
        bad = copy.deepcopy(plan)
        bad["tasks"][0]["output"] += "/../../escape"
        with self.assertRaises(ValueError):
            observe.validate_plan(bad)

    def fixture(self, root):
        source = root / "source"
        (source / "model").mkdir(parents=True)
        data = {"input_manifest.json": b"{}\n", "run_result.json": b"{}\n",
                "model/adapter_model.safetensors": b"fake-adapter", "model/adapter_config.json": b"{}\n"}
        for name, payload in data.items():
            (source / name).write_bytes(payload)
        task = {"name": "I", "job_name": "round_I", "output": "results/round/I", "command": ["python", "train"]}
        trainer = "b" * 64
        plan = {"account": "ordinary", "inputs_sha256": {"experiments/agent_feedback/train_sft.py": trainer}}
        manifest = {"model": "I", "output": task["output"], "plan_sha256": "a" * 64,
                    "job": {"name": "round_I", "command": task["command"], "user": "ordinary",
                            "status": "completed", "returncode": 0, "finished_at": 10},
                    "run_result": {"status": "completed", "gpu_count": 1,
                                   "metrics": {"train_loss": 0.2}, "script_sha256": trainer},
                    "input_manifest": {},
                    "files": [{"path": name, "bytes": len(payload),
                               "sha256": hashlib.sha256(payload).hexdigest()} for name, payload in data.items()]}

        class FakeRemote:
            copies = 0
            reads = 0
            def read(self, operation, **kwargs):
                self.reads += 1
                if operation != "backup_manifest":
                    raise AssertionError("Unexpected remote operation")
                return copy.deepcopy(manifest)
            def copy(self, registered_task, destination):
                self.copies += 1
                shutil.copytree(source, destination, dirs_exist_ok=True)

        return task, plan, manifest, FakeRemote()

    def test_exception_backup_verified_idempotent_and_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task, plan, manifest, remote = self.fixture(root)
            backups = root / "recovery_backups"
            backups.mkdir()
            first = observe.exception_backup(remote, task, plan, "a" * 64, backups, "controller_error")
            second = observe.exception_backup(remote, task, plan, "a" * 64, backups, "controller_error")
            self.assertEqual(first, second)
            self.assertEqual(remote.copies, 1)
            record = json.loads((Path(first["path"]) / "exception_backup_verification.json").read_text())
            self.assertFalse(record["normal_controller_ack_sent"])
            self.assertFalse(record["training_completion_claim"])
            self.assertTrue(record["verified"])
            self.assertFalse((root / "backup_acks").exists())
            (Path(first["path"]) / "model/adapter_model.safetensors").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                observe.exception_backup(remote, task, plan, "a" * 64, backups, "controller_error")

    def test_invalid_manifest_and_changed_copy_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task, plan, manifest, remote = self.fixture(root)
            bad = copy.deepcopy(manifest)
            bad["files"][0]["path"] = "../escape"
            with self.assertRaises(ValueError):
                observe.validate_backup_manifest(bad, task, plan, "a" * 64)
            bad = copy.deepcopy(manifest)
            bad["job"]["command"] = ["different", "command"]
            with self.assertRaises(ValueError):
                observe.validate_backup_manifest(bad, task, plan, "a" * 64)
            original_read = remote.read
            def changing_read(operation, **kwargs):
                value = original_read(operation, **kwargs)
                if remote.reads > 1:
                    value["files"][0]["sha256"] = "0" * 64
                return value
            remote.read = changing_read
            backups = root / "recovery_backups"
            backups.mkdir()
            with self.assertRaisesRegex(ValueError, "changed during"):
                observe.exception_backup(remote, task, plan, "a" * 64, backups, "controller_error")
            self.assertEqual(list(backups.rglob("exception_backup_verification.json")), [])

    @unittest.skipIf(os.geteuid() == 0, "Remote reader intentionally rejects root")
    def test_remote_reader_locally_read_only_with_identity_and_symlink_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            task, plan, manifest, _ = self.fixture(project)
            plan.update(account=pwd.getpwuid(os.geteuid()).pw_name,
                        remote_project=str(project), output_root="results/round", tasks=[task])
            plan_path = project / "plan.json"
            plan_path.write_text(json.dumps(plan))
            plan_hash = observe.sha(plan_path)
            output = project / task["output"]
            shutil.copytree(project / "source", output)
            job = manifest["job"]
            job["user"] = plan["account"]
            job_path = project / "results/agent_feedback/jobs/round_I.json"
            job_path.parent.mkdir(parents=True)
            job_path.write_text(json.dumps(job))
            (output.parent / "controller_status.json").write_text(json.dumps({
                "plan_sha256": plan_hash, "status": "controller_error"}))
            request = {"project": str(project), "plan": "plan.json", "plan_sha256": plan_hash}
            def call(operation, **extra):
                return subprocess.run([sys.executable, "-c", observe.REMOTE_READER,
                                       json.dumps({**request, "operation": operation, **extra})],
                                      capture_output=True, text=True)
            before = {str(p.relative_to(project)): observe.sha(p) for p in project.rglob("*") if p.is_file()}
            snapshot = call("snapshot")
            self.assertEqual(snapshot.returncode, 0, snapshot.stderr)
            self.assertEqual(json.loads(snapshot.stdout)["controller"]["status"], "controller_error")
            copied = call("backup_manifest", model="I")
            self.assertEqual(copied.returncode, 0, copied.stderr)
            self.assertEqual(len(json.loads(copied.stdout)["files"]), 4)
            after = {str(p.relative_to(project)): observe.sha(p) for p in project.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            (output / "model/unsafe").symlink_to(project / "source/input_manifest.json")
            rejected = call("backup_manifest", model="I")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Symlink", rejected.stderr)
            request["plan_sha256"] = "0" * 64
            rejected = call("snapshot")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("plan identity differs", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
