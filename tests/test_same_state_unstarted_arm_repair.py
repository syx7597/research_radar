"""Temporary CPU admission fixtures; no real model/data/process inspection.

Production-schema labels occur only in isolated synthetic metadata. Runtime,
GPU, process liveness and supervision are mocked, and no real child is run.
"""
from contextlib import ExitStack
from copy import deepcopy
import io
import fcntl
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.agent_feedback import rebuilt_same_state_runs as frozen
from scripts.same_state_recheck_20261201 import complete_unstarted_arm as repair


class UnstartedArmRepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.old_cwd = Path.cwd()
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, self.old_cwd)
        os.chdir(self.tmp.name)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.root = Path("cpu_fixture_run"); self.root.mkdir()
        self.plan_path = self.root / "plan.json"
        self.script = Path("cpu_fixture_repair.py"); self.script.write_text("# CPU fixture only\n")
        for target, name, value in ((repair, "ROOT", self.root), (repair, "PLAN", self.plan_path),
                                    (repair, "SCRIPT", self.script), (frozen.public, "PROJECT", Path.cwd()),
                                    (frozen.public, "JOBS", Path("jobs"))):
            self.stack.enter_context(patch.object(target, name, value))
        Path("jobs").mkdir()
        self.plan = {"output_root": str(self.root), "job_prefix": "cpu_fixture_", "versions": {},
                     "evidence_kind": "real_model", "runtime": {"uid": 1001, "python_executable": "/cpu_fixture/python"}}
        self.write(self.plan_path, self.plan)
        self.plan_hash = frozen.digest(self.plan_path)
        self.stack.enter_context(patch.object(repair, "PLAN_SHA", self.plan_hash))
        self.states = [{"id": "cpu_fixture:q", "condition": c} for c in ("clean", "divergent")]
        self.binding = {"states_path": str(self.root / "cohort.states.jsonl")}
        for name in ("freeze_record.json", "cohort.json", "cohort.ledger.jsonl"):
            self.write(self.root / name, {"cpu_fixture": True})
        self.write(self.root / "execution_binding.json", self.binding)
        self.jsonl(self.root / "cohort.states.jsonl", self.states)
        self.tasks = frozen.tasks(self.plan, "resume")
        self.target = next(t for t in self.tasks if t["key"] == repair.MISSING)
        self.marker = {"controller_pid": 999001, "started_at": 1,
            "plan_sha256": self.plan_hash, "binding_sha256": frozen.digest(self.root / "execution_binding.json"),
            "gpu_by_key": {t["key"]: i for i, t in enumerate(self.tasks)}}
        self.write(self.root / "resume.started.json", self.marker)
        self.write(self.root / "resume.failed.json", {"errors": [{"key": repair.MISSING}], "gold_opened": False, "evidence_kind": "real_model"})
        self.write(self.root / "sequence_status.json", {"status": "failed", "phase": "resume", "controller_pid": 999002})
        for i, task in enumerate(self.tasks):
            if task["key"] == repair.MISSING: continue
            prediction, runtime, job = frozen.task_paths(task)
            self.jsonl(prediction, self.states)
            self.write(runtime, {"status": "completed", "arm": task["key"], "states": 2, "versions": {},
                "binding_sha256": frozen.digest(self.root / "execution_binding.json"), "predictions_sha256": frozen.digest(prediction), "cpu_fixture": True})
            self.write(job, {"name": task["name"], "status": "completed", "returncode": 0, "user": "yxsong", "uid": 1001,
                "supervisor_pid": 999010 + i, "child_pid": 999020 + i, "gpus": [i], "started_at": 2,
                "finished_at": 3, "gpu_seconds": 1, "cap_gpu_seconds": 5400, "plan_sha256": self.plan_hash,
                "command": frozen.child_command(self.plan, "resume", task["key"], self.plan_path), "evidence_kind": "real_model", "cpu_fixture": True})
        self.failure_log = frozen.public.JOBS / (self.target["name"] + ".supervisor.log")
        self.failure_log.write_text('Traceback\n  in supervisor\n    budget_state(plan, task["cap_seconds"])\nValueError: Invalid diagnostic job accounting\n')
        self.stack.enter_context(patch.object(frozen, "read_plan", return_value=self.plan))
        self.stack.enter_context(patch.object(frozen, "read_execution_binding", return_value=self.binding))
        self.stack.enter_context(patch.object(frozen, "load_states", return_value=self.states))
        self.stack.enter_context(patch.object(frozen.public, "require_runtime"))
        self.idle = self.stack.enter_context(patch.object(frozen.public, "idle_gpu"))
        self.budget = self.stack.enter_context(patch.object(frozen, "budget_state", return_value={"cpu_fixture": True}))
        self.stack.enter_context(patch.object(frozen.public, "ledger_state", return_value=(50, [])))

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def jsonl(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_admission_is_only_original_A2_and_keeps_every_existing_arm(self):
        before = {str(p): frozen.digest(p) for t in self.tasks if t["key"] != repair.MISSING for p in frozen.task_paths(t)}
        plan, task, marker = repair.admit(frozen, frozen.public)
        self.assertEqual((task["key"], task["cap_seconds"]), ("A_20261004", 5400))
        record = frozen.read(self.root / "repair_admission.json")
        self.assertEqual(record["gpu"], 2)
        self.assertEqual(len(record["absent_before_start"]), 4)
        self.assertTrue(all(record["preserved_before_sha256"][p] == h for p, h in before.items()))
        self.assertTrue(all(not Path(p).exists() for p in record["absent_before_start"]))
        self.budget.assert_called_once_with(self.plan, 5400); self.idle.assert_called_once_with(2)

    def test_any_existing_A2_artifact_forbids_retry(self):
        for path in [*frozen.task_paths(self.target), frozen.public.JOBS / (self.target["name"] + ".log")]:
            with self.subTest(path=path):
                path.write_text("CPU partial artifact")
                with self.assertRaises(FileExistsError): repair.admit(frozen, frozen.public)
                path.unlink()
        self.assertFalse((self.root / "repair_admission.json").exists())

    def test_partial_existing_arm_blocks_admission(self):
        prediction = frozen.task_paths(self.tasks[0])[0]
        self.jsonl(prediction, self.states[:1])
        with self.assertRaises(ValueError): repair.admit(frozen, frozen.public)
        self.idle.assert_not_called()

    def test_registered_plan_and_original_gpu_assignment_are_fixed(self):
        self.marker["gpu_by_key"][repair.MISSING] = 1; self.write(self.root / "resume.started.json", self.marker)
        with self.assertRaises(ValueError): repair.admit(frozen, frozen.public)
        self.plan_path.write_text("{}")
        with self.assertRaises(ValueError): repair.admit(frozen, frozen.public)

    def test_budget_or_occupancy_failure_never_admits(self):
        for mocked in (self.budget, self.idle):
            mocked.side_effect = RuntimeError("CPU gate blocked")
            with self.assertRaises(RuntimeError): repair.admit(frozen, frozen.public)
            self.assertFalse((self.root / "repair_admission.json").exists())
            mocked.side_effect = None

    def test_failure_after_supervise_is_not_the_unstarted_case(self):
        self.failure_log.write_text("in supervisor\nin supervise\nInvalid diagnostic job accounting\n")
        with self.assertRaises(ValueError): repair.admit(frozen, frozen.public)

    def test_original_sequence_and_all_managed_processes_must_stop(self):
        with patch.object(repair, "dead", return_value=False): self.assertFalse(repair.original_run_stopped(frozen, frozen.public))
        with patch.object(repair, "dead", return_value=True) as dead:
            self.assertTrue(repair.original_run_stopped(frozen, frozen.public)); self.assertEqual(dead.call_count, 8)
        self.write(self.root / "sequence_status.json", {"status": "running"})
        self.assertFalse(repair.original_run_stopped(frozen, frozen.public))

    def test_wrong_or_multiple_failed_arms_require_separate_review(self):
        for errors in ([{"key": "C_20261004"}], [{"key": repair.MISSING}, {"key": "C_20261003"}]):
            self.write(self.root / "resume.failed.json", {"errors": errors, "gold_opened": False, "evidence_kind": "real_model"})
            with self.assertRaises(ValueError): repair.original_run_stopped(frozen, frozen.public)

    def test_preexisting_analysis_and_repair_admission_are_not_overwritten(self):
        self.write(self.root / "analysis.started.json", {"cpu_fixture": True})
        with self.assertRaises(FileExistsError): repair.admit(frozen, frozen.public)
        (self.root / "analysis.started.json").unlink()
        repair.admit(frozen, frozen.public)
        before = (self.root / "repair_admission.json").read_bytes()
        with self.assertRaises(FileExistsError): repair.admit(frozen, frozen.public)
        self.assertEqual((self.root / "repair_admission.json").read_bytes(), before)

    def test_gold_aliases_rejected_before_failure_log_or_prediction_read(self):
        gold = frozen.GOLD; gold.parent.mkdir(parents=True, exist_ok=True); gold.write_text("CPU secret reference")
        original = io.open
        def sentinel(path, *a, **kw):
            if isinstance(path, (str, os.PathLike)) and Path(path).exists() and os.path.samefile(path, gold):
                raise AssertionError("Premature gold read")
            return original(path, *a, **kw)
        prediction = frozen.task_paths(self.tasks[0])[0]
        for path in (self.failure_log, prediction):
            before = path.read_bytes(); path.unlink(); os.link(gold, path)
            with patch("io.open", side_effect=sentinel), self.assertRaises(ValueError): repair.admit(frozen, frozen.public)
            path.unlink(); path.write_bytes(before)

    def test_supervisor_requires_inherited_locks_parent_and_sealed_admission(self):
        repair.admit(frozen, frozen.public)
        admission_path = self.root / "repair_admission.json"
        expected = frozen.digest(admission_path)
        with (frozen.public.JOBS / "budget.lock").open("a") as budget, (self.root / "controller.lock").open("a") as controller:
            for handle in (budget, controller): fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            args = SimpleNamespace(budget_fd=budget.fileno(), controller_fd=controller.fileno(), admission_sha256=expected)
            with patch.object(repair, "install_signals"), patch.object(repair.os, "getppid", return_value=os.getpid()), \
                 patch.object(frozen, "supervise") as launch:
                repair.supervisor(args, frozen, frozen.public)
                launch.assert_called_once_with(self.plan, self.target, 2, self.plan_path)
            with patch.object(repair, "install_signals"), patch.object(repair.os, "getppid", return_value=999999), \
                 patch.object(frozen, "supervise") as launch, self.assertRaises(ValueError):
                repair.supervisor(args, frozen, frozen.public)
            launch.assert_not_called()
            record = frozen.read(admission_path); record["preserved_before_sha256"] = {}; self.write(admission_path, record)
            with patch.object(repair, "install_signals"), patch.object(frozen, "supervise") as launch, self.assertRaises(ValueError):
                repair.supervisor(args, frozen, frozen.public)
            launch.assert_not_called()

    def test_supervisor_rejects_unrelated_descriptor(self):
        repair.admit(frozen, frozen.public)
        with (frozen.public.JOBS / "budget.lock").open("a") as budget, (self.root / "controller.lock").open("a"), \
             (self.root / "unrelated.lock").open("a") as other:
            args = SimpleNamespace(budget_fd=budget.fileno(), controller_fd=other.fileno(),
                                   admission_sha256=frozen.digest(self.root / "repair_admission.json"))
            with patch.object(repair, "install_signals"), patch.object(frozen, "supervise") as launch, self.assertRaises(ValueError):
                repair.supervisor(args, frozen, frozen.public)
            launch.assert_not_called()


if __name__ == "__main__": unittest.main()
