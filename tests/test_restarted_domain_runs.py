"""Fixed-task control using temporary CPU fixtures; no model/GPU/server calls."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from experiments.radar_domain import restarted_runs as runs


class RestartedDomainRunsTest(unittest.TestCase):
    def setUp(self):
        names = [runs.ROOT / "preparation.json", runs.PREPARE_SCRIPT, runs.ENTRY,
                 *[runs.CONFIG / (n + ".json") for n in runs.NAMES], *[runs.OLD_CONFIG / (n + ".json") for n in runs.NAMES]]
        originals = {p: p.read_bytes() for p in names}
        self.tmp = tempfile.TemporaryDirectory(); self.old_cwd = Path.cwd()
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, self.old_cwd)
        os.chdir(self.tmp.name)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runs.public, "PROJECT", Path.cwd()))
        for p, content in originals.items(): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(content)
        runs.public.JOBS.mkdir(parents=True)
        self.write(runs.public.JOBS / "cpu_fixture_anchor.json", {"started_at": 100, "finished_at": 100 + runs.ANCHOR_SECONDS, "gpus": [0], "evidence_kind": "cpu_fixture"})
        self.write(runs.INITIAL, {"cpu_fixture": True}); self.write(runs.PAIRED, {"cpu_fixture": True})
        self.source = Path("cpu_fixture_source.txt"); self.source.write_text("cpu_fixture")
        self.identity = {"user": "yxsong", "uid": 1001, "python_executable": "/cpu_fixture/.venv/bin/python"}
        def inventory(*, fixture=False):
            self.assertTrue(fixture)
            runs.diagnostic_gate(fixture=True)
            return runs.configurations(), runs.hashes([*names, self.source])
        self.gate = self.stack.enter_context(patch.object(runs, "diagnostic_gate", return_value={}))
        self.stack.enter_context(patch.object(runs, "inventory", side_effect=inventory))
        self.stack.enter_context(patch.object(runs.public, "require_runtime"))
        self.idle = self.stack.enter_context(patch.object(runs.public, "idle_gpu"))
        def inputs(task, binding):
            result = runs.hashes([self.source, runs.INITIAL, runs.PAIRED])
            for prior in runs.DEPENDENCIES[task]: result.update(runs.completed(prior, binding)["outputs_sha256"])
            return result
        self.stack.enter_context(patch.object(runs, "task_inputs", side_effect=inputs))
        self.stack.enter_context(patch("experiments.radar_domain.table_inference.load_partition",
            side_effect=lambda manifest, split, supplement: {"questions": [{"id": f"cpu_fixture:{i}"} for i in range(576 if split == "train" else 108)]}))
        self.calls = []

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def freeze(self): return runs.freeze(fixture=True, identity=self.identity)

    def fake_job(self, task, binding, started):
        self.calls.append(task)
        with (runs.public.JOBS / "budget.lock").open("a") as extra:
            with self.assertRaises(BlockingIOError): fcntl.flock(extra, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = runs.specification(task); output = Path(spec["output"]); output.mkdir(parents=True)
        config = binding["configs"][task]
        self.write(Path(spec["runtime_evidence"]), {"cpu_fixture": True})
        if spec["kind"] == "train":
            self.write(output / "run_result.json", {"status": "completed", "arm": spec["arm"], "job_id": config["job_id"],
                "config": {"path": spec["config"], "sha256": runs.sha(spec["config"])},
                "preparation": {"path": spec["preparation"], "sha256": runs.sha(spec["preparation"])}, "global_steps": 1, "cpu_fixture": True})
        else:
            n = 576 if config["split"] == "train" else 108
            data = output / "rollouts.jsonl"
            data.write_text("".join(json.dumps({"id": f"cpu_fixture:{i}", "provenance": {"kind": "model_generated", "generation_id": config["job_id"]}, "cpu_fixture": True}) + "\n" for i in range(n)))
            self.write(output / "generation.json", {"status": "completed", "origin": "model_generated", "generation_id": config["job_id"],
                "split": config["split"], "collector_role": config["model_role"], "completed_questions": n,
                "rollouts": {"path": str(data), "sha256": runs.sha(data), "rows": n}, "cpu_fixture": True})
        inner = runs.read(runs.ROUND_LEDGER_PATH) if runs.ROUND_LEDGER_PATH.exists() else {
            "schema": "radar_domain_gpu_budget_v1", "round_cap_gpu_hours": 8, "prior_project_gpu_hours": 24.192471, "project_cap_gpu_hours": 72, "jobs": []}
        inner["jobs"].extend({"job_id": config["job_id"] + suffix, "status": "completed", "gpu_hours": .00001, "cpu_fixture": True} for suffix in ("_cuda_preflight", ""))
        self.write(runs.ROUND_LEDGER_PATH, inner)
        self.write(runs.job_path(task), {"name": runs.job_name(task), "status": "completed", "returncode": 0,
            "user": "yxsong", "uid": 1001, "gpus": [started["gpu"]], "command": runs.worker_command(binding, task),
            "started_at": started["started_at"], "finished_at": started["started_at"] + .01, "gpu_seconds": .01,
            "cap_gpu_seconds": runs.cap_seconds(task), "binding_sha256": runs.sha(runs.ROOT / "run_binding.json"),
            "task_started_sha256": runs.sha(runs.task_root(task) / "started.json"), "evidence_kind": "cpu_fixture"})

    def launch(self, task, launcher=None): runs.launch(task, fixture=True, launcher=launcher or self.fake_job)

    def test_no_same_state_result_or_review_cannot_freeze(self):
        self.gate.side_effect = ValueError("independent diagnostic review missing")
        with self.assertRaises(ValueError): self.freeze()
        self.assertFalse((runs.ROOT / "run_binding.json").exists())

    def test_production_rejects_cpu_binding(self):
        self.freeze()
        with self.assertRaises(ValueError): runs.read_binding()

    def test_fixed_seven_names_and_configuration_changes_are_rejected(self):
        with self.assertRaises(ValueError): runs.specification("generate_A_holdout")
        path = runs.CONFIG / "train_I.json"; original = runs.read(path)
        changed = dict(original, learning_rate=.00001); self.write(path, changed)
        report = runs.read(runs.ROOT / "preparation.json"); report["configs"]["train_I"]["prepared_sha256"] = runs.sha(path)
        self.write(runs.ROOT / "preparation.json", report)
        with self.assertRaises(ValueError): runs.configurations()

    def test_seven_explicit_tasks_share_budget_and_preserve_old_records(self):
        self.freeze()
        for task in runs.NAMES: self.launch(task)
        self.assertEqual(self.calls, list(runs.NAMES))
        self.assertAlmostEqual(runs.budget()["domain_gpu_seconds"], .07, places=5)
        self.assertEqual(len(runs.read(runs.ROUND_LEDGER_PATH)["jobs"]), 14)
        before = runs.sha(runs.task_root("train_I") / "complete.json")
        with self.assertRaises(FileExistsError): self.launch("train_I")
        self.assertEqual(runs.sha(runs.task_root("train_I") / "complete.json"), before)

    def test_missing_training_predecessor_blocks_development(self):
        self.freeze()
        with self.assertRaises(FileNotFoundError): self.launch("generate_I_dev")
        self.assertFalse(runs.task_root("generate_I_dev").exists())

    def test_partial_output_or_failed_launch_is_never_retried(self):
        self.freeze()
        def fail(task, binding, started):
            Path(started["specification"]["output"]).mkdir(parents=True)
            raise RuntimeError("CPU fixture partial")
        with self.assertRaises(RuntimeError): self.launch("train_I", fail)
        self.assertTrue((runs.task_root("train_I") / "failed.json").exists())
        with self.assertRaises(FileExistsError): self.launch("train_I")

    def test_project_and_round_caps_and_active_jobs_block_before_start(self):
        self.freeze()
        for bad in (float("nan"), True, -1):
            with self.assertRaises(ValueError): runs.budget(bad)
        with self.assertRaises(RuntimeError): runs.budget(8 * 3600 + 1)
        with patch.object(runs.public, "ledger_state", return_value=(runs.ANCHOR_SECONDS + (72-runs.ANCHOR_HOURS)*3600, [])), self.assertRaises(RuntimeError): runs.budget(0)
        self.write(runs.public.JOBS / "cpu_fixture_active.json", {"started_at": time.time(), "finished_at": None, "gpus": [0]})
        with self.assertRaises(RuntimeError): self.launch("train_I")
        self.assertFalse(runs.task_root("train_I").exists())

    def test_new_task_rechecks_prior_inner_ledger_entries(self):
        self.freeze(); self.launch("train_I")
        inner = runs.read(runs.ROUND_LEDGER_PATH); inner["jobs"][0]["gpu_hours"] = .1; self.write(runs.ROUND_LEDGER_PATH, inner)
        with self.assertRaises(ValueError): self.launch("generate_I_dev")

    def test_all_commands_use_fixed_interpreter_and_training_adapter(self):
        binding = self.freeze()
        for task in runs.NAMES:
            commands = runs.task_commands(binding, task, 0)
            self.assertEqual(len(commands), 2)
            self.assertTrue(all(c[0] == self.identity["python_executable"] for c in commands))
            if task.startswith("train_"): self.assertTrue(all(c[2] == str(runs.ENTRY) for c in commands))
            self.assertNotIn("holdout", " ".join(sum(commands, [])))

    def test_unregistered_child_is_rejected_before_any_command(self):
        binding = self.freeze(); self.launch("train_I")
        with patch.object(runs, "read_binding", return_value=binding), patch.object(runs.subprocess, "run") as child, self.assertRaises(ValueError):
            runs.child("train_I")
        child.assert_not_called()


class OwnedGroupCleanupTest(unittest.TestCase):
    def test_exited_worker_with_term_ignoring_descendant_is_fully_reaped(self):
        with tempfile.TemporaryDirectory() as folder:
            ready = Path(folder) / "ready"
            worker = "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c',sys.argv[1]]); p.wait()"
            descendant = "import signal,time,pathlib,sys; signal.signal(signal.SIGTERM,signal.SIG_IGN); pathlib.Path(sys.argv[0]).write_text('ready'); time.sleep(60)"
            # The child writes a marker using a literal path inside its own temporary fixture.
            descendant = descendant.replace("sys.argv[0]", repr(str(ready)))
            process = subprocess.Popen([sys.executable, "-c", worker, descendant], start_new_session=True,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                until = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < until: time.sleep(.02)
                self.assertTrue(ready.exists())
                os.kill(process.pid, signal.SIGTERM); process.wait(timeout=5)
                self.assertTrue(runs.live_group(process.pid))
                runs.terminate_group(process, lambda: None, grace=.02)
                self.assertFalse(runs.live_group(process.pid))
            finally:
                if runs.live_group(process.pid): os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


if __name__ == "__main__": unittest.main()
