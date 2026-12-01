"""Synthetic CPU-only completion/assembly lifecycle, without model or gold I/O."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.agent_feedback import same_state_completion_runs as runs
from tests import test_rebuilt_same_state_inference as support


class CompletionRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.cwd = Path.cwd()
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, self.cwd)
        os.chdir(self.tmp.name)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runs.public, "PROJECT", Path.cwd()))
        self.stack.enter_context(patch.object(runs.public, "require_runtime"))
        self.stack.enter_context(patch.object(runs.public, "idle_gpu"))
        setup = support.RebuiltSameStateInferenceTest(); setup.setUp()
        self.executor = setup.executor
        self.states = []
        for i in range(2):
            for original in setup.states:
                row = deepcopy(original); row["id"] = f"cpu_fixture:{i}"; self.states.append(row)
        self.runtime = {"user": "yxsong", "uid": 1001, "python_executable": "/cpu_fixture/.venv/bin/python"}
        self.counts = dict(zip(runs.ARMS, (2, 2, 0, 1)))
        self.source_plan = {"runtime": self.runtime, "versions": {"torch": "cpu_fixture"}, "pool": {"manifest_sha256": "f"*64}, "inputs_sha256": {}}
        self.source_binding = {"initial_prompt_ids_sha256": {s["id"]: {"clean": "a"*64, "divergent": "b"*64} for s in self.states}, "inputs_sha256": {}}
        self.arms, self.prefixes = {}, {}
        for name in ("plan.json", "freeze_record.json", "execution_binding.json", "cohort.json", "cohort.ledger.jsonl",
                     "resume.started.json", "resume.failed.json", "sequence_status.json", "repair_sequence_status.json"):
            self.write(runs.SOURCE / name, {"cpu_fixture": True})
        self.jsonl(runs.SOURCE / "cohort.states.jsonl", self.states)
        for i, arm in enumerate(runs.ARMS):
            whole = self.rows(arm, self.states)
            n = self.counts[arm]; path = runs.SOURCE / (arm + ".jsonl")
            if n: self.jsonl(path, whole[:n])
            self.prefixes[arm] = whole[:n]
            self.arms[arm] = {"prefix": {"path": str(path) if n else None, "sha256": runs.sha(path) if n else None, "rows": n},
                "pair_start": n-n%2, "skip_overlap": n%2, "segment_rows": 4-(n-n%2), "selected_suffix_count": 4-n,
                "gpu": i, "model": {"adapter": "cpu_fixture_model/" + arm}}
        runs.public.JOBS.mkdir(parents=True)
        self.write(runs.public.JOBS / "cpu_fixture_prior.json", {"started_at": 100, "finished_at": 100 + runs.ANCHOR_SECONDS, "gpus": [0]})
        originals = []
        for i in range(6):
            p = runs.public.JOBS / (runs.SOURCE.name + f"_cpu_fixture_{i}.json")
            self.write(p, {"started_at": 100, "finished_at": 100 + runs.SOURCE_SECONDS/6, "gpus": [0], "status": "failed", "evidence_kind": "cpu_fixture"})
            originals.append(p)
        self.write(runs.AUDIT, {"evidence_kind": "cpu_fixture"})
        for file in (runs.SELF, runs.HELPER, Path("experiments/agent_feedback/same_state_analysis.py"),
                     Path("experiments/agent_feedback/rebuilt_same_state_inference.py")):
            file.parent.mkdir(parents=True, exist_ok=True); file.write_text("# cpu_fixture\n")
        inputs = runs.hashes([*originals, runs.AUDIT, *[p for p in runs.SOURCE.rglob("*") if p.is_file()],
                             runs.SELF, runs.HELPER, "experiments/agent_feedback/same_state_analysis.py",
                             "experiments/agent_feedback/rebuilt_same_state_inference.py"])
        self.source_plan["inputs_sha256"] = inputs
        self.source_inputs = inputs
        self.stack.enter_context(patch.object(runs, "source_inventory", side_effect=lambda **kw: (
            deepcopy(self.source_plan), deepcopy(self.source_binding), {}, deepcopy(self.states), deepcopy(self.arms), deepcopy(self.prefixes), dict(inputs))))

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def jsonl(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def rows(self, arm, states, varied_overlap=False):
        ids = [101, 102] * len(states)
        if varied_overlap: ids.insert(0, 103)
        actions = iter(ids)
        return list(runs.inference.resume_rows(self.executor, support.FakeTokenizer(),
            lambda prompt, allowance: prompt + [next(actions), 99], states, arm))

    def freeze(self): return runs.freeze(fixture=True, executor_factory=lambda _: self.executor)

    def launcher(self, plan, arm, marker):
        self.assertTrue(all(runs.job_path(a).exists() for a in runs.ARMS))
        with (runs.public.JOBS / "budget.lock").open("a") as other:
            with self.assertRaises(BlockingIOError): fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = plan["arms"][arm]["pair_start"]
        rows = self.rows(arm, self.states[start:], varied_overlap=bool(plan["arms"][arm]["skip_overlap"]))
        prediction, runtime, job = runs.segment_paths(arm)
        self.jsonl(prediction, rows)
        self.write(runtime, {"schema": "same_state_segment_runtime_v2", "status": "completed", "arm": arm,
            "states": len(rows), "pair_start": start, "predictions_sha256": runs.sha(prediction),
            "plan_sha256": runs.sha(runs.ROOT / "plan.json"), "versions": plan["versions"], "evidence_kind": "cpu_fixture"})
        row = runs.read(job); row.update(status="completed", returncode=0, finished_at=row["started_at"]+.01, gpu_seconds=.01)
        self.write(job, row)

    def generated(self):
        plan = self.freeze(); runs.run(fixture=True, launcher=self.launcher); return plan

    def test_freeze_preserves_full_source_and_rejects_production_fixture(self):
        plan = self.freeze()
        self.assertEqual(plan["states"], 4)
        self.assertEqual(plan["budget"]["original_same_state_gpu_seconds"], runs.SOURCE_SECONDS)
        with self.assertRaises(ValueError): runs.read_plan()
        self.assertEqual(runs.read_plan(fixture=True)["inputs_sha256"], self.source_inputs)
        with self.assertRaises(FileExistsError): self.freeze()

    def test_all_inflight_jobs_are_reserved_before_workers_and_single_pool_is_used(self):
        plan = self.generated()
        complete = runs.read(runs.ROOT / "segments.complete.json")
        self.assertEqual(len(complete["outputs_sha256"]), 12)
        self.assertAlmostEqual(runs.budget(plan)["same_state_gpu_seconds"], runs.SOURCE_SECONDS+.04, places=4)
        with self.assertRaises(ValueError): runs.run(fixture=True, launcher=self.launcher)

    def test_assembly_keeps_original_odd_prefix_even_if_regeneration_differs(self):
        plan = self.generated()
        before = {a: runs.sha(spec["prefix"]["path"]) for a, spec in plan["arms"].items() if spec["prefix"]["rows"]}
        runs.assemble(fixture=True, executor_factory=lambda _: self.executor)
        manifest = runs.read(runs.ROOT / "assembly_manifest.json")
        arm = runs.ARMS[-1]; item = manifest["arms"][arm]
        self.assertEqual((item["pair_start"], item["skip_overlap"], item["selected_suffix_count"]), (0, 1, 3))
        self.assertFalse(item["overlap_equal"])
        actual = runs.old.load_jsonl(item["assembled"]["path"], item["assembled"]["sha256"])
        self.assertEqual(actual[0], self.prefixes[arm][0])
        for a, h in before.items(): self.assertEqual(runs.sha(plan["arms"][a]["prefix"]["path"]), h)
        rows = runs.verify_assembly(plan, executor_factory=lambda _: self.executor)
        self.assertEqual({a: len(r) for a, r in rows.items()}, {a: 4 for a in runs.ARMS})
        binding = runs.read(runs.ROOT / "execution_binding.json")
        self.assertTrue(binding["derived_from_fragments"])
        for a in runs.ARMS:
            runtime = runs.read(runs.ROOT / (a + ".runtime.json"))
            self.assertEqual(runtime["schema"], "same_state_assembled_runtime_v2")
            self.assertTrue(runtime["derived_from_fragments"])
        with self.assertRaises(FileExistsError): runs.assemble(fixture=True, executor_factory=lambda _: self.executor)

    def test_partial_segment_cannot_authorize_assembly(self):
        self.freeze()
        def partial(plan, arm, marker):
            self.launcher(plan, arm, marker)
            if arm == runs.ARMS[0]: self.jsonl(runs.segment_path(arm), [])
        with self.assertRaises(ValueError): runs.run(fixture=True, launcher=partial)
        self.assertFalse((runs.ROOT / "segments.complete.json").exists())
        with self.assertRaises(FileNotFoundError): runs.assemble(fixture=True, executor_factory=lambda _: self.executor)

    def test_changed_original_prefix_or_budget_invalidates_binding(self):
        self.freeze()
        prefix = Path(self.arms[runs.ARMS[0]]["prefix"]["path"]); prefix.write_text(prefix.read_text() + "\n")
        with self.assertRaises(ValueError): runs.read_plan(fixture=True)

    def test_different_assembly_choice_fails_even_with_resealed_file_hash(self):
        plan = self.generated(); runs.assemble(fixture=True, executor_factory=lambda _: self.executor)
        manifest = runs.read(runs.ROOT / "assembly_manifest.json")
        arm = runs.ARMS[-1]; output = runs.ROOT / (arm + ".jsonl")
        values = runs.old.load_jsonl(output, runs.sha(output))
        segment = runs.old.load_jsonl(runs.segment_path(arm), runs.sha(runs.segment_path(arm)))
        values[0] = segment[0]; self.jsonl(output, values)
        manifest["arms"][arm]["assembled"]["sha256"] = runs.sha(output); self.write(runs.ROOT / "assembly_manifest.json", manifest)
        binding = runs.read(runs.ROOT / "execution_binding.json")
        binding["inputs_sha256"][str(output)] = runs.sha(output)
        binding["inputs_sha256"][str(runs.ROOT / "assembly_manifest.json")] = runs.sha(runs.ROOT / "assembly_manifest.json")
        self.write(runs.ROOT / "execution_binding.json", binding)
        with self.assertRaises(ValueError): runs.verify_assembly(plan, executor_factory=lambda _: self.executor)

    def test_cpu_fixture_analysis_never_opens_reference_file(self):
        self.generated(); runs.assemble(fixture=True, executor_factory=lambda _: self.executor)
        with self.assertRaisesRegex(ValueError, "CPU fixtures stop"):
            runs.analyze(fixture=True, executor_factory=lambda _: self.executor)
        self.assertFalse((runs.ROOT / "analysis").exists())


if __name__ == "__main__": unittest.main()
