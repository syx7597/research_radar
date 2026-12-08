"""CPU fixtures for two-segment budgets, immutable prefixes and exact assembly."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from experiments.radar_domain import discovery_tail_runs_20261208 as tail


class DiscoveryTailRunTests(unittest.TestCase):
    def setUp(self):
        config = tail.read(tail.previous.ROOT/"config.json")
        self.tmp = tempfile.TemporaryDirectory(); cwd = Path.cwd()
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, cwd); os.chdir(self.tmp.name)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(tail.public, "PROJECT", Path.cwd()))
        self.write(tail.previous.ROOT/"config.json", config)
        costs = (916.9792482852936, 925.8569147586823, 1595.956300497055, 1395.374383687973,
                 1319.4118390083313, 1219.2078478336334, 2668.996520757675)
        for path, cost in zip(tail.OLD_JOBS, costs):
            self.write(path, {"started_at": 1000, "finished_at": 1000+cost, "gpus": [0], "status": "completed", "cpu_fixture": True})
        self.write(tail.public.JOBS/"fixture_prior.json", {"started_at": 1000,
            "finished_at": 1000+tail.shared.ANCHOR_SECONDS-tail.PRIOR_SECONDS, "gpus": [0], "cpu_fixture": True})
        self.inner = {"schema": "radar_domain_gpu_budget_v1", "round_cap_gpu_hours": 8, "project_cap_gpu_hours": 72,
            "prior_project_gpu_hours": 24.192471, "jobs": [{"job_id": "fixture_archived_running", "status": "running", "reserved_gpu_hours": .75}]}
        self.write(tail.ROUND_LEDGER_PATH, self.inner)
        ids = [f"fixture:{i:03d}" for i in range(108)]
        self.value = {"question_ids": ids, "segments": tail.segments(ids), "assembly": deepcopy(tail.ASSEMBLY),
            "old_outer_sha256": tail.hashes(tail.OLD_JOBS), "legacy_inner_entries": {
                r["job_id"]: tail.shared.object_sha(r) for r in self.inner["jobs"]}}

    def write(self, path, value):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def test_prior_costs_count_once_and_both_full_reservations_fit(self):
        original = tail.sha(tail.ROUND_LEDGER_PATH)
        result = tail.budget(self.value, {"part0": 2700, "part1": 2700})
        self.assertAlmostEqual(result["prior_domain_gpu_seconds"], tail.PRIOR_SECONDS)
        self.assertEqual(result["additional_gpu_seconds"], 0)
        self.assertEqual(result["segments_gpu_seconds"], {"part0": 0, "part1": 0})
        self.assertAlmostEqual(result["project_gpu_hours"], tail.shared.ANCHOR_HOURS+tail.shared.OUTSIDE_HOURS)
        self.assertEqual(tail.sha(tail.ROUND_LEDGER_PATH), original)

    def test_shared_5400_and_individual_2700_limits(self):
        for name, elapsed in (("part0", 900), ("part1", 600)):
            self.write(self.value["segments"][name]["outer_job"], {"started_at": 1000, "finished_at": 1000+elapsed,
                "gpus": [self.value["segments"][name]["gpu_index"]], "cpu_fixture": True})
        result = tail.budget(self.value, {"part0": 1800, "part1": 2100})
        self.assertEqual(result["additional_gpu_seconds"], 1500)
        self.assertAlmostEqual(result["domain_gpu_seconds"], tail.PRIOR_SECONDS+1500)
        for reservations in ({"part0": 1800.01, "part1": 2100}, {"part0": 1800, "part1": 2100.01}):
            with self.assertRaises(RuntimeError): tail.budget(self.value, reservations)

    def test_other_active_job_and_invalid_reservations_are_rejected(self):
        for value in ({"other": 1}, {"part0": -1}, {"part0": float("nan")}, {"part0": True}):
            with self.assertRaises(ValueError): tail.budget(self.value, value)
        self.write(tail.public.JOBS/"fixture_other.json", {"started_at": 1, "finished_at": None, "gpus": [3], "cpu_fixture": True})
        with self.assertRaisesRegex(RuntimeError, "Another project task"): tail.budget(self.value)

    def test_archived_running_row_is_never_rewritten(self):
        tail.previous.legacy_entries(self.value)
        changed = deepcopy(self.inner); changed["jobs"][0]["status"] = "completed"
        self.write(tail.ROUND_LEDGER_PATH, changed)
        with self.assertRaises(ValueError): tail.previous.legacy_entries(self.value)

    def test_exact_tail_and_overlap_selection(self):
        tail.validate_layout(self.value)
        ids = self.value["question_ids"]
        a, b = self.value["segments"]["part0"], self.value["segments"]["part1"]
        self.assertEqual((len(a["question_ids"]), len(b["question_ids"])), (20, 18))
        self.assertEqual(a["question_ids"][0], ids[70])
        retained = ids[:71]+a["question_ids"][1:]+b["question_ids"]
        self.assertEqual(retained, ids); self.assertEqual(len(set(retained)), 108)
        self.assertEqual((a["gpu_index"], b["gpu_index"]), (0, 1))

    def test_changed_ranges_duplicate_ids_or_overlap_replacement_rejected(self):
        a = deepcopy(self.value); a["segments"]["part0"]["start"] = 71
        b = deepcopy(self.value); b["question_ids"][71] = b["question_ids"][70]
        c = deepcopy(self.value); c["assembly"]["old_prefix_stop"] = 70
        for value in (a, b, c):
            with self.assertRaises(ValueError): tail.validate_layout(value)

    def test_existing_output_prevents_either_gpu_worker(self):
        tail.OUTPUT.mkdir(parents=True)
        with patch.object(tail, "plan", return_value=self.value), patch.object(tail.public, "require_runtime"), \
             patch.object(tail, "signal"), patch.object(tail.subprocess, "Popen") as spawn, self.assertRaises(FileExistsError):
            tail.run()
        spawn.assert_not_called()

    def test_two_owned_workers_publish_terminal_jobs_before_evaluation(self):
        self.value["runtime"] = {"python_executable": "cpu_fixture_python"}
        self.write(tail.ROOT/"plan.json", self.value)
        for spec in self.value["segments"].values(): Path(spec["runtime_path"]).parent.mkdir(parents=True)
        def spawn(command, **kwargs):
            name = command[-1]; spec = self.value["segments"][name]
            for filename in ("segment.json", "generation.json", "rollouts.jsonl"):
                self.write(Path(spec["output_dir"])/filename, {"cpu_fixture": True})
            self.write(spec["runtime_path"], {"cpu_fixture": True})
            return Mock(pid=80000+spec["gpu_index"], poll=Mock(return_value=0), wait=Mock(return_value=0))
        with patch.object(tail, "plan", return_value=self.value), patch.object(tail.public, "require_runtime"), \
             patch.object(tail.public, "idle_gpu") as idle, patch.object(tail, "signal"), \
             patch.object(tail.shared, "live_group", return_value=False), \
             patch.object(tail.subprocess, "Popen", side_effect=spawn) as launched, \
             patch.object(tail.subprocess, "run") as evaluate:
            tail.run()
        self.assertEqual(launched.call_count, 2)
        self.assertEqual([call.args[0] for call in idle.call_args_list], [0, 1])
        self.assertEqual(tail.read(tail.ROOT/"tails.complete.json")["status"], "completed")
        self.assertEqual(len(tail.read(tail.ROOT/"tails.complete.json")["outputs_sha256"]), 10)
        for spec in self.value["segments"].values():
            self.assertEqual(tail.read(spec["outer_job"])["status"], "completed")
        evaluate.assert_called_once()


if __name__ == "__main__": unittest.main()
