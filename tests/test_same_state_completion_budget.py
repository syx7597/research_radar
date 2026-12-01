"""Temporary CPU ledgers for the fixed same-state completion resource pool."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.agent_feedback import same_state_completion_runs as runs
from experiments.agent_feedback.same_state_fragments import assemble_rows


class SameStateCompletionBudgetTest(unittest.TestCase):
    NOW = 1_000_000.0

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        previous = Path.cwd()
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(os.chdir, previous)
        os.chdir(self.temporary.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runs.public, "PROJECT", Path.cwd()))
        self.stack.enter_context(patch.object(runs.public, "JOBS", Path("fixture/jobs")))
        self.stack.enter_context(patch.object(runs, "SOURCE", Path("fixture/same_state_recheck_v1")))
        self.stack.enter_context(patch.object(runs, "ROOT", Path("fixture/same_state_completion_v2")))
        self.stack.enter_context(patch.object(runs.time, "time", return_value=self.NOW))
        self.stack.enter_context(patch.object(runs.public, "idle_gpu", side_effect=AssertionError("CPU ledger test cannot inspect GPU")))
        self.stack.enter_context(patch.object(runs.subprocess, "run", side_effect=AssertionError("CPU ledger test cannot launch subprocess")))
        names = ("probe_A_20261003", "collect_0", "collect_1", "resume_A_20261003", "resume_C_20261003", "resume_C_20261004")
        durations = (100., 3300., 3322.72070837021, 5366., 5366., 5366.)
        self.originals = {}
        for name, elapsed in zip(names, durations):
            path = runs.public.JOBS / (runs.SOURCE.name + "_" + name + ".json")
            self.write(path, self.record(path.stem, elapsed, status="failed" if "resume" in name else "completed", start=1000.))
            self.originals[str(path)] = self.sha(path)
        self.history = runs.public.JOBS / "cpu_fixture_earlier_project.json"
        self.history_seconds = runs.ANCHOR_SECONDS - runs.SOURCE_SECONDS
        self.write(self.history, self.record(self.history.stem, self.history_seconds, start=2000.))
        self.plan = {"evidence_kind": "cpu_fixture", "runtime": {"python_executable": "/cpu_fixture/python", "uid": 1001},
                     "arms": {arm: {"gpu": index} for index, arm in enumerate(runs.ARMS)},
                     "budget": {"original_jobs_sha256": self.originals,
                                "original_same_state_gpu_seconds": runs.SOURCE_SECONDS,
                                "shared_remaining_gpu_seconds": runs.ROUND_SECONDS - runs.SOURCE_SECONDS}}
        self.write(runs.ROOT / "plan.json", self.plan)
        self.write(runs.ROOT / "segments.started.json", {"controller_pid": 1001, "started_at": self.NOW,
                   "plan_sha256": self.sha(runs.ROOT / "plan.json"), "evidence_kind": "cpu_fixture"})

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True))

    def record(self, name, elapsed, *, status="completed", start=None, gpu=0):
        start = self.NOW - elapsed if start is None else start
        active = status in {"reserved", "starting", "running"}
        return {"name": name, "evidence_kind": "cpu_fixture", "status": status,
                "started_at": start, "finished_at": None if active else start + elapsed,
                "gpu_seconds": None if active else elapsed, "gpus": [gpu],
                "user": "yxsong", "uid": 1001, "controller_pid": 1001,
                "supervisor_pid": None if status == "reserved" else 1002, "child_pid": None}

    def segment(self, arm, elapsed, *, status="reserved", start=None):
        path = runs.job_path(arm)
        row = self.record(path.stem, elapsed, status=status, start=start, gpu=runs.ARMS.index(arm))
        row.update(shared_pool=True, cap_gpu_seconds=runs.ROUND_SECONDS - runs.SOURCE_SECONDS,
                   command=runs.child_command(self.plan, arm), plan_sha256=self.sha(runs.ROOT / "plan.json"),
                   stage_started_sha256=self.sha(runs.ROOT / "segments.started.json"))
        self.write(path, row)
        return path

    def four_segments(self, elapsed, *, status="reserved"):
        return [self.segment(arm, elapsed, status=status) for arm in runs.ARMS]

    def test_original_job_filter_retains_only_six_source_json_records(self):
        candidates = dict(self.originals)
        candidates.update({str(runs.job_path(runs.ARMS[0])): "a" * 64,
                           str(self.history): "b" * 64,
                           str(runs.public.JOBS / (runs.SOURCE.name + "_resume_A_20261004.supervisor.log")): "c" * 64,
                           str(runs.SOURCE / "plan.json"): "d" * 64})
        self.assertEqual(runs.original_jobs(candidates), self.originals)
        self.assertEqual(len(runs.original_jobs(candidates)), 6)

    def test_snapshot_captures_now_after_reading_a_newer_job(self):
        target = self.segment(runs.ARMS[0], 0, start=self.NOW + 1)
        clock, events = [self.NOW], []
        real_read = runs.read
        def reading(path):
            value = real_read(path)
            events.append(("read", str(path)))
            if Path(path) == target:
                clock[0] = self.NOW + 2
            return value
        def current_time():
            events.append(("now", clock[0]))
            return clock[0]
        with patch.object(runs, "read", side_effect=reading), patch.object(runs.time, "time", side_effect=current_time):
            snapshot = runs.ledger_snapshot()
        self.assertEqual(events[-1], ("now", self.NOW + 2))
        self.assertEqual(snapshot["charges"][str(target)], 1)
        self.assertEqual(snapshot["active"], [str(target)])

    def test_original_six_and_new_four_share_one_pool(self):
        self.four_segments(100, status="running")
        value = runs.budget(self.plan, stopping=True)
        self.assertAlmostEqual(value["original_same_state_gpu_seconds"], runs.SOURCE_SECONDS, places=6)
        self.assertAlmostEqual(value["new_segment_gpu_seconds"], 400, places=6)
        self.assertAlmostEqual(value["same_state_gpu_seconds"], runs.SOURCE_SECONDS + 400, places=6)
        self.assertAlmostEqual(value["remaining_same_state_seconds"], 9879.279291629791 - 400, places=6)
        self.assertAlmostEqual(value["project_gpu_hours"], runs.ANCHOR_HOURS + runs.OUTSIDE_HOURS + 400 / 3600, places=8)

    def test_reserved_jobs_count_before_supervisors_or_children_exist(self):
        self.four_segments(0)
        value = runs.budget(self.plan, stopping=True)
        self.assertEqual(value["active_segments"], 4)
        self.assertEqual(value["shutdown_margin_seconds"], 140)
        self.assertEqual(value["new_segment_gpu_seconds"], 0)
        for path in map(runs.job_path, runs.ARMS):
            row = runs.read(path)
            self.assertIsNone(row["supervisor_pid"])
            self.assertIsNone(row["child_pid"])

    def test_stopping_budget_requires_all_four_preallocated_records(self):
        paths = self.four_segments(1)
        paths[-1].unlink()
        with self.assertRaises((ValueError, RuntimeError)):
            runs.budget(self.plan, stopping=True)

    def test_active_reservation_identity_cannot_be_changed(self):
        paths = self.four_segments(1)
        original = runs.read(paths[0])
        for field, value in (("name", "cpu_fixture_different_task"), ("shared_pool", False),
                             ("gpus", [3]), ("plan_sha256", "0" * 64),
                             ("stage_started_sha256", "0" * 64), ("controller_pid", 9999),
                             ("cap_gpu_seconds", 32700)):
            self.write(paths[0], dict(original, **{field: value}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                runs.budget(self.plan, stopping=True)
        self.write(paths[0], original)

    def test_shutdown_margin_boundary_is_pooled_across_active_jobs(self):
        available = runs.ROUND_SECONDS - runs.SOURCE_SECONDS
        self.four_segments((available - 140) / 4)
        allowed = runs.budget(self.plan, stopping=True)
        self.assertAlmostEqual(allowed["remaining_same_state_seconds"], 140, places=6)
        self.four_segments((available - 140) / 4 + .01)
        with self.assertRaises(RuntimeError):
            runs.budget(self.plan, stopping=True)
        # Actual elapsed resource is still below the cap; only cleanup margin is exhausted.
        self.assertGreater(runs.budget(self.plan)["remaining_same_state_seconds"], 0)

    def test_completed_segments_release_only_their_cleanup_margin(self):
        start = self.NOW - 100
        self.segment(runs.ARMS[0], 10, start=start, status="completed")
        self.segment(runs.ARMS[1], 20, start=start, status="completed")
        self.segment(runs.ARMS[2], 100, start=start, status="running")
        self.segment(runs.ARMS[3], 100, start=start, status="reserved")
        value = runs.budget(self.plan, stopping=True)
        self.assertEqual(value["new_segment_gpu_seconds"], 230)
        self.assertEqual(value["active_segments"], 2)
        self.assertEqual(value["shutdown_margin_seconds"], 70)

    def test_each_segment_cannot_spend_the_shared_allowance_independently(self):
        allowance = runs.ROUND_SECONDS - runs.SOURCE_SECONDS
        self.four_segments(allowance / 3, status="completed")
        with self.assertRaises(RuntimeError):
            runs.budget(self.plan)

    def test_reservation_boundary_and_invalid_reservations(self):
        remaining = runs.ROUND_SECONDS - runs.SOURCE_SECONDS
        runs.budget(self.plan, reserve=remaining)
        with self.assertRaises(RuntimeError):
            runs.budget(self.plan, reserve=remaining + .01)
        for invalid in (-1, True, float("inf"), float("nan")):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                runs.budget(self.plan, reserve=invalid)

    def test_project_72h_gate_preserves_domain_8h(self):
        addition = (64 - runs.ANCHOR_HOURS - runs.OUTSIDE_HOURS) * 3600
        self.write(self.history, self.record(self.history.stem, self.history_seconds + addition, start=2000.))
        self.assertAlmostEqual(runs.budget(self.plan)["project_gpu_hours"], 64, places=8)
        self.write(self.history, self.record(self.history.stem, self.history_seconds + addition + 1, start=2000.))
        with self.assertRaises(RuntimeError):
            runs.budget(self.plan)

    def test_unrelated_active_job_and_changed_original_evidence_are_rejected(self):
        unexpected = runs.public.JOBS / "cpu_fixture_other_active.json"
        self.write(unexpected, self.record(unexpected.stem, 1, status="running"))
        with self.assertRaisesRegex(RuntimeError, "Unrelated"):
            runs.budget(self.plan)
        unexpected.unlink()
        original = Path(next(iter(self.originals)))
        original.write_text(original.read_text() + "\n")
        with self.assertRaises(ValueError):
            runs.budget(self.plan)

    def test_original_jobs_must_remain_terminal_at_the_frozen_total(self):
        path = Path(next(iter(self.originals)))
        original = runs.read(path)
        changed = dict(original, finished_at=None, status="running")
        self.write(path, changed)
        self.plan["budget"]["original_jobs_sha256"][str(path)] = self.sha(path)
        with self.assertRaisesRegex(ValueError, "complete and unchanged"):
            runs.budget(self.plan)
        self.write(path, dict(original, finished_at=original["finished_at"] + 1))
        self.plan["budget"]["original_jobs_sha256"][str(path)] = self.sha(path)
        with self.assertRaisesRegex(ValueError, "fees differ"):
            runs.budget(self.plan)

    def test_actual_clock_regression_is_still_rejected(self):
        self.segment(runs.ARMS[0], 0, start=self.NOW + 1)
        with self.assertRaisesRegex(ValueError, "clock regression"):
            runs.ledger_snapshot()

    def test_registered_prefix_counts_and_fixed_overlap_match_helper(self):
        # Structure-only synthetic states exercise assembly indexes, not execution replay.
        states = []
        for index in range(357):
            messages = [{"role": "system", "content": "cpu_fixture"}, {"role": "user", "content": "synthetic"},
                        {"role": "assistant", "content": "synthetic prefix"}, {"role": "tool", "content": "{}"}]
            for condition in ("clean", "divergent"):
                history = deepcopy(messages)
                if condition == "divergent":
                    history += [{"role": "assistant", "content": "synthetic divergence"}, {"role": "tool", "content": "{}"}]
                states.append({"id": f"cpu_fixture:{index}", "condition": condition, "messages": history,
                    "events": [{}] * (1 if condition == "clean" else 2), "prefix_calls": 1 if condition == "clean" else 2,
                    "remaining_calls": 22, "remaining_generated_tokens": 2048, "state_sha256": "0" * 64})
        expected = ((686, 686, 0, 28), (570, 570, 0, 144), (0, 0, 0, 714), (567, 566, 1, 147))
        generated = selected = 0
        for arm, (count, start, overlap, kept) in zip(runs.ARMS, expected):
            self.assertEqual(runs.PREFIX[arm], count)
            rows = [{"id": s["id"], "condition": s["condition"], "arm": arm,
                     "prediction": None, "evidence_kind": "cpu_fixture"} for s in states]
            segment = deepcopy(rows[start:])
            if overlap:
                segment[0]["prediction"] = "different CPU fixture output"
            assembled, report = assemble_rows(states, rows[:count], segment, arm)
            self.assertEqual(assembled, rows)
            self.assertEqual((report["pair_start"], report["skip_overlap"], report["selected_suffix_count"]),
                             (start, overlap, kept))
            self.assertEqual(report["overlap_equal"], False if overlap else None)
            generated += len(segment); selected += kept
        self.assertEqual((generated, selected), (1034, 1033))


if __name__ == "__main__":
    unittest.main()
