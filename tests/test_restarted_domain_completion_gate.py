"""Synthetic admission records for the fully assembled public diagnostic."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack

from experiments.radar_domain import restarted_runs as runs
from experiments.agent_feedback import same_state_completion_runs as completion


class CompletionGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); previous = Path.cwd(); os.chdir(self.tmp.name)
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, previous)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.root = Path("diagnostic_fixture"); self.root.mkdir()
        for module, key, value in ((runs, "DIAGNOSTIC", self.root), (runs.public, "PROJECT", Path.cwd()),
                                   (runs, "VERIFIER", Path("fixture_math.py")),
                                   (runs, "COMPLETION_VERIFIER", Path("fixture_verifier.py"))):
            self.stack.enter_context(patch.object(module, key, value))
        for p in (runs.VERIFIER, runs.COMPLETION_VERIFIER, Path("experiments/agent_feedback/same_state_analysis.py"), Path("source/prefix.jsonl")):
            self.write(p, {"evidence_kind": "cpu_fixture"})
        source_hash = runs.sha("source/prefix.jsonl")
        self.plan = {"schema": "same_state_completion_plan_v2", "questions": 1, "states": 2,
                     "source_states": {"sha256": source_hash}, "inputs_sha256": {"source/prefix.jsonl": source_hash}}
        self.write(self.root / "plan.json", self.plan); plan_sha = runs.sha(self.root / "plan.json")
        self.stack.enter_context(patch.object(completion, "read_plan", return_value=self.plan))
        self.write(self.root / "freeze_record.json", {"cpu_fixture": True})
        self.write(self.root / "execution_binding.json", {"schema": "same_state_execution_binding_v1", "ready": False,
            "evidence_kind": "cpu_fixture", "derived_from_fragments": True, "protocol_sha256": plan_sha,
            "states_sha256": source_hash, "inputs_sha256": self.plan["inputs_sha256"]})
        self.write(self.root / "assembly_manifest.json", {"schema": "same_state_assembly_v2", "arms": {a: {} for a in runs.same.ARMS}})
        segments = {}
        for a in runs.same.ARMS:
            for ext in (".jsonl", ".runtime.json"):
                self.write(self.root / (a + ext), {"evidence_kind": "cpu_fixture"})
            for number in range(3):
                p = self.root / "fixture_segments" / (a + str(number) + ".json")
                self.write(p, {"evidence_kind": "cpu_fixture"}); segments[str(p)] = runs.sha(p)
        self.write(self.root / "segments.complete.json", {"status": "completed", "evidence_kind": "cpu_fixture", "outputs_sha256": segments})
        summary = self.root / "analysis/summary.json"; scored = self.root / "analysis/question_results.private.jsonl"
        self.write(summary, {"questions": 1, "continuation_replay_passed": True}); self.write(scored, {"evidence_kind": "cpu_fixture"})
        outputs = {str(p): runs.sha(p) for p in (summary, scored)}
        self.write(self.root / "analysis.complete.json", {"evidence_kind": "cpu_fixture", "plan_sha256": plan_sha,
            "same_state_gpu_seconds": 100., "analysis_sha256": runs.sha("experiments/agent_feedback/same_state_analysis.py"), "outputs_sha256": outputs})
        checked = {**self.plan["inputs_sha256"], **segments, **outputs}
        checked.update(runs.hashes([p for p in self.root.rglob("*") if p.is_file()]))
        self.review = {"schema": "same_state_completion_result_review_v2", "status": "passed", "evidence_kind": "cpu_fixture",
            "independent_recompute": True, "reviewer": "CPU fixture only", "plan_sha256": plan_sha,
            "summary_sha256": runs.sha(summary), "question_results_sha256": runs.sha(scored),
            "analysis_complete_sha256": runs.sha(self.root / "analysis.complete.json"),
            "verifier_sha256": runs.sha(runs.COMPLETION_VERIFIER), "statistic_helper_sha256": runs.sha(runs.VERIFIER),
            "questions": 1, "assembled_rows": 8, "same_state_gpu_seconds": 100., "verified_inputs_sha256": checked}
        self.write(self.root / "parent_result_review.json", self.review)

    @staticmethod
    def write(path, value):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def test_complete_review_binds_sources_segments_and_derived_outputs(self):
        result = runs.diagnostic_gate(fixture=True)
        self.assertIn("source/prefix.jsonl", result)
        self.assertIn(str(self.root / "A_20261003.runtime.json"), result)
        self.assertIn(str(runs.COMPLETION_VERIFIER), result)

    def test_review_cannot_omit_an_assembled_output(self):
        self.review["verified_inputs_sha256"].pop(str(self.root / "C_20261004.jsonl"))
        self.write(self.root / "parent_result_review.json", self.review)
        with self.assertRaisesRegex(ValueError, "bind all sources"):
            runs.diagnostic_gate(fixture=True)

    def test_changed_original_prefix_is_detected(self):
        self.write("source/prefix.jsonl", {"evidence_kind": "cpu_fixture", "changed": True})
        with self.assertRaisesRegex(ValueError, "Changed domain binding"):
            runs.diagnostic_gate(fixture=True)

    def test_pending_or_unreplayed_result_is_rejected(self):
        self.review["status"] = "pending"
        self.write(self.root / "parent_result_review.json", self.review)
        with self.assertRaisesRegex(ValueError, "passed independent recount"):
            runs.diagnostic_gate(fixture=True)


if __name__ == "__main__": unittest.main()
