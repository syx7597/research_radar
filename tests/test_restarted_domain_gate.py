"""CPU-only synthetic metadata for the restarted domain's diagnostic gate."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.radar_domain import restarted_runs as runs


class RestartedDomainGateTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        previous = Path.cwd()
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(os.chdir, previous)
        os.chdir(self.temporary.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path("fixture/same_state_recheck_cpu")
        self.verifier = Path("scripts/fixture_verifier.py")
        self.stack.enter_context(patch.object(runs.public, "PROJECT", Path.cwd()))
        self.stack.enter_context(patch.object(runs, "DIAGNOSTIC", self.root))
        self.stack.enter_context(patch.object(runs, "VERIFIER", self.verifier))
        self.stack.enter_context(patch.object(runs.public, "runtime_identity", side_effect=AssertionError("No runtime/GPU admission in CPU gate test")))
        self.stack.enter_context(patch.object(runs.public, "idle_gpu", side_effect=AssertionError("No GPU use in CPU gate test")))
        self.stack.enter_context(patch.object(runs.subprocess, "run", side_effect=AssertionError("No subprocess in CPU gate test")))

        self.analysis_source = Path("experiments/agent_feedback/same_state_analysis.py")
        self.text(self.analysis_source, "# cpu_fixture: frozen statistical implementation\n")
        self.text(self.verifier, "# cpu_fixture: independent verifier identity\n")
        self.static = Path("fixture/frozen_input.json")
        self.write(self.static, {"purpose": "cpu_fixture immutable input"})
        self.plan = {"evidence_kind": "cpu_fixture", "inputs_sha256": {str(self.static): self.sha(self.static)}}
        self.write(self.root / "plan.json", self.plan)
        self.write(self.root / "freeze_record.json", {"plan_sha256": self.sha(self.root / "plan.json")})
        self.write(self.root / "execution_binding.json", {"inputs_sha256": {str(self.static): self.sha(self.static)}})
        self.write(self.root / "resume.started.json", {"stage": "resume"})
        self.output = self.root / "fixture_output.json"
        self.write(self.output, {"purpose": "cpu_fixture completed continuation artifact"})
        self.write(self.root / "resume.complete.json", {"outputs_sha256": {str(self.output): self.sha(self.output)}})
        self.summary = self.root / "analysis/summary.json"
        self.private = self.root / "analysis/question_results.private.jsonl"
        self.write(self.summary, {"continuation_replay_passed": True, "questions": 1})
        self.text(self.private, json.dumps({"id": "cpu_fixture:q", "evidence_kind": "cpu_fixture"}) + "\n")
        self.complete = {"evidence_kind": "cpu_fixture", "plan_sha256": self.sha(self.root / "plan.json"),
                         "analysis_sha256": self.sha(self.analysis_source),
                         "outputs_sha256": {str(p): self.sha(p) for p in (self.summary, self.private)}}
        self.write(self.root / "analysis.complete.json", self.complete)
        self.review = {"schema": "same_state_independent_result_review_v1", "status": "passed",
                       "evidence_kind": "cpu_fixture", "independent_recompute": True,
                       "reviewer": "CPU fixture reviewer", "plan_sha256": self.sha(self.root / "plan.json"),
                       "analysis_sha256": self.sha(self.summary), "summary_sha256": self.sha(self.summary),
                       "question_results_sha256": self.sha(self.private),
                       "analysis_complete_sha256": self.sha(self.root / "analysis.complete.json"),
                       "verifier_sha256": self.sha(self.verifier), "operational_repair": None}
        self.write(self.root / "parent_result_review.json", self.review)
        self.read_plan = self.stack.enter_context(patch.object(runs.same, "read_plan", return_value=self.plan))
        self.read_binding = self.stack.enter_context(patch.object(runs.same, "read_execution_binding", return_value={"evidence_kind": "cpu_fixture"}))
        self.stage = self.stack.enter_context(patch.object(runs.same, "stage_complete", return_value=({}, {})))
        self.verify_repair = self.stack.enter_context(patch(
            "scripts.same_state_recheck_20261201.verify_results.verify_repair",
            side_effect=AssertionError("An unrepaired fixture must not invoke repair verification")))

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def text(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def write(self, path, value):
        self.text(path, json.dumps({"evidence_kind": "cpu_fixture", **value}, sort_keys=True))

    def gate(self):
        return runs.diagnostic_gate(fixture=True)

    def repaired(self):
        script = Path("scripts/same_state_recheck_20261201/complete_unstarted_arm.py")
        self.text(script, "# cpu_fixture: separately reviewed repair implementation\n")
        preserved = {}
        for index in range(19):
            path = self.root / f"preserved_{index:02d}.json"
            self.write(path, {"index": index, "purpose": "cpu_fixture original failure/three-arm evidence"})
            preserved[str(path)] = self.sha(path)
        admission = self.root / "repair_admission.json"
        status = self.root / "repair_sequence_status.json"
        self.write(admission, {"preserved_before_sha256": preserved, "repair_script_sha256": self.sha(script)})
        self.write(status, {"status": "completed", "phase": "analysis_completed"})
        self.write(self.root / "resume.complete.json", {
            "outputs_sha256": {str(self.output): self.sha(self.output)},
            "operational_repair": {"admission_sha256": self.sha(admission)}})
        proof = {"missing_arm": "A_20261004", "preserved_files": 19,
                 "admission_sha256": self.sha(admission),
                 "completion_sha256": self.sha(self.root / "resume.complete.json"),
                 "original_failed_records_preserved": True}
        self.review["operational_repair"] = deepcopy(proof)
        self.write(self.root / "parent_result_review.json", self.review)
        self.verify_repair.side_effect = None
        self.verify_repair.return_value = proof
        return proof, preserved, (admission, status, script)

    def test_completed_replayed_analysis_and_passed_review_are_bound(self):
        inputs = self.gate()
        self.read_plan.assert_called_once_with(self.root / "plan.json", fixture=True)
        self.read_binding.assert_called_once_with(self.root / "execution_binding.json", fixture=True)
        self.stage.assert_called_once_with(self.root / "plan.json", "resume", fixture=True)
        self.verify_repair.assert_not_called()
        for path in (self.summary, self.private, self.root / "parent_result_review.json", self.verifier, self.static, self.output):
            self.assertEqual(inputs[str(path)], self.sha(path))

    def test_missing_completed_analysis_is_rejected(self):
        (self.root / "analysis.complete.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.gate()

    def test_nonpassed_or_nonindependent_review_is_rejected(self):
        for field, value in (("status", "pending"), ("status", "failed"), ("independent_recompute", False),
                             ("reviewer", ""), ("evidence_kind", "real_model")):
            changed = dict(self.review, **{field: value})
            self.write(self.root / "parent_result_review.json", changed)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.gate()

    def test_summary_and_analysis_completion_identity_mismatches_are_rejected(self):
        for key in ("analysis_sha256", "summary_sha256", "analysis_complete_sha256", "question_results_sha256", "verifier_sha256"):
            self.write(self.root / "parent_result_review.json", dict(self.review, **{key: "0" * 64}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.gate()

    def test_valid_review_cannot_hide_a_wrong_completion_output_hash(self):
        changed = deepcopy(self.complete)
        changed["outputs_sha256"][str(self.summary)] = "0" * 64
        self.write(self.root / "analysis.complete.json", changed)
        review = dict(self.review, analysis_complete_sha256=self.sha(self.root / "analysis.complete.json"))
        self.write(self.root / "parent_result_review.json", review)
        with self.assertRaisesRegex(ValueError, "Changed domain binding"):
            self.gate()

    def test_missing_replay_attestation_is_rejected_even_with_matching_hashes(self):
        self.write(self.summary, {"continuation_replay_passed": False, "questions": 1})
        complete = deepcopy(self.complete)
        complete["outputs_sha256"][str(self.summary)] = self.sha(self.summary)
        self.write(self.root / "analysis.complete.json", complete)
        review = dict(self.review, analysis_sha256=self.sha(self.summary), summary_sha256=self.sha(self.summary),
                      analysis_complete_sha256=self.sha(self.root / "analysis.complete.json"))
        self.write(self.root / "parent_result_review.json", review)
        with self.assertRaises(ValueError):
            self.gate()

    def test_repair_verifier_is_called_and_every_proof_file_is_bound(self):
        _, preserved, files = self.repaired()
        inputs = self.gate()
        self.verify_repair.assert_called_once_with(self.root)
        for name, expected in preserved.items():
            self.assertEqual(inputs[name], expected)
        for path in files:
            self.assertEqual(inputs[str(path)], self.sha(path))

    def test_repair_proof_must_equal_the_independent_review_exactly(self):
        proof, _, _ = self.repaired()
        self.verify_repair.return_value = dict(proof, preserved_files=18)
        with self.assertRaisesRegex(ValueError, "repair review differs"):
            self.gate()

    def test_failed_repair_verification_is_not_bypassed_by_passed_review(self):
        self.repaired()
        self.verify_repair.side_effect = ValueError("cpu_fixture repaired evidence changed")
        with self.assertRaisesRegex(ValueError, "repaired evidence changed"):
            self.gate()

    def test_repair_marker_requires_reviewed_repair_evidence(self):
        self.repaired()
        self.review["operational_repair"] = None
        self.write(self.root / "parent_result_review.json", self.review)
        with self.assertRaises(ValueError):
            self.gate()

    def test_repair_provenance_changes_invalidate_frozen_domain_inputs(self):
        _, preserved, files = self.repaired()
        inputs = self.gate()
        for path in (*files, Path(next(iter(preserved)))):
            original = path.read_text()
            path.write_text(original + "\n")
            with self.subTest(path=str(path)), self.assertRaises(ValueError):
                runs.check(inputs)
            path.write_text(original)


if __name__ == "__main__":
    unittest.main()
