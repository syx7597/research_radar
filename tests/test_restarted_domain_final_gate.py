"""CPU metadata checks for the separately budgeted fixed final-tail result."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from tests import test_restarted_domain_completion_gate as support_module
from experiments.radar_domain import restarted_runs as runs
from experiments.agent_feedback import same_state_final_runs as final


class FinalGateTest(unittest.TestCase):
    def setUp(self):
        support = support_module.CompletionGateTest(); support.setUp(); self.addCleanup(support.doCleanups)
        self.root, self.plan, self.write = support.root, support.plan, support.write
        self.stack = support.stack
        self.stack.enter_context(patch.object(runs, "FINAL_VERIFIER", Path("fixture_final.py")))
        self.write(runs.FINAL_VERIFIER, {"evidence_kind": "cpu_fixture"})
        self.plan["schema"] = "same_state_final_plan_v3"; self.write(self.root / "plan.json", self.plan)
        self.stack.enter_context(patch.object(final, "read_plan", return_value=self.plan))
        plan_sha = runs.sha(self.root / "plan.json")
        path = self.root / "execution_binding.json"; binding = runs.read(path); binding["protocol_sha256"] = plan_sha; self.write(path,binding)
        path = self.root / "assembly_manifest.json"; manifest = runs.read(path); manifest["schema"] = "same_state_final_assembly_v3"; self.write(path,manifest)
        self.tails = runs.read(self.root / "segments.complete.json")
        self.tails["outputs_sha256"] = dict(list(self.tails["outputs_sha256"].items())[:9])
        self.write(self.root / "tails.complete.json", self.tails)
        path = self.root / "analysis.complete.json"; complete = runs.read(path)
        complete.update(plan_sha256=plan_sha, source_same_state_gpu_seconds=32667.667358398438,
                        additional_gpu_seconds=50., same_state_gpu_seconds=32717.667358398438)
        self.write(path,complete)
        self.review = support.review
        self.review.update(schema="same_state_final_result_review_v3",plan_sha256=plan_sha,
            verifier_sha256=runs.sha(runs.FINAL_VERIFIER),assembly_helper_sha256=runs.sha(runs.COMPLETION_VERIFIER),
            source_same_state_gpu_seconds=complete["source_same_state_gpu_seconds"],additional_gpu_seconds=50.,
            same_state_gpu_seconds=complete["same_state_gpu_seconds"])
        self.seal_review()

    def seal_review(self):
        path = self.root / "parent_result_review.json"
        self.review["analysis_complete_sha256"] = runs.sha(self.root / "analysis.complete.json")
        self.review["verified_inputs_sha256"] = {**self.plan["inputs_sha256"],**runs.hashes(p for p in self.root.rglob("*") if p.is_file() and p!=path)}
        self.write(path,self.review)

    def test_complete_final_review_admits_explicit_additional_allocation(self):
        proof = runs.diagnostic_gate(fixture=True)
        self.assertIn(str(runs.FINAL_VERIFIER), proof)
        self.assertIn(str(self.root / "tails.complete.json"), proof)

    def test_extra_allocation_cannot_exceed_registered_5400_seconds(self):
        path = self.root / "analysis.complete.json"; complete = runs.read(path)
        complete.update(additional_gpu_seconds=5401.,same_state_gpu_seconds=32667.667358398438+5401.)
        self.write(path,complete);self.review.update(additional_gpu_seconds=complete["additional_gpu_seconds"],same_state_gpu_seconds=complete["same_state_gpu_seconds"]);self.seal_review()
        with self.assertRaisesRegex(ValueError,"Full final-state"):
            runs.diagnostic_gate(fixture=True)

    def test_tail_proof_cannot_be_omitted(self):
        self.review["verified_inputs_sha256"].pop(next(iter(self.tails["outputs_sha256"])))
        self.write(self.root / "parent_result_review.json",self.review)
        with self.assertRaisesRegex(ValueError,"omitted or changed"):
            runs.diagnostic_gate(fixture=True)

    def test_mixed_run_requires_explicit_derived_binding(self):
        path=self.root / "execution_binding.json";value=runs.read(path);value["derived_from_fragments"]=False;self.write(path,value);self.seal_review()
        with self.assertRaisesRegex(ValueError,"Full final-state"):
            runs.diagnostic_gate(fixture=True)


if __name__ == "__main__":unittest.main()
