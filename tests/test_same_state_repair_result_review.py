"""Synthetic provenance checks for an explicit never-started-arm completion."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from scripts.same_state_recheck_20261201.verify_results import ARMS, sha, verify_repair


@contextmanager
def fixture():
    before_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="unstarted_arm_review_fixture_") as folder:
        os.chdir(folder)
        try:
            root = Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1")
            jobs = Path("results/agent_feedback/jobs")
            prefix = root.name + "_resume_"
            script = Path("scripts/same_state_recheck_20261201/complete_unstarted_arm.py")
            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            base = [root / n for n in ("plan.json", "freeze_record.json", "execution_binding.json", "cohort.json",
                    "cohort.states.jsonl", "cohort.ledger.jsonl", "resume.started.json", "resume.failed.json", "sequence_status.json")]
            base.append(jobs / (prefix + "A_20261004.supervisor.log"))
            for path in [*base, script]: write(path, {"evidence_kind": "cpu_fixture"})
            write(root / "sequence_status.json", {"status": "failed", "phase": "resume"})
            write(root / "resume.failed.json", {"errors": [{"key": "A_20261004"}]})
            all_outputs = [p for arm in ARMS for p in (root / (arm + ".jsonl"), root / (arm + ".runtime.json"), jobs / (prefix + arm + ".json"))]
            for path in all_outputs:
                if "A_20261004" not in path.name:
                    write(path, {"evidence_kind": "cpu_fixture"}); base.append(path)
            admission = {"schema": "same_state_unstarted_arm_admission_v1", "status": "admitted", "missing_arm": "A_20261004",
                "gpu": 2, "original_arm_never_started": True, "model_state_or_inference_configuration_changed": False,
                "existing_arms_rerun": False, "original_plan_sha256": sha(root / "plan.json"),
                "repair_script_sha256": sha(script), "preserved_before_sha256": {str(p): sha(p) for p in base},
                "admitted_at": 100, "absent_before_start": [str(root / "A_20261004.jsonl"), str(root / "A_20261004.runtime.json"),
                    str(jobs / (prefix + "A_20261004.json")), str(jobs / (prefix + "A_20261004.log"))]}
            write(root / "repair_admission.json", admission)
            for path in all_outputs:
                if "A_20261004" in path.name: write(path, {"evidence_kind": "cpu_fixture"})
            write(jobs / (prefix + "A_20261004.json"), {"status": "completed", "returncode": 0, "gpus": [2],
                "started_at": 101, "supervisor_pid": 999, "plan_sha256": sha(root / "plan.json")})
            write(root / "analysis.complete.json", {"evidence_kind": "cpu_fixture"})
            write(root / "repair_sequence_status.json", {"original_three_arms_and_failed_records_unchanged": True,
                "admission_sha256": sha(root / "repair_admission.json"), "analysis_complete_sha256": sha(root / "analysis.complete.json"),
                "supervisor_pid": 999})
            write(root / "resume.complete.json", {"outputs_sha256": {str(p): sha(p) for p in all_outputs},
                "operational_repair": {"admission_path": str(root / "repair_admission.json"),
                    "admission_sha256": sha(root / "repair_admission.json"), "script": str(script),
                    "script_sha256": sha(script), "only_original_unstarted_arm_completed": "A_20261004"}})
            yield root, write
        finally:
            os.chdir(before_cwd)


class RepairResultReviewTest(unittest.TestCase):
    def test_all_original_three_arms_preserved(self):
        with fixture() as (root, _):
            result = verify_repair(root)
            self.assertEqual(result["preserved_files"], 19)
            self.assertEqual(result["missing_arm"], "A_20261004")

    def test_replacing_a_completed_arm_is_rejected(self):
        with fixture() as (root, write):
            write(root / "C_20261003.jsonl", {"evidence_kind": "cpu_fixture", "changed": True})
            with self.assertRaisesRegex(ValueError, "Pre-repair evidence changed"):
                verify_repair(root)

    def test_partial_final_inventory_is_rejected(self):
        with fixture() as (root, write):
            path = root / "resume.complete.json"; value = json.loads(path.read_text())
            value["outputs_sha256"].pop(str(root / "A_20261004.runtime.json")); write(path, value)
            with self.assertRaisesRegex(ValueError, "twelve"):
                verify_repair(root)


if __name__ == "__main__":
    unittest.main()
