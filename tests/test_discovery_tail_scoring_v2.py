import unittest
from unittest.mock import patch
from experiments.radar_domain import discovery_tail_scoring_20261208_v2 as adapter


class TimeoutGuardTests(unittest.TestCase):
    def job(self):
        return {"status": "failed", "returncode": -15, "gpus": [0],
            "stop_reason": "Attempt, domain or project allowance exhausted", "cap_gpu_seconds": 2700,
            "started_at": 1000., "finished_at": 3668.996520757675, "gpu_seconds": 2668.996520757675}

    def test_actual_combined_message_is_accepted_from_numeric_evidence(self):
        evidence = adapter.validate_timeout(self.job(), 7372.786534070969, 48.42182515282923)
        self.assertEqual(evidence["original_stop_reason"], self.job()["stop_reason"])
        self.assertLess(evidence["domain_hours_including_cleanup"], 8)

    def test_unrelated_failure_or_nonexhausted_per_job_budget_is_rejected(self):
        for changed in ({"stop_reason": "arbitrary failure"}, {"returncode": 1},
                        {"finished_at": 2000., "gpu_seconds": 1000.}, {"status": "completed"}):
            with self.assertRaises(ValueError): adapter.validate_timeout({**self.job(), **changed}, 7372.8, 48.42)

    def test_actual_domain_or_project_exhaustion_is_not_relabelled(self):
        for domain, project in ((8*3600-1000, 48.42), (7372.8, 71.9)):
            with self.assertRaisesRegex(ValueError, "remain available"):
                adapter.validate_timeout(self.job(), domain, project)

    def test_only_one_guard_changes_and_original_functions_restore(self):
        original, bindings = adapter.base.require, adapter.base.Bindings
        with patch.object(adapter, "verify_files"):
            with adapter.admitted_timeout({"status": "passed", "source_files_sha256": {}}):
                adapter.base.require(False, "Original supervised time-cap failure required")
                with self.assertRaisesRegex(ValueError, "unrelated validation"):
                    adapter.base.require(False, "unrelated validation")
        self.assertIs(adapter.base.require, original)
        self.assertIs(adapter.base.Bindings, bindings)


if __name__ == "__main__": unittest.main()
