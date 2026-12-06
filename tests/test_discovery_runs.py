import unittest
from unittest.mock import patch
from experiments.radar_domain import discovery_runs_20261206 as run


class DiscoveryBudgetTests(unittest.TestCase):
    def setUp(self):
        paths = [str(p) for p in run.OLD_JOBS]
        amounts = [916.9792482852936, 925.8569147586823, 1595.956300497055, 1395.374383687973, 1319.4118390083313]
        self.plan = {"old_outer_sha256": {p: "fixture" for p in paths}}
        self.snapshot = {"rows": {p: {"finished_at": 1} for p in paths},
            "charges": dict(zip(paths, amounts)), "active": [],
            "total_seconds": run.shared.ANCHOR_SECONDS + (48.08315630620877-run.shared.ANCHOR_HOURS-run.shared.OUTSIDE_HOURS)*3600}

    def call(self, reserve=0):
        with patch.object(run, "ledger_snapshot", return_value=self.snapshot), patch.object(run, "check"):
            return run.budget(self.plan, reserve)

    def test_old_costs_once_and_own_cap(self):
        self.assertAlmostEqual(self.call(3600)["domain_gpu_seconds"], 6153.578686237335)
        self.assertAlmostEqual(self.call()["project_gpu_hours"], 48.08315630620877)
        self.snapshot["charges"][str(run.JOB)] = 3500
        self.assertAlmostEqual(self.call(100)["domain_gpu_seconds"], 9653.578686237335)
        with self.assertRaises(RuntimeError): self.call(100.01)

    def test_other_task_changed_prior_job_and_project_exhaustion_rejected(self):
        self.snapshot["active"] = ["another-project-task"]
        with self.assertRaises(RuntimeError): self.call()
        self.snapshot["active"] = []
        self.snapshot["rows"][str(run.OLD_JOBS[0])]["finished_at"] = None
        with self.assertRaises(ValueError): self.call()
        self.snapshot["rows"][str(run.OLD_JOBS[0])]["finished_at"] = 1
        self.snapshot["total_seconds"] += 24*3600
        with self.assertRaises(RuntimeError): self.call()

    def test_invalid_reservations_rejected(self):
        for reserve in (-1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError): self.call(reserve)


if __name__ == "__main__": unittest.main()
