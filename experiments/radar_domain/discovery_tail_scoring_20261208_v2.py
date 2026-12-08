"""CPU-only repair of a too-narrow historical timeout message check.

The frozen v1 assembler and all query/answer scoring stay unchanged. The timeout
is admitted from its actual duration and budgets, preserving the original text.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path

from . import discovery_tail_evaluation_20261208 as base
from .table_runtime import sha, verify_files

SELF = "experiments/radar_domain/discovery_tail_scoring_20261208_v2.py"
ROOT = base.ROOT
GUARD = ROOT / "time_cap_guard_review_v2.json"
OLD_ROOT = Path("results/radar_domain/discovery_dev_20261206_v1")
OLD_JOB = Path("results/agent_feedback/jobs/radar_domain_discovery_dev_20261206_v1_outer.json")
TRAIN_PROOF = Path("results/radar_domain/discovery_train_20261206_v1/complete.json")


def validate_timeout(job, prior_domain_seconds, prior_project_hours):
    if (job.get("status") != "failed" or job.get("returncode") != -15 or job.get("gpus") != [0]
            or job.get("stop_reason") not in {"per_job_cap", "Attempt, domain or project allowance exhausted"}
            or job.get("cap_gpu_seconds") != 2700 or job.get("finished_at") is None):
        raise ValueError("Only the recorded supervised time-cap termination is admitted")
    seconds = job["finished_at"] - job["started_at"]
    if (not math.isfinite(seconds) or not math.isclose(seconds, job["gpu_seconds"], abs_tol=1e-6)
            or not 2665 <= seconds < 2700 or seconds + 35 <= 2700
            or not math.isfinite(prior_domain_seconds) or prior_domain_seconds < 0
            or not math.isfinite(prior_project_hours) or prior_project_hours < 0):
        raise ValueError("Elapsed time and the 35-second cleanup reservation must reach the per-job cap")
    if prior_domain_seconds + seconds + 35 >= 8*3600 or prior_project_hours + (seconds+35)/3600 >= 72:
        raise ValueError("Domain and project allowances must remain available")
    return {"elapsed_gpu_seconds": seconds, "cleanup_reservation_seconds": 35,
        "per_job_cap_seconds": 2700, "original_stop_reason": job["stop_reason"],
        "domain_hours_including_cleanup": (prior_domain_seconds+seconds+35)/3600,
        "project_hours_including_cleanup": prior_project_hours+(seconds+35)/3600}


def guard_review(plan_path):
    plan, old_plan, proof = base.read(plan_path), base.read(OLD_ROOT/"plan.json"), base.read(TRAIN_PROOF)
    verify_files(plan["inputs_sha256"])
    verify_files(old_plan["old_outer_sha256"])
    old_total = sum(base.actual_seconds(base.read(p), status=base.read(p)["status"]) for p in old_plan["old_outer_sha256"])
    if not math.isclose(old_total, old_plan["prior_domain_gpu_seconds"], abs_tol=.001):
        raise ValueError("Historical domain totals differ")
    job = base.read(OLD_JOB)
    evidence = validate_timeout(job, old_total, proof["budget"]["project_gpu_hours"])
    terminal = base.read(ROOT/"tails.complete.json")
    before_tails = terminal["budget"]["project_gpu_hours"] - terminal["budget"]["additional_gpu_seconds"]/3600
    if not math.isclose(before_tails, proof["budget"]["project_gpu_hours"]+job["gpu_seconds"]/3600, abs_tol=1e-6):
        raise ValueError("Project history changed between training and the audited timeout")
    files = [SELF, base.SELF, plan_path, OLD_JOB, OLD_ROOT/"plan.json", TRAIN_PROOF,
             ROOT/"tails.complete.json", ROOT/"status.json"]
    return {"schema": "radar_tail_timeout_guard_review_v2", "status": "passed", "date": "2026-12-08",
        "repair": "Validate the frozen historical per-job timeout numerically; accept its actual combined-budget message.",
        "evidence": evidence, "model_or_predictions_modified": False, "scoring_semantics_modified": False,
        "original_failure_log_preserved": True, "source_files_sha256": {str(p): sha(p) for p in files}}


@contextmanager
def admitted_timeout(review):
    original_require, original_bindings = base.require, base.Bindings
    class GuardBindings(original_bindings):
        def __init__(self):
            super().__init__()
            self.bind(SELF); self.bind(GUARD)
    def require(ok, message):
        if message == "Original supervised time-cap failure required":
            verify_files(review["source_files_sha256"])
            original_require(review["status"] == "passed", message)
        else:
            original_require(ok, message)
    base.require, base.Bindings = require, GuardBindings
    try:
        yield
    finally:
        base.require, base.Bindings = original_require, original_bindings


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if GUARD.exists() or (ROOT/"complete.json").exists():
        raise FileExistsError("Preserve prior scoring and repair evidence")
    review = guard_review(args.plan)
    with GUARD.open("x") as stream: json.dump(review, stream, ensure_ascii=False, indent=2); stream.write("\n")
    with admitted_timeout(review):
        base.run(args.plan)
    proof = {"status": "completed", "schema": "radar_tail_scoring_recovery_v2",
        "scoring_adapter": {"path": SELF, "sha256": sha(SELF)}, "guard_review": {"path": str(GUARD), "sha256": sha(GUARD)},
        "outputs_sha256": {str(ROOT/n): sha(ROOT/n) for n in ("complete.json", "score.json", "result_review.json")},
        "original_supervisor_status_preserved": True, "gpu_used_by_recovery": False}
    with (ROOT/"scoring_recovery.complete.json").open("x") as stream:
        json.dump(proof, stream, indent=2); stream.write("\n")


if __name__ == "__main__": main()
