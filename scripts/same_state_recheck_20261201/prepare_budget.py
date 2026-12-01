"""Reconcile the shared job ledger and preserved outside-ledger metadata."""
import hashlib
import json
from pathlib import Path
import time
from experiments.agent_feedback import rebuilt_public_runs as public


def main():
    root = public.REBUILD / "same_state_preparation"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "budget_review.json"
    if destination.exists():
        raise FileExistsError("Keep the previous budget review")
    baseline = json.loads(Path("cache/public_recheck_20261201/outside_ledger_baseline.json").read_text())["files"]
    for row in baseline:
        assert public.digest(row["path"]) == row["sha256"], row["path"]
    # New model and evaluation runtimes have ordinary-account job records.
    baseline_paths = {row["path"] for row in baseline}
    candidates = [str(p) for p in Path("results").rglob("*.runtime.json")
                  if str(p) not in baseline_paths and "rebuild_20261130_" not in str(p)]
    assert not candidates, candidates
    total, active = public.ledger_state(time.time())
    assert not active, active
    old = public.read(public.REBUILD / "evaluation_preparation/budget_review_20261201.json")
    used = old["documented_anchor_gpu_hours"] + old["outside_ledger_delta_gpu_hours"] + (total - old["agent_ledger_anchor_seconds"]) / 3600
    report = {"schema": "rebuilt_same_state_budget_v1", "status": "reviewed", "ready": True,
              "rebuild_plan_sha256": public.digest(public.REBUILD / "plan.json"),
              "documented_anchor_gpu_hours": old["documented_anchor_gpu_hours"],
              "agent_ledger_anchor_seconds": old["agent_ledger_anchor_seconds"],
              "outside_ledger_delta_gpu_hours": old["outside_ledger_delta_gpu_hours"],
              "reserved_followup_gpu_hours": 8, "reviewed_at": time.time(), "reviewer": "AI /root",
              "review_date": "2026-12-01", "ledger_seconds_at_review": total,
              "project_gpu_hours_at_review": used, "budget_reserved": False,
              "other_ledger_evidence": {"previous_review": str(public.REBUILD / "evaluation_preparation/budget_review_20261201.json"),
                  "previous_review_sha256": public.digest(public.REBUILD / "evaluation_preparation/budget_review_20261201.json"),
                  "baseline_files_rechecked": len(baseline), "new_outside_runtime_candidates": candidates,
                  "active_project_jobs": active, "review_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
              "same_state_cap_gpu_hours": 32700 / 3600,
              "remaining_after_same_state_and_domain_caps": 72 - used - 32700 / 3600 - 8}
    assert report["remaining_after_same_state_and_domain_caps"] >= 0
    public.write_new(destination, report)
    print(json.dumps({"project_gpu_hours": used, "remaining_after_caps": report["remaining_after_same_state_and_domain_caps"]}))


if __name__ == "__main__":
    main()
