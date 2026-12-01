"""Complete only the never-started A2 after the registered admission race.

The frozen experimental modules, plan, states and three completed arms remain
unchanged. This explicit operational repair preserves the failed first launch,
serializes the missing original task, then uses the original full analysis.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1")
PLAN = ROOT / "plan.json"
PLAN_SHA = "fe47f4d98b2e88fd970957ccba8a88837b2df57a56c8bd10def5e220ac47a483"
MISSING = "A_20261004"
SCRIPT = Path("scripts/same_state_recheck_20261201/complete_unstarted_arm.py")


def modules():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.agent_feedback import rebuilt_same_state_runs as frozen
    return frozen, frozen.public


def save_state(frozen, public, **values):
    path = ROOT / "repair_sequence_status.json"
    old = frozen.read(path) if path.exists() else {"schema": "same_state_unstarted_arm_repair_v1", "started_at": time.time()}
    old.update(values, heartbeat_at=time.time())
    public.save_job(path, old)


def dead(pid):
    if type(pid) is not int or pid <= 0: raise ValueError("Invalid original process identity")
    try: os.kill(pid, 0)
    except ProcessLookupError: return True
    return False


def original_run_stopped(frozen, public):
    state = frozen.read(ROOT / "sequence_status.json")
    if state["status"] == "running": return False
    if state["status"] != "failed" or state["phase"] != "resume":
        raise ValueError("This repair is only for the failed original resume launch")
    failed = frozen.read(ROOT / "resume.failed.json")
    if (len(failed.get("errors", [])) != 1 or failed["errors"][0].get("key") != MISSING
            or failed.get("gold_opened") is not False or failed.get("evidence_kind") != "real_model"):
        raise ValueError("Exactly the registered unstarted A2 admission failure is required")
    started = frozen.read(ROOT / "resume.started.json")
    pids = [state["controller_pid"], started["controller_pid"]]
    for task in frozen.tasks(frozen.read(PLAN), "resume"):
        if task["key"] == MISSING: continue
        job = frozen.read(frozen.task_paths(task)[2])
        if job.get("status") != "completed" or job.get("returncode") != 0:
            raise ValueError("Preserve an incomplete/failed existing arm for separate review")
        pids.extend((job["supervisor_pid"], job["child_pid"]))
    return all(dead(pid) for pid in pids)


def admit(frozen, public):
    if frozen.digest(PLAN) != PLAN_SHA: raise ValueError("Original registered plan changed")
    if any((ROOT / name).exists() for name in ("resume.complete.json", "analysis.started.json", "analysis", "analysis.complete.json")):
        raise FileExistsError("A completion or analysis already exists")
    plan = frozen.read_plan(PLAN); public.require_runtime(plan)
    binding = frozen.read_execution_binding(frozen.binding_path(plan, "resume"))
    states = frozen.load_states(binding, binding["states_path"])
    marker = frozen.read(ROOT / "resume.started.json")
    if (marker.get("plan_sha256") != PLAN_SHA or marker["gpu_by_key"].get(MISSING) != 2
            or marker.get("binding_sha256") != frozen.digest(ROOT / "execution_binding.json")):
        raise ValueError("Original A2 assignment differs")
    tasks = frozen.tasks(plan, "resume")
    target = next(t for t in tasks if t["key"] == MISSING)
    untouched = [*frozen.task_paths(target), public.JOBS / (target["name"] + ".log")]
    if any(path.exists() for path in untouched):
        raise FileExistsError("Missing arm has already started or has partial output; no retry")
    failure_log = public.JOBS / (target["name"] + ".supervisor.log")
    frozen.guard([failure_log, *[path for task in tasks if task["key"] != MISSING for path in frozen.task_paths(task)]])
    log = failure_log.read_text()
    if ("Invalid diagnostic job accounting" not in log or "in supervisor" not in log
            or "in supervise\n" in log):
        raise ValueError("Expected pre-registration accounting exception not found")
    before = {str(p): frozen.digest(p) for p in [PLAN, ROOT / "freeze_record.json", ROOT / "execution_binding.json",
        ROOT / "cohort.json", ROOT / "cohort.states.jsonl", ROOT / "cohort.ledger.jsonl",
        ROOT / "resume.started.json", ROOT / "resume.failed.json", ROOT / "sequence_status.json", failure_log]}
    keys = [(s["id"], s["condition"]) for s in states]
    for task in tasks:
        if task["key"] == MISSING: continue
        frozen.validate_job(plan, task, marker, PLAN)
        prediction, runtime, job = frozen.task_paths(task)
        rows = [json.loads(line) for line in prediction.read_text().splitlines() if line.strip()]
        metadata = frozen.read(runtime)
        if ([(r["id"], r["condition"]) for r in rows] != keys
                or metadata.get("status") != "completed" or metadata.get("arm") != task["key"]
                or metadata.get("states") != len(states) or metadata.get("versions") != plan["versions"]
                or metadata.get("binding_sha256") != frozen.digest(ROOT / "execution_binding.json")
                or metadata.get("predictions_sha256") != frozen.digest(prediction)):
            raise ValueError("Existing arm completeness or identity differs")
        before.update({str(p): frozen.digest(p) for p in (prediction, runtime, job)})
    if public.ledger_state(time.time())[1]: raise RuntimeError("Other project jobs still active")
    budget = frozen.budget_state(plan, target["cap_seconds"])
    public.idle_gpu(2)
    record = {"schema": "same_state_unstarted_arm_admission_v1", "date": "2026-12-01", "status": "admitted",
              "evidence_kind": "real_model", "reason": "A2 supervisor failed its accounting check before job registration",
              "missing_arm": MISSING, "gpu": 2, "original_plan_sha256": PLAN_SHA,
              "original_arm_never_started": True, "absent_before_start": list(map(str, untouched)),
              "preserved_before_sha256": before, "repair_script_sha256": frozen.digest(SCRIPT),
              "controller_pid": os.getpid(), "admitted_at": time.time(), "budget": budget,
              "model_state_or_inference_configuration_changed": False, "existing_arms_rerun": False,
              "reference_answers_opened_by_repair": False}
    public.write_new(ROOT / "repair_admission.json", record)
    return plan, target, marker


def install_signals():
    def interrupted(signum, _): raise InterruptedError("Repair interrupted: " + str(signum))
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(signum, interrupted)


def supervisor(args, frozen, public):
    install_signals()
    for fd, path in ((args.budget_fd, public.JOBS / "budget.lock"), (args.controller_fd, ROOT / "controller.lock")):
        actual, expected = os.fstat(fd), path.stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino): raise ValueError("Wrong inherited lease")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if frozen.digest(ROOT / "repair_admission.json") != args.admission_sha256:
        raise ValueError("Pre-registered repair admission changed")
    admission = frozen.read(ROOT / "repair_admission.json")
    if (admission["controller_pid"] != os.getppid() or admission["repair_script_sha256"] != frozen.digest(SCRIPT)
            or admission["original_plan_sha256"] != PLAN_SHA or frozen.digest(PLAN) != PLAN_SHA):
        raise ValueError("Registered repair parent and source required")
    frozen.check_hashes(admission["preserved_before_sha256"])
    if any(Path(p).exists() for p in admission["absent_before_start"]): raise FileExistsError("Never restart A2")
    plan = frozen.read_plan(PLAN); public.require_runtime(plan)
    task = next(t for t in frozen.tasks(plan, "resume") if t["key"] == MISSING)
    public.idle_gpu(2); frozen.budget_state(plan, task["cap_seconds"])
    # The original child, model loader, state-only inference and watchdog are used.
    # With the other arms terminal, there is no concurrent job admission.
    frozen.supervise(plan, task, 2, PLAN)


def run_repair(frozen, public):
    install_signals()
    if frozen.digest(PLAN) != PLAN_SHA: raise ValueError("Original registered plan changed")
    public.require_runtime(frozen.read(PLAN))
    if (ROOT / "repair_sequence_status.json").exists(): raise FileExistsError("Repair already registered")
    public.write_new(ROOT / "repair_sequence_status.json", {"schema": "same_state_unstarted_arm_repair_v1",
        "status": "waiting", "phase": "wait_for_original_three_arms", "controller_pid": os.getpid(), "started_at": time.time()})
    started = time.monotonic()
    try:
        while not original_run_stopped(frozen, public):
            if time.monotonic() - started > 2 * 3600: raise TimeoutError("Original phase did not reach the required terminal state")
            save_state(frozen, public, status="waiting", phase="wait_for_original_three_arms")
            time.sleep(15)
        with (public.JOBS / "budget.lock").open("a") as budget, (ROOT / "controller.lock").open("a") as control:
            fcntl.flock(budget, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not original_run_stopped(frozen, public): raise RuntimeError("Original processes still active")
            plan, task, marker = admit(frozen, public)
            admission_sha = frozen.digest(ROOT / "repair_admission.json")
            admission = frozen.read(ROOT / "repair_admission.json")
            command = [sys.executable, "-u", str(SCRIPT), "--supervisor", "--budget-fd", str(budget.fileno()),
                       "--controller-fd", str(control.fileno()), "--admission-sha256", admission_sha]
            save_state(frozen, public, status="running", phase="complete_original_A2")
            with (ROOT / "repair_supervisor.log").open("x") as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(budget.fileno(), control.fileno()))
                try:
                    while process.poll() is None:
                        save_state(frozen, public, status="running", phase="complete_original_A2", supervisor_pid=process.pid)
                        try: process.wait(timeout=10)
                        except subprocess.TimeoutExpired: pass
                except BaseException:
                    # Keep the watchdog alive while it cleans its separate GPU-child session.
                    # The frozen inner cleanup can take 20+10 seconds; killing this
                    # supervisor sooner could leave its child without a watchdog.
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try: process.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            save_state(frozen, public, cleanup_pending=True, supervisor_pid=process.pid)
                    raise
                if process.returncode: raise RuntimeError("Missing-arm run failed; preserve its partial records")
            if frozen.digest(ROOT / "repair_admission.json") != admission_sha:
                raise ValueError("Repair admission changed during execution")
            frozen.check_hashes({str(SCRIPT): admission["repair_script_sha256"]})
            frozen.check_hashes(admission["preserved_before_sha256"])
            _, hashes = frozen.validate_outputs(plan, frozen.read_execution_binding(ROOT / "execution_binding.json"), "resume", marker, PLAN)
            frozen.budget_state(plan, 0)
            public.write_new(ROOT / "resume.complete.json", {"stage": "resume", "status": "completed", "plan_sha256": PLAN_SHA,
                "binding_sha256": frozen.digest(ROOT / "execution_binding.json"),
                "started_sha256": frozen.digest(ROOT / "resume.started.json"), "outputs_sha256": hashes,
                "gold_opened": False, "evidence_kind": "real_model", "operational_repair": {
                    "admission_path": str(ROOT / "repair_admission.json"), "admission_sha256": admission_sha,
                    "script": str(SCRIPT), "script_sha256": frozen.digest(SCRIPT), "only_original_unstarted_arm_completed": MISSING}})
            save_state(frozen, public, status="running", phase="analyze_complete_four_arms")
            frozen.analyze(PLAN)
            if frozen.digest(ROOT / "repair_admission.json") != admission_sha:
                raise ValueError("Repair admission changed during analysis")
            frozen.check_hashes({str(SCRIPT): admission["repair_script_sha256"]})
            frozen.check_hashes(admission["preserved_before_sha256"])
            save_state(frozen, public, status="completed", phase="analysis_completed", finished_at=time.time(),
                       admission_sha256=admission_sha,
                       analysis_complete_sha256=frozen.digest(ROOT / "analysis.complete.json"),
                       original_three_arms_and_failed_records_unchanged=True)
    except BaseException as error:
        save_state(frozen, public, status="failed", error=f"{type(error).__name__}: {error}", finished_at=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervisor", action="store_true")
    parser.add_argument("--budget-fd", type=int)
    parser.add_argument("--controller-fd", type=int)
    parser.add_argument("--admission-sha256")
    args = parser.parse_args()
    frozen, public = modules()
    if args.supervisor: return supervisor(args, frozen, public)
    frozen.guard([ROOT / "repair.lock", ROOT / "repair_sequence_status.json"])
    with (ROOT / "repair.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_repair(frozen, public)


if __name__ == "__main__":
    main()
