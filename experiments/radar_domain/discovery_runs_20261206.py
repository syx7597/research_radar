"""One bounded shared-model success adaptation; no automatic A/C training."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from . import schema_dev_runs_20261205 as previous
from . import restarted_runs as shared
from .table_job_budget import ROUND_LEDGER_PATH
from experiments.agent_feedback.same_state_completion_runs import ledger_snapshot

public = shared.public
read, sha, check, hashes = shared.read, shared.sha, shared.check, shared.hashes
ROOT = Path("results/radar_domain/discovery_train_20261206_v1")
OUTPUT = Path("data/radar_domain_recovery_v2/discovery_train_20261206_v1")
PREPARATION = Path("results/radar_domain/discovery_candidate_20261206_v1/preparation.json")
REVIEW = previous.ROOT / "result_review.json"
SELF = Path("experiments/radar_domain/discovery_runs_20261206.py")
MODULE = "experiments.radar_domain.discovery_runs_20261206"
JOB = public.JOBS / "radar_domain_discovery_20261206_v1_outer.json"
OLD_JOBS = previous.OLD_JOBS + [previous.JOB]
CAP = 3600


def budget(value, reserve=0):
    if not public.finite(reserve):
        raise ValueError("Finite nonnegative reservation required")
    snapshot = ledger_snapshot()
    check(value["old_outer_sha256"])
    for path in value["old_outer_sha256"]:
        if path not in snapshot["rows"] or snapshot["rows"][path].get("finished_at") is None:
            raise ValueError("Prior domain jobs must be terminal")
    old = sum(snapshot["charges"][p] for p in value["old_outer_sha256"])
    if not math.isclose(old, 6153.578686237335, abs_tol=.001):
        raise ValueError("Prior domain fees changed")
    if set(snapshot["active"]) - {str(JOB)}:
        raise RuntimeError("Another project task is active")
    if snapshot["total_seconds"] < shared.ANCHOR_SECONDS:
        raise ValueError("Project ledger regressed")
    project = shared.ANCHOR_HOURS + (snapshot["total_seconds"] - shared.ANCHOR_SECONDS)/3600 + shared.OUTSIDE_HOURS
    current = snapshot["charges"].get(str(JOB), 0)
    if current + reserve > CAP or old + current + reserve > 8*3600 or project + reserve/3600 > 72:
        raise RuntimeError("Training, domain or project budget exhausted")
    return {"old_domain_gpu_seconds": old, "adaptation_gpu_seconds": current,
            "domain_gpu_seconds": old + current, "project_gpu_hours": project}


def freeze():
    from . import discovery_training_20261206 as training
    if ROOT.exists():
        raise FileExistsError("Keep earlier registration")
    identity = public.runtime_identity()
    config = training.default_config()
    prep, review = read(PREPARATION), read(REVIEW)
    if (prep.get("status") != "cpu_preparation_completed" or prep.get("source_split") != "train"
            or prep.get("statistics", {}).get("records") != 576 or prep.get("full_reference_answers_identical") != 576
            or prep.get("model_runs") != 0 or review.get("status") != "passed" or review.get("questions") != 108):
        raise ValueError("Complete train-only preparation and prior dev review required")
    check(prep["inputs_sha256"]); check(review["source_files_sha256"])
    outputs = {v["path"]: v["sha256"] for v in prep["outputs"].values()}
    check(outputs)
    old_complete = read(previous.ROOT / "complete.json")
    check(old_complete["outputs_sha256"])
    initial = read(previous.OLD_ROOT / "tasks/train_I/complete.json")
    check(initial["outputs_sha256"])
    implementations = [SELF, "experiments/radar_domain/discovery_training_20261206.py",
        "experiments/radar_domain/discovery_curriculum_20261206.py", "experiments/radar_domain/table_training.py",
        "experiments/radar_domain/table_runtime.py", "experiments/radar_domain/table_job_budget.py",
        "scripts/radar_restart_20261201/training_entry.py", "experiments/radar_domain/restarted_runs.py"]
    inputs = {**prep["inputs_sha256"], **outputs, **initial["outputs_sha256"],
        **shared.runtime.model_files(config["base_model_dir"], config["adapter_dir"]),
        **hashes([PREPARATION, REVIEW, previous.ROOT/"complete.json", *implementations])}
    snapshot = read(ROUND_LEDGER_PATH)
    value = {"schema": "radar_discovery_adaptation_plan_v1", "ready": True, "runtime": identity,
        "config": config, "gpu_index": 0, "preparation": str(PREPARATION), "inputs_sha256": inputs,
        "old_outer_sha256": hashes(OLD_JOBS), "legacy_inner_entries": {
            r["job_id"]: shared.object_sha(r) for r in snapshot["jobs"]},
        "outer_cap_seconds": CAP, "domain_cap_hours": 8, "project_cap_hours": 72,
        "expected_records": 576, "expected_steps": 72, "expected_supervised_tokens": 161923,
        "expected_input_tokens": 3191539, "automatic_retry": False, "automatic_AC_training": False,
        "interpretation": "Shared successful-trajectory adaptation, not the A/C recovery intervention."}
    previous.legacy_entries(value); budget(value, CAP)
    public.write_new(ROOT/"inner_ledger_before.json", snapshot)
    public.write_new(ROOT/"config.json", config)
    value["inputs_sha256"].update(hashes([ROOT/"inner_ledger_before.json", ROOT/"config.json"]))
    public.write_new(ROOT/"plan.json", value)
    public.write_new(ROOT/"freeze_record.json", {"plan_sha256": sha(ROOT/"plan.json")})


def plan():
    from .discovery_training_20261206 import default_config
    value = read(ROOT/"plan.json")
    if (value.get("schema") != "radar_discovery_adaptation_plan_v1" or value.get("ready") is not True
            or value.get("config") != default_config() or value["config"] != read(ROOT/"config.json")
            or value.get("outer_cap_seconds") != CAP or value.get("automatic_retry") is not False
            or value.get("automatic_AC_training") is not False
            or read(ROOT/"freeze_record.json").get("plan_sha256") != sha(ROOT/"plan.json")):
        raise ValueError("Registered immutable adaptation plan required")
    check(value["inputs_sha256"]); previous.legacy_entries(value)
    return value


def command(value):
    return [value["runtime"]["python_executable"], "-u", "-m", MODULE, "worker"]


def worker():
    from . import discovery_training_20261206 as training
    value = plan(); public.require_runtime(value); job = read(JOB)
    if (job.get("supervisor_pid") != os.getppid() or job.get("child_pid") != os.getpid()
            or job.get("uid") != os.geteuid() or job.get("user") != "yxsong"
            or job.get("command") != command(value) or job.get("plan_sha256") != sha(ROOT/"plan.json")
            or job.get("gpus") != [0] or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"):
        raise ValueError("Registered ordinary-account supervisor required")
    if OUTPUT.exists() or (ROOT/"runtime.json").exists():
        raise FileExistsError("Keep existing training output")
    training.preflight(PREPARATION, ROOT/"config.json", ROOT/"runtime.json", gpu_index=0)
    training.train(PREPARATION, ROOT/"config.json", ROOT/"runtime.json", OUTPUT)


def run():
    def interrupted(signum, _): raise InterruptedError(str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, interrupted)
    with (public.JOBS/"budget.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value = plan(); public.require_runtime(value)
        if any(p.exists() or p.is_symlink() for p in (JOB, ROOT/"status.json", ROOT/"runtime.json", OUTPUT)):
            raise FileExistsError("No automatic retry or overwrite")
        resource = budget(value, CAP); public.idle_gpu(0)
        public.write_new(ROOT/"status.json", {"status": "running", "controller_pid": os.getpid(), "started_at": time.time()})
        public.write_new(ROOT/"started.json", {"plan_sha256": sha(ROOT/"plan.json"), "budget": resource})
        start = time.time(); mono = time.monotonic(); process = None
        job = {"name": JOB.stem, "supervisor_pid": os.getpid(), "child_pid": None, "user": "yxsong",
            "uid": os.geteuid(), "gpus": [0], "command": command(value), "started_at": start,
            "finished_at": None, "status": "starting", "plan_sha256": sha(ROOT/"plan.json"),
            "cap_gpu_seconds": CAP, "evidence_kind": "real_model"}
        public.write_new(JOB, job)
        def pending():
            job.update(status="cleanup_pending", heartbeat_at=time.time()); public.save_job(JOB, job)
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONHASHSEED="20261003", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
            with (ROOT/"worker.log").open("x") as log:
                process = subprocess.Popen(job["command"], env=env, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                job.update(child_pid=process.pid, status="running"); public.save_job(JOB, job)
                while process.poll() is None:
                    job["heartbeat_at"] = time.time(); public.save_job(JOB, job)
                    try:
                        budget(value, 35)
                        if time.monotonic() - mono >= CAP - 35: raise RuntimeError("per_job_cap")
                    except (ValueError, RuntimeError) as error:
                        job["stop_reason"] = str(error); shared.terminate_group(process, pending); break
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired: pass
                code = process.wait()
                if shared.live_group(process.pid):
                    job["stop_reason"] = "live_descendants"; shared.terminate_group(process, pending)
                job.update(returncode=code, status="completed" if code == 0 and not job.get("stop_reason") else "failed")
        except BaseException as error:
            if process is not None: shared.terminate_group(process, pending)
            job.update(status="failed", error=f"{type(error).__name__}: {error}"); raise
        finally:
            job["finished_at"] = time.time(); job["gpu_seconds"] = job["finished_at"] - start; public.save_job(JOB, job)
        if job["status"] != "completed": raise RuntimeError("Training stopped; artifacts preserved")
        result = read(OUTPUT/"run_result.json")
        if (result.get("status") != "completed" or result.get("stage") != "shared_success_adaptation"
                or result.get("arm") != "I_discovery" or result.get("global_steps") != value["expected_steps"]
                or result.get("actual_supervised_tokens") != value["expected_supervised_tokens"]
                or result.get("actual_input_tokens") != value["expected_input_tokens"]):
            raise ValueError("Actual training totals differ from the one-pass plan")
        weights = result["final_adapter_files_sha256"]; check(weights)
        inner = previous.legacy_entries(value)
        if inner.get(value["config"]["job_id"], {}).get("status") != "completed":
            raise ValueError("Inner training budget did not complete")
        public.write_new(ROOT/"complete.json", {"status": "completed", "plan_sha256": sha(ROOT/"plan.json"),
            "outputs_sha256": {**weights, **hashes([OUTPUT/"run_result.json", OUTPUT/"worker_result.json",
                OUTPUT/"model_probe.json", OUTPUT/"input_manifest.json", ROOT/"runtime.json", JOB])}, "budget": budget(value)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("command", choices=["freeze", "run", "worker"])
    args = parser.parse_args(); error = None
    try: {"freeze": freeze, "run": run, "worker": worker}[args.command]()
    except BaseException as exc: error = f"{type(exc).__name__}: {exc}"; raise
    finally:
        p = ROOT/"status.json"
        if args.command == "run" and p.exists() and read(p).get("controller_pid") == os.getpid():
            value = read(p); value.update(status="failed" if error else "completed", error=error, finished_at=time.time())
            public.save_job(p, value)
