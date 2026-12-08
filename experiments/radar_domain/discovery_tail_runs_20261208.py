"""Two fixed GPU tails complete the preserved 71-row discovery dev prefix."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from . import discovery_dev_runs_20261206 as previous
from . import restarted_runs as shared, table_inference as science
from .table_job_budget import ROUND_LEDGER_PATH
from experiments.agent_feedback.same_state_completion_runs import ledger_snapshot

public = shared.public
read, sha, check, hashes = shared.read, shared.sha, shared.check, shared.hashes
ROOT = Path("results/radar_domain/discovery_tail_20261208_v1")
OUTPUT = Path("data/radar_domain_recovery_v2/discovery_tail_20261208_v1")
PREP = Path("results/radar_domain/discovery_tail_20261208_preparation")
SELF = Path("experiments/radar_domain/discovery_tail_runs_20261208.py")
ADAPTER = Path("experiments/radar_domain/discovery_tail_20261208.py")
EVALUATOR = Path("experiments/radar_domain/discovery_tail_evaluation_20261208.py")
MODULE = "experiments.radar_domain.discovery_tail_runs_20261208"
PREFIX = "radar_domain_discovery_tail_20261208_v1"
OLD_JOBS = previous.OLD_JOBS + [previous.JOB]
CAP, TOTAL_CAP, PRIOR_SECONDS = 2700, 5400, 10041.783054828644
LAYOUT = {"part0": (70, 90, 0), "part1": (90, 108, 1)}
ASSEMBLY = {"old_prefix_stop": 71, "overlap_indices": [70], "segments": [
    {"name": "part0", "keep_start": 71, "keep_stop": 90},
    {"name": "part1", "keep_start": 90, "keep_stop": 108}]}


def segments(ids):
    old = read(previous.ROOT/"config.json")
    result = {}
    for name, (start, stop, gpu) in LAYOUT.items():
        result[name] = {"start": start, "stop": stop, "gpu_index": gpu,
            "config_path": str(ROOT/name/"config.json"), "runtime_path": str(ROOT/name/"runtime.json"),
            "output_dir": str(OUTPUT/name), "outer_job": str(public.JOBS/(PREFIX+"_"+name+"_outer.json")),
            "config": {**old, "job_id": PREFIX+"_"+name+"_generate", "gpu_index": gpu, "max_gpu_hours": .75},
            "question_ids": ids[start:stop]}
    return result


def validate_layout(value):
    ids = value["question_ids"]
    if len(ids) != len(set(ids)) or len(ids) != 108 or value["assembly"] != ASSEMBLY:
        raise ValueError("Fixed complete 108-question assembly required")
    if value["segments"] != segments(ids):
        raise ValueError("Keep the fixed ranges, GPUs, configuration and ordered segment IDs")
    retained = ids[:71] + value["segments"]["part0"]["question_ids"][1:] + value["segments"]["part1"]["question_ids"]
    if retained != ids or len(set(retained)) != 108:
        raise ValueError("Assembly must retain the old overlap and exactly one output for each question")


def budget(value, reserves=None):
    reserves = {} if reserves is None else reserves
    if set(reserves) - set(LAYOUT) or any(not public.finite(v) for v in reserves.values()):
        raise ValueError("Finite nonnegative reservations for named segments required")
    snapshot = ledger_snapshot(); check(value["old_outer_sha256"])
    for path in value["old_outer_sha256"]:
        if path not in snapshot["rows"] or snapshot["rows"][path].get("finished_at") is None:
            raise ValueError("All prior outer jobs must be terminal")
    old = sum(snapshot["charges"][p] for p in value["old_outer_sha256"])
    if not math.isclose(old, PRIOR_SECONDS, abs_tol=.001):
        raise ValueError("Prior domain fees changed")
    jobs = {name: spec["outer_job"] for name, spec in value["segments"].items()}
    if set(snapshot["active"]) - set(jobs.values()):
        raise RuntimeError("Another project task is active")
    if snapshot["total_seconds"] < shared.ANCHOR_SECONDS:
        raise ValueError("Project ledger regressed")
    current = {name: snapshot["charges"].get(path, 0) for name, path in jobs.items()}
    project = shared.ANCHOR_HOURS + (snapshot["total_seconds"]-shared.ANCHOR_SECONDS)/3600 + shared.OUTSIDE_HOURS
    reserved, charged = sum(reserves.values()), sum(current.values())
    if (any(current[name]+reserves.get(name, 0) > CAP+1e-6 for name in jobs)
            or charged+reserved > TOTAL_CAP+1e-6 or old+charged+reserved > 8*3600
            or project+reserved/3600 > 72):
        raise RuntimeError("Segment, aggregate, domain or project allowance exhausted")
    return {"prior_domain_gpu_seconds": old, "segments_gpu_seconds": current, "additional_gpu_seconds": charged,
            "domain_gpu_seconds": old+charged, "project_gpu_hours": project}


def require_dead_pids(audit, snapshot):
    old = read(previous.JOB); config = read(previous.ROOT/"config.json")
    stale = next(r for r in snapshot["jobs"] if r["job_id"] == config["job_id"])
    expected = {old["supervisor_pid"], old["child_pid"], stale["pid"]}
    if (old.get("status") != "failed" or old.get("finished_at") is None or old.get("returncode") != -15
            or stale.get("status") != "running" or stale.get("reserved_gpu_hours") != .75
            or not expected <= set(audit["source_processes_checked_dead"])):
        raise ValueError("Preserved interrupted worker and reservation need a process audit")
    if any(type(pid) is not int or pid <= 0 or Path(f"/proc/{pid}").exists() for pid in expected):
        raise ValueError("A prior source process is still present")


def freeze():
    from .discovery_inference_20261206 import admitted_discovery
    identity = public.runtime_identity()
    if ROOT.exists(): raise FileExistsError("Keep earlier tail registration")
    audit, replay = read(PREP/"source_audit.json"), read(PREP/"prefix_replay_review.json")
    check(audit["source_files_sha256"]); check(replay["source_files_sha256"])
    if (audit.get("status") != "terminal_time_cap_with_preserved_prefix" or audit.get("completed_rows") != 71
            or audit.get("full_questions") != 108 or replay.get("status") != "passed" or replay.get("rows") != 71
            or replay.get("predictions_scored") is not False or replay.get("token_accounting_verified") is not True):
        raise ValueError("A complete unscored 71-row replay review is required")
    snapshot = read(ROUND_LEDGER_PATH); require_dead_pids(audit, snapshot)
    old_config = read(previous.ROOT/"config.json")
    data = science.load_partition(old_config["split_manifest"], "dev")
    ids = [r["id"] for r in data["questions"]]
    raw = previous.OUTPUT/"rollouts.jsonl"; old_rows = science.rows(raw)
    if len(old_rows) != 71 or [r["id"] for r in old_rows] != ids[:71]:
        raise ValueError("Preserve the complete ordered 71-row prefix")
    if any((previous.ROOT/name).exists() for name in ("score.json", "complete.json", "generation.complete.json")):
        raise ValueError("Source must remain an unscored interrupted attempt")
    inputs = {**audit["source_files_sha256"], **replay["source_files_sha256"],
        **hashes([PREP/"source_audit.json", PREP/"prefix_replay_review.json", raw, previous.OUTPUT/"generation.json",
                  previous.ROOT/"config.json", SELF, ADAPTER, EVALUATOR, PREP/"software_review.json",
                  "experiments/radar_domain/table_evaluation.py", "experiments/radar_domain/table_scoring.py",
                  "experiments/radar_domain/predicate_scoring_guard.py",
                  "scripts/radar_restart_20261206/review_discovery_results.py"])}
    with admitted_discovery(data["catalog"]):
        _, _, admitted_inputs = science.load_config(previous.ROOT/"config.json")
        inputs.update(admitted_inputs); inputs.update(science.implementation_files())
    inputs.update(shared.runtime.model_files(old_config["base_model_dir"], old_config["adapter_dir"]))
    value = {"schema": "radar_discovery_tail_completion_v1", "ready": True, "runtime": identity,
        "question_ids": ids, "segments": segments(ids), "assembly": ASSEMBLY,
        "old_rollouts": {"path": str(raw), "sha256": sha(raw), "rows": 71},
        "old_generation": {"path": str(previous.OUTPUT/"generation.json"), "sha256": sha(previous.OUTPUT/"generation.json")},
        "source_audit": {"path": str(PREP/"source_audit.json"), "sha256": sha(PREP/"source_audit.json")},
        "prefix_replay_review": {"path": str(PREP/"prefix_replay_review.json"), "sha256": sha(PREP/"prefix_replay_review.json")},
        "inputs_sha256": inputs, "old_outer_sha256": hashes(OLD_JOBS),
        "legacy_inner_entries": {r["job_id"]: shared.object_sha(r) for r in snapshot["jobs"]},
        "per_segment_cap_seconds": CAP, "aggregate_cap_gpu_seconds": TOTAL_CAP,
        "prior_domain_gpu_seconds": PRIOR_SECONDS, "domain_cap_hours": 8, "project_cap_hours": 72,
        "automatic_retry": False, "automatic_followup": False, "partial_scores_used_for_selection": False}
    validate_layout(value); check(inputs); previous.legacy_entries(value)
    budget(value, {name: CAP for name in LAYOUT})
    public.write_new(ROOT/"inner_ledger_before.json", snapshot)
    inputs[str(ROOT/"inner_ledger_before.json")] = sha(ROOT/"inner_ledger_before.json")
    for spec in value["segments"].values():
        public.write_new(spec["config_path"], spec["config"]); inputs[spec["config_path"]] = sha(spec["config_path"])
    public.write_new(ROOT/"plan.json", value)
    public.write_new(ROOT/"freeze_record.json", {"plan_sha256": sha(ROOT/"plan.json")})


def plan():
    value = read(ROOT/"plan.json")
    if (value.get("schema") != "radar_discovery_tail_completion_v1" or value.get("ready") is not True
            or value.get("per_segment_cap_seconds") != CAP or value.get("aggregate_cap_gpu_seconds") != TOTAL_CAP
            or value.get("prior_domain_gpu_seconds") != PRIOR_SECONDS or value.get("domain_cap_hours") != 8
            or value.get("project_cap_hours") != 72 or value.get("automatic_retry") is not False
            or value.get("automatic_followup") is not False or value.get("partial_scores_used_for_selection") is not False
            or read(ROOT/"freeze_record.json").get("plan_sha256") != sha(ROOT/"plan.json")):
        raise ValueError("Immutable bounded tail plan required")
    validate_layout(value); check(value["inputs_sha256"]); previous.legacy_entries(value)
    if value["legacy_inner_entries"] != {r["job_id"]: shared.object_sha(r) for r in read(ROOT/"inner_ledger_before.json")["jobs"]}:
        raise ValueError("Preserve every archived inner entry")
    return value


def command(value, name):
    return [value["runtime"]["python_executable"], "-u", "-m", MODULE, "worker", "--segment", name]


def worker(name):
    from .discovery_tail_20261208 import selected_segment, write_segment
    value = plan(); public.require_runtime(value); spec = value["segments"][name]; job = read(spec["outer_job"])
    if (job.get("supervisor_pid") != os.getppid() or job.get("child_pid") != os.getpid()
            or job.get("uid") != os.geteuid() or job.get("user") != "yxsong" or job.get("command") != command(value, name)
            or job.get("gpus") != [spec["gpu_index"]] or job.get("plan_sha256") != sha(ROOT/"plan.json")
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(spec["gpu_index"])):
        raise ValueError("Owned ordinary-account segment supervisor required")
    if Path(spec["output_dir"]).exists() or Path(spec["runtime_path"]).exists(): raise FileExistsError("Keep partial segment")
    with selected_segment(ROOT/"plan.json", name):
        science.preflight(spec["config_path"], spec["runtime_path"])
        science.generate(spec["config_path"], spec["runtime_path"], spec["output_dir"])
    write_segment(ROOT/"plan.json", name)


def run():
    def interrupted(signum, _): raise InterruptedError(str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, interrupted)
    with (public.JOBS/"budget.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value = plan(); public.require_runtime(value)
        protected = [ROOT/"started.json", ROOT/"status.json", OUTPUT]
        for spec in value["segments"].values(): protected.extend([Path(spec["outer_job"]), Path(spec["runtime_path"])])
        if any(p.exists() or p.is_symlink() for p in protected): raise FileExistsError("No retry or overwrite")
        resource = budget(value, {name: CAP for name in LAYOUT})
        for spec in value["segments"].values(): public.idle_gpu(spec["gpu_index"])
        public.write_new(ROOT/"status.json", {"status": "running", "controller_pid": os.getpid(), "started_at": time.time()})
        public.write_new(ROOT/"started.json", {"plan_sha256": sha(ROOT/"plan.json"), "budget": resource})
        active, jobs, logs, mono = {}, {}, {}, {}
        def request_stop(names):
            # Signal every owned group first, so simultaneous limits share the
            # cleanup interval instead of waiting through two grace periods.
            for name in names:
                try: os.killpg(active[name].pid, signal.SIGTERM)
                except ProcessLookupError: pass
        def pending(name):
            jobs[name].update(status="cleanup_pending", heartbeat_at=time.time())
            public.save_job(Path(value["segments"][name]["outer_job"]), jobs[name])
        def finish(name, stop=None):
            process, job = active[name], jobs[name]
            if stop or shared.live_group(process.pid):
                job["stop_reason"] = stop or "live_descendants"
                shared.terminate_group(process, lambda: pending(name))
            code = process.wait(); job.update(returncode=code, finished_at=time.time())
            job["gpu_seconds"] = job["finished_at"]-job["started_at"]
            job["status"] = "completed" if code == 0 and not job.get("stop_reason") else "failed"
            public.save_job(Path(value["segments"][name]["outer_job"]), job); del active[name]
        try:
            for name, spec in value["segments"].items():
                job = {"name": Path(spec["outer_job"]).stem, "supervisor_pid": os.getpid(), "child_pid": None,
                    "user": "yxsong", "uid": os.geteuid(), "gpus": [spec["gpu_index"]], "command": command(value, name),
                    "started_at": time.time(), "finished_at": None, "status": "starting", "cap_gpu_seconds": CAP,
                    "plan_sha256": sha(ROOT/"plan.json"), "evidence_kind": "real_model"}
                jobs[name] = job; mono[name] = time.monotonic(); public.write_new(spec["outer_job"], job)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec["gpu_index"]), PYTHONHASHSEED="20261003",
                    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
                logs[name] = (ROOT/name/"worker.log").open("x")
                process = subprocess.Popen(job["command"], env=env, stdin=subprocess.DEVNULL, stdout=logs[name],
                    stderr=subprocess.STDOUT, start_new_session=True)
                active[name] = process; job.update(child_pid=process.pid, status="running"); public.save_job(Path(spec["outer_job"]), job)
            while active:
                expired = [name for name in active if active[name].poll() is None and time.monotonic()-mono[name] >= CAP-35]
                request_stop(expired)
                for name in list(active):
                    if name in expired: finish(name, "per_segment_cap")
                    elif active[name].poll() is not None: finish(name)
                    else:
                        jobs[name]["heartbeat_at"] = time.time(); public.save_job(Path(value["segments"][name]["outer_job"]), jobs[name])
                if active:
                    budget(value, {name: 35 for name in active})
                    time.sleep(2)
        except BaseException as exc:
            request_stop(list(active))
            for name in list(active): finish(name, f"supervisor:{type(exc).__name__}")
            for name, job in jobs.items():
                if job.get("finished_at") is None:
                    job.update(status="failed", finished_at=time.time(), error=str(exc))
                    job["gpu_seconds"] = job["finished_at"]-job["started_at"]
                    public.save_job(Path(value["segments"][name]["outer_job"]), job)
            raise
        finally:
            for stream in logs.values(): stream.close()
        if any(job["status"] != "completed" for job in jobs.values()) or set(jobs) != set(LAYOUT):
            raise RuntimeError("A segment stopped; preserve all outputs without scoring")
        plan(); previous.legacy_entries(value)
        outputs = []
        for spec in value["segments"].values():
            outputs.extend([Path(spec["output_dir"])/name for name in ("segment.json", "generation.json", "rollouts.jsonl")])
            outputs.extend([spec["runtime_path"], spec["outer_job"]])
        public.write_new(ROOT/"tails.complete.json", {"status": "completed", "plan_sha256": sha(ROOT/"plan.json"),
            "outputs_sha256": hashes(outputs), "budget": budget(value)})
    subprocess.run([value["runtime"]["python_executable"], "-m", "experiments.radar_domain.discovery_tail_evaluation_20261208",
                    "--plan", str(ROOT/"plan.json")], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("command", choices=("freeze", "run", "worker"))
    parser.add_argument("--segment", choices=tuple(LAYOUT)); args = parser.parse_args(); error = None
    if args.command == "worker" and args.segment is None: parser.error("worker requires --segment")
    try: worker(args.segment) if args.command == "worker" else {"freeze": freeze, "run": run}[args.command]()
    except BaseException as exc: error = f"{type(exc).__name__}: {exc}"; raise
    finally:
        status = ROOT/"status.json"
        if args.command == "run" and status.exists() and read(status).get("controller_pid") == os.getpid():
            value = read(status); value.update(status="failed" if error else "completed", error=error, finished_at=time.time())
            public.save_job(status, value)
