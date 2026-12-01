"""Complete fixed independent states from immutable timed-out prefixes.

Four tails share the original same-state round's remaining allocation. Frozen
model/state/inference semantics remain unchanged; original failures are retained.
No reference answer is opened before complete four-arm assembly and replay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import rebuilt_same_state_runs as old
from . import rebuilt_same_state_inference as inference
from . import same_state_analysis as analysis
from .same_state_fragments import assemble_rows, validate_fragment
from .same_state_inference import validate_inventory
from experiments.condition_consistency.executor import KoPLExecutor

public = old.public
ROOT = old.REBUILD / "same_state_completion_20261201_v2"
SOURCE = old.REBUILD / "same_state_recheck_v1"
AUDIT = old.REBUILD / "same_state_completion_preparation_20261201/source_audit.json"
SELF = Path("experiments/agent_feedback/same_state_completion_runs.py")
HELPER = Path("experiments/agent_feedback/same_state_fragments.py")
MODULE = "experiments.agent_feedback.same_state_completion_runs"
ARMS = tuple(old.ARMS)
PREFIX = dict(zip(ARMS, (686, 570, 0, 567)))
TOTAL = 714
SOURCE_SECONDS = 22820.72070837021
ROUND_SECONDS = 32700
ANCHOR_HOURS, ANCHOR_SECONDS, OUTSIDE_HOURS = 24.205480915484326, 85223.37118554115, 0.0010921646000002106
read, sha, check = old.read, old.digest, old.check_hashes


def hashes(paths):
    paths = list(paths); old.guard(paths)
    return {str(p): sha(p) for p in paths}


def job_name(arm): return ROOT.name + "_segment_" + arm
def job_path(arm): return public.JOBS / (job_name(arm) + ".json")
def segment_path(arm): return ROOT / "segments" / (arm + ".jsonl")
def segment_paths(arm):
    p = segment_path(arm); return p, p.with_suffix(".runtime.json"), job_path(arm)


def original_jobs(inputs):
    return {p: h for p, h in inputs.items() if Path(p).parent == public.JOBS and Path(p).suffix == ".json"
            and Path(p).name.startswith(SOURCE.name + "_")}


def source_inventory(*, fixture=False, replay=False, executor_factory=KoPLExecutor):
    source_plan = old.read_plan(SOURCE / "plan.json", fixture=fixture)
    source_binding = old.read_execution_binding(SOURCE / "execution_binding.json", fixture=fixture)
    audit = read(AUDIT)
    if (audit.get("schema") != "same_state_completion_source_audit_v1"
            or audit.get("status") != "verified_terminal_source_prefixes"
            or audit.get("all_server_local_hashes_match") is not True
            or audit.get("reference_answers_opened") is not False or audit.get("model_accuracy_computed") is not False
            or not fixture and audit.get("evidence_kind") == "cpu_fixture"):
        raise ValueError("Verified terminal prefix source audit required")
    check(audit["source_files_sha256"])
    states = old.load_states(source_binding, SOURCE / "cohort.states.jsonl")
    validate_inventory(states)
    expected = {a: audit["arms"][a]["prefix_rows"] for a in ARMS} if fixture else PREFIX
    if len(states) != audit["states_per_arm"] or not fixture and len(states) != TOTAL:
        raise ValueError("Keep every original state")
    inputs = {**source_plan["inputs_sha256"], **source_binding["inputs_sha256"], **audit["source_files_sha256"]}
    extra = [AUDIT, SOURCE / "plan.json", SOURCE / "freeze_record.json", SOURCE / "execution_binding.json",
             SOURCE / "cohort.states.jsonl", SOURCE / "cohort.json", SOURCE / "cohort.ledger.jsonl",
             SOURCE / "resume.started.json", SOURCE / "resume.failed.json", SOURCE / "sequence_status.json",
             SOURCE / "repair_sequence_status.json", SELF, HELPER, "experiments/agent_feedback/same_state_analysis.py"]
    if read(SOURCE / "sequence_status.json").get("status") != "failed" or read(SOURCE / "repair_sequence_status.json").get("status") != "failed":
        raise ValueError("Keep the failed original run and refused unstarted-arm repair")
    arms, prefixes = {}, {}
    executor = executor_factory(public.KB) if replay else None
    for arm in ARMS:
        item = audit["arms"][arm]; n = expected[arm]
        if not 0 <= n < len(states) or item != {"prefix_rows": n, "remaining_rows": len(states)-n,
                "pair_start": n-n%2, "skip_overlap": n%2, "partial_path": str(SOURCE / (arm + ".jsonl")) if n else None}:
            raise ValueError("Fixed prefix identity or original pair boundary differs")
        task = next(t for t in old.tasks(source_plan, "resume") if t["key"] == arm)
        paths = old.task_paths(task)
        if n:
            if paths[1].exists(): raise ValueError("Timed-out source unexpectedly has a completed runtime")
            rows = old.load_jsonl(paths[0], audit["source_files_sha256"][str(paths[0])])
            job = read(paths[2])
            if (job.get("status") != "failed" or job.get("stop_reason") != "per_job_cap"
                    or job.get("finished_at") is None or job.get("user") != "yxsong"
                    or job.get("plan_sha256") != sha(SOURCE / "plan.json")):
                raise ValueError("Only the registered original per-job timeout source is supported")
            if len(rows) != n or [(r["id"], r["condition"]) for r in rows] != [(s["id"], s["condition"]) for s in states[:n]]:
                raise ValueError("Source must be the complete consecutive valid prefix")
            if any(r.get("arm") != arm for r in rows): raise ValueError("Source arm identity differs")
            if replay: validate_fragment(executor, states[:n], rows, arm)
            prefix = {"path": str(paths[0]), "sha256": sha(paths[0]), "rows": n}
        else:
            if any(p.exists() or p.is_symlink() for p in (*paths, public.JOBS / (task["name"] + ".log"))):
                raise ValueError("Original A2 must remain never started")
            log = public.JOBS / (task["name"] + ".supervisor.log")
            old.guard([log])
            if "Invalid diagnostic job accounting" not in log.read_text(): raise ValueError("Original A2 admission failure missing")
            extra.append(log); rows = []; prefix = {"path": None, "sha256": None, "rows": 0}
        prefixes[arm] = rows
        arms[arm] = {"prefix": prefix, "pair_start": n-n%2, "skip_overlap": n%2,
                     "segment_rows": len(states)-(n-n%2), "selected_suffix_count": len(states)-n,
                     "gpu": ARMS.index(arm), "model": source_plan["models"][arm]}
    for stage in old.CAPS:
        for task in old.tasks(source_plan, stage):
            p = old.task_paths(task)[2]
            if p.exists(): extra.append(p)
    inputs.update(hashes(extra)); check(inputs)
    return source_plan, source_binding, audit, states, arms, prefixes, inputs


def ledger_snapshot():
    """Capture all rows BEFORE now; a newly published job cannot predate its end."""
    paths = list(public.JOBS.glob("*.json")); old.guard(paths)
    rows = {str(p): read(p) for p in paths}
    now = time.time()
    seconds, active, charges = 0., [], {}
    for name, row in rows.items():
        start, end, gpus = row.get("started_at"), row.get("finished_at"), row.get("gpus")
        if (not public.finite(start) or end is not None and not public.finite(end)
                or not isinstance(gpus, list) or not gpus or len(set(gpus)) != len(gpus)
                or any(type(g) is not int or g not in range(4) for g in gpus)):
            raise ValueError("Invalid project ledger entry")
        if end is None: active.append(name); end = now
        if end < start: raise ValueError("Actual ledger clock regression")
        charges[name] = (end-start)*len(gpus); seconds += charges[name]
    return {"captured_after_rows_at": now, "rows": rows, "charges": charges, "total_seconds": seconds, "active": active}


def budget(plan, *, reserve=0, stopping=False):
    if not public.finite(reserve): raise ValueError("Invalid reservation")
    snapshot = ledger_snapshot(); rows, charges = snapshot["rows"], snapshot["charges"]
    original_paths = plan["budget"]["original_jobs_sha256"]
    check(original_paths)
    if any(p not in rows or rows[p].get("finished_at") is None for p in original_paths):
        raise ValueError("Original stage ledger must remain complete and unchanged")
    original = sum(charges[p] for p in original_paths)
    if not math.isclose(original, plan["budget"]["original_same_state_gpu_seconds"], abs_tol=.001):
        raise ValueError("Original same-state fees differ")
    if stopping:
        marker_path = ROOT / "segments.started.json"
        marker = read(marker_path)
        for arm in ARMS:
            row = rows.get(str(job_path(arm)))
            if (row is None or row.get("name") != job_name(arm) or row.get("shared_pool") is not True
                    or row.get("gpus") != [plan["arms"][arm]["gpu"]]
                    or row.get("plan_sha256") != sha(ROOT / "plan.json")
                    or row.get("stage_started_sha256") != sha(marker_path)
                    or row.get("controller_pid") != marker["controller_pid"]
                    or row.get("cap_gpu_seconds") != plan["budget"]["shared_remaining_gpu_seconds"]):
                raise ValueError("Every admitted segment must remain in the shared-pool snapshot")
    current = sum(charges.get(str(job_path(a)), 0) for a in ARMS)
    phase = original + current
    if snapshot["total_seconds"] + .001 < ANCHOR_SECONDS: raise ValueError("Project ledger regressed")
    project = ANCHOR_HOURS + (snapshot["total_seconds"]-ANCHOR_SECONDS)/3600 + OUTSIDE_HOURS
    active = [p for p in snapshot["active"] if p in {str(job_path(a)) for a in ARMS}]
    other = [p for p in snapshot["active"] if p not in active]
    margin = 35 * len(active) if stopping else 0
    if other: raise RuntimeError("Unrelated project jobs remain active")
    if phase + reserve + margin > ROUND_SECONDS + 1e-6 or project + (reserve+margin)/3600 + 8 > 72 + 1e-9:
        raise RuntimeError("Shared same-state/project allowance reached")
    return {"same_state_gpu_seconds": phase, "new_segment_gpu_seconds": current, "original_same_state_gpu_seconds": original,
        "remaining_same_state_seconds": ROUND_SECONDS-phase, "project_gpu_hours": project,
        "active_segments": len(active), "shutdown_margin_seconds": margin, "captured_after_rows_at": snapshot["captured_after_rows_at"]}


def freeze(*, fixture=False, executor_factory=KoPLExecutor):
    if (ROOT / "plan.json").exists() or (ROOT / "freeze_record.json").exists(): raise FileExistsError("Keep every earlier completion attempt")
    source, binding, audit, states, arms, _, inputs = source_inventory(fixture=fixture, replay=True, executor_factory=executor_factory)
    public.require_runtime(source)
    originals = original_jobs(inputs)
    snap = ledger_snapshot()
    spent = sum(snap["charges"][p] for p in originals)
    if snap["active"] or not math.isclose(spent, SOURCE_SECONDS, abs_tol=.001):
        raise ValueError("Original terminal resource snapshot differs")
    spent = SOURCE_SECONDS
    plan = {"schema": "same_state_completion_plan_v2", "ready": not fixture,
        "evidence_kind": "cpu_fixture" if fixture else "real_model", "runtime": source["runtime"], "versions": source["versions"],
        "source_v1": {"root": str(SOURCE), "plan": {"path": str(SOURCE / "plan.json"), "sha256": sha(SOURCE / "plan.json")},
                      "execution_binding": {"path": str(SOURCE / "execution_binding.json"), "sha256": sha(SOURCE / "execution_binding.json")}},
        "source_audit": {"path": str(AUDIT), "sha256": sha(AUDIT)},
        "source_states": {"path": str(SOURCE / "cohort.states.jsonl"), "sha256": sha(SOURCE / "cohort.states.jsonl")},
        "source_cohort": {"path": str(SOURCE / "cohort.json"), "sha256": sha(SOURCE / "cohort.json")},
        "pool": source["pool"], "arms": arms, "states": len(states), "questions": len(states)//2,
        "initial_prompt_ids_sha256": binding["initial_prompt_ids_sha256"], "inputs_sha256": inputs,
        "budget": {"original_jobs_sha256": originals, "original_same_state_gpu_seconds": spent,
            "same_state_cap_seconds": ROUND_SECONDS, "shared_remaining_gpu_seconds": ROUND_SECONDS-spent,
            "reserved_domain_gpu_hours": 8, "project_cap_hours": 72, "anchor_gpu_hours": ANCHOR_HOURS,
            "anchor_ledger_seconds": ANCHOR_SECONDS, "outside_ledger_gpu_hours": OUTSIDE_HOURS,
            "allocation": "shared pool, active_count times 35 seconds shutdown margin",
            "original_per_arm_cap_reallocated": True},
        "training": False, "model_selection": False, "automatic_retry": False, "gold_opened": False}
    budget(plan, reserve=ROUND_SECONDS-spent)
    public.write_new(ROOT / "plan.json", plan)
    public.write_new(ROOT / "freeze_record.json", {"plan_sha256": sha(ROOT / "plan.json"), "gold_opened": False})
    public.write_new(ROOT / "sequence_status.json", {"status": "frozen", "phase": "frozen", "plan_sha256": sha(ROOT / "plan.json")})
    return plan


def read_plan(*, fixture=False):
    plan = read(ROOT / "plan.json")
    if (plan.get("schema") != "same_state_completion_plan_v2" or plan.get("evidence_kind") != ("cpu_fixture" if fixture else "real_model")
            or plan.get("ready") is not (not fixture) or plan.get("training") is not False
            or plan.get("model_selection") is not False or plan.get("automatic_retry") is not False
            or plan.get("gold_opened") is not False or set(plan["arms"]) != set(ARMS)
            or read(ROOT / "freeze_record.json").get("plan_sha256") != sha(ROOT / "plan.json")):
        raise ValueError("Frozen completion plan required")
    check(plan["inputs_sha256"])
    source, binding, audit, states, arms, _, inputs = source_inventory(fixture=fixture)
    if (plan["arms"] != arms or plan["inputs_sha256"] != inputs or plan["runtime"] != source["runtime"]
            or plan["versions"] != source["versions"] or plan["pool"] != source["pool"]
            or plan["states"] != len(states) or plan["questions"] != len(states)//2
            or plan["initial_prompt_ids_sha256"] != binding["initial_prompt_ids_sha256"]
            or plan["source_audit"] != {"path": str(AUDIT), "sha256": sha(AUDIT)}
            or plan["source_states"] != {"path": str(SOURCE / "cohort.states.jsonl"), "sha256": sha(SOURCE / "cohort.states.jsonl")}
            or plan["source_cohort"] != {"path": str(SOURCE / "cohort.json"), "sha256": sha(SOURCE / "cohort.json")}):
        raise ValueError("Completion inputs or full state identity differs")
    expected_budget = {"original_jobs_sha256": original_jobs(inputs),
        "original_same_state_gpu_seconds": SOURCE_SECONDS, "same_state_cap_seconds": ROUND_SECONDS,
        "shared_remaining_gpu_seconds": ROUND_SECONDS-SOURCE_SECONDS, "reserved_domain_gpu_hours": 8,
        "project_cap_hours": 72, "anchor_gpu_hours": ANCHOR_HOURS, "anchor_ledger_seconds": ANCHOR_SECONDS,
        "outside_ledger_gpu_hours": OUTSIDE_HOURS,
        "allocation": "shared pool, active_count times 35 seconds shutdown margin", "original_per_arm_cap_reallocated": True}
    if plan["budget"] != expected_budget: raise ValueError("Completion resource allocation changed")
    return plan


def load_states(plan):
    return old.load_jsonl(plan["source_states"]["path"], plan["source_states"]["sha256"])


def load_prefix(plan, arm):
    item = plan["arms"][arm]["prefix"]
    return old.load_jsonl(item["path"], item["sha256"]) if item["rows"] else []


def state(plan, **values):
    path = ROOT / "sequence_status.json"
    row = read(path); row.update(values, heartbeat_at=time.time(), plan_sha256=sha(ROOT / "plan.json"))
    public.save_job(path, row)


def child_command(plan, arm):
    return [plan["runtime"]["python_executable"], "-u", "-m", MODULE, "child", "--arm", arm]


def validate_segment(plan, arm, marker):
    prediction, runtime, job_file = segment_paths(arm)
    old.guard([prediction, runtime, job_file])
    job, metadata = read(job_file), read(runtime)
    if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason")
            or job.get("name") != job_name(arm) or job.get("user") != "yxsong" or job.get("uid") != plan["runtime"]["uid"]
            or type(job.get("uid")) is not int or job["uid"] <= 0 or job.get("gpus") != [plan["arms"][arm]["gpu"]]
            or job.get("command") != child_command(plan, arm) or job.get("plan_sha256") != sha(ROOT / "plan.json")
            or job.get("stage_started_sha256") != sha(ROOT / "segments.started.json")
            or job.get("evidence_kind") != plan["evidence_kind"]
            or any(not public.finite(job.get(k)) for k in ("started_at", "finished_at", "gpu_seconds"))
            or job["started_at"] < marker["started_at"] or job["finished_at"] < job["started_at"]
            or not math.isclose(job["gpu_seconds"], job["finished_at"]-job["started_at"], abs_tol=.001)
            or job["gpu_seconds"] > plan["budget"]["shared_remaining_gpu_seconds"]):
        raise ValueError("Complete real bounded segment job required")
    if (metadata.get("schema") != "same_state_segment_runtime_v2" or metadata.get("status") != "completed"
            or metadata.get("arm") != arm or metadata.get("states") != plan["arms"][arm]["segment_rows"]
            or metadata.get("pair_start") != plan["arms"][arm]["pair_start"]
            or metadata.get("predictions_sha256") != sha(prediction) or metadata.get("plan_sha256") != sha(ROOT / "plan.json")
            or metadata.get("versions") != plan["versions"] or metadata.get("evidence_kind") != plan["evidence_kind"]):
        raise ValueError("Segment runtime or original interval differs")
    rows = old.load_jsonl(prediction, metadata["predictions_sha256"])
    states = load_states(plan)[plan["arms"][arm]["pair_start"]:]
    if ([(r["id"], r["condition"]) for r in rows] != [(s["id"], s["condition"]) for s in states]
            or any(r.get("arm") != arm or r.get("evidence_kind") != plan["evidence_kind"] for r in rows)):
        raise ValueError("Fixed complete suffix order/provenance required")
    return rows, hashes((prediction, runtime, job_file))


def require_segments(plan):
    marker, complete = read(ROOT / "segments.started.json"), read(ROOT / "segments.complete.json")
    if (marker.get("plan_sha256") != sha(ROOT / "plan.json") or marker.get("gold_opened") is not False
            or complete.get("plan_sha256") != sha(ROOT / "plan.json") or complete.get("status") != "completed"
            or complete.get("started_sha256") != sha(ROOT / "segments.started.json")
            or complete.get("evidence_kind") != plan["evidence_kind"] or complete.get("gold_opened") is not False):
        raise ValueError("Complete fixed four-segment stage required")
    predictions, bound = {}, {}
    for arm in ARMS:
        predictions[arm], item = validate_segment(plan, arm, marker); bound.update(item)
    if complete.get("outputs_sha256") != bound or len(bound) != 12: raise ValueError("Exactly twelve segment bindings required")
    budget(plan)
    return predictions, bound


def run(*, fixture=False, launcher=None):
    if fixture and launcher is None: raise ValueError("CPU fixture requires explicit fake launcher")
    with (public.JOBS / "budget.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read_plan(fixture=fixture); public.require_runtime(plan)
        if read(ROOT / "sequence_status.json").get("status") != "frozen": raise ValueError("Stage already started")
        paths = [ROOT / f"segments.{n}.json" for n in ("started", "complete", "failed")]
        paths += [p for a in ARMS for p in segment_paths(a)]
        paths += [public.JOBS / (job_name(a) + suffix) for a in ARMS for suffix in (".log", ".supervisor.log", ".lock")]
        if any(p.exists() or p.is_symlink() for p in paths): raise FileExistsError("Keep previous segment attempts")
        snap = budget(plan)
        if snap["active_segments"]: raise RuntimeError("Unexpected active segment")
        for a in ARMS: public.idle_gpu(plan["arms"][a]["gpu"])
        marker = {"schema": "same_state_segments_start_v2", "controller_pid": os.getpid(), "started_at": time.time(),
            "plan_sha256": sha(ROOT / "plan.json"), "gold_opened": False, "evidence_kind": plan["evidence_kind"],
            "budget": snap, "arms": list(ARMS)}
        public.write_new(ROOT / "segments.started.json", marker)
        # Publish all allocations before starting any watchdog. Every budget
        # snapshot therefore covers all admitted/in-flight tasks, even at startup.
        for arm in ARMS:
            public.write_new(job_path(arm), {"name": job_name(arm), "status": "reserved", "started_at": marker["started_at"],
                "finished_at": None, "controller_pid": os.getpid(), "supervisor_pid": None, "child_pid": None,
                "user": "yxsong", "uid": plan["runtime"]["uid"], "gpus": [plan["arms"][arm]["gpu"]],
                "command": child_command(plan, arm), "plan_sha256": sha(ROOT / "plan.json"),
                "stage_started_sha256": sha(ROOT / "segments.started.json"), "evidence_kind": plan["evidence_kind"],
                "cap_gpu_seconds": plan["budget"]["shared_remaining_gpu_seconds"], "shared_pool": True})
        state(plan, status="running", phase="running_segments")
        def execute(arm):
            if launcher is not None: return launcher(plan, arm, marker)
            command = [plan["runtime"]["python_executable"], "-u", "-m", MODULE, "supervisor", "--arm", arm,
                       "--lock-fd", str(lease.fileno()), "--stage-sha256", sha(ROOT / "segments.started.json")]
            with (public.JOBS / (job_name(arm) + ".supervisor.log")).open("x") as log:
                subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, pass_fds=(lease.fileno(),))
        errors = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(execute, arm): arm for arm in ARMS}
            for future in as_completed(futures):
                arm = futures[future]
                try: future.result()
                except BaseException as error:
                    errors.append({"arm": arm, "error": str(error)})
                    row = read(job_path(arm))
                    if row["status"] == "reserved" and row["supervisor_pid"] is None:
                        row.update(status="failed", finished_at=time.time(), stop_reason="supervisor_not_started", error=str(error))
                        row["gpu_seconds"] = row["finished_at"]-row["started_at"]; public.save_job(job_path(arm), row)
        if errors:
            public.write_new(ROOT / "segments.failed.json", {"errors": errors, "gold_opened": False, "evidence_kind": plan["evidence_kind"]})
            state(plan, status="failed", phase="segments_failed", errors=errors)
            raise RuntimeError("Shared-pool completion incomplete; keep all partials and do not score")
        bound = {}
        for arm in ARMS:
            _, item = validate_segment(plan, arm, marker); bound.update(item)
        read_plan(fixture=fixture); final_budget = budget(plan)
        public.write_new(ROOT / "segments.complete.json", {"status": "completed", "plan_sha256": sha(ROOT / "plan.json"),
            "started_sha256": sha(ROOT / "segments.started.json"), "outputs_sha256": bound, "budget": final_budget,
            "gold_opened": False, "evidence_kind": plan["evidence_kind"]})
        state(plan, status="segments_completed", phase="segments_completed", budget=final_budget)


def supervise(args):
    def interrupted(signum, _): raise InterruptedError("Segment watchdog interrupted: " + str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, interrupted)
    actual, expected = os.fstat(args.lock_fd), (public.JOBS / "budget.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino): raise ValueError("Wrong inherited project lease")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Heavy asset checks run in the supervised child, inside the charged window.
    plan, marker = read(ROOT / "plan.json"), read(ROOT / "segments.started.json")
    if (marker["controller_pid"] != os.getppid() or sha(ROOT / "segments.started.json") != args.stage_sha256
            or marker["plan_sha256"] != sha(ROOT / "plan.json")
            or plan.get("evidence_kind") != "real_model" or plan.get("ready") is not True
            or os.geteuid() != plan["runtime"]["uid"] or sys.executable != plan["runtime"]["python_executable"]):
        raise ValueError("Registered real segment watchdog required")
    with job_path(args.arm).with_suffix(".lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        row = read(job_path(args.arm))
        if (row.get("status") != "reserved" or row.get("supervisor_pid") is not None
                or row.get("controller_pid") != os.getppid() or row.get("command") != child_command(plan, args.arm)):
            raise ValueError("Segment allocation already claimed")
        row.update(supervisor_pid=os.getpid(), status="starting", heartbeat_at=time.time()); public.save_job(job_path(args.arm), row)
        deadline = time.monotonic() + max(0, plan["budget"]["shared_remaining_gpu_seconds"]-(time.time()-row["started_at"])-35)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(plan["arms"][args.arm]["gpu"]), PYTHONHASHSEED="20261003",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        child = None
        try:
            with job_path(args.arm).with_suffix(".log").open("x") as log:
                child = subprocess.Popen(row["command"], env=env, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                row.update(child_pid=child.pid, status="running"); public.save_job(job_path(args.arm), row)
                while child.poll() is None:
                    row["heartbeat_at"] = time.time(); public.save_job(job_path(args.arm), row)
                    try:
                        budget(plan, stopping=True)
                        if time.monotonic() >= deadline: raise RuntimeError("independent_shared_pool_deadline")
                    except (ValueError, RuntimeError) as error:
                        row["stop_reason"] = str(error); public.terminate_owned(child); break
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired: pass
                code = child.wait(); row.update(returncode=code, status="completed" if code == 0 and not row.get("stop_reason") else "failed")
        except BaseException as error:
            if child is not None: public.terminate_owned(child)
            row.update(status="failed", error=f"{type(error).__name__}: {error}"); raise
        finally:
            row["finished_at"] = time.time(); row["gpu_seconds"] = row["finished_at"]-row["started_at"]
            public.save_job(job_path(args.arm), row)
        if row["status"] != "completed": raise RuntimeError("Segment did not complete within the shared original budget")


def child(arm):
    plan = read_plan(); public.require_runtime(plan)
    plan_sha = sha(ROOT / "plan.json")
    row = read(job_path(arm)); marker = read(ROOT / "segments.started.json")
    if (row.get("supervisor_pid") != os.getppid() or row.get("child_pid") != os.getpid()
            or row.get("command") != child_command(plan, arm) or row.get("plan_sha256") != sha(ROOT / "plan.json")
            or row.get("stage_started_sha256") != sha(ROOT / "segments.started.json")
            or row.get("user") != "yxsong" or row.get("uid") != os.geteuid()
            or row.get("gpus") != [plan["arms"][arm]["gpu"]]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(plan["arms"][arm]["gpu"])):
        raise ValueError("Child requires its original allocated watchdog")
    prediction, runtime, _ = segment_paths(arm)
    if prediction.exists() or runtime.exists(): raise FileExistsError("Never overwrite segment output")
    public.idle_gpu(plan["arms"][arm]["gpu"])
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import PeftModel
    set_seed(20261003)
    tokenizer = AutoTokenizer.from_pretrained(public.BASE, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    executor = KoPLExecutor(str(public.KB))
    states = load_states(plan)[plan["arms"][arm]["pair_start"]:]
    prompts = {s["id"]: plan["initial_prompt_ids_sha256"][s["id"]] for s in states}
    inference.validate_initial_states(executor, tokenizer, states, prompts)
    model = AutoModelForCausalLM.from_pretrained(public.BASE, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(model, plan["arms"][arm]["model"]["adapter"]).eval()
    def generate_tokens(ids, allowance):
        batch = tokenizer.pad({"input_ids": [ids]}, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=allowance, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
        return output[0].tolist()
    prediction.parent.mkdir(parents=True, exist_ok=True); begin = time.monotonic()
    with prediction.open("x") as stream:
        for i, value in enumerate(inference.resume_rows(executor, tokenizer, generate_tokens, states, arm, evidence_kind="real_model")):
            stream.write(json.dumps(value, ensure_ascii=False) + "\n"); stream.flush()
            print(json.dumps({"states_completed": i+1, "segment_states": len(states), "seconds": time.monotonic()-begin}), flush=True)
    if sha(ROOT / "plan.json") != plan_sha: raise ValueError("Completion plan changed during generation")
    public.write_new(runtime, {"schema": "same_state_segment_runtime_v2", "status": "completed", "arm": arm,
        "states": len(states), "pair_start": plan["arms"][arm]["pair_start"], "predictions_sha256": sha(prediction),
        "plan_sha256": plan_sha, "versions": plan["versions"], "evidence_kind": "real_model",
        "seconds": time.monotonic()-begin, "unchanged_resume_implementation_sha256": sha("experiments/agent_feedback/rebuilt_same_state_inference.py")})


def assemble(*, fixture=False, executor_factory=KoPLExecutor):
    plan = read_plan(fixture=fixture); public.require_runtime(plan)
    if (ROOT / "assembly_manifest.json").exists() or (ROOT / "execution_binding.json").exists() or any((ROOT / (a + ".jsonl")).exists() for a in ARMS):
        raise FileExistsError("Keep previous or partial assembly")
    segments, segment_hashes = require_segments(plan)
    states = load_states(plan); executor = executor_factory(public.KB)
    manifest = {"schema": "same_state_assembly_v2", "evidence_kind": plan["evidence_kind"], "derived_from_fragments": True,
        "plan_sha256": sha(ROOT / "plan.json"), "source_v1": str(SOURCE),
        "source_states": plan["source_states"], "source_cohort": plan["source_cohort"],
        "inputs_sha256": {**plan["inputs_sha256"], **segment_hashes}, "arms": {}, "gold_opened": False,
        "selection_rule": "fixed original prefix plus segment after fixed overlap; original row always retained"}
    state(plan, status="running", phase="assembling")
    predictions = {}
    for arm in ARMS:
        prefix = load_prefix(plan, arm); suffix = segments[arm]; start = plan["arms"][arm]["pair_start"]
        validate_fragment(executor, states[:len(prefix)], prefix, arm)
        validate_fragment(executor, states[start:], suffix, arm)
        combined, counts = assemble_rows(states, prefix, suffix, arm)
        output = ROOT / (arm + ".jsonl")
        public.write_new(output, combined, jsonl=True); predictions[arm] = combined
        manifest["arms"][arm] = {"prefix": plan["arms"][arm]["prefix"],
            "segment": {"path": str(segment_path(arm)), "sha256": sha(segment_path(arm)), "rows": len(suffix)},
            "pair_start": start, "skip_overlap": plan["arms"][arm]["skip_overlap"],
            "selected_suffix_count": plan["arms"][arm]["selected_suffix_count"],
            "overlap_equal": counts["overlap_equal"],
            "assembled": {"path": str(output), "sha256": sha(output), "rows": len(combined)}}
    analysis.validate_resumes(executor, states, predictions)
    read_plan(fixture=fixture); check(segment_hashes)
    public.write_new(ROOT / "assembly_manifest.json", manifest)
    inputs = {**plan["inputs_sha256"], **segment_hashes, **hashes([ROOT / "plan.json", ROOT / "freeze_record.json",
        ROOT / "segments.started.json", ROOT / "segments.complete.json", ROOT / "assembly_manifest.json",
        *[ROOT / (a + ".jsonl") for a in ARMS]])}
    binding = {"schema": "same_state_execution_binding_v1", "ready": not fixture, "derived_from_fragments": True,
        "evidence_kind": plan["evidence_kind"], "protocol_path": str(ROOT / "plan.json"), "protocol_sha256": sha(ROOT / "plan.json"),
        "states_sha256": plan["source_states"]["sha256"], "state_replay_passed": True, "token_budget_passed": True,
        "inference_sha256": sha("experiments/agent_feedback/rebuilt_same_state_inference.py"), "versions": plan["versions"],
        "initial_prompt_ids_sha256": plan["initial_prompt_ids_sha256"], "inputs_sha256": inputs,
        "assembly_manifest": {"path": str(ROOT / "assembly_manifest.json"), "sha256": sha(ROOT / "assembly_manifest.json")}}
    public.write_new(ROOT / "execution_binding.json", binding)
    for arm in ARMS:
        job = read(job_path(arm)); original = public.JOBS / (SOURCE.name + "_resume_" + arm + ".json")
        original_seconds = read(original)["gpu_seconds"] if original.exists() else 0
        public.write_new(ROOT / (arm + ".runtime.json"), {"schema": "same_state_assembled_runtime_v2", "status": "completed",
            "derived_from_fragments": True, "arm": arm, "states": len(states), "versions": plan["versions"],
            "binding_sha256": sha(ROOT / "execution_binding.json"), "predictions_sha256": sha(ROOT / (arm + ".jsonl")),
            "fragment_sources": manifest["arms"][arm], "evidence_kind": plan["evidence_kind"],
            "gpu_seconds_from_all_fragment_jobs": original_seconds + job["gpu_seconds"],
            "cost_scope": "All source and segment job time, including loading, overlap and interrupted work"})
    state(plan, status="assembled", phase="assembled", assembly_manifest_sha256=sha(ROOT / "assembly_manifest.json"))


def verify_assembly(plan, *, executor_factory=KoPLExecutor):
    segments, segment_hashes = require_segments(plan)
    manifest, binding = read(ROOT / "assembly_manifest.json"), read(ROOT / "execution_binding.json")
    if (manifest.get("schema") != "same_state_assembly_v2" or manifest.get("derived_from_fragments") is not True
            or manifest.get("source_states") != plan["source_states"] or manifest.get("source_cohort") != plan["source_cohort"]
            or manifest.get("plan_sha256") != sha(ROOT / "plan.json") or manifest.get("gold_opened") is not False
            or set(manifest["arms"]) != set(ARMS) or binding.get("schema") != "same_state_execution_binding_v1"
            or binding.get("derived_from_fragments") is not True or binding.get("evidence_kind") != plan["evidence_kind"]
            or binding.get("protocol_path") != str(ROOT / "plan.json") or binding.get("protocol_sha256") != sha(ROOT / "plan.json")
            or binding.get("states_sha256") != plan["source_states"]["sha256"] or binding.get("versions") != plan["versions"]
            or binding.get("state_replay_passed") is not True or binding.get("token_budget_passed") is not True):
        raise ValueError("Derived full-state analysis binding differs")
    expected_inputs = {**plan["inputs_sha256"], **segment_hashes, **hashes([ROOT / "plan.json", ROOT / "freeze_record.json",
        ROOT / "segments.started.json", ROOT / "segments.complete.json", ROOT / "assembly_manifest.json",
        *[ROOT / (a + ".jsonl") for a in ARMS]])}
    if binding["inputs_sha256"] != expected_inputs: raise ValueError("Complete fragment provenance required")
    check(binding["inputs_sha256"])
    states = load_states(plan); predictions = {}
    for arm in ARMS:
        expected, counts = assemble_rows(states, load_prefix(plan, arm), segments[arm], arm)
        item = manifest["arms"][arm]
        required = {"prefix": plan["arms"][arm]["prefix"], "segment": {
            "path": str(segment_path(arm)), "sha256": sha(segment_path(arm)), "rows": len(segments[arm])},
            "pair_start": plan["arms"][arm]["pair_start"], "skip_overlap": plan["arms"][arm]["skip_overlap"],
            "selected_suffix_count": plan["arms"][arm]["selected_suffix_count"], "overlap_equal": counts["overlap_equal"],
            "assembled": {"path": str(ROOT / (arm + ".jsonl")), "sha256": sha(ROOT / (arm + ".jsonl")), "rows": len(states)}}
        if item != required: raise ValueError("Assembly source/overlap declaration differs")
        actual = old.load_jsonl(item["assembled"]["path"], item["assembled"]["sha256"])
        if actual != expected: raise ValueError("Assembly changed original rows or selected a different overlap")
        runtime = read(ROOT / (arm + ".runtime.json"))
        if (runtime.get("schema") != "same_state_assembled_runtime_v2" or runtime.get("status") != "completed"
                or runtime.get("derived_from_fragments") is not True or runtime.get("fragment_sources") != item
                or runtime.get("arm") != arm or runtime.get("states") != len(states) or runtime.get("versions") != plan["versions"]
                or runtime.get("binding_sha256") != sha(ROOT / "execution_binding.json")
                or runtime.get("predictions_sha256") != item["assembled"]["sha256"]):
            raise ValueError("Assembled runtime must remain explicitly derived")
        predictions[arm] = actual
    analysis.validate_resumes(executor_factory(public.KB), states, predictions)
    return predictions


def analyze(*, fixture=False, executor_factory=KoPLExecutor):
    plan = read_plan(fixture=fixture); public.require_runtime(plan)
    if (ROOT / "analysis").exists() or (ROOT / "analysis.started.json").exists(): raise FileExistsError("Keep earlier analysis or audit failure")
    verify_assembly(plan, executor_factory=executor_factory)
    public.write_new(ROOT / "analysis.started.json", {"plan_sha256": sha(ROOT / "plan.json"), "gold_opened": False,
        "assembly_manifest_sha256": sha(ROOT / "assembly_manifest.json"), "evidence_kind": plan["evidence_kind"]})
    if fixture: raise ValueError("CPU fixtures stop after full assembly/replay; no reference file is accepted here")
    state(plan, status="running", phase="analyzing")
    subprocess.run([plan["runtime"]["python_executable"], "-m", "experiments.agent_feedback.same_state_analysis",
        "--binding", str(ROOT / "execution_binding.json"), "--states", plan["source_states"]["path"],
        "--predictions-dir", str(ROOT), "--output-dir", str(ROOT / "analysis")], check=True)
    read_plan(); verify_assembly(plan, executor_factory=executor_factory)
    final_budget = budget(plan)
    public.write_new(ROOT / "analysis.complete.json", {"plan_sha256": sha(ROOT / "plan.json"), "evidence_kind": "real_model",
        "analysis_sha256": sha("experiments/agent_feedback/same_state_analysis.py"),
        "assembly_manifest_sha256": sha(ROOT / "assembly_manifest.json"), "execution_binding_sha256": sha(ROOT / "execution_binding.json"),
        "outputs_sha256": hashes([ROOT / "analysis/summary.json", ROOT / "analysis/question_results.private.jsonl"]),
        "same_state_gpu_seconds": final_budget["same_state_gpu_seconds"], "budget": final_budget})
    state(plan, status="completed", phase="analysis_completed", analysis_complete_sha256=sha(ROOT / "analysis.complete.json"), budget=final_budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "assemble", "analyze", "child", "supervisor"))
    parser.add_argument("--arm", choices=ARMS); parser.add_argument("--lock-fd", type=int); parser.add_argument("--stage-sha256")
    args = parser.parse_args()
    if args.command == "child": return child(args.arm)
    if args.command == "supervisor": return supervise(args)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "controller.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return {"freeze": freeze, "run": run, "assemble": assemble, "analyze": analyze}[args.command]()
        except BaseException as error:
            if args.command != "freeze" and (ROOT / "sequence_status.json").exists():
                state(read(ROOT / "plan.json"), status="failed", phase=args.command + "_failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__": main()
