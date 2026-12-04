"""One explicit 108-question I_domain rerun; old partials and ledger rows stay intact."""
import argparse
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from . import restarted_runs as shared, table_inference as science
from .table_job_budget import ROUND_LEDGER_PATH
from experiments.agent_feedback.same_state_completion_runs import ledger_snapshot

public=shared.public
read,sha,check,hashes=shared.read,shared.sha,shared.check,shared.hashes
ROOT=Path("results/radar_domain/I_dev_attempt_20261205_v2")
OUTPUT=Path("data/radar_domain_recovery_v2/restart_20261201_v1/I_dev_attempt_20261205_v2")
PREP=Path("results/radar_domain/I_dev_attempt_20261205_v2_preparation")
OLD_CONFIG=Path("experiments/radar_domain/configs/restart_20261201_v1/generate_I_dev.json")
OLD_OUTPUT=Path("data/radar_domain_recovery_v2/restart_20261201_v1/I_dev")
OLD_ROOT=Path("results/radar_domain/restart_20261201_v1")
SELF=Path("experiments/radar_domain/idev_attempt_20261205.py")
MODULE="experiments.radar_domain.idev_attempt_20261205"
PREFIX="radar_domain_continuation_20261205_I_dev_v2"
JOB=public.JOBS/(PREFIX+"_outer.json")
OLD_JOBS=[public.JOBS/("radar_restart_20261201_v1_"+task+"_supervised.json") for task in ("train_I","generate_I_dev")]
CAP=2700


def configuration():
    return {**read(OLD_CONFIG),"job_id":PREFIX+"_generate","max_gpu_hours":.75}


def legacy_entries(plan):
    current=read(ROUND_LEDGER_PATH);rows={r["job_id"]:r for r in current["jobs"]}
    if (len(rows)!=len(current["jobs"]) or current.get("round_cap_gpu_hours")!=8
            or current.get("project_cap_gpu_hours")!=72 or current.get("prior_project_gpu_hours")!=24.192471):
        raise ValueError("Keep the original shared domain ledger")
    if any(k not in rows or shared.object_sha(rows[k])!=h for k,h in plan["legacy_inner_entries"].items()):
        raise ValueError("An archived inner entry was rewritten")
    return rows


def budget(plan,reserve=0):
    if not public.finite(reserve):raise ValueError("Finite nonnegative allowance required")
    snapshot=ledger_snapshot();check(plan["old_outer_sha256"])
    for p in plan["old_outer_sha256"]:
        if p not in snapshot["rows"] or snapshot["rows"][p].get("finished_at") is None:raise ValueError("Old outer tasks must be terminal")
    old=sum(snapshot["charges"][p] for p in plan["old_outer_sha256"])
    if not math.isclose(old,1842.8361630439758,abs_tol=.001):raise ValueError("Original domain fees changed")
    if set(snapshot["active"])-{str(JOB)}:raise RuntimeError("Other project task still active")
    if snapshot["total_seconds"]<shared.ANCHOR_SECONDS:raise ValueError("Project ledger regressed")
    project=shared.ANCHOR_HOURS+(snapshot["total_seconds"]-shared.ANCHOR_SECONDS)/3600+shared.OUTSIDE_HOURS
    current=snapshot["charges"].get(str(JOB),0)
    if current+reserve>CAP+1e-6 or old+current+reserve>8*3600 or project+reserve/3600>72:
        raise RuntimeError("Attempt, domain or project allowance exhausted")
    return {"old_domain_gpu_seconds":old,"attempt_gpu_seconds":current,"domain_gpu_seconds":old+current,"project_gpu_hours":project}


def freeze():
    identity=public.runtime_identity()
    if ROOT.exists():raise FileExistsError("Keep previous attempt registration")
    audit=read(PREP/"source_audit.json");check(audit["source_files_sha256"])
    if (audit.get("status")!="terminal_outer_failure_with_preserved_sources" or audit.get("old_saved_rows")!=65
            or audit.get("complete_development_questions")!=108 or audit.get("old_predictions_scored") is not False):
        raise ValueError("Original failed-attempt audit required")
    snapshot=read(PREP/"inner_ledger_before.json");entries={r["job_id"]:shared.object_sha(r) for r in snapshot["jobs"]}
    old, data, inputs=science.load_config(OLD_CONFIG)
    if len(data["questions"])!=108 or old["model_role"]!="I_domain" or old["split"]!="dev" or old["runtime_user"]!="yxsong":
        raise ValueError("Complete fixed I_domain development task required")
    failed=read(OLD_JOBS[1]);stale=next(r for r in snapshot["jobs"] if r["job_id"]==old["job_id"])
    if (failed.get("status")!="failed" or failed.get("stop_reason")!="per_job_cap" or failed.get("returncode")!=-15
            or stale.get("status")!="running" or stale.get("reserved_gpu_hours")!=.25
            or set(audit["source_processes_checked_dead"])!={failed["supervisor_pid"],failed["child_pid"],stale["pid"]}):
        raise ValueError("Audited terminal process identities and preserved reservation required")
    proof=read(OLD_ROOT/"tasks/train_I/complete.json");backup=read(OLD_ROOT/"initial_backup_status.json")
    check(proof["outputs_sha256"])
    if (proof.get("status")!="completed" or backup.get("status")!="completed" or backup.get("all_output_hashes_match") is not True
            or backup.get("complete_sha256")!=sha(OLD_ROOT/"tasks/train_I/complete.json")
            or backup.get("files_verified")!=13 or len(proof["outputs_sha256"])!=13
            or backup.get("adapter_sha256")!=sha(Path(old["adapter_dir"])/"adapter_model.safetensors")):
        raise ValueError("Completed original I and verified backup required")
    inputs.update(proof["outputs_sha256"]);inputs.update(audit["source_files_sha256"])
    inputs.update(shared.final_diagnostic_gate())
    inputs.update(science.implementation_files());inputs.update(shared.runtime.model_files(old["base_model_dir"],old["adapter_dir"]))
    inputs.update(hashes([PREP/"source_audit.json",PREP/"inner_ledger_before.json",OLD_ROOT/"tasks/train_I/complete.json",
        OLD_ROOT/"initial_backup_status.json",SELF,"experiments/radar_domain/restarted_runs.py",
        "experiments/radar_domain/table_evaluation.py","experiments/radar_domain/table_scoring.py"]))
    plan={"schema":"radar_I_dev_attempt_v2","ready":True,"runtime":identity,"config":configuration(),"questions":108,
        "question_ids":[q["id"] for q in data["questions"]],"inputs_sha256":inputs,"old_outer_sha256":hashes(OLD_JOBS),
        "legacy_inner_entries":entries,"outer_cap_seconds":CAP,"domain_cap_hours":8,"project_cap_hours":72,
        "inner_policy":"Preserve old running row and its 0.25h reservation; outer actual fees are counted once.",
        "old_rows_used_for_selection":False,"automatic_retry":False}
    legacy_entries(plan);budget(plan,CAP)
    public.write_new(ROOT/"config.json",plan["config"]);plan["inputs_sha256"][str(ROOT/"config.json")]=sha(ROOT/"config.json")
    public.write_new(ROOT/"plan.json",plan);public.write_new(ROOT/"freeze_record.json",{"plan_sha256":sha(ROOT/"plan.json")})


def plan():
    value=read(ROOT/"plan.json")
    if (value.get("schema")!="radar_I_dev_attempt_v2" or value.get("ready") is not True or value.get("config")!=configuration()
            or value.get("outer_cap_seconds")!=CAP or value.get("domain_cap_hours")!=8 or value.get("project_cap_hours")!=72
            or value.get("questions")!=108 or len(set(value.get("question_ids",[])))!=108 or value.get("automatic_retry") is not False
            or value.get("old_rows_used_for_selection") is not False or value["config"]!=read(ROOT/"config.json")
            or read(ROOT/"freeze_record.json").get("plan_sha256")!=sha(ROOT/"plan.json")):
        raise ValueError("Fixed independently registered attempt required")
    if value["legacy_inner_entries"]!={r["job_id"]:shared.object_sha(r) for r in read(PREP/"inner_ledger_before.json")["jobs"]}:
        raise ValueError("Keep every original inner entry")
    check(value["inputs_sha256"]);legacy_entries(value);return value


def worker_command(value):return [value["runtime"]["python_executable"],"-u","-m",MODULE,"worker"]


def worker():
    value=plan();public.require_runtime(value);job=read(JOB)
    if (job.get("supervisor_pid")!=os.getppid() or job.get("child_pid")!=os.getpid() or job.get("uid")!=os.geteuid() or job.get("user")!="yxsong"
            or job.get("gpus")!=[value["config"]["gpu_index"]]
            or job.get("command")!=worker_command(value) or job.get("plan_sha256")!=sha(ROOT/"plan.json")
            or os.environ.get("CUDA_VISIBLE_DEVICES")!=str(value["config"]["gpu_index"])):
        raise ValueError("Worker requires its registered ordinary-account supervisor")
    if OUTPUT.exists() or (ROOT/"runtime.json").exists():raise FileExistsError("Keep partial output")
    science.preflight(ROOT/"config.json",ROOT/"runtime.json")
    science.generate(ROOT/"config.json",ROOT/"runtime.json",OUTPUT)


def complete_generation(value):
    generation=read(OUTPUT/"generation.json");rows=science.rows(OUTPUT/"rollouts.jsonl");inner=legacy_entries(value)
    if (generation.get("status")!="completed" or generation.get("origin")!="model_generated"
            or generation.get("generation_id")!=value["config"]["job_id"] or generation.get("completed_questions")!=108
            or [r["id"] for r in rows]!=value["question_ids"] or len(rows)!=108
            or generation.get("rollouts")!={"path":str(OUTPUT/"rollouts.jsonl"),"sha256":sha(OUTPUT/"rollouts.jsonl"),"rows":108}
            or generation.get("budgets")!=science.BUDGET or generation.get("batch_size")!=1 or generation.get("decoding")!="greedy"):
        raise ValueError("Only a complete new 108-question generation can be scored")
    if any(r.get("provenance")!={"kind":"model_generated","generation_id":value["config"]["job_id"]} for r in rows):
        raise ValueError("All 108 rows must come from this new attempt")
    ids=(value["config"]["job_id"]+"_cuda_preflight",value["config"]["job_id"])
    if any(inner.get(i,{}).get("status")!="completed" for i in ids):raise ValueError("Both new inner tasks must complete")
    old_rows=science.rows(OLD_OUTPUT/"rollouts.jsonl")
    def without_id(row):
        row=deepcopy(row);row["provenance"].pop("generation_id",None);return row
    if len(old_rows)!=65 or [r["id"] for r in old_rows]!=value["question_ids"][:65]:raise ValueError("Old prefix changed")
    public.write_new(ROOT/"prefix_consistency.json",{"old_rows":65,"compared_fields":"all except provenance.generation_id",
        "identical_rows":sum(without_id(a)==without_id(b) for a,b in zip(old_rows,rows)),"new_rows_selected":108,
        "old_rows_selected":0,"old_and_new_sha256":hashes([OLD_OUTPUT/"rollouts.jsonl",OUTPUT/"rollouts.jsonl"])})
    return hashes([OUTPUT/"generation.json",OUTPUT/"rollouts.jsonl",ROOT/"runtime.json",JOB])


def run():
    def interrupted(signum,_):raise InterruptedError("Attempt supervisor interrupted: "+str(signum))
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
    with (public.JOBS/"budget.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        value=plan();public.require_runtime(value)
        if any(p.exists() or p.is_symlink() for p in (JOB,ROOT/"started.json",ROOT/"status.json",ROOT/"runtime.json",OUTPUT)):
            raise FileExistsError("This attempt already exists; no automatic retry")
        resource=budget(value,CAP);public.idle_gpu(value["config"]["gpu_index"])
        public.write_new(ROOT/"status.json",{"status":"running","controller_pid":os.getpid(),"started_at":time.time()})
        public.write_new(ROOT/"started.json",{"plan_sha256":sha(ROOT/"plan.json"),"budget":resource})
        start=time.time();mono=time.monotonic();process=None
        job={"name":JOB.stem,"supervisor_pid":os.getpid(),"child_pid":None,"user":"yxsong","uid":os.geteuid(),
            "gpus":[value["config"]["gpu_index"]],"command":worker_command(value),"started_at":start,"finished_at":None,
            "status":"starting","plan_sha256":sha(ROOT/"plan.json"),"cap_gpu_seconds":CAP,"evidence_kind":"real_model"}
        public.write_new(JOB,job)
        def pending():job.update(status="cleanup_pending",heartbeat_at=time.time());public.save_job(JOB,job)
        try:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(value["config"]["gpu_index"]),PYTHONHASHSEED="20261003",
                HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="4",PYTHONUNBUFFERED="1")
            with (ROOT/"worker.log").open("x") as log:
                process=subprocess.Popen(job["command"],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                job.update(child_pid=process.pid,status="running");public.save_job(JOB,job)
                while process.poll() is None:
                    job["heartbeat_at"]=time.time();public.save_job(JOB,job)
                    try:
                        budget(value,35)
                        if time.monotonic()-mono>=CAP-35:raise RuntimeError("per_job_cap")
                    except (ValueError,RuntimeError) as error:
                        job["stop_reason"]=str(error);shared.terminate_group(process,pending);break
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                code=process.wait()
                if shared.live_group(process.pid):job["stop_reason"]="live_descendants";shared.terminate_group(process,pending)
                job.update(returncode=code,status="completed" if code==0 and not job.get("stop_reason") else "failed")
        except BaseException as error:
            if process is not None:shared.terminate_group(process,pending)
            job.update(status="failed",error=f"{type(error).__name__}: {error}");raise
        finally:
            job["finished_at"]=time.time();job["gpu_seconds"]=job["finished_at"]-start;public.save_job(JOB,job)
        if job["status"]!="completed":raise RuntimeError("Attempt stopped; keep all partial artifacts")
        value=plan();outputs=complete_generation(value)
        public.write_new(ROOT/"generation.complete.json",{"status":"completed","plan_sha256":sha(ROOT/"plan.json"),
            "outputs_sha256":outputs,"budget":budget(value),"old_partial_preserved":True})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="")
    subprocess.run([value["runtime"]["python_executable"],"-m","experiments.radar_domain.table_evaluation","score",
        "--generation",str(OUTPUT/"generation.json"),"--summary",str(ROOT/"score.json"),"--scored-rows",str(OUTPUT/"scored.jsonl")],check=True,env=env)
    public.write_new(ROOT/"complete.json",{"status":"completed","plan_sha256":sha(ROOT/"plan.json"),
        "outputs_sha256":hashes([ROOT/"generation.complete.json",ROOT/"score.json",OUTPUT/"scored.jsonl",ROOT/"prefix_consistency.json"])})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("command",choices=("freeze","run","worker"))
    args=parser.parse_args();error=None
    try:{"freeze":freeze,"run":run,"worker":worker}[args.command]()
    except BaseException as exc:error=f"{type(exc).__name__}: {exc}";raise
    finally:
        status_path=ROOT/"status.json"
        if args.command=="run" and status_path.exists() and read(status_path).get("controller_pid")==os.getpid():
            value=read(status_path);value.update(status="failed" if error else "completed",error=error,finished_at=time.time(),
                generation_complete=(ROOT/"generation.complete.json").exists(),score_complete=(ROOT/"complete.json").exists())
            public.save_job(status_path,value)
