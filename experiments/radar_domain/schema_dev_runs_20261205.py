"""One complete I-domain dev diagnostic of metadata feedback for empty Scan."""
import argparse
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
ROOT=Path("results/radar_domain/schema_dev_20261205_v1")
OUTPUT=Path("data/radar_domain_recovery_v2/restart_20261201_v1/schema_dev_20261205_v1")
PREVIOUS=Path("results/radar_domain/catalog_dev_20261205_v1")
OLD_CONFIG=Path("experiments/radar_domain/configs/restart_20261201_v1/generate_I_dev.json")
OLD_OUTPUT=Path("data/radar_domain_recovery_v2/restart_20261201_v1/catalog_dev_20261205_v1")
OLD_ROOT=Path("results/radar_domain/restart_20261201_v1")
SELF=Path("experiments/radar_domain/schema_dev_runs_20261205.py")
MODULE="experiments.radar_domain.schema_dev_runs_20261205"
PREFIX="radar_domain_schema_20261205_v1"
JOB=public.JOBS/(PREFIX+"_outer.json")
OLD_JOBS=[public.JOBS/("radar_restart_20261201_v1_"+task+"_supervised.json") for task in ("train_I","generate_I_dev")]
OLD_JOBS.append(public.JOBS/"radar_domain_continuation_20261205_I_dev_v2_outer.json")
OLD_JOBS.append(public.JOBS/"radar_domain_catalog_20261205_v1_outer.json")
CAP=2700
ADAPTER=Path("experiments/radar_domain/schema_feedback_20261205.py")
BASE_ADAPTER=Path("experiments/radar_domain/catalog_visibility_20261205.py")
POLICY={"kind":"development_interface_diagnostic", "change":"family metadata feedback only for accepted empty Scan; source-ID directory remains visible",
    "new_training":False,"question_or_reference_changes":False,"scoring_relaxed":False,
    "question_specific_directory":False,"automatic_followup":False}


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
    if not math.isclose(old,4834.166847229004,abs_tol=.001):raise ValueError("Original domain fees changed")
    if set(snapshot["active"])-{str(JOB)}:raise RuntimeError("Other project task still active")
    if snapshot["total_seconds"]<shared.ANCHOR_SECONDS:raise ValueError("Project ledger regressed")
    project=shared.ANCHOR_HOURS+(snapshot["total_seconds"]-shared.ANCHOR_SECONDS)/3600+shared.OUTSIDE_HOURS
    current=snapshot["charges"].get(str(JOB),0)
    if current+reserve>CAP+1e-6 or old+current+reserve>8*3600 or project+reserve/3600>72:
        raise RuntimeError("Attempt, domain or project allowance exhausted")
    return {"old_domain_gpu_seconds":old,"attempt_gpu_seconds":current,"domain_gpu_seconds":old+current,"project_gpu_hours":project}


def freeze():
    from .schema_feedback_20261205 import schema_directory, visible_schema_feedback
    identity=public.runtime_identity()
    if ROOT.exists():raise FileExistsError("Keep previous diagnostic registration")
    old, data, inputs=science.load_config(OLD_CONFIG)
    if len(data["questions"])!=108 or old["model_role"]!="I_domain" or old["split"]!="dev" or old["runtime_user"]!="yxsong":
        raise ValueError("Complete fixed I_domain development task required")
    complete=read(PREVIOUS/"generation.complete.json");check(complete["outputs_sha256"])
    terminal=read(PREVIOUS/"complete.json");check(terminal["outputs_sha256"])
    review=read(PREVIOUS/"result_review.json")
    if (terminal.get("status")!="completed" or not isinstance(review,dict)
            or review.get("schema")!="radar_catalog_result_review_v1" or review.get("status")!="passed"
            or review.get("questions")!=108 or review.get("score_sha256")!=sha(PREVIOUS/"score.json")):
        raise ValueError("Completed previous evaluation and independent result review required")
    check(review["source_files_sha256"])
    generation=read(OLD_OUTPUT/"generation.json");score=read(PREVIOUS/"score.json")
    if (complete.get("status")!="completed" or generation.get("status")!="completed"
            or generation.get("completed_questions")!=108 or generation.get("collector_role")!="I_domain"
            or generation.get("adapter_dir")!=old["adapter_dir"] or generation.get("split")!="dev"
            or score.get("status")!="complete_replay_and_score" or score.get("overall",{}).get("questions")!=108
            or score.get("generation")!={"path":str(OLD_OUTPUT/"generation.json"),"sha256":sha(OLD_OUTPUT/"generation.json")}):
        raise ValueError("Completed unchanged-I baseline generation and full score required")
    check({score["private_scored_rows"]["path"]:score["private_scored_rows"]["sha256"]})
    check(generation["model_files_sha256"])
    snapshot=read(ROUND_LEDGER_PATH);entries={r["job_id"]:shared.object_sha(r) for r in snapshot["jobs"]}
    stale=next(r for r in snapshot["jobs"] if r["job_id"]==old["job_id"])
    if stale.get("status")!="running" or stale.get("reserved_gpu_hours")!=.25:
        raise ValueError("Keep the archived interrupted-generation reservation unchanged")
    proof=read(OLD_ROOT/"tasks/train_I/complete.json");backup=read(OLD_ROOT/"initial_backup_status.json")
    check(proof["outputs_sha256"])
    if (proof.get("status")!="completed" or backup.get("status")!="completed" or backup.get("all_output_hashes_match") is not True
            or backup.get("complete_sha256")!=sha(OLD_ROOT/"tasks/train_I/complete.json")
            or backup.get("files_verified")!=13 or len(proof["outputs_sha256"])!=13
            or backup.get("adapter_sha256")!=sha(Path(old["adapter_dir"])/"adapter_model.safetensors")):
        raise ValueError("Completed original I and verified backup required")
    inputs.update(proof["outputs_sha256"]);inputs.update(complete["outputs_sha256"]);inputs.update(terminal["outputs_sha256"])
    inputs[score["private_scored_rows"]["path"]]=score["private_scored_rows"]["sha256"]
    inputs.update(shared.final_diagnostic_gate())
    with visible_schema_feedback(data["catalog"]):inputs.update(science.implementation_files())
    inputs.update(shared.runtime.model_files(old["base_model_dir"],old["adapter_dir"]))
    inputs.update(hashes([PREVIOUS/"generation.complete.json",PREVIOUS/"complete.json",PREVIOUS/"score.json",
        PREVIOUS/"result_review.json",OLD_ROOT/"tasks/train_I/complete.json",OLD_ROOT/"initial_backup_status.json",
        SELF,ADAPTER,BASE_ADAPTER,"experiments/radar_domain/restarted_runs.py","experiments/radar_domain/predicate_scoring_guard.py",
        "experiments/radar_domain/table_evaluation.py","experiments/radar_domain/table_scoring.py",
        "experiments/radar_domain/table_recovery_data.py"]))
    value={"schema":"radar_schema_dev_diagnostic_v1","ready":True,"runtime":identity,"config":configuration(),"questions":108,
        "question_ids":[q["id"] for q in data["questions"]],"inputs_sha256":inputs,"old_outer_sha256":hashes(OLD_JOBS),
        "legacy_inner_entries":entries,"outer_cap_seconds":CAP,"domain_cap_hours":8,"project_cap_hours":72,
        "inner_policy":"Preserve old running row and its 0.25h reservation; outer actual fees are counted once.",
        "directory_sha256":shared.object_sha(schema_directory(data["catalog"])),"policy":POLICY,
        "old_rows_used_for_selection":False,"automatic_retry":False}
    legacy_entries(value);budget(value,CAP)
    public.write_new(ROOT/"inner_ledger_before.json",snapshot)
    value["inputs_sha256"][str(ROOT/"inner_ledger_before.json")]=sha(ROOT/"inner_ledger_before.json")
    public.write_new(ROOT/"config.json",value["config"]);value["inputs_sha256"][str(ROOT/"config.json")]=sha(ROOT/"config.json")
    public.write_new(ROOT/"plan.json",value);public.write_new(ROOT/"freeze_record.json",{"plan_sha256":sha(ROOT/"plan.json")})


def plan():
    value=read(ROOT/"plan.json")
    if (value.get("schema")!="radar_schema_dev_diagnostic_v1" or value.get("policy")!=POLICY or value.get("ready") is not True or value.get("config")!=configuration()
            or value.get("outer_cap_seconds")!=CAP or value.get("domain_cap_hours")!=8 or value.get("project_cap_hours")!=72
            or value.get("questions")!=108 or len(set(value.get("question_ids",[])))!=108 or value.get("automatic_retry") is not False
            or value.get("old_rows_used_for_selection") is not False or value["config"]!=read(ROOT/"config.json")
            or read(ROOT/"freeze_record.json").get("plan_sha256")!=sha(ROOT/"plan.json")):
        raise ValueError("Fixed independently registered attempt required")
    if value["legacy_inner_entries"]!={r["job_id"]:shared.object_sha(r) for r in read(ROOT/"inner_ledger_before.json")["jobs"]}:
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
    from .schema_feedback_20261205 import schema_directory, visible_schema_feedback
    data=science.load_partition(value["config"]["split_manifest"],"dev")
    if shared.object_sha(schema_directory(data["catalog"]))!=value["directory_sha256"]:
        raise ValueError("Visible directory differs from registered catalog metadata")
    with visible_schema_feedback(data["catalog"]):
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
    if any(generation.get("implementation_sha256",{}).get(str(p))!=sha(p) for p in (ADAPTER,BASE_ADAPTER)):
        raise ValueError("Generation must bind both schema-feedback and source-directory adapters")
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
    subprocess.run([value["runtime"]["python_executable"],"-m","experiments.radar_domain.schema_feedback_20261205","score",
        "--generation",str(OUTPUT/"generation.json"),"--summary",str(ROOT/"score.json"),"--scored-rows",str(OUTPUT/"scored.jsonl")],check=True,env=env)
    public.write_new(ROOT/"complete.json",{"status":"completed","plan_sha256":sha(ROOT/"plan.json"),
        "outputs_sha256":hashes([ROOT/"generation.complete.json",ROOT/"score.json",OUTPUT/"scored.jsonl"])})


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
