"""Complete fixed dev evaluation of the backed-up shared-success adapted I."""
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
from . import discovery_runs_20261206 as training_run
from .table_job_budget import ROUND_LEDGER_PATH
from experiments.agent_feedback.same_state_completion_runs import ledger_snapshot

public=shared.public
read,sha,check,hashes=shared.read,shared.sha,shared.check,shared.hashes
ROOT=Path("results/radar_domain/discovery_dev_20261206_v1")
OUTPUT=Path("data/radar_domain_recovery_v2/discovery_dev_20261206_v1")
TRAIN_ROOT=training_run.ROOT
TRAIN_OUTPUT=training_run.OUTPUT
OLD_CONFIG=Path("experiments/radar_domain/configs/restart_20261201_v1/generate_I_dev.json")
SELF=Path("experiments/radar_domain/discovery_dev_runs_20261206.py")
MODULE="experiments.radar_domain.discovery_dev_runs_20261206"
PREFIX="radar_domain_discovery_dev_20261206_v1"
JOB=public.JOBS/(PREFIX+"_outer.json")
OLD_JOBS=training_run.OLD_JOBS+[training_run.JOB]
CAP=2700
ADAPTER=Path("experiments/radar_domain/discovery_inference_20261206.py")
CATALOG_ADAPTER=Path("experiments/radar_domain/catalog_visibility_20261205.py")
POLICY={"kind":"shared_success_adaptation_development", "change":"evaluate the newly adapted shared I with the original catalog-visible interface",
    "new_training":False,"question_or_reference_changes":False,"scoring_relaxed":False,
    "question_specific_directory":False,"automatic_followup":False}


def configuration():
    return {**read(OLD_CONFIG),"job_id":PREFIX+"_generate","max_gpu_hours":.75,
        "adapter_dir":str(TRAIN_OUTPUT/"model"),"collector_training_result":str(TRAIN_OUTPUT/"run_result.json")}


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
    expected=plan["prior_domain_gpu_seconds"]
    train_charge=snapshot["charges"].get(str(training_run.JOB))
    if (not public.finite(expected) or train_charge is None
            or not math.isclose(expected,6153.578686237335+train_charge,abs_tol=.001)
            or not math.isclose(old,expected,abs_tol=.001)):
        raise ValueError("Original domain and actual adaptation fees changed")
    if set(snapshot["active"])-{str(JOB)}:raise RuntimeError("Other project task still active")
    if snapshot["total_seconds"]<shared.ANCHOR_SECONDS:raise ValueError("Project ledger regressed")
    project=shared.ANCHOR_HOURS+(snapshot["total_seconds"]-shared.ANCHOR_SECONDS)/3600+shared.OUTSIDE_HOURS
    current=snapshot["charges"].get(str(JOB),0)
    if current+reserve>CAP+1e-6 or old+current+reserve>8*3600 or project+reserve/3600>72:
        raise RuntimeError("Attempt, domain or project allowance exhausted")
    return {"old_domain_gpu_seconds":old,"attempt_gpu_seconds":current,"domain_gpu_seconds":old+current,"project_gpu_hours":project}


def freeze():
    from .catalog_visibility_20261205 import catalog_directory
    from .discovery_inference_20261206 import admitted_discovery
    identity=public.runtime_identity()
    if ROOT.exists():raise FileExistsError("Keep earlier development registration")
    config=configuration();data=science.load_partition(config["split_manifest"],"dev")
    if len(data["questions"])!=108 or config["model_role"]!="I_domain" or config["split"]!="dev" or config["runtime_user"]!="yxsong":
        raise ValueError("Complete fixed shared-I development task required")
    proof=read(TRAIN_ROOT/"complete.json");backup=read(TRAIN_ROOT/"local_backup_review.json")
    check(proof["outputs_sha256"])
    if (proof.get("status")!="completed" or backup.get("status")!="passed" or backup.get("all_output_hashes_match") is not True
            or backup.get("complete_sha256")!=sha(TRAIN_ROOT/"complete.json")):
        raise ValueError("Completed shared-success training and verified local backup required")
    result=read(TRAIN_OUTPUT/"run_result.json")
    if (result.get("schema")!="radar_discovery_success_training_result_v1" or result.get("status")!="completed"
            or result.get("stage")!="shared_success_adaptation" or result.get("arm")!="I_discovery"
            or result.get("global_steps")!=72 or result.get("actual_supervised_tokens")!=161923
            or result.get("actual_input_tokens")!=3191539 or "paired_settings" in result):
        raise ValueError("The shared-adaptation identity and exact one-pass training inventory are required")
    train_job=read(training_run.JOB)
    if (train_job.get("status")!="completed" or train_job.get("finished_at") is None
            or not math.isclose(proof["budget"]["domain_gpu_seconds"],6153.578686237335+train_job["gpu_seconds"],abs_tol=.001)):
        raise ValueError("Completed training fees must match its outer ledger")
    snapshot=read(ROUND_LEDGER_PATH);entries={r["job_id"]:shared.object_sha(r) for r in snapshot["jobs"]}
    inputs={**proof["outputs_sha256"],**hashes([OLD_CONFIG,TRAIN_ROOT/"complete.json",TRAIN_ROOT/"local_backup_review.json"])}
    inputs.update({data["descriptor"][k]["path"]:data["descriptor"][k]["sha256"] for k in ("questions","catalog")})
    inputs[data["manifest"]]=data["manifest_sha256"]
    with admitted_discovery(data["catalog"]):
        admitted,_=science.collector_training_identity(config["collector_training_result"],role="I_domain",
            adapter_dir=config["adapter_dir"],parent_manifest=config["split_manifest"],base_model_dir=config["base_model_dir"])
        inputs[admitted["path"]]=admitted["sha256"]
        inputs.update(science.implementation_files())
    inputs.update(shared.runtime.model_files(config["base_model_dir"],config["adapter_dir"]))
    inputs.update(hashes([SELF,ADAPTER,CATALOG_ADAPTER,"experiments/radar_domain/discovery_training_20261206.py",
        "experiments/radar_domain/discovery_runs_20261206.py","experiments/radar_domain/restarted_runs.py",
        "experiments/radar_domain/predicate_scoring_guard.py","experiments/radar_domain/table_evaluation.py",
        "experiments/radar_domain/table_scoring.py","experiments/radar_domain/table_recovery_data.py"]))
    value={"schema":"radar_discovery_dev_evaluation_v1","ready":True,"runtime":identity,"config":config,"questions":108,
        "question_ids":[q["id"] for q in data["questions"]],"inputs_sha256":inputs,"old_outer_sha256":hashes(OLD_JOBS),
        "prior_domain_gpu_seconds":proof["budget"]["domain_gpu_seconds"],"legacy_inner_entries":entries,
        "outer_cap_seconds":CAP,"domain_cap_hours":8,"project_cap_hours":72,
        "inner_policy":"Preserve every prior inner entry; count completed outer fees once.",
        "directory_sha256":shared.object_sha(catalog_directory(data["catalog"])),"policy":POLICY,
        "training_stage":"shared_success_adaptation","training_arm":"I_discovery",
        "old_rows_used_for_selection":False,"automatic_retry":False}
    check(inputs);legacy_entries(value);budget(value,CAP)
    public.write_new(ROOT/"inner_ledger_before.json",snapshot)
    value["inputs_sha256"][str(ROOT/"inner_ledger_before.json")]=sha(ROOT/"inner_ledger_before.json")
    public.write_new(ROOT/"config.json",value["config"]);value["inputs_sha256"][str(ROOT/"config.json")]=sha(ROOT/"config.json")
    public.write_new(ROOT/"plan.json",value);public.write_new(ROOT/"freeze_record.json",{"plan_sha256":sha(ROOT/"plan.json")})


def plan():
    value=read(ROOT/"plan.json")
    if (value.get("schema")!="radar_discovery_dev_evaluation_v1" or value.get("policy")!=POLICY or value.get("ready") is not True or value.get("config")!=configuration()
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
    from .catalog_visibility_20261205 import catalog_directory
    from .discovery_inference_20261206 import admitted_discovery
    data=science.load_partition(value["config"]["split_manifest"],"dev")
    if shared.object_sha(catalog_directory(data["catalog"]))!=value["directory_sha256"]:
        raise ValueError("Visible directory differs from registered catalog metadata")
    with admitted_discovery(data["catalog"]):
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
    if any(generation.get("implementation_sha256",{}).get(str(p))!=sha(p) for p in (ADAPTER,CATALOG_ADAPTER)):
        raise ValueError("Generation must bind discovery identity and catalog visibility adapters")
    if (generation.get("adapter_dir")!=value["config"]["adapter_dir"]
            or generation.get("collector_training_result")!={"path":value["config"]["collector_training_result"],
                "sha256":sha(value["config"]["collector_training_result"])}):
        raise ValueError("Generated model must be the completed shared-success adapted I")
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
    subprocess.run([value["runtime"]["python_executable"],"-m","experiments.radar_domain.discovery_inference_20261206","score",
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
