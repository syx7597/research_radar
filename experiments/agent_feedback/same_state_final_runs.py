"""Three fixed A2 tail slices; immutable V1/V2 evidence and original statistics.

Only 219 new retained states are completed. The 220 generated states include one
fixed overlap; the earlier row always wins. Additional allocation is a shared
5400 GPU-second extension, separately reported from the original failed round.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import same_state_completion_runs as v2

old, public, inference, analysis = v2.old, v2.public, v2.inference, v2.analysis
read, sha, check, hashes = v2.read, v2.sha, v2.check, v2.hashes
validate_fragment, assemble_rows = v2.validate_fragment, v2.assemble_rows
ROOT = old.REBUILD / "same_state_final_20261202_v3"
AUDIT = old.REBUILD / "same_state_final_preparation_20261202/source_audit.json"
SELF = Path("experiments/agent_feedback/same_state_final_runs.py")
MODULE = "experiments.agent_feedback.same_state_final_runs"
A2 = "A_20261004"
SLICES = ((494, 568), (568, 642), (642, 714))
SOURCE_SECONDS, ADDITIONAL_SECONDS = 32667.667358398438, 5400


def tail_path(index): return ROOT / "tails" / f"{A2}.slice_{index}.jsonl"
def job_name(index): return ROOT.name + f"_A2_slice_{index}"
def job_path(index): return public.JOBS / (job_name(index) + ".json")
def paths(index):
    p = tail_path(index); return p, p.with_suffix(".runtime.json"), job_path(index)


def compose_final(states, prefixes, segments, tails):
    if len(states) != 714 or set(prefixes) != set(v2.ARMS) or set(segments) != set(v2.ARMS) or len(tails) != 3:
        raise ValueError("Keep the complete original four-arm population")
    keys = [(s["id"], s["condition"]) for s in states]
    for i, (lo, hi) in enumerate(SLICES):
        if ([(r["id"], r["condition"]) for r in tails[i]] != keys[lo:hi]
                or any(r.get("arm") != A2 for r in tails[i])):
            raise ValueError("Every fixed A2 slice must be complete and ordered")
    if {a: len(prefixes[a]) for a in v2.ARMS} != v2.PREFIX or {a: len(segments[a]) for a in v2.ARMS} != dict(zip(v2.ARMS, (28,144,495,148))):
        raise ValueError("Immutable V1/V2 retained prefix counts differ")
    predictions, diagnostics = {}, {}
    for arm in v2.ARMS:
        prefix, suffix = (segments[A2], sum(tails, [])) if arm == A2 else (prefixes[arm], segments[arm])
        predictions[arm], diagnostics[arm] = assemble_rows(states, prefix, suffix, arm)
    return predictions, diagnostics


def source_inventory(*, fixture=False, replay=False, executor_factory=v2.KoPLExecutor):
    plan = v2.read_plan(fixture=fixture); states = v2.load_states(plan); audit = read(AUDIT)
    if (audit.get("schema") != "same_state_final_source_audit_v3" or audit.get("status") != "verified_terminal_source_fragments"
            or audit.get("all_server_local_hashes_match") is not True or audit.get("A2_prefix_rows") != 495
            or audit.get("states_per_arm") != 714 or audit.get("questions") != 357
            or audit.get("tail_slices") != [list(s) for s in SLICES]
            or audit.get("reference_answers_opened") is not False or audit.get("model_accuracy_computed") is not False
            or not fixture and audit.get("evidence_kind")=="cpu_fixture"):
        raise ValueError("Verified terminal V2 source audit required")
    check(audit["source_files_sha256"])
    marker = read(v2.ROOT / "segments.started.json")
    if read(v2.ROOT / "sequence_status.json").get("status") != "failed": raise ValueError("Retain the failed V2 round")
    segments, prefixes = {}, {a: v2.load_prefix(plan, a) for a in v2.ARMS}
    inputs = {**plan["inputs_sha256"], **audit["source_files_sha256"]}
    for arm in v2.ARMS:
        p, runtime, job_path_v2 = v2.segment_paths(arm)
        if arm != A2:
            segments[arm], bound = v2.validate_segment(plan, arm, marker); inputs.update(bound)
        else:
            if runtime.exists(): raise ValueError("Failed V2 A2 must not acquire a completed runtime")
            job = read(job_path_v2)
            if (job.get("status") != "failed" or job.get("stop_reason") != "Shared same-state/project allowance reached"
                    or job.get("finished_at") is None or job.get("plan_sha256") != sha(v2.ROOT / "plan.json")
                    or job.get("evidence_kind") != plan["evidence_kind"]):
                raise ValueError("Registered V2 A2 stopping evidence required")
            segments[A2] = old.load_jsonl(p, audit["source_files_sha256"][str(p)])
            if (len(segments[A2]) != 495 or [(r["id"], r["condition"]) for r in segments[A2]] != [(s["id"], s["condition"]) for s in states[:495]]
                    or any(r.get("arm")!=A2 or r.get("evidence_kind")!=plan["evidence_kind"] for r in segments[A2])):
                raise ValueError("A2 must retain its entire consecutive 495-state prefix")
            inputs.update(hashes([p, job_path_v2]))
    retained = {}
    executor = executor_factory(public.KB) if replay else None
    for arm in v2.ARMS:
        retained[arm] = segments[A2] if arm == A2 else assemble_rows(states, prefixes[arm], segments[arm], arm)[0]
        if replay: validate_fragment(executor, states[:len(retained[arm])], retained[arm], arm)
    inputs.update(hashes([AUDIT, SELF, v2.ROOT / "plan.json", v2.ROOT / "freeze_record.json",
        v2.ROOT / "segments.started.json", v2.ROOT / "segments.failed.json", v2.ROOT / "sequence_status.json",
        v2.ROOT / "driver_status.json", "experiments/agent_feedback/same_state_analysis.py"]))
    return plan, states, prefixes, segments, inputs


def budget(plan, *, reserve=0, stopping=False):
    if not public.finite(reserve): raise ValueError("Finite additional allocation required")
    snap = v2.ledger_snapshot(); rows, charges = snap["rows"], snap["charges"]
    historical = plan["budget"]["historical_jobs_sha256"]; check(historical)
    if any(p not in rows or rows[p].get("finished_at") is None for p in historical): raise ValueError("Historical jobs must remain terminal")
    used = sum(charges[p] for p in historical)
    if not math.isclose(used, SOURCE_SECONDS, abs_tol=.001): raise ValueError("Historical actual fees changed")
    names = {str(job_path(i)) for i in range(3)}
    active = [p for p in snap["active"] if p in names]
    if set(snap["active"]) - names: raise RuntimeError("Other project work is still active")
    if stopping:
        marker = read(ROOT / "tails.started.json")
        for i in range(3):
            row = rows.get(str(job_path(i)))
            if (row is None or row.get("name") != job_name(i) or row.get("gpus") != [i]
                    or row.get("shared_pool") is not True or row.get("cap_gpu_seconds") != ADDITIONAL_SECONDS
                    or row.get("plan_sha256") != sha(ROOT / "plan.json")
                    or row.get("stage_started_sha256") != sha(ROOT / "tails.started.json")
                    or row.get("controller_pid") != marker["controller_pid"]):
                raise ValueError("All three admitted slices must remain in the one ledger snapshot")
    extra = sum(charges.get(p, 0) for p in names); margin = 35 * len(active) if stopping else 0
    if snap["total_seconds"] < v2.ANCHOR_SECONDS: raise ValueError("Project ledger regressed")
    project = v2.ANCHOR_HOURS + (snap["total_seconds"]-v2.ANCHOR_SECONDS)/3600 + v2.OUTSIDE_HOURS
    if extra + reserve + margin > ADDITIONAL_SECONDS + 1e-6 or project + (reserve+margin)/3600 + 8 > 72 + 1e-9:
        raise RuntimeError("Final shared extension or project allowance reached")
    return {"source_same_state_gpu_seconds": used, "additional_gpu_seconds": extra, "same_state_gpu_seconds": used+extra,
        "additional_cap_gpu_seconds": ADDITIONAL_SECONDS, "project_gpu_hours": project, "reserved_domain_hours": 8,
        "active_slices": len(active), "shutdown_margin_seconds": margin, "captured_after_rows_at": snap["captured_after_rows_at"]}


def plan_record(source, inputs, *, fixture=False):
    history = {p: h for p,h in inputs.items() if Path(p).parent == public.JOBS and Path(p).suffix == ".json"
               and (Path(p).name.startswith(v2.SOURCE.name+"_") or Path(p).name.startswith(v2.ROOT.name+"_"))}
    return {"schema": "same_state_final_plan_v3", "ready": not fixture, "evidence_kind": "cpu_fixture" if fixture else "real_model",
        "runtime": source["runtime"], "versions": source["versions"], "pool": source["pool"],
        "source_v1": str(v2.SOURCE), "source_v2": {"root": str(v2.ROOT), "plan_sha256": sha(v2.ROOT / "plan.json")},
        "source_audit": {"path": str(AUDIT), "sha256": sha(AUDIT)}, "source_states": source["source_states"], "source_cohort": source["source_cohort"],
        "models": {a: source["arms"][a]["model"] for a in v2.ARMS}, "initial_prompt_ids_sha256": source["initial_prompt_ids_sha256"],
        "states": 714, "questions": 357, "arm": A2, "tail_slices": [list(s) for s in SLICES], "gpu_indices": [0,1,2],
        "inputs_sha256": inputs, "budget": {"historical_jobs_sha256": history, "source_same_state_gpu_seconds": SOURCE_SECONDS,
            "additional_cap_gpu_seconds": ADDITIONAL_SECONDS, "original_round_cap_seconds": 32700, "project_cap_hours":72,
            "reserved_domain_hours":8, "anchor_gpu_hours":v2.ANCHOR_HOURS,"anchor_ledger_seconds":v2.ANCHOR_SECONDS,
            "outside_ledger_gpu_hours":v2.OUTSIDE_HOURS,"allocation":"one shared extension; active_count times 35 seconds stopping margin"},
        "training":False,"model_selection":False,"automatic_retry":False,"gold_opened":False}


def freeze(*, fixture=False, executor_factory=v2.KoPLExecutor):
    if (ROOT / "plan.json").exists() or (ROOT / "freeze_record.json").exists(): raise FileExistsError("Keep the final attempt")
    source, _, _, _, inputs = source_inventory(fixture=fixture, replay=True, executor_factory=executor_factory)
    public.require_runtime(source)
    plan = plan_record(source, inputs, fixture=fixture); resource = budget(plan, reserve=ADDITIONAL_SECONDS)
    if resource["active_slices"]: raise ValueError("No final job may predate freezing")
    public.write_new(ROOT / "plan.json", plan)
    public.write_new(ROOT / "freeze_record.json", {"plan_sha256":sha(ROOT / "plan.json"),"gold_opened":False,"budget":resource})
    public.write_new(ROOT / "sequence_status.json", {"status":"frozen","phase":"frozen","plan_sha256":sha(ROOT / "plan.json")})
    return plan


def read_plan(*, fixture=False):
    plan = read(ROOT / "plan.json"); seal=read(ROOT / "freeze_record.json")
    if (plan.get("ready") is not (not fixture) or plan.get("evidence_kind") != ("cpu_fixture" if fixture else "real_model")
            or seal.get("plan_sha256") != sha(ROOT / "plan.json") or seal.get("gold_opened") is not False):
        raise ValueError("Frozen real final plan required")
    check(plan["inputs_sha256"])
    source, _, _, _, inputs = source_inventory(fixture=fixture)
    if plan != plan_record(source, inputs, fixture=fixture): raise ValueError("Fixed sources, slices or extra allocation changed")
    return plan


def state(**values):
    path=ROOT / "sequence_status.json"; value=read(path)
    value.update(values,heartbeat_at=time.time(),plan_sha256=sha(ROOT / "plan.json"));public.save_job(path,value)


def command(plan, index):
    return [plan["runtime"]["python_executable"],"-u","-m",MODULE,"child","--slice",str(index)]


def validate_tail(plan,index):
    prediction,runtime,job_file=paths(index);old.guard([prediction,runtime,job_file])
    marker=read(ROOT / "tails.started.json");job=read(job_file);meta=read(runtime);lo,hi=SLICES[index]
    if (job.get("status")!="completed" or job.get("returncode")!=0 or job.get("stop_reason")
            or job.get("name")!=job_name(index) or job.get("user")!="yxsong" or job.get("uid")!=plan["runtime"]["uid"]
            or type(job.get("uid")) is not int or job["uid"]<=0 or job.get("gpus")!=[index]
            or job.get("command")!=command(plan,index) or job.get("plan_sha256")!=sha(ROOT / "plan.json")
            or job.get("stage_started_sha256")!=sha(ROOT / "tails.started.json")
            or job.get("evidence_kind")!=plan["evidence_kind"] or job.get("cap_gpu_seconds")!=ADDITIONAL_SECONDS
            or any(not public.finite(job.get(k)) for k in ("started_at","finished_at","gpu_seconds"))
            or job["started_at"]<marker["started_at"] or job["finished_at"]<job["started_at"]
            or not math.isclose(job["gpu_seconds"],job["finished_at"]-job["started_at"],abs_tol=.001)
            or job["gpu_seconds"]>ADDITIONAL_SECONDS): raise ValueError("Complete original-task supervised tail required")
    if (meta.get("schema")!="same_state_final_tail_runtime_v3" or meta.get("status")!="completed" or meta.get("arm")!=A2
            or meta.get("slice_index")!=index or meta.get("slice_range")!=[lo,hi] or meta.get("states")!=hi-lo
            or meta.get("plan_sha256")!=sha(ROOT / "plan.json") or meta.get("predictions_sha256")!=sha(prediction)
            or meta.get("versions")!=plan["versions"] or meta.get("evidence_kind")!=plan["evidence_kind"]):
        raise ValueError("Fixed tail runtime identity differs")
    rows=old.load_jsonl(prediction,meta["predictions_sha256"])
    states=old.load_jsonl(plan["source_states"]["path"],plan["source_states"]["sha256"])[lo:hi]
    if ([(r["id"],r["condition"]) for r in rows]!=[(s["id"],s["condition"]) for s in states]
            or any(r.get("arm")!=A2 or r.get("evidence_kind")!=plan["evidence_kind"] for r in rows)):
        raise ValueError("Tail coverage or provenance differs")
    return rows,hashes(paths(index))


def require_tails(plan):
    complete=read(ROOT / "tails.complete.json")
    if (complete.get("status")!="completed" or complete.get("plan_sha256")!=sha(ROOT / "plan.json")
            or complete.get("started_sha256")!=sha(ROOT / "tails.started.json") or complete.get("gold_opened") is not False
            or complete.get("evidence_kind")!=plan["evidence_kind"]): raise ValueError("Complete three-tail stage required")
    tails,bound=[],{}
    for i in range(3):
        rows,items=validate_tail(plan,i);tails.append(rows);bound.update(items)
    if complete.get("outputs_sha256")!=bound or len(bound)!=9: raise ValueError("Exactly nine complete tail files required")
    budget(plan)
    return tails,bound


def run(*,fixture=False,launcher=None):
    if fixture and launcher is None: raise ValueError("Explicit CPU fixture launcher required")
    with (public.JOBS / "budget.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read_plan(fixture=fixture);public.require_runtime(plan)
        if read(ROOT / "sequence_status.json").get("status")!="frozen": raise ValueError("Final stage already attempted")
        protected=[ROOT / f"tails.{s}.json" for s in ("started","complete","failed")]
        protected += [p for i in range(3) for p in paths(i)]
        protected += [public.JOBS / (job_name(i)+s) for i in range(3) for s in (".lock",".log",".supervisor.log")]
        if any(p.exists() or p.is_symlink() for p in protected): raise FileExistsError("Keep all previous final fragments")
        resource=budget(plan,reserve=ADDITIONAL_SECONDS)
        for i in range(3):public.idle_gpu(i)
        marker={"controller_pid":os.getpid(),"started_at":time.time(),"plan_sha256":sha(ROOT / "plan.json"),
                "gold_opened":False,"evidence_kind":plan["evidence_kind"],"budget":resource}
        public.write_new(ROOT / "tails.started.json",marker)
        for i in range(3):
            public.write_new(job_path(i),{"name":job_name(i),"status":"reserved","started_at":marker["started_at"],"finished_at":None,
                "controller_pid":os.getpid(),"supervisor_pid":None,"child_pid":None,"user":"yxsong","uid":plan["runtime"]["uid"],
                "gpus":[i],"command":command(plan,i),"plan_sha256":sha(ROOT / "plan.json"),
                "stage_started_sha256":sha(ROOT / "tails.started.json"),"evidence_kind":plan["evidence_kind"],
                "cap_gpu_seconds":ADDITIONAL_SECONDS,"shared_pool":True})
        state(status="running",phase="running_tails")
        def execute(index):
            if launcher:return launcher(plan,index,marker)
            cmd=[plan["runtime"]["python_executable"],"-u","-m",MODULE,"supervisor","--slice",str(index),
                 "--lock-fd",str(lease.fileno()),"--stage-sha256",sha(ROOT / "tails.started.json")]
            with (public.JOBS / (job_name(index)+".supervisor.log")).open("x") as log:
                subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                               start_new_session=True,pass_fds=(lease.fileno(),))
        errors=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures={pool.submit(execute,i):i for i in range(3)}
            for future in as_completed(futures):
                try:future.result()
                except BaseException as error:
                    i=futures[future];errors.append({"slice":i,"error":str(error)})
                    row=read(job_path(i))
                    if row["status"]=="reserved" and row["supervisor_pid"] is None:
                        row.update(status="failed",finished_at=time.time(),stop_reason="supervisor_not_started",error=str(error))
                        row["gpu_seconds"]=row["finished_at"]-row["started_at"];public.save_job(job_path(i),row)
        if errors:
            public.write_new(ROOT / "tails.failed.json",{"errors":errors,"gold_opened":False,"evidence_kind":plan["evidence_kind"]})
            state(status="failed",phase="tails_failed",errors=errors);raise RuntimeError("Final tail incomplete; no scoring or automatic retry")
        outputs={}
        for i in range(3):outputs.update(validate_tail(plan,i)[1])
        read_plan(fixture=fixture)
        public.write_new(ROOT / "tails.complete.json",{"status":"completed","plan_sha256":sha(ROOT / "plan.json"),
            "started_sha256":sha(ROOT / "tails.started.json"),"outputs_sha256":outputs,"gold_opened":False,
            "evidence_kind":plan["evidence_kind"],"budget":budget(plan)})
        state(status="tails_completed",phase="tails_completed")


def supervisor(args):
    def interrupted(signum,_):raise InterruptedError("Final watchdog interrupted: "+str(signum))
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
    actual,expected=os.fstat(args.lock_fd),(public.JOBS / "budget.lock").stat()
    if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):raise ValueError("Wrong inherited budget lease")
    fcntl.flock(args.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan,marker=read(ROOT / "plan.json"),read(ROOT / "tails.started.json");i=args.slice
    if (marker["controller_pid"]!=os.getppid() or sha(ROOT / "tails.started.json")!=args.stage_sha256
            or marker["plan_sha256"]!=sha(ROOT / "plan.json") or plan.get("evidence_kind")!="real_model"
            or plan.get("ready") is not True or os.geteuid()!=plan["runtime"]["uid"]
            or sys.executable!=plan["runtime"]["python_executable"]):raise ValueError("Registered real final watchdog required")
    with job_path(i).with_suffix(".lock").open("a") as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);row=read(job_path(i))
        if row.get("status")!="reserved" or row.get("supervisor_pid") is not None or row.get("command")!=command(plan,i):
            raise ValueError("Tail allocation already claimed")
        row.update(supervisor_pid=os.getpid(),status="starting",heartbeat_at=time.time());public.save_job(job_path(i),row)
        deadline=time.monotonic()+max(0,ADDITIONAL_SECONDS-(time.time()-row["started_at"])-35)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),PYTHONHASHSEED="20261003",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                 TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="4",PYTHONUNBUFFERED="1")
        child=None
        try:
            with job_path(i).with_suffix(".log").open("x") as log:
                child=subprocess.Popen(row["command"],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row.update(child_pid=child.pid,status="running");public.save_job(job_path(i),row)
                while child.poll() is None:
                    row["heartbeat_at"]=time.time();public.save_job(job_path(i),row)
                    try:
                        budget(plan,stopping=True)
                        if time.monotonic()>=deadline:raise RuntimeError("independent_final_pool_deadline")
                    except (ValueError,RuntimeError) as error:
                        row["stop_reason"]=str(error);public.terminate_owned(child);break
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                code=child.wait();row.update(returncode=code,status="completed" if code==0 and not row.get("stop_reason") else "failed")
        except BaseException as error:
            if child is not None:public.terminate_owned(child)
            row.update(status="failed",error=f"{type(error).__name__}: {error}");raise
        finally:
            row["finished_at"]=time.time();row["gpu_seconds"]=row["finished_at"]-row["started_at"];public.save_job(job_path(i),row)
        if row["status"]!="completed":raise RuntimeError("Final slice did not complete")


def child(index):
    plan=read_plan();public.require_runtime(plan);identity=sha(ROOT / "plan.json");row=read(job_path(index))
    if (row.get("supervisor_pid")!=os.getppid() or row.get("child_pid")!=os.getpid() or row.get("uid")!=os.geteuid()
            or row.get("user")!="yxsong" or row.get("command")!=command(plan,index) or row.get("gpus")!=[index]
            or row.get("plan_sha256")!=identity or row.get("stage_started_sha256")!=sha(ROOT / "tails.started.json")
            or os.environ.get("CUDA_VISIBLE_DEVICES")!=str(index)):raise ValueError("Tail child must belong to its registered watchdog")
    prediction,runtime,_=paths(index)
    if prediction.exists() or runtime.exists():raise FileExistsError("Never overwrite a final slice")
    public.idle_gpu(index)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
    from peft import PeftModel
    set_seed(20261003);tokenizer=AutoTokenizer.from_pretrained(public.BASE,local_files_only=True,padding_side="left")
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    lo,hi=SLICES[index];states=old.load_jsonl(plan["source_states"]["path"],plan["source_states"]["sha256"])[lo:hi]
    executor=v2.KoPLExecutor(str(public.KB))
    inference.validate_initial_states(executor,tokenizer,states,{s["id"]:plan["initial_prompt_ids_sha256"][s["id"]] for s in states})
    model=AutoModelForCausalLM.from_pretrained(public.BASE,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda()
    model=PeftModel.from_pretrained(model,plan["models"][A2]["adapter"]).eval()
    def generate(ids,allowance):
        batch=tokenizer.pad({"input_ids":[ids]},padding=True,return_tensors="pt").to("cuda")
        with torch.inference_mode():result=model.generate(**batch,max_new_tokens=allowance,do_sample=False,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,use_cache=True)
        return result[0].tolist()
    prediction.parent.mkdir(parents=True,exist_ok=True);begin=time.monotonic()
    with prediction.open("x") as stream:
        for n,value in enumerate(inference.resume_rows(executor,tokenizer,generate,states,A2,evidence_kind="real_model")):
            stream.write(json.dumps(value,ensure_ascii=False)+"\n");stream.flush()
            print(json.dumps({"states_completed":n+1,"slice_states":hi-lo,"seconds":time.monotonic()-begin}),flush=True)
    if sha(ROOT / "plan.json")!=identity:raise ValueError("Final plan changed during generation")
    public.write_new(runtime,{"schema":"same_state_final_tail_runtime_v3","status":"completed","arm":A2,"slice_index":index,
        "slice_range":[lo,hi],"states":hi-lo,"predictions_sha256":sha(prediction),"plan_sha256":identity,
        "versions":plan["versions"],"evidence_kind":"real_model","seconds":time.monotonic()-begin})


def fragment(path,rows,start,begin=0):
    return {"path":str(path),"sha256":sha(path),"rows":rows,"state_start":start,"take":[begin,rows]}


def assembly_arm(arm,diagnostic):
    if arm==A2:
        fragments=[fragment(v2.segment_path(A2),495,0)]
        fragments += [fragment(tail_path(i),hi-lo,lo,1 if i==0 else 0) for i,(lo,hi) in enumerate(SLICES)]
        overlap=[{"global_index":494,"earlier_fragment":0,"later_fragment":1,"equal":diagnostic["overlap_equal"],"policy":"keep_earlier"}]
    else:
        n=v2.PREFIX[arm]
        fragments=[fragment(v2.SOURCE / (arm+".jsonl"),n,0),fragment(v2.segment_path(arm),714-(n-n%2),n-n%2,n%2)]
        overlap=[{"global_index":n-1,"earlier_fragment":0,"later_fragment":1,"equal":diagnostic["overlap_equal"],"policy":"keep_earlier"}] if n%2 else []
    return {"fragments":fragments,"overlap_checks":overlap,
            "assembled":{"path":str(ROOT / (arm+".jsonl")),"sha256":sha(ROOT / (arm+".jsonl")),"rows":714}}


def assembled_inputs(plan,tail_hashes):
    return {**plan["inputs_sha256"],**tail_hashes,**hashes([ROOT / "plan.json",ROOT / "freeze_record.json",ROOT / "tails.started.json",
        ROOT / "tails.complete.json",ROOT / "assembly_manifest.json",*[ROOT / (a+".jsonl") for a in v2.ARMS]])}


def assemble(*,fixture=False,executor_factory=v2.KoPLExecutor):
    plan=read_plan(fixture=fixture);public.require_runtime(plan)
    if (ROOT / "assembly_manifest.json").exists() or (ROOT / "execution_binding.json").exists() or any((ROOT / (a+".jsonl")).exists() for a in v2.ARMS):
        raise FileExistsError("Keep earlier or partial final assembly")
    tails,bound=require_tails(plan)
    _,states,prefixes,segments,_=source_inventory(fixture=fixture)
    predictions,diagnostics=compose_final(states,prefixes,segments,tails)
    executor=executor_factory(public.KB)
    for i,(lo,hi) in enumerate(SLICES):validate_fragment(executor,states[lo:hi],tails[i],A2)
    analysis.validate_resumes(executor,states,predictions)
    state(status="running",phase="assembling")
    manifest={"schema":"same_state_final_assembly_v3","derived_from_fragments":True,"evidence_kind":plan["evidence_kind"],
        "plan_sha256":sha(ROOT / "plan.json"),"source_v1":str(v2.SOURCE),"source_v2":str(v2.ROOT),
        "source_states":plan["source_states"],"source_cohort":plan["source_cohort"],
        "inputs_sha256":{**plan["inputs_sha256"],**bound},"arms":{},"gold_opened":False}
    for arm in v2.ARMS:
        public.write_new(ROOT / (arm+".jsonl"),predictions[arm],jsonl=True)
        manifest["arms"][arm]=assembly_arm(arm,diagnostics[arm])
    read_plan(fixture=fixture);check(bound)
    public.write_new(ROOT / "assembly_manifest.json",manifest)
    binding={"schema":"same_state_execution_binding_v1","ready":not fixture,"derived_from_fragments":True,
        "evidence_kind":plan["evidence_kind"],"protocol_path":str(ROOT / "plan.json"),"protocol_sha256":sha(ROOT / "plan.json"),
        "states_sha256":plan["source_states"]["sha256"],"state_replay_passed":True,"token_budget_passed":True,
        "inference_sha256":sha("experiments/agent_feedback/rebuilt_same_state_inference.py"),"versions":plan["versions"],
        "initial_prompt_ids_sha256":plan["initial_prompt_ids_sha256"],"inputs_sha256":assembled_inputs(plan,bound)}
    public.write_new(ROOT / "execution_binding.json",binding)
    for arm in v2.ARMS:
        jobs=[v2.job_path(arm)];original=public.JOBS / (v2.SOURCE.name+"_resume_"+arm+".json")
        if original.exists():jobs.append(original)
        if arm==A2:jobs += [job_path(i) for i in range(3)]
        public.write_new(ROOT / (arm+".runtime.json"),{"schema":"same_state_final_assembled_runtime_v3","status":"completed",
            "derived_from_fragments":True,"arm":arm,"states":714,"versions":plan["versions"],
            "binding_sha256":sha(ROOT / "execution_binding.json"),"predictions_sha256":sha(ROOT / (arm+".jsonl")),
            "fragment_sources":manifest["arms"][arm],"evidence_kind":plan["evidence_kind"],
            "gpu_seconds_from_all_fragment_jobs":sum(read(p)["gpu_seconds"] for p in jobs)})
    state(status="assembled",phase="assembled",assembly_manifest_sha256=sha(ROOT / "assembly_manifest.json"))


def verify_assembly(plan,*,fixture=False,executor_factory=v2.KoPLExecutor):
    tails,bound=require_tails(plan);_,states,prefixes,segments,_=source_inventory(fixture=fixture)
    expected,diagnostics=compose_final(states,prefixes,segments,tails)
    manifest,binding=read(ROOT / "assembly_manifest.json"),read(ROOT / "execution_binding.json")
    if (manifest.get("schema")!="same_state_final_assembly_v3" or manifest.get("derived_from_fragments") is not True
            or manifest.get("plan_sha256")!=sha(ROOT / "plan.json") or manifest.get("source_states")!=plan["source_states"]
            or manifest.get("source_cohort")!=plan["source_cohort"] or set(manifest["arms"])!=set(v2.ARMS)
            or manifest.get("gold_opened") is not False or binding.get("schema")!="same_state_execution_binding_v1"
            or binding.get("ready") is not plan["ready"] or binding.get("derived_from_fragments") is not True
            or binding.get("protocol_sha256")!=sha(ROOT / "plan.json") or binding.get("protocol_path")!=str(ROOT / "plan.json")
            or binding.get("states_sha256")!=plan["source_states"]["sha256"] or binding.get("versions")!=plan["versions"]
            or binding.get("state_replay_passed") is not True or binding.get("token_budget_passed") is not True
            or binding.get("inputs_sha256")!=assembled_inputs(plan,bound)):
        raise ValueError("Complete derived final binding required")
    check(binding["inputs_sha256"])
    for arm in v2.ARMS:
        item=assembly_arm(arm,diagnostics[arm]);meta=read(ROOT / (arm+".runtime.json"))
        if manifest["arms"][arm]!=item or old.load_jsonl(item["assembled"]["path"],item["assembled"]["sha256"])!=expected[arm]:
            raise ValueError("Final assembly changed a retained earlier row or fixed slice")
        if (meta.get("schema")!="same_state_final_assembled_runtime_v3" or meta.get("status")!="completed"
                or meta.get("derived_from_fragments") is not True or meta.get("arm")!=arm or meta.get("states")!=714
                or meta.get("versions")!=plan["versions"] or meta.get("binding_sha256")!=sha(ROOT / "execution_binding.json")
                or meta.get("predictions_sha256")!=item["assembled"]["sha256"] or meta.get("fragment_sources")!=item):
            raise ValueError("Final runtime must remain explicitly derived")
    analysis.validate_resumes(executor_factory(public.KB),states,expected)
    return expected


def analyze():
    plan=read_plan();public.require_runtime(plan)
    if (ROOT / "analysis").exists() or (ROOT / "analysis.started.json").exists():raise FileExistsError("Keep previous analysis")
    verify_assembly(plan)
    public.write_new(ROOT / "analysis.started.json",{"plan_sha256":sha(ROOT / "plan.json"),"gold_opened":False})
    state(status="running",phase="analyzing")
    subprocess.run([plan["runtime"]["python_executable"],"-m","experiments.agent_feedback.same_state_analysis",
        "--binding",str(ROOT / "execution_binding.json"),"--states",plan["source_states"]["path"],
        "--predictions-dir",str(ROOT),"--output-dir",str(ROOT / "analysis")],check=True)
    read_plan();verify_assembly(plan);resource=budget(plan)
    public.write_new(ROOT / "analysis.complete.json",{"plan_sha256":sha(ROOT / "plan.json"),"evidence_kind":"real_model",
        "analysis_sha256":sha("experiments/agent_feedback/same_state_analysis.py"),
        "assembly_manifest_sha256":sha(ROOT / "assembly_manifest.json"),"execution_binding_sha256":sha(ROOT / "execution_binding.json"),
        "outputs_sha256":hashes([ROOT / "analysis/summary.json",ROOT / "analysis/question_results.private.jsonl"]),
        "source_same_state_gpu_seconds":resource["source_same_state_gpu_seconds"],"additional_gpu_seconds":resource["additional_gpu_seconds"],
        "same_state_gpu_seconds":resource["same_state_gpu_seconds"],"budget":resource})
    state(status="completed",phase="analysis_completed",analysis_complete_sha256=sha(ROOT / "analysis.complete.json"),budget=resource)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","run","assemble","analyze","child","supervisor"))
    parser.add_argument("--slice",type=int,choices=range(3));parser.add_argument("--lock-fd",type=int);parser.add_argument("--stage-sha256")
    args=parser.parse_args()
    if args.command in ("child","supervisor") and args.slice is None:parser.error("--slice is required")
    if args.command=="child":return child(args.slice)
    if args.command=="supervisor":return supervisor(args)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT / "controller.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:return {"freeze":freeze,"run":run,"assemble":assemble,"analyze":analyze}[args.command]()
        except BaseException as error:
            if args.command!="freeze" and (ROOT / "sequence_status.json").exists():state(status="failed",phase=args.command+"_failed",error=f"{type(error).__name__}: {error}")
            raise


if __name__=="__main__":main()
