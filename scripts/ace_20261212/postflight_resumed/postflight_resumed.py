"""Strict one-time resumed ACE_20261212_v1 offline terminal-snapshot recount.

Python >=3.10, standard library only. No project imports, no GPU, no network.
No CLI input can supply replacement answers, modify a pin or select a subset.
All structural and cost checks precede the only mirror-gold read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys


VERSION = "ACE_20261212_v1"
RUN = VERSION.lower()
DATA = "data/"+RUN
RESULT = "results/agent_feedback/"+RUN
JOBS = "results/agent_feedback/jobs"
REBUILD = "results/agent_feedback/rebuild_20261130_v2"
BASE = "models/qwen2.5-3b-instruct"
KB = "datasets/kqa_pro/kb.json"
PYTHON = "/home/yxsong/research_radar/.venv/bin/python"
PREFIX = [PYTHON, "-B", "-u", "-m"]
MODULE = "experiments.recovery_ace."
SEEDS = (20261003, 20261004)
ARMS = tuple(f"{a}_{s}" for a in "ACE" for s in SEEDS)
CLEAN, DIRTY = "clean", "divergent"
CONDITIONS = (CLEAN, DIRTY)
CONTRASTS = ("C-E", "C-A", "E-A")
COSTS = ("continuation_calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")
N, MAX_N, SAMPLES, RNG = 2000, 300, 5000, 20261212
PREVIOUS = 50.47874731149435
VERSIONS = dict(torch="2.6.0+cu124", transformers="5.18.0", tokenizers="0.23.2",
                peft="0.21.2", accelerate="1.15.0", trl="1.14.1", datasets="5.2.0")
STATIC = {
    "I": "6803d9629a6e2fcd8f8421ff63bfef3c8b9ac1eba27ebda50bf33a16e3fcc591",
    "A_20261003": "74eb66331929a9d05f2de13f8f0ac5cbfd7ab446446bd4f6daac04193a96468d",
    "A_20261004": "f75073ada22c9d450af5a048c1ea81980f8409c66c4ac2e86f59ec20a81ae4e4",
    "C_20261003": "c1d349c81f4faaab7f37e2962bf7b0be20e7042c8eaf9c2d2ff5d56f19584531",
    "C_20261004": "5e58656e91e7529481f428ff101f114f957b42b2f70e8ab72f2ae4a59c04961a",
}
CONFIG = "f6fbd1800d82b35e27be7658c99723218fdb63fa3481e45da6b86c65868b3807"
SYSTEM = "56d272d64229ca043e8c18302ebc8cf414eb380a1c8f3b617901e1ccc80c9313"
OFFICIAL = "94eb964ea460663cef58f91ce2e75caca418ec49aae76d58c6268d685130242e"
BUNDLE, PROTOCOL, POOL = (RESULT+"/"+s+".json" for s in ("bundle","protocol","pool_manifest"))
QUESTIONS, GOLD = DATA+"/pool/pool.questions.jsonl", DATA+"/pool/pool.gold.jsonl"
PROBE, TRAIN, E_DATA = DATA+"/probe.questions.jsonl", DATA+"/training/manifest.json", DATA+"/training/E.jsonl"
BIND, LEDGER, COHORT = DATA+"/runtime.json", DATA+"/eligibility.jsonl", DATA+"/cohort.json"
STATES, BLIND, PRIVATE = DATA+"/accepted.states.jsonl", DATA+"/selected_prompts.json", DATA+"/outcomes.private.jsonl"
FINAL = RESULT+"/final.json"
PINS = {
    BUNDLE:"313db38d22579fac3b83b459b6fe815bc5d0ca8395011a723a8cdf50908f5168",
    PROTOCOL:"abaa36789a63614b667cf073270a0a363a0a54c605d7f434a31504861be452bd",
    POOL:"dc3ff9b19b3d43eee8f2a5504debfbd578eaf4b5fcd970c700fce275f81596b1",
    QUESTIONS:"7ee1fb06301b9d49004435e6c82a5b6e2e35c44e648f92b9335c2df10ed962ac",
    GOLD:"526c2cea322667ee080b999b1feda0e9a2faf4519e68ecd2ff69577751f8b793",
    TRAIN:"7f21a447cc697933c71f7e9877915bf9d5207011d57dbed7663e34fcf5698a19",
    E_DATA:"b26964bbba361c41813f267fa544968e42a507b821c90870c543bdfb4eeae2e2",
    PROBE:"0a88c8fa2b3deb9aaf0631a79af1c79c1030794700b0150e0ede739e00e8bbb3",
}


class Invalid(ValueError):
    """Refuse this snapshot without leaking questions, answers or predictions."""


def need(ok, reason):
    if not ok:
        raise Invalid(reason)


def natural(v):
    return type(v) is int and v >= 0


def number(v):
    return type(v) in (int,float) and math.isfinite(v)


def same(actual, expected, label):
    """Exact shape, types and counts. Only floating statistics use tolerance."""
    if type(expected) is dict:
        need(type(actual) is dict and actual.keys()==expected.keys(), label+" keys")
        for k,v in expected.items():
            same(actual[k],v,label)
    elif type(expected) is list:
        need(type(actual) is list and len(actual)==len(expected),label+" size")
        for x,y in zip(actual,expected):
            same(x,y,label)
    elif type(expected) is float:
        need(number(actual) and math.isclose(actual,expected,abs_tol=1e-8,rel_tol=1e-12),label+" mismatch")
    else:
        need(type(actual) is type(expected) and actual==expected,label+" mismatch")


def fields(record, **expected):
    for k,v in expected.items():
        same(record[k],v,k)


def valid_sha(s):
    return isinstance(s,str) and re.fullmatch("[a-f0-9]{64}",s) is not None


def h(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    def unique(pairs):
        doc=dict(pairs)
        need(len(doc)==len(pairs),"duplicate JSON key")
        return doc
    def finite(x):
        val=float(x)
        need(math.isfinite(val),"nonfinite value")
        return val
    return json.loads(data,object_pairs_hook=unique,parse_constant=finite,parse_float=finite)


class Mirror:
    """Resolve only fixed paths or names in the expected artifact inventory."""
    def __init__(self,path):
        self.root=Path(path).resolve(strict=True)
        self.pins={}
        self.signatures={}
        self.ready=False

    def path(self,key):
        need(isinstance(key,str) and not Path(key).is_absolute() and
             all(part not in ("",".","..") for part in key.split("/")),"unsafe mirror path")
        p=self.root
        for part in key.split("/"):
            p=p/part
            need(not p.is_symlink(),"symbolic links are not mirror evidence")
        return p

    def read(self,key,expected=None,*,binary=False):
        need(key!=GOLD or self.ready,"premature reference access")
        p=self.path(key)
        stat=p.stat()
        need(p.is_file() and stat.st_nlink==1,"expected unaliased file")
        signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        need(self.signatures.setdefault(key,signature)==signature,"snapshot changed during review")
        if binary:
            digest=hashlib.sha256()
            with p.open("rb") as handle:
                for piece in iter(lambda:handle.read(2**22),b""):
                    digest.update(piece)
            value=digest.hexdigest()
        else:
            raw=p.read_bytes()
            value=h(raw)
        for bound in (PINS.get(key),self.pins.get(key),expected):
            need(bound is None or value==bound,"SHA-256 mismatch: "+key)
        self.pins[key]=value
        if not binary:
            return raw

    def json(self,key,expected=None):
        return decode(self.read(key,expected))

    def lines(self,key,expected=None):
        return [decode(line) for line in self.read(key,expected).splitlines()]

    def finish(self):
        for k,sig in self.signatures.items():
            st=self.path(k).stat()
            need((st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)==sig and st.st_nlink==1,
                 "mirror changed during analysis")


def score(answer,prediction):
    """Independent implementation of the pinned KQA Pro whether_equal rules."""
    if prediction is None:
        return 0
    def normalize(x):
        x=str(x)
        try:
            value,*suffix=x.split()
            num=float(value)
            # The historical release uses a signed test, not abs(...).
            if num - int(num) < 1e-5:
                num=int(num)
            return " ".join([str(num),*suffix])
        except (ValueError, OverflowError):
            return x
    def when(x):
        parts=x.split("-")
        return date(*map(int,parts)) if len(parts)==3 else int(x)
    a,b=map(normalize,(answer,prediction))
    if a==b:
        return 1
    try:
        left,right=when(a),when(b)
    except (ValueError,OverflowError):
        return 0
    if isinstance(left,date) and isinstance(right,date):
        return int(left==right)
    return int(getattr(left,"year",left)==getattr(right,"year",right))


def interval(samples):
    s=sorted(samples)
    def at(p):
        x=(len(s)-1)*p
        lo=math.floor(x)
        return s[lo]+(x-lo)*(s[math.ceil(x)]-s[lo])
    return [at(.025),at(.975)]


def comparison(outcomes,contrast):
    """One vector per question; both seeds and conditions travel together."""
    high,low=contrast.split("-")
    n=len(outcomes)
    need(n>0,"empty cohort")
    result={}
    vectors=[]
    for cond in (DIRTY,CLEAN):
        changes={}
        totals=[0]*n
        for seed in SEEDS:
            gaps=[r[f"{high}_{seed}"][cond]-r[f"{low}_{seed}"][cond] for r in outcomes]
            totals=[x+y for x,y in zip(totals,gaps)]
            changes[str(seed)]={"wins":gaps.count(1),"ties":gaps.count(0),"losses":gaps.count(-1),
                                "delta_pp":100*sum(gaps)/n}
        result[cond]={"seeds":changes}
        vectors.append(totals)
    vectors.append([x-y for x,y in zip(*vectors)])
    rng=random.Random(RNG)
    draws=[[],[],[]]
    for _ in range(SAMPLES):
        indexes=[int(rng.random()*n) for _ in range(n)]
        for vec,samples in zip(vectors,draws):
            samples.append(50*sum(vec[i] for i in indexes)/n)
    for key,vec,samples in zip((DIRTY,CLEAN,"D_minus_N"),vectors,draws):
        result.setdefault(key,{}).update(delta_pp=50*sum(vec)/n,ci95_pp=interval(samples))
    return result


def decision(primary):
    a,b=primary["ci95_pp"]
    by_seed=[v["delta_pp"] for v in primary["seeds"].values()]
    if a>0 and min(by_seed)>0:
        return "C_over_E_on_D"
    if b<0 and max(by_seed)<0:
        return "E_over_C_on_D"
    return "inconclusive_not_equivalence"


def check_trace(row,arm,question,initial=None):
    """Inspect serialized event/assistant/tool consistency, not KB execution."""
    fields(row,arm=arm,evidence_kind="real_model",id=question["id"])
    events,messages=row["events"],row["messages"]
    p=0 if initial is None else initial["prefix_calls"]
    limit=24 if initial is None else initial["remaining_calls"]
    keys={"id","arm","messages","events","input_tokens","generated_tokens","total_tokens",
          "stop_reason","prediction","invalid_calls","calls","evidence_kind"}
    keys.update({"selected_handle"} if initial is None else
                {"condition","prefix_calls","remaining_calls","initial_state_sha256","continuation_calls"})
    need(set(row)==keys and isinstance(events,list) and len(messages)==2+2*len(events),"trace schema")
    fields(row,calls=len(events))
    need(messages[0]["role"]=="system" and h(messages[0]["content"].encode())==SYSTEM
         and messages[1]=={"role":"user","content":question["question"]},"prompt identity")
    need(all(set(m)=={"role","content"} and isinstance(m["content"],str) for m in messages),"message fields")
    n=len(events)-p
    need(0<=n<=limit and all(natural(row[k]) for k in COSTS[1:]),"trace counters")
    if initial is not None:
        fields(row,condition=initial["condition"],prefix_calls=p,remaining_calls=limit,continuation_calls=n,
               initial_state_sha256=initial["state_sha256"])
        need(messages[:2+2*p]==initial["messages"] and events[:p]==initial["events"],"state was changed")
    need(row["total_tokens"]==row["input_tokens"]+row["generated_tokens"]
         and n<=row["input_tokens"]<=8191*n and row["generated_tokens"]<=min(2048,192*n)
         and row["total_tokens"]<=8192*n,"token budget")
    reason=row["stop_reason"]
    need(reason in {"finished","call_budget","context_budget","generation_budget"}
         and ((reason=="finished")== (row["prediction"] is not None))
         and (reason=="finished" or ((reason=="call_budget")==(n==limit)))
         and (reason!="generation_budget" or row["generated_tokens"]==2048),"stop reason")
    graph=[]
    final_handle=None
    invalid=0
    for i,e in enumerate(events):
        action,tool=messages[2+2*i:4+2*i]
        kind,args,obs=e["tool"],e["arguments"],e["observation"]
        need(set(e)=={"tool","arguments","observation"} and action["role"]=="assistant"
             and tool["role"]=="tool" and type(obs["ok"]) is bool and type(args) is dict,"event schema")
        need(tool["content"]==json.dumps(obs,ensure_ascii=False,separators=(",",":")),"tool event changed")
        need(kind in ("step","finish","invalid"),"tool role")
        parts=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",action["content"],flags=re.S)
        try:
            raw=json.loads(parts[0]) if len(parts)==1 else None
        except ValueError:
            raw=None
        schemas={"step":{"function","inputs","dependencies"},"finish":{"answer_handle"}}
        parsed=(type(raw) is dict and set(raw)=={"name","arguments"} and isinstance(raw["name"],str)
                and raw["name"] in schemas and type(raw["arguments"]) is dict
                and set(raw["arguments"])==schemas[raw["name"]])
        if kind!="invalid":
            need(parsed and raw=={"name":kind,"arguments":args},"assistant/event mismatch")
        else:
            need(not parsed and not obs["ok"] and not args,"incorrect invalid-action event")
        if not obs["ok"]:
            invalid+=int(i>=p)
            continue
        if kind=="step":
            deps=args["dependencies"]
            need(natural(obs["handle"]) and obs["handle"]==len(graph) and type(deps) is list
                 and all(natural(k) and k<len(graph) for k in deps),"invalid dependencies")
            graph.append(deps)
        else:
            final_handle=args["answer_handle"]
            need(natural(final_handle) and final_handle<len(graph) and i==len(events)-1 and i>=p
                 and reason=="finished" and obs["done"] is True and isinstance(obs["answer"],str)
                 and obs["answer"]==row["prediction"],"finish mismatch")
    need(invalid==row["invalid_calls"] and ((final_handle is not None)==(reason=="finished")),"invalid-call counter")
    if not initial:
        fields(row,selected_handle=final_handle)
        return None
    if initial["condition"]==CLEAN or not events[p-1]["observation"]["ok"]:
        return None
    reachable=set() if final_handle is None else {final_handle}
    for k in reversed(range(len(graph))):
        if k in reachable:
            reachable.update(graph[k])
    return (p-1) not in reachable and any(x<p-1 for x in reachable)


def layout(n):
    need(natural(n) and 1<=n<=MAX_N,"unknown or empty effective cohort")
    cut=2*(n//2)
    slices=[(0,cut),(cut,2*n)] if cut else [(0,2*n)]
    plan={"probe":("I",PROBE,0,8),
          "collector_0":("I",QUESTIONS,0,N//2),
          "collector_1":("I",QUESTIONS,N//2,N)}
    for i,(start,stop) in enumerate(slices):
        for arm in ARMS:
            plan[f"{arm}_part{i}"]=(arm,STATES,start,stop)
    return plan


def model_dir(arm):
    if arm.startswith("E_"):
        return DATA+"/"+arm+"/model"
    suffix="I" if arm=="I" else arm[0]+str(SEEDS.index(int(arm[2:]))+1)
    return REBUILD+"/"+suffix+"/model"


def job_file(tag):
    return JOBS+"/"+RUN+"_"+tag+".json"


def evidence(tag):
    if tag.startswith("E_") and "_part" not in tag:
        return DATA+"/"+tag+"/complete.json"
    return DATA+"/outputs/"+tag+".runtime.json"


def prediction(tag):
    return DATA+"/outputs/"+tag+".jsonl"


def command(tag,spec,mirror,weights):
    if spec is None:
        return [*PREFIX,MODULE+"training","train","--seed",tag[2:],"--data-dir",DATA+"/training",
                "--output",DATA+"/"+tag]
    arm,source,lo,hi=spec
    mode="resume" if source==STATES else "collect"
    return [*PREFIX,MODULE+"infer","--mode",mode,"--arm",arm,"--input",source,
            "--input-sha256",mirror.pins[source],"--output",prediction(tag),
            "--model",BASE,"--kb",KB,"--adapter",model_dir(arm),"--adapter-sha256",weights[arm],
            "--start",str(lo),"--stop",str(hi)]+(["--cohort",BLIND] if mode=="resume" else [])


def cohort_checks(questions,ledger,cohort,states,blind,final):
    ids=[q["id"] for q in questions]
    need(len(ids)==len(set(ids))==N and [r["id"] for r in ledger]==ids,"question/eligibility order")
    ok=[]
    prompts={}
    accepted=0
    for entry in ledger:
        a=entry["construction"]
        fields(a,id=entry["id"])
        need(a["status"] in ("accepted","excluded"),"construction status")
        if a["status"]=="excluded":
            fields(entry,eligible=False,reason=a["reason"])
            continue
        accepted+=1
        checks=entry["token_checks"]
        need([v["condition"] for v in checks]==list(CONDITIONS),"budget condition order")
        for v in checks:
            fields(v,id=entry["id"])
            need(type(v["within_budgets"]) is bool and valid_sha(v["initial_prompt_ids_sha256"]),"budget record")
            if v["within_budgets"]:
                need(0<v["initial_prompt_tokens"]<=v["max_reference_prompt_tokens"]<8192
                     and 0<v["max_reference_turn_tokens"]<=192 and 0<v["reference_generated_tokens"]<=2048,
                     "admitted reference out of bounds")
        admitted=all(v["within_budgets"] for v in checks)
        fields(entry,eligible=admitted,reason="accepted" if admitted else "reference_token_budget")
        if admitted:
            ok.append(entry["id"])
            if len(ok)<=MAX_N:
                prompts[entry["id"]]={v["condition"]:v["initial_prompt_ids_sha256"] for v in checks}
    selected=ok[:MAX_N]
    counts=dict(Counter(r["reason"] for r in ledger))
    fields(cohort,schema="same_state_cohort_v1",source_questions=N,eligible_ids=ok,eligible_pairs=len(ok),
           replay_accepted_pairs=accepted,selected_ids=selected,selected_pairs=len(selected),
           selection_cap=MAX_N,excess_pairs=len(ok)-len(selected),counts=counts,AC_predictions_used=False,
           all_source_questions_accounted_for=True,state_replay_passed=True,token_budget_passed=True,
           evaluation_possible=True,initial_prompt_ids_sha256=prompts)
    fields(final,counts=counts,questions=len(selected),excluded_by_ordered_cap=len(ok)-len(selected))
    same(blind,{"initial_prompt_ids_sha256":prompts},"blind prompts")
    need(len(states)==len(selected)*2 and selected,"state count")
    for i,qid in enumerate(selected):
        pair=states[2*i:2*i+2]
        k=pair[0]["prefix_calls"]
        need(natural(k) and 1<=k<=22,"invalid successful prefix")
        for j,row in enumerate(pair):
            need(set(row)=={"condition","id","remaining_calls","remaining_generated_tokens","prefix_calls",
                            "events","messages","state_sha256"},"unexpected state fields")
            fields(row,id=qid,condition=CONDITIONS[j],remaining_calls=23-k,
                   remaining_generated_tokens=2048,prefix_calls=k+j)
            need(valid_sha(row["state_sha256"]) and len(row["events"])==k+j and len(row["messages"])==2+2*(k+j),
                 "invalid state evidence")
        need(pair[0]["events"]==pair[1]["events"][:-1] and pair[0]["messages"]==pair[1]["messages"][:-2]
             and pair[0]["state_sha256"]!=pair[1]["state_sha256"]
             and all(e["tool"]=="step" and e["observation"]["ok"] for e in pair[0]["events"]),
             "unmatched clean/divergent histories")
    return selected


def check_e(m,tag,job,proof,meta,source):
    seed=int(tag[2:])
    fields(proof,arm="E",seed=seed,status="completed",manifest_sha256=PINS[TRAIN],
           entry_sha256=source["experiments/recovery_ace/training.py"])
    hashes=proof["files_sha256"]
    epath=DATA+"/"+tag+"/"
    required={"model/adapter_config.json","model/adapter_model.safetensors","input_manifest.json","run_result.json"}
    need(required<=set(hashes) and hashes["model/adapter_config.json"]==CONFIG,"incomplete E training")
    for path,digest in hashes.items():
        need((path in required or re.fullmatch(r"model/[\w.-]+",path)) and valid_sha(digest),"bad E filename")
        m.read(epath+path,digest,binary=True)
    im=m.json(epath+"input_manifest.json")
    run=m.json(epath+"run_result.json")
    fields(im,examples=5772,input_tokens=9674986,supervised_tokens=788534,max_length=3456,token_cache_sha256=PINS[E_DATA])
    fields(im["config"],adapter=model_dir("I"),data=E_DATA,model=BASE,output=epath[:-1],seed=seed,epochs=1.,
           pretokenized=True,batch_size=2,accumulation=8,learning_rate=.0001,program=False,
           continuation_manifest=TRAIN,max_length=8192,max_steps=-1,limit=0,tokenize_only=False)
    fields(im["continuation"],arm="E",manifest_sha256=PINS[TRAIN],artifact_sha256=PINS[E_DATA],
           expected_supervised_tokens=788534,adapter_weights_sha256=STATIC["I"],adapter_config_sha256=CONFIG,
           tokenizer_files_sha256=meta["tokenizer"]["files_sha256"])
    fields(im,versions={k:VERSIONS[k] for k in ("torch","transformers","peft","accelerate","trl")})
    fields(run,status="completed",gpu_count=1,seed=seed,data_sha256=PINS[E_DATA],
           cuda_visible_devices=str(job["gpus"][0]),microbatches=2886,actual_supervised_tokens=788534,
           actual_input_tokens=9674986,script_sha256=source["experiments/agent_feedback/train_sft.py"])
    need(run["metrics"]["epoch"]==1 and number(run["metrics"]["train_loss"])
         and number(run["seconds"]) and 0<run["seconds"]<=job["gpu_seconds"]+1,"E run record")
    weight=hashes["model/adapter_model.safetensors"]
    need(weight not in STATIC.values(),"E checkpoint reused")
    return weight


# This is a separate acceptance profile, not a fallback for unidentified PIDs.
ORIGINAL_TAGS = (
    "probe", "collector_0", "collector_1", "E_20261003", "E_20261004",
    "A_20261003_part0", "A_20261004_part0", "C_20261003_part0", "C_20261004_part0",
)
REMAINING_TAGS = (
    "E_20261003_part0", "E_20261004_part0", "A_20261003_part1", "A_20261004_part1",
    "C_20261003_part1", "C_20261004_part1", "E_20261003_part1", "E_20261004_part1",
)
ORIGINAL_LAUNCH = DATA+"/launch.json"
RESUME_DIR = DATA+"/resume_01"
RESUME_SCRIPT = RESUME_DIR+"/resume.py"
RESUME_PRIOR = RESUME_DIR+"/prior.json"
RESUME_LAUNCH = RESUME_DIR+"/launch.json"
FIRST_PID = 1029542
RESUME_COMPLETE = RESUME_DIR+"/complete.json"
ORIGINAL_LOG = DATA+"/controller.log"
SECOND_PID = 1034206
# The four immutable launch/transition files were sealed before the remaining
# 8 jobs finished. Reading resume.py as bytes is intentional. Never execute it.
RESUME_DIGESTS = {
    ORIGINAL_LAUNCH:"0627d1186c94a434b769c8f570aed2a86f2e371b69fbfb00ffc659119ebdc08a",
    RESUME_SCRIPT:"db78f6073a4f5bf5c303b14189ba05387272a3746340c8da120e69dbe97a92d2",
    RESUME_PRIOR:"d2d4ec869f3fab00c3c305ffb9e59e68ffcee353e29ae4b78c409366afcdd172",
    RESUME_LAUNCH:"ab7b38c53e4fc68a294bb852e480232d45a710ae4a6dc42caf446ad50fe6ede8",
}
FIXED_TIMES = (1797092639.1061018,1797099712.157489,1797099714.3777654)
TICKS = ("107571068","108278595")
FIXED_PAIRS = 280
FIXED_OLD_HOURS = 6.179068802528911


def resume_registration(m,launch,refs,tags):
    need(set(tags)==set(ORIGINAL_TAGS+REMAINING_TAGS) and len(tags)==17,
         "resumed experiment must contain the exact 9+8 registered jobs")
    need(natural(SECOND_PID) and SECOND_PID>0 and SECOND_PID!=FIRST_PID,
         "missing independently registered continuation identity")
    fields(launch,pid=FIRST_PID)
    need(set(RESUME_DIGESTS)=={ORIGINAL_LAUNCH,RESUME_SCRIPT,RESUME_PRIOR,RESUME_LAUNCH}
         and all(valid_sha(d) for d in RESUME_DIGESTS.values()),"unsealed continuation evidence")
    need(m.pins[ORIGINAL_LAUNCH]==RESUME_DIGESTS[ORIGINAL_LAUNCH],"original launch changed")
    m.read(RESUME_SCRIPT,RESUME_DIGESTS[RESUME_SCRIPT],binary=True)
    prior=m.json(RESUME_PRIOR,RESUME_DIGESTS[RESUME_PRIOR])
    second=m.json(RESUME_LAUNCH,RESUME_DIGESTS[RESUME_LAUNCH])
    complete=m.json(RESUME_COMPLETE)
    fields(launch,start_ticks=TICKS[0])
    fields(prior,schema="ace_idle_transition_review_v1",old_pid=FIRST_PID,
           old_launch_sha256=m.pins[ORIGINAL_LAUNCH],old_tags=list(ORIGINAL_TAGS),
           new_tags=list(REMAINING_TAGS),prior_resume_rows_replayed=4*FIXED_PAIRS,
           prior_scores_inspected=False)
    fields(second,pid=SECOND_PID,start_ticks=TICKS[1],original_pid=FIRST_PID,
           command=[PYTHON,"-B","-u",RESUME_SCRIPT,"run"],binding=m.pins[BIND],
           prior_sha256=m.pins[RESUME_PRIOR],script_sha256=m.pins[RESUME_SCRIPT],
           original_launch_sha256=m.pins[ORIGINAL_LAUNCH],remaining_tags=list(REMAINING_TAGS))
    fields(complete,status="completed",supervisor_pid=SECOND_PID,
           launch_sha256=m.pins[RESUME_LAUNCH],prior_sha256=m.pins[RESUME_PRIOR],
           final_sha256=m.pins[FINAL],new_tags=list(REMAINING_TAGS))
    times=(launch["launched_at"],prior["created_at"],second["launched_at"])
    need(times==FIXED_TIMES and number(complete["at"]) and int(TICKS[0])<int(TICKS[1]),
         "unexpected original/resume times")
    frozen=prior["prior_files_sha256"]
    required={ORIGINAL_LAUNCH,BIND,ORIGINAL_LOG,BUNDLE,COHORT,BLIND,STATES,LEDGER,RESUME_SCRIPT}
    required.update(job_file(t) for t in ORIGINAL_TAGS)
    required.update(evidence(t) for t in ORIGINAL_TAGS)
    required.update(prediction(t) for t in ORIGINAL_TAGS if t not in ("E_20261003","E_20261004"))
    need(set(frozen)==required and len(frozen)==34 and all(valid_sha(d) for d in frozen.values()),
         "unexpected pre-resume evidence inventory")
    # The prior record is independently pinned. Re-hashing its fixed contents
    # detects a replaced job even when both the job and final have been resealed.
    for key,digest in frozen.items():
        if key in refs:
            need(refs[key]==digest,"earlier evidence changed in the final manifest")
        m.read(key,digest,binary=True)
    fields(prior["budget"],project_hours=PREVIOUS+FIXED_OLD_HOURS,
           round_hours=FIXED_OLD_HOURS,remaining_seconds=64800.-FIXED_OLD_HOURS*3600,
           active_workers=0)
    return dict(original_pid=FIRST_PID,resumed_pid=SECOND_PID,
                old_tags=list(ORIGINAL_TAGS),new_tags=list(REMAINING_TAGS),
                original_launch=times[0],registration=times[1],resume_launch=times[2],
                completed_at=complete["at"],prechecked_files=len(frozen))


def verify_transition(jobs,transition):
    first_times=[(jobs[t]["started_at"],jobs[t]["finished_at"]) for t in ORIGINAL_TAGS]
    second_times=[(jobs[t]["started_at"],jobs[t]["finished_at"]) for t in REMAINING_TAGS]
    first_start=min(a for a,_ in first_times)
    first_end=max(b for _,b in first_times)
    next_start=min(a for a,_ in second_times)
    next_end=max(b for _,b in second_times)
    need(transition["original_launch"]<=first_start<first_end
         and first_end<=transition["registration"]<=transition["resume_launch"]
         and transition["resume_launch"]<=next_start<next_end<=transition["completed_at"],
         "original/registered continuation job chronology mismatch")
    # The registered continuation calls the existing four-GPU wave twice.
    launched=[jobs[t] for t in REMAINING_TAGS]
    need([j["gpus"] for j in launched]==[[0],[1],[2],[3]]*2
         and [j["started_at"] for j in launched]==sorted(j["started_at"] for j in launched)
         and max(j["finished_at"] for j in launched[:4])<=min(j["started_at"] for j in launched[4:]),
         "continuation order or four-GPU wave assignment mismatch")
    transition.update(original_first_start=first_start,original_last_finish=first_end,
                      resumed_first_start=next_start,resumed_last_finish=next_end,
                      old_gpu_seconds=math.fsum(b-a for a,b in first_times),
                      resumed_gpu_seconds=math.fsum(b-a for a,b in second_times))
    same(transition["old_gpu_seconds"],3600.*FIXED_OLD_HOURS,"previously sealed elapsed time")


def job_checks(m,tags,refs,binding,launch,final):
    transition=resume_registration(m,launch,refs,tags)
    files={job_file(t) for t in tags}
    actual={JOBS+"/"+p.name for p in m.path(JOBS).glob(RUN+"_*.json")}
    need(actual==files,"missing or extra experiment jobs")
    jobs={}
    spans=defaultdict(list)
    for tag in tags:
        name=job_file(tag)
        record=m.json(name,refs[name])
        fields(record,name=RUN+"_"+tag,user="yxsong",binding=m.pins[BIND],status="completed",returncode=0,
               output_sha256=refs[evidence(tag)],
               supervisor_pid=FIRST_PID if tag in ORIGINAL_TAGS else SECOND_PID)
        gpu=record["gpus"]
        need(type(gpu) is list and len(gpu)==1 and natural(gpu[0]) and gpu[0]<4,"job GPU")
        a,b=record["started_at"],record["finished_at"]
        need(number(a) and number(b) and binding["at"]<=a<b and natural(record["child_pid"])
             and record["child_pid"]>0,"job time or worker")
        fields(record,gpu_seconds=float(b-a),heartbeat_at=float(b))
        jobs[tag]=record
        spans[gpu[0]].append((a,b))
    for gpu_jobs in spans.values():
        ordered=sorted(gpu_jobs)
        need(all(x[1]<=y[0] for x,y in zip(ordered,ordered[1:])),"overlapping allocations")
    first=["collector_0","collector_1",*[f"E_{s}" for s in SEEDS]]
    need(jobs["probe"]["finished_at"]<=min(jobs[t]["started_at"] for t in first)
         and max(jobs[t]["finished_at"] for t in first)<=min(jobs[t]["started_at"] for t in tags if "_part" in t),
         "out-of-order jobs")
    verify_transition(jobs,transition)
    seconds=math.fsum(r["finished_at"]-r["started_at"] for r in jobs.values())
    previous=binding["ledger"]["project_hours"]
    same(seconds,transition["old_gpu_seconds"]+transition["resumed_gpu_seconds"],"cross-stage costs")
    need(0<seconds<=18*3600 and previous+seconds/3600<=72,"GPU budget exceeded")
    fields(final["budget"],project_hours=previous+seconds/3600,round_hours=seconds/3600,active_workers=0,
           remaining_seconds=min(18*3600-seconds,(72-previous)*3600-seconds))
    return jobs,seconds,transition


def runtime_checks(m,spec,tag,job,runtime,assets,weights,source,states,blind):
    arm,path,start,end=spec
    resume=path==STATES
    adapter=model_dir(arm)
    expected={**assets,adapter+"/adapter_config.json":CONFIG,adapter+"/adapter_model.safetensors":weights[arm]}
    if arm.startswith("E_"):
        expected[evidence(arm)]=m.pins[evidence(arm)]
    fields(runtime,schema="ace_inference_v1",status="completed",arm=arm,start=start,stop=end,
           selected_rows=end-start,source_rows=len(states) if resume else 8 if path==PROBE else N,
           mode="resume" if resume else "collect",evidence_kind="real_model",versions=VERSIONS,
           input_sha256=m.pins[path],adapter_sha256=weights[arm],gpu=job["gpus"][0],
           batch_size=1 if resume else 8,max_context=8192,max_generated=2048,max_calls=24,
           per_turn=192,seed=20261003,do_sample=False,training=False,gold_opened=False,
           worker_sha256=source["experiments/recovery_ace/infer.py"],assets_sha256=expected)
    if resume:
        raw=json.dumps(blind["initial_prompt_ids_sha256"],sort_keys=True,ensure_ascii=False,separators=(",",":"))
        fields(runtime,cohort_sha256=m.pins[BLIND],initial_prompt_inventory_sha256=h(raw.encode()))
    need(valid_sha(runtime["predictions_sha256"]) and number(runtime["seconds"])
         and 0<runtime["seconds"]<=job["gpu_seconds"]+1,"runtime duration or digest")
    rows=m.lines(prediction(tag),runtime["predictions_sha256"])
    need(len(rows)==end-start,"truncated prediction file")
    costs=("calls",*COSTS) if resume else ("calls",*COSTS[1:])
    totals={key:sum(r[key] for r in rows) for key in costs}
    same(runtime["totals"],dict(rows=len(rows),**totals),"prediction costs")
    return rows


def check_eligibility(gold,questions,collection,ledger):
    """Recheck score and syntactic prefix facts; execution validity is external."""
    need([r["id"] for r in gold]==[r["id"] for r in questions],"reference ordering")
    for ref,question,row,entry in zip(gold,questions,collection,ledger,strict=True):
        need(set(ref)=={"id","question","answer","program"} and ref["question"]==question["question"],
             "reference row schema")
        a=entry["construction"]
        failed=not score(ref["answer"],row["prediction"])
        fields(a,free_run_failed=failed)
        need((entry["reason"]=="free_run_answer_correct")== (not failed),"I eligibility contradiction")
        if a["status"]!="accepted":
            continue
        calls=[("step",{k:node[k] for k in ("function","inputs","dependencies")}) for node in ref["program"]]
        calls.append(("finish",{"answer_handle":len(calls)-1}))
        k=0
        for (tool,args),event in zip(calls,row["events"]):
            if not event["observation"]["ok"] or event["tool"]!=tool or event["arguments"]!=args:
                break
            k+=1
        need(1<=k<min(len(calls),len(row["events"])) and len(calls)+1<=24,"inadmissible handoff")
        divergence=row["events"][k]
        obs=divergence["observation"]
        fields(a,shared_prefix_calls=k,divergence_call_index=k,divergence_executable=obs["ok"],
               divergence_tool=divergence["tool"],source_rollout_calls=len(row["events"]),
               clean_calls=len(calls),recovery_calls=len(calls)+1,
               supervised_reference_calls=len(calls)-k)


def recount(answers,selected,values,private):
    need([r["id"] for r in private]==selected,"private outcome order")
    accumulated={arm:{c:Counter() for c in CONDITIONS} for arm in ARMS}
    observations=[]
    for qid,record in zip(selected,private,strict=True):
        scored={a:{} for a in ARMS}
        for arm in ARMS:
            for condition in CONDITIONS:
                pred,cost,reuse=values[(qid,arm,condition)]
                correct=score(answers[qid],pred)
                scored[arm][condition]=correct
                aggregate=accumulated[arm][condition]
                aggregate.update(cost)
                aggregate.update(rows=1,finished=int(pred is not None),correct=correct)
                if reuse is not None:
                    aggregate.update(executable_D=1,correct_reuse=int(correct and reuse))
        same(record,{"id":qid,"correct":scored},"independent official scoring")
        observations.append(scored)
    arms={a:{c:dict(v) for c,v in cells.items()} for a,cells in accumulated.items()}
    contrasts={key:comparison(observations,key) for key in CONTRASTS}
    return arms,contrasts,decision(contrasts["C-E"][DIRTY])


def verify(path,expected_final=None):
    m=Mirror(path)
    # Establish *complete* producer termination and an exact closed set of
    # evidence paths before reading any private labels or outcome counters.
    final=m.json(FINAL,expected_final)
    fields(final,status="complete",all_six_replayed=True,primary="C-E.divergent",
           resamples=SAMPLES,seed=RNG,unit="question")
    n=final["questions"]
    plan=layout(n)
    fields(final,continuations=12*n,questions=FIXED_PAIRS)
    train_tags=[f"E_{s}" for s in SEEDS]
    tags=[*train_tags,*plan]
    refs=final["source_hashes"]
    main_files=[BIND,COHORT,STATES,BLIND,LEDGER,PRIVATE]
    required=set(main_files)|{job_file(t) for t in tags}|{evidence(t) for t in tags}
    need(set(refs)==required and all(valid_sha(x) for x in refs.values()),"terminal bindings incomplete")
    need(set(final["arms"])==set(ARMS) and set(final["contrasts"])==set(CONTRASTS)
         and final["decision"] in {"C_over_E_on_D","E_over_C_on_D","inconclusive_not_equivalence"},
         "missing final comparisons")
    outputs={prediction(t) for t in plan}|{evidence(t) for t in plan}
    need({DATA+"/outputs/"+p.name for p in m.path(DATA+"/outputs").iterdir()}==outputs,
         "output segment inventory differs")
    bundle=m.json(BUNDLE)
    design=m.json(PROTOCOL)
    pool=m.json(POOL)
    meta=m.json(TRAIN)
    m.read(E_DATA,binary=True)
    source=bundle["inputs_sha256"]
    fields(bundle,version=VERSION)
    need(len(bundle["prior_jobs"])==104 and source["external/kqa_pro_baselines/evaluate.py"]==OFFICIAL,
         "prior job inventory or scoring release")
    need(all(source[k]==PINS[k] for k in (PROTOCOL,POOL,TRAIN)),"bundle references")
    fields(design,version=VERSION,arms=list(ARMS),candidate_size=N,seed=RNG,E_sha256=PINS[E_DATA])
    fields(pool,version=VERSION,protocol_sha256=PINS[PROTOCOL],sample_size=N,questions_sha256=PINS[QUESTIONS],
           gold_sha256=PINS[GOLD],historical_overlap=0,subset_scoring_permitted=False)
    fields(meta,arm="E",status="ready",seeds=list(SEEDS))
    fields(meta["E"],sha256=PINS[E_DATA],records=5772,input_tokens=9674986,supervised_tokens=788534)
    base={p:v for p,v in meta["training_model_pins_sha256"].items() if p.startswith(BASE+"/")}
    need(len(base)==9,"base model manifest")
    base[KB]=source[KB]
    runtime=m.json(BIND,refs[BIND])
    fields(runtime,bundle=PINS[BUNDLE],dev_sha256=PINS[PROBE])
    fields(runtime["runtime"],python_executable=PYTHON,user="yxsong",python_hash_seed="20261003",versions=VERSIONS)
    fields(runtime["ledger"],project_hours=PREVIOUS,round_hours=0.,remaining_seconds=64800.,active_workers=0)
    fields(bundle["local_budget_snapshot"],project_hours=PREVIOUS,round_hours=0.,remaining_seconds=64800.,active_workers=0)
    launch=m.json(DATA+"/launch.json")
    fields(launch,command=[*PREFIX,MODULE+"controller","run"],runtime_sha256=m.pins[BIND])
    need(number(runtime["at"]) and number(launch["launched_at"]) and runtime["at"]<=launch["launched_at"]
         and natural(launch["pid"]) and launch["pid"]>0,"launch identity")
    jobs,seconds,transition=job_checks(m,tags,refs,runtime,launch,final)
    weights=dict(STATIC)
    for tag in train_tags:
        proof=m.json(evidence(tag),refs[evidence(tag)])
        weights[tag]=check_e(m,tag,jobs[tag],proof,meta,source)
        fields(jobs[tag],command=command(tag,None,m,weights))
    need(len(set(weights.values()))==7,"adapter substitution")
    questions=m.lines(QUESTIONS)
    probe=m.lines(PROBE)
    for items,count in ((questions,N),(probe,8)):
        need(len(items)==count and all(set(q)=={"id","question"} and isinstance(q["question"],str)
             and re.fullmatch(r"train:[0-9]+",q["id"]) for q in items),"blind question inventory")
    need(h(json.dumps([int(q["id"][6:]) for q in questions]).encode())==pool["id_sequence_sha256"],
         "candidate ID digest")
    qmap={q["id"]:q for q in questions}
    ledger=m.lines(LEDGER,refs[LEDGER])
    cohort=m.json(COHORT,refs[COHORT])
    states=m.lines(STATES,refs[STATES])
    blind=m.json(BLIND,refs[BLIND])
    selected=cohort_checks(questions,ledger,cohort,states,blind,final)
    collection=[]
    values={}
    for tag,spec in plan.items():
        arm,src,first,stop=spec
        fields(jobs[tag],command=command(tag,spec,m,weights))
        runtime=m.json(evidence(tag),refs[evidence(tag)])
        rows=runtime_checks(m,spec,tag,jobs[tag],runtime,base,weights,source,states,blind)
        if src!=STATES:
            expected=(probe if src==PROBE else questions)[first:stop]
            for q,row in zip(expected,rows,strict=True):
                check_trace(row,arm,q)
            if src==QUESTIONS:
                collection.extend(rows)
        else:
            for initial,row in zip(states[first:stop],rows,strict=True):
                qid=initial["id"]
                reused=check_trace(row,arm,qmap[qid],initial)
                key=(qid,arm,initial["condition"])
                need(key not in values,"duplicate continuation")
                values[key]=(row["prediction"],{k:row[k] for k in COSTS},reused)
    need(len(collection)==N and len(values)==12*n,"incomplete retained rows")
    original={r["id"]:r for r in collection}
    handoffs={r["id"]:r["construction"]["shared_prefix_calls"] for r in ledger if r["eligible"]}
    for state in states:
        orig=original[state["id"]]
        k=state["prefix_calls"]
        need(k==handoffs[state["id"]]+int(state["condition"]==DIRTY)
             and state["events"]==orig["events"][:k] and state["messages"]==orig["messages"][:2+2*k],
             "state is not the recorded I history")
    private=m.lines(PRIVATE,refs[PRIVATE])
    need([row["id"] for row in private]==selected,"private result coverage")
    for record in private:
        need(set(record)=={"id","correct"} and set(record["correct"])==set(ARMS)
             and all(set(c)==set(CONDITIONS) and all(type(x) is int and x in (0,1) for x in c.values())
                     for c in record["correct"].values()),"private result schema")
    need(required<=set(m.pins),"unchecked binding")
    m.finish()
    # The only gold read. No CLI exists to bypass the structural checks.
    m.ready=True
    gold=m.lines(GOLD)
    check_eligibility(gold,questions,collection,ledger)
    answers={r["id"]:r["answer"] for r in gold}
    totals,contrasts,outcome=recount(answers,selected,values,private)
    fields(final,arms=totals,contrasts=contrasts,decision=outcome)
    m.finish()
    return {"schema":"ace_independent_recount_resume_01_v1","status":"verified","version":VERSION,
            "supervision_chain":transition,
            "verified_sha256":m.pins,"reviewer_script_sha256":h(Path(__file__).read_bytes()),
            "question_pool":N,"eligible_pairs":cohort["eligible_pairs"],"selected_pairs":n,
            "retained_continuations":12*n,"arm_totals":totals,"contrasts":contrasts,
            "primary":"C-E.divergent","decision":outcome,"bootstrap_seed":RNG,"bootstrap_draws":SAMPLES,
            "gpu_seconds":seconds,"budget":final["budget"],"jobs":len(jobs),
            "costs_by_job_seconds":{k:v["gpu_seconds"] for k,v in jobs.items()},
            "independent_score_rule":"KQA Pro whether_equal reimplementation, null submission always wrong",
            "controller_replay_attestation":True,"independent_executor_replay":False,
            "retokenized":False,"model_calls":0,"uses_historical_budget_anchor":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--mirror",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--expect-final-sha256")
    args=parser.parse_args()
    try:
        if args.expect_final_sha256:
            need(valid_sha(args.expect_final_sha256),"invalid final digest")
        out=args.out.resolve()
        need(not out.is_relative_to(args.mirror.resolve()) and not out.exists()
             and not args.out.is_symlink(),"write a new report outside the snapshot")
        result=verify(args.mirror,args.expect_final_sha256)
        with os.fdopen(os.open(args.out,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w",encoding="utf-8") as f:
            json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write("\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as err:
        reason=str(err) if isinstance(err,Invalid) else type(err).__name__
        print("Review rejected: "+reason,file=sys.stderr)
        return 1
    print("Complete ACE snapshot independently recounted. Report written.")
    return 0


if __name__=="__main__":
    sys.exit(main())
