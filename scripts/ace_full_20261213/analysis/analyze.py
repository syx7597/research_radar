"""Read-only recount of the complete two-seed E supplement on the old holdout.
Requires Python 3.10+ standard library. Never loads the new same-state pool.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys


N, HALF, SEED, REPS = 2000, 1000, 20261003, 5000
SEEDS = (20261003, 20261004)
OLD_ARMS = tuple(f"{a}_{seed}" for seed in SEEDS for a in "AC")
NEW_ARMS = tuple(f"E_{seed}" for seed in SEEDS)
ARMS = OLD_ARMS + NEW_ARMS
PAIRS = ("C-E", "E-A", "C-A")
COST = ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")
LEVELS = ("unfinished", "finished_wrong", "correct")
OLD = "results/agent_feedback/rebuild_20261130_v2/public_recheck_20261201_v1/"
DATA = "data/agent_feedback/"
QUESTIONS = DATA+"holdout.questions.jsonl"
GOLD = DATA+"holdout.gold.jsonl"
TRAIN = DATA+"train.gold.jsonl"
RECOVERY = DATA+"recovery.recovery.jsonl"
SUMMARY = OLD+"analysis/summary.json"
SCORED = OLD+"analysis/question_results.private.jsonl"
PINS = {
    OLD+"protocol.json":"eb150bbf00f089cf86fb14eea4221b4fe24c0573323eb736aa53816f5c404d94",
    OLD+"generate.complete.json":"8dc1826ef96dd2160c3e58d27cc3ffdb951970c2dd9bdb7c7d91f268377506b3",
    OLD+"analysis/execution_audit.json":"4186bea6b20035848dd64f1ccd36f0126f3ea0484a8c4b958cf7252daf0f39d3",
    SUMMARY:"ae8b4c37cf3fa23d1cb5d3eefb9613ac94539c5548c8ab361e981ea9c641e261",
    SCORED:"77d5cec4d540c998ad1d866625afc5a43b40dda7978e7176b9555f34d09833a2",
    QUESTIONS:"343d6dc2315d0415cd6175b3b08634f3ca8bba1371793df6f7a2784a5d43b9b5",
    GOLD:"05ae200a046a9007ee7b89e151a245c050977b40df8af9d4d176c3145e71b2db",
    TRAIN:"2c1d811e95c17a58000bff0aa601b5fa7e2d6337aab58685aebd86ff50f8896c",
    RECOVERY:"291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88",
}
EXPECTED = dict(zip(OLD_ARMS, (1556,1664,1595,1676)))
SYSTEM = "56d272d64229ca043e8c18302ebc8cf414eb380a1c8f3b617901e1ccc80c9313"


PROTOCOL_SHA="2687c24b9767e27bc11f402b157e8789db636a3e5ffa0b605479bb04979ba4b6"
SCRIPT_SHA="71bb644b96a41bb4d6b778cfd98e77a654068eb01d1a8af4c66cc3e1f6f62e66"
SCRIPT="scripts/ace_full_20261213/run.py"
OUT_PREFIX="data/ace_full_20261213_v1/"
JOB_PREFIX="efull_20261213_v1_"
COMMAND=["/home/yxsong/research_radar/.venv/bin/python","-B","-u",SCRIPT]
WEIGHTS={"E_20261003":"839f3f0e36351177b9967467ae3a772ae640bbeb03c33454f129964ed407a14a",
         "E_20261004":"60ca0ea4d1249a3808d7ec74d7496fdc278009257b6359bee45fa3872f4fc1ca"}
START, PRIOR, MAX_H = 62.631290224851774, 12.152542913357417, 5.65


class Invalid(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(2**21), b""):
            h.update(part)
    return h.hexdigest()


def decode(data):
    def unique(pairs):
        d = dict(pairs)
        check(len(d)==len(pairs), "Repeated JSON property")
        return d
    def bad(_):
        raise Invalid("Nonfinite JSON value")
    return json.loads(data,object_pairs_hook=unique,parse_constant=bad)


def sha_ok(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}",value) is not None


class Tree:
    """Check every registered input upfront, and again before exporting results."""
    def __init__(self, directory):
        self.root=Path(directory).resolve(strict=True)
        self.pins={}
        check(self.root.is_dir(),"Input must be a directory")

    def path(self,name):
        check(type(name) is str and all(s not in ("",".","..") for s in name.split("/"))
              and "\\" not in name and not Path(name).is_absolute(),"Unsafe file name")
        path=self.root
        for part in name.split("/"):
            path=path/part
            check(not path.is_symlink(),"Input alias rejected")
        return path

    def pin(self,name,expected=None):
        path=self.path(name)
        check(path.is_file(),"Missing registered file")
        value=digest(path)
        check((expected is None or value==expected) and self.pins.setdefault(name,value)==value,
              "Source identity mismatch")
        return value

    def obj(self,name):
        check(name in self.pins,"Unbound metadata")
        raw=self.path(name).read_bytes()
        check(hashlib.sha256(raw).hexdigest()==self.pins[name],"Metadata changed")
        return decode(raw)

    def lines(self,name):
        check(name in self.pins,"Unbound data")
        hasher=hashlib.sha256()
        with self.path(name).open("rb") as f:
            for line in f:
                hasher.update(line)
                yield decode(line)
        check(hasher.hexdigest()==self.pins[name],"Input changed while reading")

    def recheck(self):
        for name,expected in list(self.pins.items()):
            self.pin(name,expected)


def layout():
    return {f"{a}_part{i}":(a,i*HALF,HALF) for a in NEW_ARMS for i in (0,1)}


def job_name(tag):
    return "jobs/"+JOB_PREFIX+tag+".json"


def verify_terminal(run):
    """Reject incomplete, mixed or out-of-budget runs before scoring any row."""
    run.pin("complete.json")
    c=run.obj("complete.json")
    check(c.get("status")=="completed" and type(c.get("replay_rows")) is int and c["replay_rows"]==2*N
          and type(c.get("replay_mismatches")) is int and c["replay_mismatches"]==0,
          "Two completed arms and exact replay required")
    check(c["protocol_sha256"]==PROTOCOL_SHA,"Unexpected protocol identity")
    run.pin("protocol.json",PROTOCOL_SHA)
    design=run.obj("protocol.json")
    check(design["version"]=="supplement_E_full_v1" and design["weights"]==WEIGHTS and
          design["source_sha256"]==SCRIPT_SHA and design["answer_sha256_deferred"]==PINS[GOLD] and
          design["cap_hours"]==MAX_H and design["prior_ACE_hours"]==PRIOR and design["prior_project_hours"]==START
          and set(design["runs"])==set(layout()) and set(design["gpu_by_tag"].values())==set(range(4))
          and all(design["inputs_sha256"][k]==PINS[k] for k in (QUESTIONS,OLD+"protocol.json",SUMMARY)),
          "Study or prior-model identity changed")
    expected={"predictions/"+tag+ext for tag in layout() for ext in (".jsonl",".runtime.json")}
    jobs={job_name(t) for t in layout()}
    refs=c["outputs_sha256"]
    check(type(refs) is dict and all(sha_ok(x) for x in refs.values()) and
          set(refs)==expected|jobs|{"score.json","launch.json","replayed.json"},"Invalid terminal inventory")
    for folder,registered in [("jobs",jobs),("predictions",expected)]:
        check({p.relative_to(run.root).as_posix() for p in run.path(folder).iterdir()}==registered,
              "Missing or extra run artifacts")
    for name,sha in refs.items():
        if name not in expected and name!="score.json":
            run.pin(name,sha)
    audit=run.obj("replayed.json")
    start=run.obj("launch.json")
    check(start["protocol_sha256"]==PROTOCOL_SHA and start["command"]==COMMAND+["run"]
          and type(start["pid"]) is int and start["pid"]>0 and design["at"]<=start["initiated"]<=audit["at"]
          and audit["rows"]==2*N and audit["mismatches"]==0 and audit["gold_opened"] is False,
          "Invalid launch or replay evidence")
    seconds={}
    for tag,(arm,offset,length) in layout().items():
        job=run.obj(job_name(tag))
        prefix="predictions/"+tag
        a,b=job["started_at"],job["finished_at"]
        check(job["status"]=="completed" and job["name"]==JOB_PREFIX+tag and job["returncode"]==0
              and job["supervisor_pid"]==start["pid"] and job["protocol_sha256"]==PROTOCOL_SHA
              and job["command"]==COMMAND+["child",tag] and job["user"]=="yxsong"
              and job["gpus"]==[design["gpu_by_tag"][tag]] and job["child_pid"]>0
              and start["initiated"]<=a<b<=audit["at"] and job["heartbeat_at"]==b
              and job["gpu_seconds"]==b-a and job["predictions_sha256"]==refs[prefix+".jsonl"] and
              job["runtime_sha256"]==refs[prefix+".runtime.json"],"Unverified or failed job")
        seconds[tag]=b-a
        run.pin(prefix+".runtime.json",refs[prefix+".runtime.json"])
        runtime=metadata(run,"predictions/",tag,arm,offset,length)
        check(runtime["config"]==design["runs"][tag] and runtime["seconds"]<=b-a+1,"Runtime or slice mismatch")
    h=math.fsum(seconds.values())/3600
    budget=c["budget"]
    remaining=min(MAX_H-h,18-PRIOR-h,72-START-h)
    check(remaining>=0 and budget["active"]==0 and
          math.isclose(budget["extra_hours"],h,abs_tol=1e-8) and
          math.isclose(budget["combined_hours"],PRIOR+h,abs_tol=1e-8) and
          math.isclose(budget["project_hours"],START+h,abs_tol=1e-6) and
          math.isclose(budget["seconds_left"],3600*remaining,abs_tol=.005),"GPU budget mismatch")
    for name in expected|{"score.json"}:
        run.pin(name,refs[name])
    receipt=run.obj("score.json")
    check(receipt["answers_opened_after_replay"] is True and receipt["questions_per_model"]==N and
          set(receipt["correct"])==set(NEW_ARMS) and
          all(type(n) is int and 0<=n<=N for n in receipt["correct"].values()),"Invalid score receipt")
    return receipt


def bind_old(old):
    for name,h in PINS.items():
        if name not in (TRAIN,RECOVERY,GOLD):
            old.pin(name,h)
    meta=old.obj(SUMMARY)
    generated=old.obj(OLD+"generate.complete.json")
    audit=old.obj(OLD+"analysis/execution_audit.json")
    check(meta["questions"]==N and meta["protocol_sha256"]==PINS[OLD+"protocol.json"] and
          meta["execution_audit_sha256"]==PINS[OLD+"analysis/execution_audit.json"] and
          audit["audit_passed"] is True and audit["mismatch_count"]==0 and
          generated["status"]=="completed" and generated["gold_opened"] is False,"Old execution incomplete")
    for arm in OLD_ARMS:
        for ext in (".jsonl",".runtime.json"):
            name=OLD+"predictions/"+arm+ext
            h=meta["original_outputs_sha256"][name]
            check(h==generated["outputs_sha256"][name],"Old evidence mismatch")
            old.pin(name,h)
    return meta


def score(answer,prediction):
    """Match the release comparator, including its signed floating test and date/year cases."""
    if prediction is None:
        return 0
    def normalize(v):
        s=str(v)
        try:
            token,*unit=s.split()
            x=float(token)
            if x-int(x)<1e-5:
                x=int(x)
            return " ".join([str(x),*unit])
        except (OverflowError,ValueError):
            return s
    def as_date(s):
        parts=s.split("-")
        return date(*map(int,parts)) if len(parts)==3 else int(s)
    x,y=normalize(answer),normalize(prediction)
    if x==y:
        return 1
    try:
        a,b=as_date(x),as_date(y)
    except (OverflowError,ValueError):
        return 0
    if isinstance(a,date) and isinstance(b,date):
        return int(a==b)
    return int(getattr(a,"year",a)==getattr(b,"year",b))


def metadata(tree,prefix,tag,arm,start,length):
    rt=tree.obj(prefix+tag+".runtime.json")
    cfg=rt["config"]
    expected={"command":"generate","batch_size":8,"offset":start,"limit":length if arm in NEW_ARMS else 0,
              "seed":SEED,"max_context":8192,"max_generated":2048,"program":False,
              "questions":QUESTIONS,"model":"models/qwen2.5-3b-instruct","kb":"datasets/kqa_pro/kb.json"}
    if arm in NEW_ARMS:
        expected["adapter"]="data/ace_20261212_v1/"+arm+"/model"
    else:
        role=arm[0]+str(SEEDS.index(int(arm[2:]))+1)
        expected["adapter"]="results/agent_feedback/rebuild_20261130_v2/"+role+"/model"
    check(all(type(cfg[k]) is type(v) and cfg[k]==v for k,v in expected.items())
          and Path(cfg["output"]).parts[-2:]==("predictions",tag+".jsonl"),
          "Slice, checkpoint, batch or generation parameters differ")
    check(rt["status"]=="completed" and rt["source_questions"]==N and rt["selected_questions"]==length
          and number(rt["seconds"]) and rt["seconds"]>0,"Invalid runtime receipt")
    return rt


def trace(row,q):
    check(row["id"]==q["id"],"Prediction order differs from the frozen holdout")
    events,msgs=row["events"],row["messages"]
    pred=row["prediction"]
    done=pred is not None
    check(not done or type(pred) is str,"Invalid prediction type")
    check(all(type(row[k]) is int and row[k]>=0 for k in COST)
          and len(events)==row["calls"]<=24 and len(msgs)==2+2*len(events)
          and row["generated_tokens"]<=min(2048,192*row["calls"])
          and row["input_tokens"]+row["generated_tokens"]==row["total_tokens"]<=8192*row["calls"],
          "Invalid trace or token counters")
    check(msgs[0]["role"]=="system" and hashlib.sha256(msgs[0]["content"].encode()).hexdigest()==SYSTEM
          and msgs[1]=={"role":"user","content":q["question"]},"Prompt mismatch")
    reason=row["stop_reason"]
    check(reason in ("finished","call_budget","context_budget","generation_budget") and
          done==(reason=="finished") and (reason!="call_budget" or row["calls"]==24) and
          (reason!="generation_budget" or row["generated_tokens"]==2048),"Invalid termination")
    selected=None
    for i,e in enumerate(events):
        a,t=msgs[2+2*i:4+2*i]
        obs=e["observation"]
        check(a["role"]=="assistant" and t["role"]=="tool" and decode(t["content"])==obs
              and type(obs["ok"]) is bool,"Event and tool observations differ")
        if e["tool"]=="finish" and obs["ok"]:
            check(done and i==len(events)-1 and obs["answer"]==pred,"Invalid terminal value")
            selected=e["arguments"]["answer_handle"]
    check(done==(selected is not None) and selected==row["selected_handle"] and
          row["invalid_calls"]==sum(not e["observation"]["ok"] for e in events),"Answer or error count mismatch")
    return {"prediction":pred,"stop_reason":reason,**{k:row[k] for k in COST}}


def load_segment(tree,prefix,tag,arm,start,length,qs):
    rt=metadata(tree,prefix,tag,arm,start,length)
    rows=[trace(r,q) for r,q in zip(tree.lines(prefix+tag+".jsonl"),qs[start:start+length],strict=True)]
    totals={k:sum(r[k] for r in rows) for k in COST}
    check(rt["totals"]==dict(totals,questions=length),"Runtime totals differ")
    return rows


def coverage(train,pairs,gold):
    def shape(program):
        sig=[]
        for i,call in enumerate(program):
            deps=call["dependencies"]
            check(type(deps) is list and all(type(k) is int and 0<=k<i for k in deps),"Invalid skeleton")
            sig.append((call["function"],tuple(deps)))
        check(sig,"Empty program")
        return tuple(sig)
    training={r["id"]:shape(r["program"]) for r in train}
    paired={r["id"] for r in pairs if r["id"]==r["pair_id"] and r["source"]=="real_failure_recovery"}
    check(len(training)==5000 and len(paired)==418 and paired<=training.keys() and
          training.keys().isdisjoint(g["id"] for g in gold),"Training or holdout scope changed")
    known={training[q] for q in paired}
    keys=[shape(g["program"]) for g in gold]
    labels=["seen" if k in known else "unseen" for k in keys]
    check(len(known)==159 and len(set(keys))==273 and Counter(labels)=={"seen":1580,"unseen":420},
          "Pair-program skeleton inventory changed")
    return labels


def inputs(old,run):
    receipt=verify_terminal(run)
    meta=bind_old(old)
    qs=list(old.lines(QUESTIONS))
    check(len(qs)==N and len({r["id"] for r in qs})==N and
          all(set(r)=={"id","question"} for r in qs),"Question inventory changed")
    traces={a:[] for a in ARMS}
    for tag,(arm,start,length) in layout().items():
        traces[arm].extend(load_segment(run,"predictions/",tag,arm,start,length,qs))
    for arm in OLD_ARMS:
        traces[arm]=load_segment(old,OLD+"predictions/",arm,arm,0,N,qs)
    check(all(len(v)==N for v in traces.values()),"Not all six arms complete")
    # Only the already assessed 2,000-question holdout, after full E and A/C verification.
    for p in (GOLD,TRAIN,RECOVERY):
        old.pin(p,PINS[p])
    gold=list(old.lines(GOLD))
    check([q["id"] for q in qs]==[r["id"] for r in gold] and
          all(q["question"]==g["question"] for q,g in zip(qs,gold,strict=True)),"Gold inventory changed")
    labels=coverage(old.lines(TRAIN),old.lines(RECOVERY),gold)
    scored=list(old.lines(SCORED))
    check([q["id"] for q in qs]==[x["id"] for x in scored],"Historical score inventory changed")
    for arm in ARMS:
        for row,ref,prior in zip(traces[arm],gold,scored,strict=True):
            correct=score(ref["answer"],row.pop("prediction"))
            if arm in OLD_ARMS:
                check(correct==prior["correct"][arm],"Independent score differs from historical score")
            row["state"]="correct" if correct else "finished_wrong" if row["stop_reason"]=="finished" else "unfinished"
        expected=EXPECTED[arm] if arm in OLD_ARMS else receipt["correct"][arm]
        check(sum(x["state"]=="correct" for x in traces[arm])==expected,"Independent totals do not match")
    return traces,labels,meta


def quantile(ordered,p):
    x=(len(ordered)-1)*p
    i,j=math.floor(x),math.ceil(x)
    return ordered[i]+(x-i)*(ordered[j]-ordered[i])


def bootstrap_pp(gaps,*,joint=True,reps=None,rng=None):
    """Empirical paired percentile bootstrap with exactly the frozen category order."""
    vals=(-1,-.5,0,.5,1) if joint else (-1,0,1)
    freq=Counter(gaps)
    check(gaps and all(x in vals for x in freq),"Invalid paired outcomes")
    if rng is None:
        rng=random.Random(SEED)
    weights=[freq[v] for v in vals]
    n=len(gaps)
    samples=sorted(100*sum(rng.choices(vals,weights=weights,k=n))/n for _ in range(REPS if reps is None else reps))
    return [quantile(samples,.025),quantile(samples,.975)]


def metrics(rows):
    n=len(rows)
    correct=sum(r["state"]=="correct" for r in rows)
    finished=sum(r["state"]!="unfinished" for r in rows)
    totals={k:sum(r[k] for r in rows) for k in COST}
    return {"questions":n,"correct":correct,"accuracy":correct/n,"finished":finished,"finish_rate":finished/n,
            "failed_to_finish":n-finished,"totals":totals,"means":{k:v/n for k,v in totals.items()},
            "stop_reasons":dict(Counter(r["stop_reason"] for r in rows))}


def compare_seed(baseline,candidate,*,with_ci=True):
    n=len(baseline)
    check(n and n==len(candidate),"Unpaired arm")
    matrix={s:dict.fromkeys(LEVELS,0) for s in LEVELS}
    diffs=[]
    for b,c in zip(baseline,candidate,strict=True):
        old,new=b["state"],c["state"]
        matrix[old][new]+=1
        diffs.append(int(new=="correct")-int(old=="correct"))
    gain=diffs.count(1)
    loss=diffs.count(-1)
    def net(src):
        return matrix[src]["correct"]-matrix["correct"][src]
    check(sum(diffs)==net("unfinished")+net("finished_wrong"),"Transition decomposition failed")
    change={"questions":n,"corrected":gain,"regressed":loss,"both_correct":matrix["correct"]["correct"],
            "both_wrong":n-gain-loss-matrix["correct"]["correct"],"net_corrected":gain-loss,
            "delta_pp":100*(gain-loss)/n,"completion_boundary_net":net("unfinished"),
            "both_finished_net":net("finished_wrong"),"row_baseline_to_column_candidate":matrix}
    if with_ci:
        change["ci95_pp"]=bootstrap_pp(diffs,joint=False)
    return change,diffs


def contrast(traces,pair,*,per_seed_ci=True,rng=None):
    high,low=pair.split("-")
    seeds={}
    by_seed=[]
    for s in SEEDS:
        e,d=compare_seed(traces[f"{low}_{s}"],traces[f"{high}_{s}"],with_ci=per_seed_ci)
        seeds[str(s)]=e
        by_seed.append(d)
    diffs=[(x+y)/2 for x,y in zip(*by_seed,strict=True)]
    average={k:sum(entry[k] for entry in seeds.values())/2 for k in
             ("corrected","regressed","net_corrected","completion_boundary_net","both_finished_net")}
    check(average["net_corrected"]==sum(diffs),"Incorrect joint net")
    return {"candidate":high,"baseline":low,"questions":len(diffs),
            "delta_pp":100*sum(diffs)/len(diffs),"ci95_pp":bootstrap_pp(diffs,rng=rng),
            "per_seed":seeds,"mean_net_counts":average}


def analyze(traces,labels,meta):
    check(set(traces)==set(ARMS) and len(labels)==N and all(len(t)==N for t in traces.values()),
          "Incomplete matched comparison")
    stats={a:metrics(traces[a]) for a in ARMS}
    check(all(meta["arms"][a]==stats[a] for a in OLD_ARMS),"Old accuracy, completion or cost changed")
    joint={pair:contrast(traces,pair) for pair in PAIRS}
    ca=joint["C-A"]
    check(ca["delta_pp"]==meta["primary"]["accuracy_delta_pp"]==4.725 and
          ca["ci95_pp"]==meta["primary"]["accuracy_delta_pp_ci"]==[3.474375,5.975],
          "Rebuilt C-A anchor did not reproduce")
    for s,changes in ca["per_seed"].items():
        original=meta["paired_comparisons"]["C_vs_A_"+s]
        check(all(changes[k]==v for k,v in original["paired_outcomes"].items())
              and original["statistical_evidence"]["accuracy_delta_pp_ci"]==changes["ci95_pp"],
              "Historical single-seed change or interval mismatch")
    check(math.isclose(joint["C-E"]["delta_pp"]+joint["E-A"]["delta_pp"],ca["delta_pp"],abs_tol=1e-10),
          "Contrast identity failed")
    sub={}
    # Within each contrast the two strata use successive independent draws, as in generalization.py.
    streams={p:random.Random(SEED) for p in PAIRS}
    for group in ("seen","unseen"):
        chosen={a:[x for x,label in zip(v,labels,strict=True) if label==group] for a,v in traces.items()}
        sub[group]={"questions":len(next(iter(chosen.values()))),"arms":{a:metrics(v) for a,v in chosen.items()},
                    "contrasts":{p:contrast(chosen,p,per_seed_ci=False,rng=streams[p]) for p in PAIRS}}
    for a in ARMS:
        check(sum(t["arms"][a]["correct"] for t in sub.values())==stats[a]["correct"],"Strata mismatch")
    return {"study":"E_on_previously_evaluated_project_holdout","questions":N,
            "evidence_scope":"supplementary; same questions as reconstructed A/C; no new-pool results",
            "independent_scoring":True,"independent_executor_replay":False,"producer_reported_replay_rows":2*N,
            "bootstrap":{"replicates":REPS,"seed":SEED,"unit":"question with both seeds",
                         "interval":"paired percentile 95%, linear interpolation; pointwise and unadjusted"},
            "arms":stats,"contrasts":joint,"exploratory_paired_skeleton":sub,
            "limits":["previously used holdout, not a new test","single shared I and fixed continuation seeds",
                      "transitions are descriptive, not causal","no independent GPU or tokenizer replay"]}


def interval_text(r):
    lo,hi=r["ci95_pp"]
    return f'{r["delta_pp"]:+.3f} [{lo:.3f}, {hi:.3f}]'


def markdown(result):
    lines=["# 完整问答补充评价","",
           "在 12 月 1 日已评价的项目留出 2,000 题上补测 E 两个续训种子。A 为普通组，C 为实际偏离组，E 为重复上一步的冗余调用组。所有未完成题计错。该项为补充分析，与新增候选池的同状态主要评价分开报告。","",
           "## 整体正确率和成本","",
           "| 模型组 | 两种子正确数 | 平均准确率 | 平均完成率 | 每题调用 | 每题无效调用 | 每题输入 token | 每题生成 token | 每题总 token |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in "ACE":
        x,y=[result["arms"][f"{a}_{s}"] for s in SEEDS]
        cols=" | ".join(f'{(x["means"][k]+y["means"][k])/2:,.2f}' for k in COST)
        lines.append(f'| {a} | {x["correct"]} / {y["correct"]} | {(x["accuracy"]+y["accuracy"])*50:.3f}% | '
                     f'{(x["finish_rate"]+y["finish_rate"])*50:.3f}% | {cols} |')
    lines+=["","## 题级配对结果","",
            "| 比较 | 种子 20261003 | 种子 20261004 | 两种子平均 | 平均净增题 | 未完成与正确间净增 | 双方完成时净增 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name,item in result["contrasts"].items():
        a,b=[interval_text(x) for x in item["per_seed"].values()]
        mean=item["mean_net_counts"]
        lines.append(f'| {name} | {a} | {b} | {interval_text(item)} | {mean["net_corrected"]:+.1f} | '
                     f'{mean["completion_boundary_net"]:+.1f} | {mean["both_finished_net"]:+.1f} |')
    lines+=["","差值按前项减后项计算，单位为百分点，方括号为 95% 配对区间。每题先平均两个种子的正确性差，再按题进行 5,000 次重采样，随机种子为 20261003。区间仅对应当前检查点下的题目抽样。状态转移是计数分解，不作因果解释。","",
            "## 探索性骨架分层","",
            "| 相对 418 个配对程序 | 题数 | C−E | E−A | C−A |","|---|---:|---:|---:|---:|"]
    for k,level in [("seen","已见"),("unseen","未见")]:
        cell=result["exploratory_paired_skeleton"][k]
        lines.append(f'| {level} | {cell["questions"]} | '+" | ".join(interval_text(cell["contrasts"][p]) for p in PAIRS)+" |")
    lines+=["","骨架由参考程序的函数名和有序依赖索引确定，不含字面参数。分层为事后探索，区间未作多重比较校正。重复调用只代表一种冗余历史。准确率不能单独证实语义识错，也不能据相近结果推断等效。","",
            "本次独立复算核对了冻结输入身份、六组完整记录、运行计数、逐题计分和区间。工具执行重放依赖生成端记录。本地未重新运行知识库、模型或分词器。"]
    return "\n".join(lines)+"\n"


def export(result,out):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (out/"REPORT.md").open("x",encoding="utf-8") as f:
        f.write(markdown(result))
    with (out/"metrics.csv").open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        cols=("questions","correct","accuracy","finished","finish_rate","failed_to_finish")
        w.writerow(["arm",*cols,*COST,*("mean_"+k for k in COST)])
        for arm,v in result["arms"].items():
            w.writerow([arm,*(v[k] for k in cols),*(v["totals"][k] for k in COST),*(v["means"][k] for k in COST)])
    with (out/"transitions.csv").open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["contrast","seed","baseline_state","candidate_state","questions"])
        for name,c in result["contrasts"].items():
            for seed,changes in c["per_seed"].items():
                for old,cols in changes["row_baseline_to_column_candidate"].items():
                    for new,n in cols.items():
                        w.writerow([name,seed,old,new,n])
    with (out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for arg in ("root","run","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    try:
        old,run=Tree(args.root),Tree(args.run)
        out=args.out.resolve()
        check(not args.out.is_symlink() and not args.out.exists() and not out.is_relative_to(run.root),
              "Provide a new export directory outside the snapshot")
        results=analyze(*inputs(old,run))
        run.recheck()
        old.recheck()
        results["script_sha256"]=digest(Path(__file__))
        results["verified_old_sha256"]=old.pins
        results["verified_run_sha256"]=run.pins
        results["budget"]=run.obj("complete.json")["budget"]
        results["gpu_seconds_per_shard"]={t:run.obj(job_name(t))["gpu_seconds"] for t in layout()}
        results["status"]="verified"
        export(results,out)
    except (OSError,KeyError,ValueError,TypeError,AttributeError,OverflowError,IndexError) as error:
        cause=str(error) if isinstance(error,Invalid) else type(error).__name__
        print("Recount rejected. "+cause,file=sys.stderr)
        return 1
    print("Full holdout supplement verified. See REPORT.md and summary.json.")
    return 0


if __name__=="__main__":
    sys.exit(main())
