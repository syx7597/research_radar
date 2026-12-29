"""Offline secondary analysis of the verified ACE resume_01 terminal snapshot only.

Standard library only. No model calls, network, external code import or KB
queries. Joins the two frozen partitions, checks recorded answer flags and
traces successful dependencies to the ordered root expression. Aggregate
outputs exclude question IDs, text, answers, model actions and raw values.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
PROTOCOL_SHA="b8ac868e83ac71ac5c67ee221072fb8ae8c0a2513df3be3602700fb36bce0b74"
DATA="data/ace_20261212_v1"
RESULT="results/agent_feedback/ace_20261212_v1"
MIRROR=DATA+"/mirrors/1797106441579905000"
REVIEW=RESULT+"/independent_final_review.json"
TABLE=RESULT+"/exports/summary.json"
PAIRS="data/agent_feedback/recovery.recovery.jsonl"
OLDGOLD="data/agent_feedback/train.gold.jsonl"
FINAL=RESULT+"/final.json"
PINS={
    REVIEW:"7f884f4b4164026d280570074f0d59c832083ec7c4fe1010782f8645d0bcb8ad",
    TABLE:"d000ed47fd74549ca0de323ca6ea2ed852d2fe6b510feb66013860b68e420956",
    PAIRS:"291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88",
    OLDGOLD:"2c1d811e95c17a58000bff0aa601b5fa7e2d6337aab58685aebd86ff50f8896c",
}
FINAL_SHA="1c5c823b162b63e33a309d296961c19d80552ca7095aa43dfb5d471512abbf40"
REVIEWER_SHA="77efedfafd87f3f812bfed95e856ba1720c70b8a24de0b18f90bbf75829592f9"
SEEDS=(20261003,20261004)
ARMS=tuple(f"{a}_{s}" for a in "ACE" for s in SEEDS)
D="divergent"
N="clean"
RNG,REPLICATES=20261212,5000
LEVELS=("unfinished","submitted_wrong","correct")
ROUTES=("prefix_without_extra","uses_extra","new_only","unfinished")


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(root,rel,pins):
    path=root/rel
    require(path.resolve().is_relative_to(root) and not path.is_symlink() and rel in pins,
            "Only the pinned inputs are allowed")
    raw=path.read_bytes()
    require(sha(raw)==pins[rel],"Source hash differs: "+rel)
    if rel.endswith(".jsonl"):
        return [json.loads(line) for line in raw.splitlines()]
    return json.loads(raw)


def index(rows,count):
    keyed={r["id"]:r for r in rows}
    require(len(rows)==len(keyed)==count,"Duplicate or missing IDs")
    return keyed


def normalized(x):
    x=str(x)
    try:
        start,*end=x.split()
        v=float(start)
        # Preserve the signed condition in the frozen KQA answer comparator.
        if v-int(v)<1e-5:
            v=int(v)
        return " ".join([str(v),*end])
    except (ValueError,OverflowError):
        return x


def match(answer,pred):
    if pred is None:
        return False
    a,b=normalized(answer),normalized(pred)
    if a==b:
        return True
    def as_date(x):
        s=x.split("-")
        return date(*map(int,s)) if len(s)==3 else int(x)
    try:
        u,v=as_date(a),as_date(b)
    except (ValueError,OverflowError):
        return False
    if isinstance(u,date) and isinstance(v,date):
        return u==v
    return getattr(u,"year",u)==getattr(v,"year",v)


def shape(program):
    return tuple((step['function'],tuple(step['dependencies'])) for step in program)


def append_expression(expr,step):
    deps=step["dependencies"]
    require(all(type(d) is int and 0<=d<len(expr) for d in deps),"Missing prior handle")
    # Physical indices are eliminated only after child expressions have been
    # resolved. Argument and dependency ordering are both significant.
    expr.append((step['function'],tuple(step['inputs']),tuple(expr[d] for d in deps)))


def ref_root(program):
    terms=[]
    for node in program:
        append_expression(terms,node)
    return terms[-1]


def references(e):
    if not e["observation"]["ok"]:
        return []
    if e["tool"]=="finish":
        return [e["arguments"]["answer_handle"]]
    require(e["tool"]=="step","Unknown successful action")
    return e["arguments"]["dependencies"]


def inspect_path(row,reference):
    """Evaluate an executable divergent handoff only, keeping unfinished cases."""
    p=row["prefix_calls"]
    k=p-1
    history=row["events"]
    require(k>0 and all(e['tool']=='step' and e['observation']['ok'] and
                        e['observation']['handle']==i for i,e in enumerate(history[:p])),
            "Unexpected historical handle sequence")
    direct=len(history)>p and k in references(history[p])
    expr=[]
    deps=[]
    answer_handle=None
    for i,event in enumerate(history):
        o=event["observation"]
        if not o["ok"]:
            continue
        if event["tool"]=="step":
            require(o["handle"]==len(expr),"Broken handle order")
            append_expression(expr,event["arguments"])
            deps.append(tuple(references(event)))
        else:
            require(event["tool"]=="finish" and i==len(history)-1 and i>=p and
                    o["done"] is True and o["answer"]==row["prediction"],"Invalid finish")
            answer_handle=references(event)[0]
    if answer_handle is None:
        require(row["prediction"] is None,"Missing submission")
        return ("unfinished",False,direct)
    require(0<=answer_handle<len(expr) and row["prediction"] is not None,"Unknown submission handle")
    reached=set()
    todo=[answer_handle]
    while todo:
        node=todo.pop()
        if node not in reached:
            reached.add(node)
            todo.extend(deps[node])
    if k in reached:
        route="uses_extra"
    elif any(d<k for d in reached):
        route="prefix_without_extra"
    else:
        route="new_only"
    return route,expr[answer_handle]==reference,direct


def transitions(low,high):
    require(len(low)==len(high)>0,"Missing pairing")
    counts=Counter(zip(low,high))
    require(set(low+high)<=set(LEVELS),"Bad outcome category")
    matrix={x:{y:counts[x,y] for y in LEVELS} for x in LEVELS}
    missing,wrong,ok=LEVELS
    p=counts[missing,ok]-counts[ok,missing]
    q=counts[wrong,ok]-counts[ok,wrong]
    wins=counts[missing,ok]+counts[wrong,ok]
    losses=counts[ok,missing]+counts[ok,wrong]
    require(wins-losses==p+q==high.count(ok)-low.count(ok),"Net decomposition failed")
    return dict(n=len(low),matrix=matrix,wins=wins,losses=losses,
                unfinished_correct_net=p,submitted_wrong_correct_net=q,correct_net=p+q)


def ci(values):
    s=sorted(values)
    def point(p):
        rank=p*(len(s)-1)
        idx=math.floor(rank)
        return s[idx]+(rank-idx)*(s[math.ceil(rank)]-s[idx])
    return [point(.025),point(.975)]


def layer(ids,flags,skeletons):
    if not ids:
        return {"n":0,"estimable":False},[]
    n=len(ids)
    seed_counts={}
    for seed in SEEDS:
        high=sum(flags[i][f"C_{seed}"][D] for i in ids)
        low=sum(flags[i][f"E_{seed}"][D] for i in ids)
        seed_counts[str(seed)]=dict(C=high,E=low,net=high-low)
    # Each term counts correct C episodes minus correct E episodes over the two seeds.
    deltas=[sum(flags[i][f"C_{s}"][D]-flags[i][f"E_{s}"][D] for s in SEEDS) for i in ids]
    require(sum(deltas)==sum(m["net"] for m in seed_counts.values()),"Layer totals differ")
    rng=random.Random(RNG)
    dist=[50*sum(rng.choices(deltas,k=n))/n for _ in range(REPLICATES)]
    result=dict(n=n,estimable=True,small_n=n<50,distinct_shapes=len({skeletons[q] for q in ids}),
                by_seed=seed_counts,delta_pp=50*sum(deltas)/n,ci95_pp=ci(dist))
    for arm in ("C","E"):
        result[arm+"_pct"]=50*sum(v[arm] for v in seed_counts.values())/n
    return result,deltas


def aggregate_paths(paths):
    all_rows=[]
    for route,strict,direct,correct in paths:
        require(route in ROUTES,"Unknown path")
        all_rows.append((route,int(strict),int(direct),int(correct)))
    groups={}
    for group in ROUTES:
        layer=[r for r in all_rows if r[0]==group]
        groups[group]=dict(rows=len(layer),correct=sum(r[3] for r in layer),
                           expression_match=sum(r[1] for r in layer),
                           correct_and_expression_match=sum(r[1]*r[3] for r in layer))
    n=len(all_rows)
    finished=n-groups['unfinished']['rows']
    require(n==sum(t["rows"] for t in groups.values()) and finished>0,"Path coverage")
    direct=sum(r[2] for r in all_rows)
    extra=groups['uses_extra']['rows']
    return dict(n=n,finished=finished,correct=sum(r[3] for r in all_rows),
                groups=groups,uses_extra_pct=100*extra/n,uses_extra_given_finish_pct=100*extra/finished,
                first_direct_extra=direct,first_direct_extra_pct=100*direct/n)


def analyze(root):
    require(sha((HERE/"PROTOCOL.md").read_bytes())==PROTOCOL_SHA,"Analysis plan changed")
    review=read(root,REVIEW,PINS)
    export=read(root,TABLE,PINS)
    require(review["status"]=="verified" and review["selected_pairs"]==280 and
            review["retained_continuations"]==3360 and review["reviewer_script_sha256"]==REVIEWER_SHA,
            "Not a verified terminal run")
    m=(root/MIRROR).resolve()
    require(m.is_relative_to(root),"Snapshot path differs")
    pins=review["verified_sha256"]
    used={}
    def mirror(key):
        result=read(m,key,pins)
        used[key]=pins[key]
        return result
    final=mirror(FINAL)
    require(pins[FINAL]==FINAL_SHA and final["all_six_replayed"] is True and final["status"]=="complete"
            and final["arms"]==export["arm_totals"]==review["arm_totals"]
            and final["contrasts"]==export["contrasts"]==review["contrasts"],"Terminal agreement")
    cohort=mirror(DATA+"/cohort.json")
    ids=cohort["selected_ids"]
    require(len(set(ids))==len(ids)==280 and ids==cohort["eligible_ids"],"Eligibility mismatch")
    states=mirror(DATA+"/accepted.states.jsonl")
    require([(v["id"],v["condition"]) for v in states]==[(i,c) for i in ids for c in (N,D)],"State order")
    private=index(mirror(DATA+"/outcomes.private.jsonl"),280)
    require(list(private)==ids,"Outcome order")
    flags={i:private[i]["correct"] for i in ids}
    gold=index(mirror(DATA+"/pool/pool.gold.jsonl"),2000)
    require(set(ids)<=set(gold),"Missing gold row")
    train=index(read(root,OLDGOLD,PINS),5000)
    pairs=index(read(root,PAIRS,PINS),418)
    require(set(pairs)<=set(train) and set(gold).isdisjoint(train),"Training/question overlap")
    training_shapes={shape(train[i]["program"]) for i in pairs}
    require(len(training_shapes)==159,"Pair skeletons changed")
    skeletons={i:shape(gold[i]["program"]) for i in ids}
    target={i:ref_root(gold[i]["program"]) for i in ids}
    enabled={v["id"] for v in states if v["condition"]==D and v['events'][-1]['observation']['ok']}
    require(len(enabled)==272,"Executable state population")
    categories={}
    traces={}
    for arm in ARMS:
        all_rows=[]
        for part in (0,1):
            raw=DATA+f"/outputs/{arm}_part{part}"
            runtime=mirror(raw+".runtime.json")
            require(runtime['status']=="completed" and runtime["arm"]==arm and runtime["mode"]=="resume"
                    and runtime["predictions_sha256"]==pins[raw+".jsonl"] and runtime["input_sha256"]==pins[DATA+"/accepted.states.jsonl"]
                    and (runtime["start"],runtime["stop"])==(part*280,part*280+280),"Segment identity")
            piece=mirror(raw+".jsonl")
            require(len(piece)==280,"Truncated segment")
            all_rows.extend(piece)
        categories[arm]=[]
        traces[arm]=[]
        for state,row in zip(states,all_rows,strict=True):
            i=state["id"]
            cond=state["condition"]
            p=state["prefix_calls"]
            require(row["id"]==i and row["arm"]==arm and row["condition"]==cond and row["prefix_calls"]==p
                    and row["initial_state_sha256"]==state["state_sha256"]
                    and row["events"][:p]==state["events"] and row["messages"][:2+2*p]==state["messages"]
                    and row["calls"]==len(row["events"])==p+row["continuation_calls"]
                    and row["evidence_kind"]=="real_model","Incorrect state linkage")
            correct=match(gold[i]["answer"],row["prediction"])
            require(int(correct)==flags[i][arm][cond] and
                    (row["prediction"] is not None)==(row["stop_reason"]=="finished"),"Archived flags differ")
            if cond==D:
                categories[arm].append("unfinished" if row["prediction"] is None else
                                       "correct" if correct else "submitted_wrong")
                if i in enabled:
                    traces[arm].append((*inspect_path(row,target[i]),correct))
        summary=final["arms"][arm][D]
        require(len(categories[arm])==280 and categories[arm].count("correct")==summary["correct"]
                and categories[arm].count("unfinished")==280-summary["finished"],"D totals")
        calc=aggregate_paths(traces[arm])
        require(calc["n"]==summary["executable_D"]==272 and
                calc["groups"]["prefix_without_extra"]["correct"]==summary["correct_reuse"],"Reused-path tally")
    transfer={}
    for base in ("E","A"):
        key="C-"+base
        pairs_by_seed={}
        for s in SEEDS:
            result=transitions(categories[f"{base}_{s}"],categories[f"C_{s}"])
            reference=final["contrasts"][key][D]["seeds"][str(s)]
            require(result["wins"]==reference["wins"] and result["losses"]==reference["losses"],"Change counts")
            pairs_by_seed[str(s)]=result
        total={k:sum(r[k] for r in pairs_by_seed.values())/2 for k in
               ("unfinished_correct_net","submitted_wrong_correct_net","correct_net")}
        total["submitted_wrong_correct_fraction"]=total["submitted_wrong_correct_net"]/total["correct_net"]
        transfer[key]=dict(by_seed=pairs_by_seed,average=total)
    paths={arm:aggregate_paths(v) for arm,v in traces.items()}
    pooled={a:aggregate_paths([x for s in SEEDS for x in traces[f"{a}_{s}"]]) for a in "ACE"}
    require(pooled["C"]["groups"]["prefix_without_extra"]["correct"]==180 and
            pooled["E"]["groups"]["prefix_without_extra"]["correct"]==17,"Main joint events changed")
    strata={}; deltas={}
    for name,subset in (("all",ids),("seen",[q for q in ids if skeletons[q] in training_shapes]),
                                  ("unseen",[q for q in ids if skeletons[q] not in training_shapes])):
        strata[name],deltas[name]=layer(subset,flags,skeletons)
    require(strata["seen"]["n"]+strata["unseen"]["n"]==280 and
            sum(deltas["seen"])+sum(deltas["unseen"])==sum(deltas["all"]),"Skeleton coverage")
    reference=final["contrasts"]["C-E"][D]
    require(all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip(
        [strata["all"]["delta_pp"],*strata["all"]["ci95_pp"]],
        [reference["delta_pp"],*reference["ci95_pp"]])),"Primary check failed")
    diff={"estimable":False}
    if deltas["seen"] and deltas["unseen"]:
        rng=random.Random(RNG)
        def sample(x):
            return 50*sum(rng.choices(x,k=len(x)))/len(x)
        boot=[sample(deltas["unseen"])-sample(deltas["seen"]) for _ in range(REPLICATES)]
        diff={"estimable":True,"delta_pp":strata["unseen"]["delta_pp"]-strata["seen"]["delta_pp"],
              "ci95_pp":ci(boot)}
    return {"analysis":"posthoc_behavior_ace_v1","known_primary_before_analysis":True,"date":"2026-12-13",
            "questions":280,"executable_D":272,"rechecked_prediction_flags":3360,
            "new_model_calls":0,"reran_knowledge_base":False,
            "transitions":transfer,"by_arm_paths":paths,"pooled_paths":pooled,
            "paired_skeletons":len(training_shapes),"structure":strata,"unseen_minus_seen":diff,
            "bootstrap":{"unit":"question with both seeds","draws":REPLICATES,"seed":RNG},
            "protocol_sha256":PROTOCOL_SHA,"script_sha256":sha(Path(__file__).read_bytes()),
            "source_hashes":PINS,"mirror":MIRROR,"mirror_hashes":used}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    root=args.root.resolve(strict=True)
    out=args.out.resolve()
    require(not out.is_relative_to(root) and not out.exists(),"New output outside original repository required")
    result=analyze(root)
    with out.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for key,stats in result["transitions"].items():
        print(key,stats)
    print("pooled paths",result["pooled_paths"])
    print("skeletons",result["structure"],result["unseen_minus_seen"])


if __name__=="__main__":
    main()
