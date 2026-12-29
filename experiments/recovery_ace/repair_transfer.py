"""Offline transfer from I histories to four previously scored 2,000-question runs.

PYTHONHASHSEED=20261003 python3 -B -m experiments.recovery_ace.repair_transfer
    --root <source project> --protocol <TRANSFER_PROTOCOL.md> --out <fresh output>
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

from . import repair_dag as d

PIN_PROTOCOL="22a775033d8b158a93e783916d048f9a17f4a5af4659c410d711343ae7d74930"
PIN_DAG="918435f11a3ce323d5c90ab82c0ff03f7d4737e518074f81eb0b7609c644e63c"
H=d.R+"rebuild_20261130_v2/public_recheck_20261201_v1/"
GOLD=d.D+"holdout.gold.jsonl"
ARMS=("A_20261003","C_20261003","A_20261004","C_20261004")
FILES={arm:H+"predictions/"+arm+".jsonl" for arm in ARMS}
PINS={name:sha for name,sha in d.PIN.items() if name in {d.KB, d.D+"train.gold.jsonl"} or name.startswith(d.BASE)}
PINS.update({GOLD:"05ae200a046a9007ee7b89e151a245c050977b40df8af9d4d176c3145e71b2db",
             H+"generate.complete.json":"8dc1826ef96dd2160c3e58d27cc3ffdb951970c2dd9bdb7c7d91f268377506b3"})


def verify(root,protocol):
    d.require(d.sha(protocol)==PIN_PROTOCOL and d.sha(protocol.with_name("PROTOCOL.md"))==d.PROTOCOL,
              "Check both protocol identities")
    d.require(d.sha(d.__file__)==PIN_DAG and os.getenv("PYTHONHASHSEED")=="20261003" and d.MAX_CALLS==24,
              "Main implementation, hash seed, or budget differs")
    src=Path(d.__file__).resolve().parents[2]
    for k,h in {**PINS}.items():
        d.require(d.sha(root/k)==h,"Source differs: "+k)
        if k.startswith(d.BASE):
            d.require(d.sha(src/k)==h,"Executor differs: "+k)
    for k,h in d.CODE.items():
        d.require(d.sha(src/k)==h,"Source code differs: "+k)
    pinned=json.loads((root/(H+"generate.complete.json")).read_text())["outputs_sha256"]
    for name in FILES.values():
        d.require(d.sha(root/name)==pinned[name],"Model prediction changed")
    return {**PINS, **{k:pinned[k] for k in FILES.values()}}


def arm_rows(params):
    root, arm = params
    gold=d.indexed(root/GOLD)
    train=d.indexed(root/(d.D+"train.gold.jsonl"))
    d.require(len(train)==5000 and len(gold)==2000 and not set(train)&set(gold), "Split identity")
    seen={d.skeleton(g) for g in train.values()}
    records=d.indexed(root/FILES[arm])
    d.require(records.keys()==gold.keys(),"Incomplete arm")
    ex=d.KoPLExecutor(root/d.KB,source_root=root/d.BASE)
    failed=[q for q in sorted(gold) if not d.compare_answers(gold[q]["answer"],records[q]["prediction"])]
    print(arm,"failed",len(failed),flush=True)
    items=[]
    for q in failed:
        items.extend(d.evaluate(ex,arm,records[q],gold[q],seen))
    d.require(len(items)==len(failed)*len(d.OFFSETS),"Missing offsets")
    print(arm,"done",flush=True)
    return items


def compare(groups):
    ids={a:{v["qid"] for v in group if v["t"]==0} for a,group in groups.items()}
    common=set.intersection(*ids.values())
    out={"all_four_failed":len(common),"failed_union":len(set.union(*ids.values())),"offsets":{}}
    for t in d.OFFSETS:
        matched=common.intersection(*(set(v["qid"] for v in group if v["t"]==t and v["replay"]=="exact"
                                          and v["status"]=="eligible") for group in groups.values()))
        out["offsets"][str(t)]={"eligible_all":len(matched),"ids_sha256":d.key(sorted(matched)),
                                 "arms":{a:d.stats([r for r in group if r["t"]==t and r["qid"] in matched])
                                         for a,group in groups.items()}}
    return out


def summarize(items):
    first=items[::len(d.OFFSETS)]
    return {"source":2000,"failed":len(first),"replay":dict(Counter(q["replay"] for q in first)),
            "offsets":d.aggregate(items)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","protocol","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--workers",type=int,choices=(1,2,3,4),default=1)
    args=cli.parse_args()
    root=args.root.resolve()
    out=args.out.resolve()
    d.require(not out.exists() and not out.is_relative_to(root), "Use a fresh path outside original project")
    pins=verify(root,args.protocol)
    params=[(root,a) for a in ARMS]
    if args.workers==1:
        groups={a:arm_rows((root,a)) for a in ARMS}
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            groups=dict(zip(ARMS,pool.map(arm_rows,params),strict=True))
    report={"type":"retrospective_reuse_of_scored_outputs_no_model_inference",
            "protocol_sha256":PIN_PROTOCOL,"main_protocol_sha256":d.PROTOCOL,"main_code_sha256":PIN_DAG,
            "script_sha256":d.sha(__file__),"inputs_sha256":pins,"code_sha256":d.CODE,
            "python":sys.version.split()[0],"offsets":d.OFFSETS,"primary_offset":4,"max_calls":24,
            "groups":{a:summarize(items) for a,items in groups.items()},"common":compare(groups)}
    out.mkdir(mode=0o700,parents=True)
    with (out/"states.jsonl").open("x") as f:
        for group in groups.values():
            for row in group:
                f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    report["states_sha256"]=d.sha(out/"states.jsonl")
    with (out/"summary.json").open("x") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for arm in ARMS:
        h=report["groups"][arm]
        print(arm,h["failed"],h["replay"],h["offsets"]["4"]["strict"])
    print("Failed in all arms",report["common"]["all_four_failed"],"eligible in all t=4",
          report["common"]["offsets"]["4"]["eligible_all"])


if __name__=="__main__":
    main()
