"""Read complete reports without publishing individual questions or predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path(__file__).resolve().parent
SEEDS = ("20261003","20261004")
MAIN = {"reverse":128,"normal":128,"free":128,"natural":371}
ANCHOR = {"reverse":128,"normal":128}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def translate(raw, first, second, panels):
    """Convert the score worker's two positional fields into explicit names."""
    check(set(raw["groups"])==set(panels),"Missing evaluation condition")
    check(raw["replayed_rows"]==4*sum(panels.values()),"Incorrect row count")
    rows = {}
    for group,n in panels.items():
        part = raw["groups"][group]
        check(part["states"]==part["questions"]==n,"Wrong condition denominator")
        check(set(part["by_seed"])==set(SEEDS),"Seeds differ")
        details = {}
        for metric in ("primary","correct","correct_expression","finished","correct_reuse"):
            values = {tag:part["arms"][key]["rates"][metric]
                      for tag,key in ((first,"G"),(second,"L"))}
            contrast = part["G_minus_L"][metric]
            check(math.isclose(contrast["delta_pp"],100*(values[first]-values[second]),abs_tol=1e-8),
                  "Paired effect differs from pooled rates")
            per_seed = {}
            for seed in SEEDS:
                row = part["by_seed"][seed]["G_minus_L"][metric]
                check(row["wins"]+row["losses"]+row["ties"]==n and
                      math.isclose(row["delta_pp"],100*(row["wins"]-row["losses"])/n,abs_tol=1e-8),
                      "Paired correctness counts disagree")
                per_seed[seed]=row
            details[metric]=dict(rates=values,first_minus_second=contrast,by_seed=per_seed)
        for metric in ("continuation_calls","invalid_calls","total_tokens"):
            details[metric]=dict(means={tag:part["arms"][key]["means"][metric]
                                        for tag,key in ((first,"G"),(second,"L"))},
                                 first_minus_second=part["G_minus_L"][metric])
        rows[group]=dict(questions=n,metrics=details)
    return dict(first=first,second=second,groups=rows)


def decision(result):
    main = result["groups"]["reverse"]["metrics"]["primary"]
    return (main["first_minus_second"]["ci95_pp"][0] > 0
            and all(main["by_seed"][s]["delta_pp"]>0 for s in SEEDS))


def accept(data):
    meta=read(FOLDER/"evaluation_manifest.json")
    expected=meta["inputs"]
    check(read(data/"evaluation/summary.json")==meta,"Wrong cohort")
    for file in ("states.jsonl","gold.jsonl"):
        check(digest(data/"evaluation"/file)==expected[file],"Changed evaluation input")
    stages=[json.loads(x) for x in (data/"stages.jsonl").read_text().splitlines()]
    check(stages[-1]["stage"]=="complete","Wait for completion and replay")
    check(stages[-1]["budget"]["remaining"]>=0,"Over budget")
    training=read(data/"training/summary.json")
    models=read(data/"models.json")
    check(set(models)=={"G1","L1","G2","L2"},"Model inventory")
    check(len({x["global_step"] for x in models.values()})==1,"Update counts differ")
    check(len({x["weights"] for x in models.values()})==4,"Repeated model weights")
    for key,item in models.items():
        check(training["input_and_corpus_hashes"][key[0]+".jsonl"]==item["data_sha256"],
              "Wrong training arm")
        check(item["global_step"]==math.ceil(training["records"]/16),"Unexpected step count")
        check(item["supervision"]>0 and math.isfinite(item["training_loss"]),"Invalid training")
    outputs={}
    arms=[("G","L",MAIN)]
    if stages[-1]["baseline_included"]:
        arms += [("G","C",ANCHOR),("L","C",ANCHOR)]
    for first,second,panels in arms:
        key=first+"_vs_"+second
        raw=read(data/key/"summary.json")
        sub=second=="C"
        for name in ("states","gold"):
            p=data/("anchor_"+name+".jsonl") if sub else data/"evaluation"/(name+".jsonl")
            if sub:
                check(p.read_bytes()==b"".join((data/"evaluation"/(name+".jsonl")).read_bytes()
                                               .splitlines(keepends=True)[:256]),"Changed anchor inputs")
            check(raw["input_sha256"][name]==digest(p),"Changed scoring source")
        for i,seed in enumerate(SEEDS,1):
            for name,slot in ((first,"G"),(second,"L")):
                tag=name+str(i)
                path=data/(tag+(".jsonl" if not sub or name=="C" else "_part.jsonl"))
                run=read(data/(tag+".runtime.json"))
                check(run["status"]=="completed","Unfinished prediction")
                check(raw["input_sha256"][seed+"."+slot]==digest(path),"Scored file mismatch")
                check(run["predictions_sha256"]==digest(data/(tag+".jsonl")),"Prediction changed")
                if name!="C":
                    check(run["adapter_sha256"]==models[tag]["weights"],"Checkpoint mismatch")
                    if sub:
                        check(path.read_bytes()==b"".join((data/(tag+".jsonl")).read_bytes()
                              .splitlines(keepends=True)[:256]),"Anchor paired with other predictions")
        outputs[key]=translate(raw,first,second,panels)
    return dict(meets_controlled_reuse_criterion=decision(outputs["G_vs_L"]),
                primary="G_vs_L reverse primary",results=outputs,
                model_totals=models,training=training,budget=stages[-1]["budget"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"data/dag_training_20261230")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=accept(args.data)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(report["meets_controlled_reuse_criterion"])
