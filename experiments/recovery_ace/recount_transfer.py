"""Standard-library recount of the CPU transfer study, using saved correctness and expressions.

Uses the previous independent nested-tuple auditor. Does not import repair_dag or run models.
"""
import argparse
from collections import Counter
from pathlib import Path
import importlib.util
import hashlib
import json

CHECKER_SHA="0ac2ae376e32c014c5d49cc23f4b8433d31c5b69b2fca2fea063cc68dd61f34f"
BASE="results/agent_feedback/rebuild_20261130_v2/public_recheck_20261201_v1/"
SCORES=BASE+"analysis/question_results.private.jsonl"
SCORES_SHA="77d5cec4d540c998ad1d866625afc5a43b40dda7978e7176b9555f34d09833a2"
ARMS=("A_20261003","C_20261003","A_20261004","C_20261004")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    assert sha(path)==CHECKER_SHA
    spec=importlib.util.spec_from_file_location("original_checker",path)
    checker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    return checker


def tally(rows,claim):
    assert claim["eligible"]==len(rows)
    if not rows:return
    for strategy in ("restart","prefix","ordered","dag"):
        values=[q["results"][strategy] for q in rows]
        assert sum(v["calls"] for v in values)==claim["arms"][strategy]["total"]
        assert sum(v["fits"] for v in values)==claim["arms"][strategy]["fits"]
        if strategy!="dag":
            deltas=Counter(str(v["calls"]-q["results"]["dag"]["calls"]) for q,v in zip(rows,values))
            assert deltas==claim[strategy+"_vs_dag"]["histogram"]


def main():
    if not __debug__:raise RuntimeError("Run without -O to enable check assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ("root","run","checker"):
        cli.add_argument("--"+flag,required=True,type=Path)
    args=cli.parse_args()
    auditor=load(args.checker)
    r=json.loads((args.run/"summary.json").read_text())
    assert sha(args.run/"states.jsonl")==r["states_sha256"]
    for p,h in r["inputs_sha256"].items():
        assert sha(args.root/p)==h
    assert sha(args.root/SCORES)==SCORES_SHA
    def indexed(name):
        with (args.root/name).open() as f:
            obj={auditor.qid(x["id"]):x for x in map(json.loads,f)}
        assert len(obj)==2000
        return obj
    gold=indexed("data/agent_feedback/holdout.gold.jsonl")
    scores=indexed(SCORES)
    assert scores.keys()==gold.keys()
    with (args.run/"states.jsonl").open() as f:
        rows=list(map(json.loads,f))
    checked,exact={},{}
    failed={arm:{q for q,rec in scores.items() if not rec["correct"][arm]} for arm in ARMS}
    common=set.intersection(*failed.values())
    assert len(common)==r["common"]["all_four_failed"]
    assert len(set.union(*failed.values()))==r["common"]["failed_union"]
    for arm in ARMS:
        pred=indexed(BASE+"predictions/"+arm+".jsonl")
        assert pred.keys()==gold.keys()
        valid=[v for v in rows if v["group"]==arm and v["status"]=="eligible"]
        for item in valid:
            q=item["qid"]
            auditor.recompute(item,pred[q],gold[q])
        checked[arm]=len(valid)
        exact[arm]=sum(v["replay"]=="exact" for v in valid)
    by_t={}
    for t in [0,2,4,8]:
        per_arm={}
        for arm in ARMS:
            f=[v for v in rows if v["group"]==arm and v["t"]==t]
            assert len(f)==len(failed[arm]) and {x["qid"] for x in f}==failed[arm]
            strict=[v for v in f if v["status"]=="eligible" and v["replay"]=="exact"]
            per_arm[arm]={v["qid"]:v for v in strict}
            c=r["groups"][arm]["offsets"][str(t)]
            tally(strict,c["strict"])
            tally([v for v in f if v["status"]=="eligible"],c["detail_sensitivity"])
            for k in ("multi_input","unary_or_nullary"):
                tally([v for v in strict if v["shape"]==k],c["strict_strata"][k])
        ids=set.intersection(*(set(grp) for grp in per_arm.values()))
        by_t[t]=len(ids)
        claim=r["common"]["offsets"][str(t)]
        assert len(ids)==claim["eligible_all"] and ids.issubset(common)
        for arm in ARMS:
            tally([per_arm[arm][q] for q in ids],claim["arms"][arm])
    print(json.dumps({"status":"verified","script_sha256":sha(Path(__file__)),
                      "checker_sha256":CHECKER_SHA,"predicted_score_file_sha256":SCORES_SHA,
                      "states_sha256":r["states_sha256"],"unique_all_four_failed":len(common),
                      "strict_common_by_t":by_t,"checked_including_detail":checked,
                      "strict":exact},indent=2))


if __name__=="__main__":
    main()
