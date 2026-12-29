"""Independent standard-library recount using exact nested operator tuples.

No engine imports. This checks recorded eligibility and recomputes required
calls on those states, without trusting the original matching implementation.
Internal value and actual answer checks are done by the main CPU experiment.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qid(s):
    return hashlib.sha256(json.dumps(s, ensure_ascii=False).encode()).hexdigest()[:18]


def expressions(nodes):
    table = []
    for row in nodes:
        table.append((row["function"], tuple(row["inputs"]), tuple(table[i] for i in row["dependencies"])))
    return table


def recompute(item, record, ref):
    program = ref["program"]
    h = item["handoff_calls"]
    assert h == item["k"]+1+item["t"] and h+item["remaining"] == 24
    assert h <= len(record["events"])
    if item["group"] == "historical_anchors":
        assert item["t"] == 0 and h == record["selection"]["shared_prefix_calls"]+1
    else:
        assert h < len(record["events"])
    history = record["events"][:h]
    successful = [a["arguments"] for a in history if a["tool"]=="step" and a["observation"]["ok"]]
    assert not any(a["tool"]=="finish" and a["observation"]["ok"] for a in history)
    targets, given = expressions(program), expressions(successful)
    k = 0
    for event, node in zip(history,program):
        if event["tool"] != "step" or not event["observation"]["ok"] or event["arguments"] != node:
            break
        k += 1
    assert k == item["k"]
    ordered = 0
    for value in given:
        if ordered < len(targets) and targets[ordered] == value:
            ordered += 1
    costs = {"restart":len(targets)+1, "prefix":len(targets)+1-k, "ordered":len(targets)+1-ordered,
             "dag":1+len(set(targets)-set(given))}
    for arm, expected in costs.items():
        raw = item["results"][arm]
        assert expected == raw["calls"] and (expected<=24-h)==raw["fits"]
        working=given.copy()
        assert len(raw["witness"]) == len(targets)
        for ix, (j, u, origin) in enumerate(raw["witness"]):
            assert j==ix
            if origin=="new":
                assert u==len(working)
                working.append(targets[j])
            assert working[u]==targets[j]
        assert len(working)-len(given)+1==expected
    return len(set(targets)) == len(targets)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--run",type=Path,required=True)
    args=cli.parse_args()
    report=json.loads((args.run/"summary.json").read_text())
    states=args.run/"states.jsonl"
    assert digest(states)==report["states_sha256"]
    for path, value in report["inputs_sha256"].items():
        assert digest(args.root/path)==value, path
    rows=[json.loads(r) for r in states.read_text().splitlines()]
    d="data/agent_feedback/"
    r="results/agent_feedback/"
    p=r+"rebuild_20261130_v2/same_state_recheck_v1/"
    groups={"rebuild_pool":(d+"same_state_v1/pool.gold.jsonl",[p+"collector_0.jsonl",p+"collector_1.jsonl"]),
            "original_dev":(d+"dev.gold.jsonl",[r+"initial_dev_v1.jsonl"]),
            "historical_anchors":(d+"train.gold.jsonl",[d+"recovery.recovery.jsonl"]),
            "original_train":(d+"train.gold.jsonl",[r+"initial_train_v1.jsonl"])}
    counts=Counter()
    strict=Counter()
    checks={}
    for g, record in report["groups"].items():
        gf, paths=groups[g]
        with (args.root/gf).open() as source:
            gold={qid(x["id"]):x for x in map(json.loads,source)}
        inputs={}
        for path in paths:
            with (args.root/path).open() as source:
                inputs.update({qid(x["id"]):x for x in map(json.loads,source)})
        assert len(inputs) == record["source"]
        tests=Counter()
        for t, details in record["offsets"].items():
            sub=[x for x in rows if x["group"]==g and x["t"]==int(t)]
            assert len(sub)==len({x["qid"] for x in sub})==record["failed_or_anchors"]
            for item in sub:
                q=item["qid"]
                if item["status"]!="eligible":
                    continue
                no_dup=recompute(item,inputs[q],gold[q])
                counts[g]+=1
                if item["replay"]=="exact":
                    strict[g]+=1
                    if int(t)==4 and no_dup:
                        tests["no_repeated_reference_expr"]+=1
                        for name,values in item["results"].items():
                            tests[name]+=values["calls"]
                        tests["shorter_than_ordered"]+=int(item["results"]["dag"]["calls"]<item["results"]["ordered"]["calls"])
            for name in ("strict","detail_sensitivity"):
                selection=[x for x in sub if x["status"]=="eligible" and (name!="strict" or x["replay"]=="exact")]
                s=details[name]
                assert len(selection)==s["eligible"]
                for arm,tally in s["arms"].items():
                    assert tally["fits"]==sum(x["results"][arm]["fits"] for x in selection)
                    assert tally["total"]==sum(x["results"][arm]["calls"] for x in selection)
        checks[g]=dict(tests)
    print(json.dumps({"status":"verified", "method":"nested_tuples_and_distinct_expression_set_difference",
          "states_sha256":digest(states),"checked_rows_including_detail":dict(counts),"strict_rows":dict(strict),
          "posthoc_t4_no_repeated_reference_nodes":checks},indent=2))


if __name__=="__main__":
    main()
