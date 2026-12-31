"""Post hoc path counts for the frozen 4-model run. Exports only aggregates."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.condition_consistency.executor import compare_answers
from experiments.dag_training.score import paired

DATA = ROOT / "data/dag_training_20261230"
SEEDS = (1,2)


def read(p, digest):
    body = p.read_bytes()
    assert hashlib.sha256(body).hexdigest() == digest
    return [json.loads(row) for row in body.splitlines()]


def term(op, tree):
    return op["function"], tuple(op["inputs"]), tuple(tree[i] for i in op["dependencies"])


def measure(st, gold, row):
    assert st["id"] == row["id"] == gold["id"]
    h = len(st["events"])
    assert row["events"][:h] == st["events"] and row["prefix_calls"] == h
    ref, tree, duplicates = [], [], 0
    for op in gold["program"]:
        ref.append(term(op,ref))
    prefix = set()
    for i, e in enumerate(row["events"]):
        if e["tool"] != "step" or not e["observation"]["ok"]:
            continue
        expr = term(e["arguments"],tree)
        assert e["observation"]["handle"] == len(tree)
        tree.append(expr)
        if i < h:
            prefix.add(expr)
        elif expr in prefix:
            duplicates += 1
    assert gold["dag_calls"] == 1 + len(set(ref) - prefix)
    count = len(row["events"]) - h
    assert row["continuation_calls"] == count
    sel = row["selected_handle"]
    good = sel is not None and compare_answers(gold["answer"],row["prediction"])
    joint = good and tree[sel] == ref[-1]
    return dict(correct=int(good),primary=int(joint and count <= gold["dag_calls"]),
                correct_expression=int(joint),continuation_calls=count,
                correct_within_calls=int(good and count <= gold["dag_calls"]),
                any_prefix_recomputed=int(duplicates>0),prefix_steps_recomputed=duplicates,
                invalid_calls=row["invalid_calls"])


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    report = json.loads((DATA/"G_vs_L/summary.json").read_text())
    pins = report["input_sha256"]
    states = read(DATA/"evaluation/states.jsonl",pins["states"])
    gold = read(DATA/"evaluation/gold.jsonl",pins["gold"])
    metrics = {}
    for arm in "GL":
        for seed in SEEDS:
            preds = read(DATA/f"{arm}{seed}.jsonl",pins[f"{20261002+seed}.{arm}"])
            metrics[arm,seed] = [measure(st,g,p) for st,g,p in zip(states,gold,preds,strict=True)]
    panels = {name:[i for i,g in enumerate(gold) if g["group"] == name] for name in report["groups"]}
    for name,indices in panels.items():
        for (arm,seed),rows in metrics.items():
            old = report["groups"][name]["by_seed"][str(20261002+seed)][arm]["totals"]
            for key in ("correct","correct_expression","primary","invalid_calls","continuation_calls"):
                assert sum(rows[i][key] for i in indices) == old[key], (name,arm,seed,key)
    for label,shorter in (("natural_shorter",True),("natural_tied",False)):
        panels[label] = [i for i in panels["natural"] if (gold[i]["dag_calls"] < gold[i]["lcs_calls"]) == shorter]
    assert len(panels["natural_shorter"]) == 36
    out = {}
    for label,indices in panels.items():
        runs = [(s,i) for s in SEEDS for i in indices]
        sums = {a:dict(sum((Counter(metrics[a,s][i]) for s,i in runs),Counter())) for a in "GL"}
        # Counter addition drops zero totals. Retain them for tables.
        for a in "GL":
            for key in metrics[a,1][0]:
                sums[a].setdefault(key,0)
        common = [(s,i) for s,i in runs if all(metrics[a,s][i]["correct"] for a in "GL")]
        diffs = [metrics["G",s][i]["continuation_calls"]-metrics["L",s][i]["continuation_calls"]
                 for s,i in common]
        contrasts = {}
        for metric in ("primary","correct","continuation_calls","any_prefix_recomputed"):
            if not label.startswith("natural_") and metric != "any_prefix_recomputed":
                continue
            delta = [sum(metrics["G",s][i][metric]-metrics["L",s][i][metric] for s in SEEDS)/2 for i in indices]
            contrasts[metric] = paired(delta,metric!="continuation_calls")
        out[label] = dict(questions=len(indices),observations=len(runs),totals=sums,
                          both_correct=dict(n=len(common),G_shorter=sum(d<0 for d in diffs),
                                            tie=diffs.count(0),L_shorter=sum(d>0 for d in diffs),
                                            G_minus_L_calls=sum(diffs),
                                            calls={a:sum(metrics[a,s][i]["continuation_calls"] for s,i in common)
                                                   for a in "GL"}),
                          exploratory_paired_contrasts=contrasts)
    result = dict(kind="Post hoc. Per question, two paired seeds. No new model runs. No multiplicity adjustment.",
                  repeat_definition="Successful step after handoff with an identical ordered expression to any pre-handoff step. Count each observation at most once for any_prefix_recomputed.",
                  groups=out)
    (HERE/"behavior.json").write_text(json.dumps(result,indent=2)+"\n")
    for group in ("reverse","natural_shorter","natural_tied","natural"):
        print(group,json.dumps(out[group]))


if __name__ == "__main__":
    main()
