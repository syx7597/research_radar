"""Build blind inputs apart from scoring labels, fixing the historical cohort by ID."""
import json
import os
from collections import Counter
from pathlib import Path

from experiments.dag_training.corpus import (
    DATA, TRAIN, checked, controlled, dag, targets, prompt_messages, Episode, read, write, sha)
from experiments.dag_training.generate import validate_states, replay

AUDIT = Path("results/agent_feedback/ace_20261212_v1/dag/run_v1/states.jsonl")
OUT = DATA/"evaluation"


def historical(executor):
    assert sha(AUDIT) == "1a2d3cd3169acc0e01c32a8877d3fe4738cfb3f2c8bd911f5e54208ea6524105"
    cohort = [r for r in read(AUDIT) if r["group"]=="rebuild_pool" and r["t"]==4
              and r["status"]=="eligible" and r["replay"]=="exact"]
    assert len(cohort)==371
    raw = {}
    for i in range(2):
        for r in checked(Path(dag.P)/f"collector_{i}.jsonl"):
            raw[dag.key(r["id"])[:18]] = r
    gold = {g["id"]:g for g in checked(TRAIN/"same_state_v1/pool.gold.jsonl")}
    assert len(raw) == len(gold) == 2400
    for old in cohort:
        trace = raw[old["qid"]]
        g = gold[trace["id"]]
        h = old["handoff_calls"]
        messages, events = trace["messages"][:2+2*h], trace["events"][:h]
        state, diff = replay(executor,dict(id=g["id"],messages=messages,events=events))
        assert not diff and state.calls == old["k"]+5
        yield g, state, messages, old["results"]["dag"]["calls"]


def build():
    if not __debug__ or os.environ.get("PYTHONHASHSEED")!="20261003":
        raise RuntimeError("Use PYTHONHASHSEED=20261003 without -O")
    os.umask(0o077)
    assert not OUT.exists() and sha(Path(dag.KB))==dag.PIN[dag.KB]
    ex = dag.KoPLExecutor(dag.KB)
    train = {r["id"] for r in checked(TRAIN/"train.gold.jsonl")}
    stats = {}
    states, labels = [], []
    def add(g, state, prompt, group, expected=None):
        ref, err = dag.reference(ex,g)
        assert not err and g["id"] not in train
        pair = targets(state,ref,g)
        assert all(arm["fits"] for arm in pair.values())
        calls = [pair[a]["calls"] for a in ("G","L")]
        if expected is not None:
            assert calls[0] == expected
        if group in ("normal","reverse"):
            assert (calls[0]<calls[1]) == (group=="reverse")
        counts = stats.setdefault(group,Counter())
        counts.update(rows=1,dag_calls=calls[0],lcs_calls=calls[1],shorter=int(calls[0]<calls[1]))
        # Opaque ID for inference. Conditions and gold fields live in the scoring file.
        key = dag.key([group,g["id"]])[:24]
        states.append(dict(id=key,messages=prompt,events=state.events))
        labels.append(dict(g,id=key,dag_calls=calls[0],lcs_calls=calls[1],group=group))
    branch = read(DATA/"fresh_branch.jsonl")
    free = read(DATA/"fresh_free.jsonl")
    for reverse,group in [(True,"reverse"),(False,"normal")]:
        for g in branch:
            state, prompt = controlled(ex,g,reverse)
            add(g,state,prompt,group)
    for g in free:
        add(g,Episode(ex),prompt_messages(g["question"]),"free")
    for g,state,prompt,expected in historical(ex):
        add(g,state,prompt,"natural",expected)
    assert len(free)==len(branch)==128
    assert stats["natural"]==Counter(rows=371,dag_calls=1762,lcs_calls=1803,shorter=36)
    assert len(states)==755 and len(set(g["question"] for g in labels))==627
    validate_states(states,8)
    tmp = DATA/"freeze_eval"
    tmp.mkdir()
    write(tmp/"states.jsonl",states)
    write(tmp/"gold.jsonl",labels)
    report = dict(states=len(states),questions=627,groups=stats,training_overlap=0,
                  inputs={p.name:sha(p) for p in (tmp/"gold.jsonl",tmp/"states.jsonl",
                          DATA/"fresh_manifest.json")},historical_sha256=sha(AUDIT),
                  code_sha256=sha(Path(__file__)))
    (tmp/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    tmp.rename(OUT)
    print(json.dumps(report))


if __name__=="__main__":
    build()
