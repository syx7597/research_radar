"""Check both training files independently of the construction code. No raw rows are written."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT/"data/dag_training_20261230"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def inspect():
    if not __debug__:
        raise RuntimeError("Use Python with checks enabled")
    summary = json.loads((DATA/"training/summary.json").read_text())
    for name,h in summary["input_and_corpus_hashes"].items():
        f = DATA/name if name.startswith("collector") else DATA/"training"/name
        assert digest(f)==h
    source = {r["id"]:r for i in range(4) for r in rows(DATA/f"collector_{i}.jsonl")}
    assert list(source)==[r["id"] for r in rows(DATA/"train_questions.jsonl")]
    questions = {r["id"]:r["question"] for r in rows(ROOT/"data/agent_feedback/train.gold.jsonl")}
    test = {r["question"] for r in rows(DATA/"evaluation/gold.jsonl")}
    assert len(source)==658 and len(questions)==5000 and len(test)==627
    assert not set(questions.values()) & test
    counts=Counter()
    unique=set()
    role_ids={role:set() for role in ("normal","reverse","real","success")}
    for g,l in zip(rows(DATA/"training/G.jsonl"), rows(DATA/"training/L.jsonl"), strict=True):
        assert g["id"]==l["id"]
        role,q = g["id"].split("/",1)
        assert q not in role_ids[role] and (q in source)==(role=="real")
        role_ids[role].add(q)
        unique.add(q)
        start = g["supervise"].index(True)
        assert start%2==0 and start==l["supervise"].index(True)
        assert g["messages"][:start]==l["messages"][:start]
        assert g["messages"][1]["content"]==questions[q]
        if role=="real":
            assert g["messages"][:start]==source[q]["messages"][:start]
        if role in ("success","normal"):
            assert g==l
        for key,row in [("G",g),("L",l)]:
            mask = row["supervise"]
            messages = row["messages"]
            assert len(mask)==len(messages)
            assert all(x==(i>=start and m["role"]=="assistant")
                       for i,(x,m) in enumerate(zip(mask,messages)))
            assert messages[-1]=={"role":"assistant","content":"Done."}
            assert '"finish"' in messages[-3]["content"] and mask[-3]
            assert len(messages)<=2+24*2+1
            if role!="success":
                counts[key+"_additional_calls"]+=sum(mask)-1
        counts["different_targets"]+=g["messages"][start:]!=l["messages"][start:]
        counts["shorter_targets"]+=sum(g["supervise"])<sum(l["supervise"])
        assert sum(g["supervise"])<=sum(l["supervise"])
        counts["records"]+=1
    assert role_ids["normal"]==role_ids["reverse"] and not (role_ids["normal"] & role_ids["success"])
    assert counts["records"]==summary["records"] and len(unique)==summary["distinct_training_questions"]
    for arm in ["G","L"]:
        assert counts[arm+"_additional_calls"]==sum(s.get(arm+"_calls",0) for s in summary["groups"].values())
    return dict(verified=True,role_sizes={k:len(v) for k,v in role_ids.items()},
                unique_train_questions=len(unique),all_train_evaluation_question_overlap=0,
                frozen_summary_sha256=digest(DATA/"training/summary.json"),**counts)


if __name__=="__main__":
    print(json.dumps(inspect(),indent=2))
