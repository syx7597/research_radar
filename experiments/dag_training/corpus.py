"""Shared pre-action states, fully supervised suffixes. Build on the collection host."""
from collections import Counter
from copy import copy
import hashlib
import json
import os
from pathlib import Path

from experiments.agent_feedback.environment import Episode, call_message, prompt_messages
from experiments.agent_feedback.recovery import append_action
from experiments.dag_training.collect import DATA, QUESTIONS, SLICES, read, write, sha, prepare
from experiments.dag_training.fresh import branches
from experiments.dag_training import lcs
from experiments.recovery_ace import repair_dag as dag

TRAIN = Path("data/agent_feedback")
ARMS = ("G", "L")


def sortkey(role, name):
    return hashlib.sha256(("dag_training_20261230/"+role+"/"+name).encode()).hexdigest()


def checked(path):
    assert sha(path) == dag.PIN[str(path)], path
    return read(path)


def controlled(ex, gold, reverse):
    """Stop immediately before the first binary operation. Remap internal branch references."""
    left, right = branches(gold["program"])
    state, mapping = Episode(ex), {}
    prompt = prompt_messages(gold["question"])
    mask = [False, False]
    order = right+left if reverse else list(range(len(left)+len(right)))
    for j in order:
        action = gold["program"][j]
        translated = dict(action, dependencies=[mapping[d] for d in action["dependencies"]])
        obs = append_action(prompt,mask,state,call_message("step",translated)["content"],False)
        assert obs["ok"] and obs["handle"] == len(mapping)
        mapping[j] = obs["handle"]
    assert not any(mask) and not state.done
    return state, prompt


def graph_suffix(state, ref, k, answer):
    """Replay the frozen graph construction witness and materialize only its new calls."""
    proof = dag.repair(state,ref,k,answer,"dag")
    if not proof["fits"]:
        return proof
    ep = copy(state)
    ep.handles, ep.events = list(state.handles), list(state.events)
    messages, mask, mapped = [], [], []

    def action(name, args):
        obs = append_action(messages,mask,ep,call_message(name,args)["content"],True)
        assert obs["ok"]
        return obs

    for j, u, origin in proof["witness"]:
        assert j == len(mapped)
        node = ref.handles[j]
        if origin == "new":
            call = dict(function=node.function, inputs=node.inputs,
                        dependencies=[mapped[d] for d in node.dependencies])
            obs = action("step",call)
            assert obs["handle"] == u
        assert dag.equal(ep.handles[u].value,node.value)
        mapped.append(u)
    action("finish",{"answer_handle":mapped[-1]})
    assert ep.done and ep.prediction == ref.prediction
    assert dag.key(ep.events[state.calls:]) == proof["suffix_sha256"]
    assert len(messages) == 2*proof["calls"] and ep.calls <= dag.MAX_CALLS
    return dict(proof,messages=messages+[{"role":"assistant","content":"Done."}],
                supervise=mask+[True])


def targets(state, ref, gold):
    k = dag.common(state.events,ref.events)
    g = graph_suffix(state,ref,k,gold["answer"])
    l = lcs.repair(state,ref,k,gold["answer"])
    assert g["calls"] <= l["calls"]
    return {"G":g,"L":l}


def paired(items, stats, role, gold, state, prompt, ref):
    arms = targets(state,ref,gold)
    if not all(a["fits"] for a in arms.values()):
        return False
    bundle = {}
    for arm, target in arms.items():
        bundle[arm] = dict(id=role+"/"+gold["id"],messages=prompt+target["messages"],
                           supervise=[False]*len(prompt)+target["supervise"])
        assert bundle[arm]["supervise"][-1]
        stats[role][arm+"_calls"] += target["calls"]
    stats[role]["rows"] += 1
    stats[role]["different"] += arms["G"]["suffix_sha256"] != arms["L"]["suffix_sha256"]
    stats[role]["shorter"] += arms["G"]["calls"] < arms["L"]["calls"]
    if role == "reverse":
        assert arms["G"]["calls"] < arms["L"]["calls"]
    if role == "normal":
        assert bundle["G"] == bundle["L"]
    items.append(bundle)
    return True


def recaptured(ex, q, gold, items, stats):
    reasons, pins = Counter(), {}
    for i, (offset, count) in enumerate(SLICES):
        path = DATA/f"collector_{i}.jsonl"
        runtime = json.loads(path.with_suffix(".runtime.json").read_text())
        assert runtime["status"] == "completed" and runtime["selected_questions"] == count
        rows = read(path)
        pins[path.name] = sha(path)
        for raw, expected in zip(rows,q[offset:offset+count],strict=True):
            assert raw["id"] == expected["id"]
            g = gold[raw["id"]]
            ep, mode, _ = dag.replay(ex,raw,g)
            if mode != "exact":
                reasons["replay_"+mode] += 1
                continue
            if dag.compare_answers(g["answer"],ep.prediction):
                reasons["now_correct"] += 1
                continue
            ref, error = dag.reference(ex,g)
            if error:
                reasons[error] += 1
                continue
            k = dag.common(ep.events,ref.events)
            if k >= min(len(ep.events),len(ref.events)):
                reasons["no_divergence"] += 1
                continue
            state, error = dag.handoff(ep,k,4)
            if error:
                reasons[error] += 1
                continue
            prompt = raw["messages"][:2+2*state.calls]
            if not paired(items,stats,"real",g,state,prompt,ref):
                reasons["budget"] += 1
                continue
            reasons["paired"] += 1
            stats["real"]["k_zero"] += k == 0
    assert sum(reasons.values()) == len(q) and reasons["paired"] > 0
    return reasons,pins


def static_examples(ex, gold, excluded, items, stats):
    selected = set()
    for name in sorted(gold,key=lambda x:sortkey("controlled_train",x)):
        g = gold[name]
        if name in excluded or not branches(g["program"]):
            continue
        ref, error = dag.reference(ex,g)
        if error:
            continue
        expr = dag.Expressions().build(ref.handles)
        if len(set(expr)) != len(expr):
            continue
        for reverse, role in [(True,"reverse"),(False,"normal")]:
            state, prompt = controlled(ex,g,reverse)
            assert paired(items,stats,role,g,state,prompt,ref)
        selected.add(name)
        if len(selected) == 256:
            break
    assert len(selected) == 256
    path = TRAIN/"train.success.jsonl"
    assert sha(path) == "e657aac461410424115355ad4868cc8d8d4988ae59f59757b008d4cf9e941598"
    success = [r for r in read(path) if r["id"] not in selected|excluded]
    for r in sorted(success,key=lambda row:sortkey("success",row["id"]))[:256]:
        assert r["id"] in gold and r["correct"]
        assert r["messages"][:2] == prompt_messages(gold[r["id"]]["question"])
        example = dict(id="success/"+r["id"],messages=r["messages"],supervise=r["supervise"])
        items.append({arm:example for arm in ARMS})
        stats["success"]["rows"] += 1
    assert len(selected) == stats["success"]["rows"] == 256


def build():
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="20261003":
        raise RuntimeError("Run with PYTHONHASHSEED=20261003 and checks enabled")
    os.umask(0o077)
    prepare()
    out = DATA/"training"
    assert not out.exists() and sha(Path(dag.KB)) == dag.PIN[dag.KB]
    ex = dag.KoPLExecutor(dag.KB)
    gold = {r["id"]:r for r in checked(TRAIN/"train.gold.jsonl")}
    q = read(QUESTIONS)
    items = []
    stats = {r:Counter() for r in ("real","normal","reverse","success")}
    reasons, pins = recaptured(ex,q,gold,items,stats)
    static_examples(ex,gold,{r["id"] for r in q},items,stats)
    items.sort(key=lambda row:sortkey("shuffle",row["G"]["id"]))
    names = [r["G"]["id"] for r in items]
    assert len(set(names)) == len(items) == reasons["paired"]+768
    assert all(r["G"]["id"] == r["L"]["id"] for r in items)
    ids = {n.split("/",1)[1] for n in names}
    assert ids <= set(gold) and len(ids) == len(items)-256
    tmp = DATA/"building"
    tmp.mkdir(mode=0o700)
    for arm in ARMS:
        path = tmp/f"{arm}.jsonl"
        write(path,[r[arm] for r in items])
        pins[path.name] = sha(path)
    report = dict(candidates=len(q), selection=reasons, groups=stats, records=len(items),
                  distinct_training_questions=len(ids), input_and_corpus_hashes=pins,
                  order_sha256=dag.key(names), code_sha256=sha(Path(__file__)))
    (tmp/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    tmp.rename(out)
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    build()
