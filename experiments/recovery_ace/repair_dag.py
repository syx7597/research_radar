"""Offline KoPL supervision construction at fixed handoffs. No model inference.

Run with PYTHONHASHSEED=20261003 python -B -m experiments.recovery_ace.repair_dag
 --root <original project> --protocol <PROTOCOL.md> --out <fresh directory>.
The source tree is read only. Only historical public splits below can be opened.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

from experiments.agent_feedback.environment import Episode, MAX_CALLS, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.condition_consistency.executor import KoPLExecutor, compare_answers, validate_program

OFFSETS = (0, 2, 4, 8)
STRATEGIES = ("restart", "prefix", "ordered", "dag")
PROTOCOL = "739782635cca9df4fcd36af0e327c26e39d2d4b211196273782657d2268f3599"
D = "data/agent_feedback/"
R = "results/agent_feedback/"
P = R+"rebuild_20261130_v2/same_state_recheck_v1/"
TRAIN = R+"initial_train_v1.jsonl"
TRAIN_SHA = "568fdd5c6eb74bc22c3b0bcc3b7ae9a057a34add62a6aca703c53ec65318b2e6"
KB = "datasets/kqa_pro/kb.json"
BASE = "external/kqa_pro_baselines/"
PIN = {
    KB:"04da7408320c5cb7023c44372cce32846d56d369d8865d2e61a18c3956661a7c",
    BASE+"Program/executor_rule.py":"eca7bfdd6c4a8648de186e4922e0e4be09c9f64bb8aa1b066e5d542336e54dc6",
    BASE+"utils/value_class.py":"83dcc227b5028dcc8835b68cc88ebc23d8a47c2c5b0259a5ce4adfd3451631a6",
    BASE+"evaluate.py":"94eb964ea460663cef58f91ce2e75caca418ec49aae76d58c6268d685130242e",
    D+"train.gold.jsonl":"2c1d811e95c17a58000bff0aa601b5fa7e2d6337aab58685aebd86ff50f8896c",
    D+"dev.gold.jsonl":"864bcb1755bc8b70943e72771d8a27455698bcf923cbaee6bf24b36edd7847b8",
    D+"same_state_v1/pool.gold.jsonl":"24e27bd49e1e50e9fda659d9045925290de47221c62f47b318fbfc26a7fadc74",
    D+"recovery.audit.jsonl":"af439cd94d15a4d60ace3d4540796367f9ae35412bec1d20da34a7988b6881bd",
    D+"recovery.recovery.jsonl":"291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88",
    R+"initial_dev_v1.jsonl":"e6130169940f5b8efdc5085266a08bd87dda6e32aefb96925ad7c06a7e9def2e",
    P+"collector_0.jsonl":"19fa2744da4abe1317dc0faf0896d3302293e94794cd5a6e402c5e507d758f07",
    P+"collector_1.jsonl":"832d81967eebd15fbe3be6122f13450f221b76dc3043cf1217efe258949ad08c",
}
CODE = {
    "experiments/agent_feedback/environment.py":"adb81075b2e0db337f06e9afeb78116e384bb18151d6d12aecbd6ab0f4594db2",
    "experiments/agent_feedback/inference.py":"c16a656cb971b38c3edd723b970662b198b5805b697fa13fd05def1319fffa28",
    "experiments/condition_consistency/executor.py":"63601ff84e5f3ffdf93e6810f95d38934ffa6cc5923a0b5a92a1775ecdc2f8fc",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def key(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def equal(a, b):
    """Exact internal typed comparison, preserving entity, fact and value order."""
    if type(a) is not type(b):
        return False
    if a is b:
        return True
    if a is None or isinstance(a, (bool, date, int, float, str)):
        return a == b
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if type(a).__name__ == "ValueClass":
        return equal(vars(a), vars(b))  # includes the unit ignored by ValueClass.__eq__
    raise TypeError(type(a).__name__)


class Expressions:
    """Hash-consed ordered expressions. A digest match alone cannot join two nodes."""
    def __init__(self):
        self.table = defaultdict(dict)
        self.index = 0

    def add(self, handle, expressions):
        deps = [expressions[j] for j in handle.dependencies]
        digest = key([handle.function, handle.inputs, [d for d, _ in deps]])
        signature = handle.function, tuple(handle.inputs), tuple(i for _, i in deps)
        bucket = self.table[digest]
        if signature not in bucket:
            bucket[signature] = self.index
            self.index += 1
        return digest, bucket[signature]

    def build(self, handles):
        out = []
        for handle in handles:
            out.append(self.add(handle, out))
        return out


def reference(ex, gold):
    try:
        program = validate_program(gold["program"])
    except (KeyError, IndexError, ValueError, TypeError):
        return None, "invalid_reference"
    ref = Episode(ex)
    for node in program:
        if not ref.step(**node)["ok"]:
            return None, "reference_step_failed"
    if not ref.finish(len(program)-1)["ok"]:
        return None, "reference_finish_failed"
    if not compare_answers(gold["answer"], ref.prediction):
        return None, "reference_wrong_answer"
    return ref, None


def match_event(old, new):
    if old == new:
        return "exact"
    a, b = old["observation"], new["observation"]
    if (not a["ok"] and not b["ok"] and "detail" in a and "detail" in b
            and {**old, "observation": {**a, "detail": b["detail"]}} == new):
        return "detail"
    return "different"


def replay(ex, raw, gold, anchor=False):
    """Verify the complete I episode, or only the actual prefix of a training pair."""
    history = raw["events"]
    messages = raw["messages"]
    if anchor:
        n = raw["selection"]["shared_prefix_calls"] + 1
        history, messages = history[:n], messages[:2+2*n]
    require(messages[:2] == prompt_messages(gold["question"]), "Question mismatch")
    require(len(messages) == 2+2*len(history), "Message count")
    ep, status, details = Episode(ex), "exact", Counter()
    for i, expected in enumerate(history):
        a, t = messages[2+2*i:4+2*i]
        require(not ep.done and a["role"] == "assistant" and t["role"] == "tool", "Malformed episode")
        require(json.loads(t["content"]) == expected["observation"], "Saved tool mismatch")
        execute_response(ep, a["content"])
        kind = match_event(expected, ep.events[-1])
        if kind == "different":
            return None, kind, {"event": i, "reason": "replay_event_mismatch"}
        if kind == "detail":
            details[expected["observation"]["error"]] += 1
            status = kind
    if not anchor and (raw["calls"] != ep.calls or raw["prediction"] != ep.prediction):
        return None, "different", {"reason": "replay_result_mismatch"}
    return ep, status, dict(details)


def common(history, ref):
    k = 0
    for a, b in zip(history, ref):
        if not a["observation"]["ok"] or a["tool"] != b["tool"] or a["arguments"] != b["arguments"]:
            break
        k += 1
    return k


def handoff(ep, k, t, anchor=False):
    h = k+1+t
    if h > len(ep.events):
        return None, "missing_position"
    if h >= MAX_CALLS or (h == len(ep.events) and (ep.done or not anchor)):
        return None, "terminal"
    state = Episode(ep.executor)
    state.calls = h
    state.events = ep.events[:h]
    n = sum(x["tool"] == "step" and x["observation"]["ok"] for x in state.events)
    state.handles = ep.handles[:n]
    return state, None


def repair(state, reference_state, k, answer, strategy):
    """Return verified extra calls, including finish, plus observable reuse provenance."""
    require(strategy in STRATEGIES and not state.done, "Unknown arm or terminal state")
    ref = reference_state.handles
    # Read-only execution, so shallow lists suffice. Do not mutate the handed-off history.
    ep = copy(state)
    ep.events, ep.handles = state.events.copy(), state.handles.copy()
    # Unlimited offline probe for exact required calls, separately tested against the real cap.
    ep.max_calls = state.calls + len(ref) + 1
    pool = Expressions()
    expr = pool.build(ep.handles)
    wanted = pool.build(ref)
    original_count = len(expr)
    by_expr = defaultdict(list)
    for u, x in enumerate(expr):
        by_expr[x].append(u)
    mapping, late, cached, executed, witness = [], 0, 0, 0, []
    cursor = 0
    stopped = False
    def matches(j, u):
        return expr[u] == wanted[j] and equal(ep.handles[u].value, ref[j].value)
    for j, needed in enumerate(ref):
        selected = None
        if strategy == "prefix" and j < k:
            selected = j
        elif strategy == "ordered" and not stopped:
            selected = next((u for u in range(cursor, original_count) if matches(j,u)), None)
            if selected is None:
                stopped = True
            else:
                cursor = selected+1
        elif strategy == "dag":
            selected = next((u for u in by_expr[wanted[j]] if matches(j,u)), None)
        if selected is None:
            deps = [mapping[d] for d in needed.dependencies]
            obs = ep.step(needed.function, needed.inputs, deps)
            require(obs["ok"], "New reference operation failed")
            selected = obs["handle"]
            expr.append(pool.add(ep.handles[-1], expr))
            by_expr[expr[-1]].append(selected)
            executed += 1
            origin = "new"
        elif selected < original_count:
            if j >= k and selected >= k:
                late += 1
                origin = "late"
            elif j >= k:
                cached += 1
                origin = "prefix_duplicate_expression"
            else:
                origin = "prefix"
        else:
            cached += 1
            origin = "new_duplicate_expression"
        require(matches(j,selected), "Internal value or expression mismatch")
        mapping.append(selected)
        witness.append([j, selected, origin])
    out = ep.finish(mapping[-1])
    require(out["ok"] and ep.done and expr[ep.selected] == wanted[-1]
            and ep.prediction == reference_state.prediction and compare_answers(answer, ep.prediction),
            "Finish, expression or answer mismatch")
    calls = ep.calls-state.calls
    require(calls == executed+1, "Call tally mismatch")
    return {"calls": calls, "fits": calls <= MAX_CALLS-state.calls, "late": late, "cached": cached,
            "witness": witness, "suffix_sha256": key(ep.events[state.calls:])}


def skeleton(gold):
    return tuple((x["function"], tuple(x["dependencies"])) for x in gold["program"])


def evaluate(ex, group, raw, gold, seen, anchor=False):
    prog = gold["program"]
    base = {"qid": key(raw["id"])[:18], "group": group, "steps":len(prog),
            "shape": "multi_input" if any(len(s["dependencies"])>1 for s in prog) else "unary_or_nullary",
            "seen_skeleton": skeleton(gold) in seen}
    ep, mode, diff = replay(ex, raw, gold, anchor)
    base.update(replay=mode, replay_notes=diff)
    reason = "replay_mismatch" if ep is None else None
    if ep is not None:
        ref, reason = reference(ex, gold)
        if ref:
            k = common(ep.events,ref.events)
            if k >= len(ep.events) or k >= len(ref.events):
                reason = "no_divergence"
            elif anchor:
                require(k == raw["selection"]["shared_prefix_calls"], "Anchor k differs")
            base.update(k=k,history_calls=ep.calls,reference_expression=Expressions().build(ref.handles)[-1][0])
    for t in ((0,) if anchor else OFFSETS):
        row = dict(base,t=t)
        if reason:
            yield dict(row,status=reason)
            continue
        state, exclude = handoff(ep,k,t,anchor)
        if state is None:
            yield dict(row,status=exclude)
            continue
        result = {s:repair(state,ref,k,gold["answer"],s) for s in STRATEGIES}
        calls = [result[s]["calls"] for s in STRATEGIES]
        require(calls == sorted(calls, reverse=True), "Savings invariant violated")
        yield dict(row,status="eligible",remaining=MAX_CALLS-state.calls,
                   handoff_calls=state.calls,results=result)


def stats(rows):
    ok = [r for r in rows if r["status"]=="eligible"]
    n = len(ok)
    reasons = Counter(("rejected_detail_changed" if r["replay"]=="detail" else r["status"]) for r in rows)
    data = {"assigned":len(rows),"eligible":n,"status":dict(Counter(r["status"] for r in rows))}
    if not ok:
        return data
    by_arm = {}
    for s in STRATEGIES:
        arm = [q["results"][s] for q in ok]
        fits = sum(r["fits"] for r in arm)
        by_arm[s] = {"fits":fits,"fits_pct_eligible":round(100*fits/n,4),
                     "fits_pct_all":round(100*fits/len(rows),4),"total":sum(x["calls"] for x in arm),
                     "mean":round(statistics.mean(x["calls"] for x in arm),5)}
    data["arms"] = by_arm
    for s in STRATEGIES[:-1]:
        savings = [q["results"][s]["calls"]-q["results"]["dag"]["calls"] for q in ok]
        data[s+"_vs_dag"] = {"saved":sum(savings),"lower":sum(x>0 for x in savings),
                              "mean":round(statistics.mean(savings),5),
                              "extra_fits":by_arm["dag"]["fits"]-by_arm[s]["fits"],
                              "histogram":dict(Counter(savings))}
    data["reuse"] = dict(Counter("both" if a["late"] and a["cached"] else "late" if a["late"]
                                 else "repeat" if a["cached"] else "none" for a in (x["results"]["dag"] for x in ok)))
    return data


def aggregate(rows):
    out={}
    for t in sorted(set(x["t"] for x in rows)):
        sub = [x for x in rows if x["t"]==t]
        strict = [dict(x,status="detail_mismatch") if x["replay"]=="detail" else x for x in sub]
        ok = [r for r in strict if r["status"]=="eligible"]
        example = {}
        categories = {"saved":lambda a:a["dag"]["calls"] < a["prefix"]["calls"],
                      "extra_over_ordered":lambda a:a["dag"]["calls"] < a["ordered"]["calls"],
                      "tied_ordered":lambda a:a["dag"]["calls"]==a["ordered"]["calls"],
                      "no_saving":lambda a:a["dag"]["calls"]==a["prefix"]["calls"],
                      "budget_insufficient":lambda a:not a["dag"]["fits"]}
        for tag, test in categories.items():
            example[tag]=next((r["qid"] for r in ok if test(r["results"])),None)
        strata = {}
        for tag,pred in [("no_shared", lambda x:x.get("k")==0), ("shared", lambda x:x.get("k",0)>0),
                ("multi_input", lambda x:x["shape"]=="multi_input"),("unary_or_nullary",lambda x:x["shape"]!="multi_input"),
                ("seen",lambda x:x["seen_skeleton"]),("unseen",lambda x:not x["seen_skeleton"])]:
            strata[tag]=stats([x for x in strict if pred(x)])
        out[str(t)]={"strict":stats(strict),"detail_sensitivity":stats(sub),"strict_strata":strata,
                     "first_cases_in_id_order":example}
    return out


def rows(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads,f)


def indexed(path):
    data=list(rows(path))
    result={x["id"]:x for x in data}
    require(len(data)==len(result),"Duplicate IDs")
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","protocol","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    root=args.root.resolve()
    out=args.out.resolve()
    require(not out.is_relative_to(root) and not out.exists(), "Use a new path outside the original project")
    require(sha(args.protocol)==PROTOCOL and MAX_CALLS==24 and os.getenv("PYTHONHASHSEED")=="20261003",
            "Protocol, call limit or seed mismatch")
    pins=dict(PIN)
    if (root/TRAIN).is_file():
        pins[TRAIN]=TRAIN_SHA
    for path, h in pins.items():
        require(sha(root/path)==h,"Unexpected input: "+path)
    src=Path(__file__).resolve().parents[2]
    for path,h in CODE.items():
        require(sha(src/path)==h,"Changed implementation: "+path)
    # The official comparator imports from the project's external/ directory.
    for rel in (BASE+"evaluate.py", BASE+"Program/executor_rule.py", BASE+"utils/value_class.py"):
        require(sha(src/rel)==PIN[rel],"Loaded engine mismatch: "+rel)
    train=indexed(root/(D+"train.gold.jsonl"))
    seen={skeleton(g) for g in train.values()}
    ledger=indexed(root/(D+"recovery.audit.jsonl"))
    require(ledger.keys()==train.keys() and len(train)==5000,"Historical training coverage")
    pairs=indexed(root/(D+"recovery.recovery.jsonl"))
    require(pairs.keys()=={q for q,r in ledger.items() if r["status"]=="accepted"},"Anchor identity")
    history={"ledger":dict(Counter(x.get("reason","accepted") for x in ledger.values())),
             "combined_rollout_available":TRAIN in pins,"combined_expected_sha256":TRAIN_SHA}
    ex=KoPLExecutor(root/KB,source_root=root/BASE)
    sources=[("rebuild_pool",D+"same_state_v1/pool.gold.jsonl",[P+"collector_0.jsonl",P+"collector_1.jsonl"],2400),
             ("original_dev",D+"dev.gold.jsonl",[R+"initial_dev_v1.jsonl"],500),
             ("historical_anchors",D+"train.gold.jsonl",[D+"recovery.recovery.jsonl"],418)]
    if TRAIN in pins:
        sources.append(("original_train",D+"train.gold.jsonl",[TRAIN],5000))
    report={"method":"offline_target_construction_only","protocol_sha256":PROTOCOL,"script_sha256":sha(__file__),
            "inputs_sha256":pins,"code_sha256":CODE,"python":sys.version.split()[0],"historical":history,
            "offsets":OFFSETS,"primary_offset":4,"max_calls":MAX_CALLS,"groups":{}}
    allrows=[]
    used=set()
    for name,gf,paths,n in sources:
        gold=indexed(root/gf)
        records=[q for path in paths for q in rows(root/path)]
        anchor=name=="historical_anchors"
        require(len(records)==n and len({q["id"] for q in records})==n and
                {q["id"] for q in records}==(pairs.keys() if anchor else gold.keys()), "Incomplete source")
        if name in ("rebuild_pool","original_dev"):
            require(not set(gold)&(set(train)|used),"Unexpected overlap")
            used.update(gold)
        results=[]
        for r in sorted(records,key=lambda q:q["id"]):
            g=gold[r["id"]]
            if not anchor and compare_answers(g["answer"],r["prediction"]):
                continue
            results.extend(evaluate(ex,name,r,g,seen,anchor))
        allrows.extend(results)
        subset=results[::1 if anchor else len(OFFSETS)]
        summary = {"source":n,"failed_or_anchors":len(subset),"replay":dict(Counter(x["replay"] for x in subset)),
                   "offsets":aggregate(results)}
        report["groups"][name]=summary
        print(name,n,len(subset),summary["replay"],summary["offsets"]["0" if anchor else "4"]["strict"],flush=True)
    out.mkdir(mode=0o700,parents=True)
    with (out/"states.jsonl").open("x",encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    report["states_sha256"]=sha(out/"states.jsonl")
    with (out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2);f.write("\n")


if __name__=="__main__":
    main()
