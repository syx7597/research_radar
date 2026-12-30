"""Replay paired KoPL continuations and publish only aggregate comparisons.

python3 -B -m experiments.dag_training.score --states states.jsonl --gold gold.jsonl \
  --pairs seed1=G1.jsonl,L1.jsonl seed2=G2.jsonl,L2.jsonl --out results
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from experiments.agent_feedback.compare import percentile
from experiments.agent_feedback.environment import Episode, MAX_CALLS, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.condition_consistency.executor import KoPLExecutor, compare_answers, validate_program
from experiments.dag_training.generate import _python_wording, _unique, validate_states
from experiments.recovery_ace.repair_dag import equal


ARMS = ("G", "L")
BOOT_SEED = 20261230
RESAMPLES = 5000
RATES = ("primary", "correct", "correct_expression", "finished", "reused_history",
         "correct_reuse", "any_invalid")
CALL_FIELDS = ("continuation_calls", "invalid_calls", "calls")
TOKENS = ("input_tokens", "generated_tokens", "total_tokens")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(executor, state, gold, row):
    """Re-execute the prompt history AND suffix, never trusting reported handles."""
    require(equal(state["id"], gold["id"]) and equal(state["id"], row["id"]), "Prediction ID mismatch")
    messages, events = row["messages"], row["events"]
    p, n = len(state["events"]), row["continuation_calls"]
    require(all(type(row.get(k)) is int and row[k] >= 0 for k in (*CALL_FIELDS, "prefix_calls")),
            "Invalid call counter")
    require(row["prefix_calls"] == p and p < MAX_CALLS and p + n == row["calls"] ==
            len(events) <= MAX_CALLS and len(messages) == 2 + 2 * len(events),
            "Inconsistent history, calls or remaining budget")
    require(messages[:2] == prompt_messages(gold["question"]) and
            messages[:2 + 2*p] == state["messages"] and equal(events[:p], state["events"]),
            "Question or frozen prefix differs")
    require(equal(row.get("remaining_calls", MAX_CALLS - p), MAX_CALLS - p),
            "Remaining call count differs")
    ep, wording = Episode(executor), []
    for i, event in enumerate(events):
        assistant, tool = messages[2 + 2*i:4 + 2*i]
        require(not ep.done and set(assistant) == set(tool) == {"role", "content"} and
                assistant.get("role") == "assistant" and
                isinstance(assistant.get("content"), str) and tool.get("role") == "tool",
                "Malformed turn or action after termination")
        observation = execute_response(ep, assistant["content"])
        saved = event["observation"]
        require(equal(json.loads(tool["content"], object_pairs_hook=_unique), saved),
                "Tool message differs from saved event")
        if not equal(ep.events[-1], event):
            # The generator may have read a historical Python 3.10 prefix on 3.12.
            # Never permit a change in a newly generated event or its feedback.
            require(i < p and not observation["ok"] and observation["error"] == "UnboundLocalError"
                    and _python_wording(saved.get("detail"), observation["detail"])
                    and equal(event, dict(ep.events[-1], observation=dict(observation, detail=saved["detail"]))),
                    f"Replay mismatch on call {i + 1}")
            wording.append(dict(call=i + 1, error="UnboundLocalError", saved_detail=saved["detail"],
                                replayed_detail=observation["detail"]))
        require(i >= p or not ep.done, "Cannot resume a terminal prefix")
    require(equal(row.get("replay_differences", []), wording), "Unverified prefix wording changes")
    require(ep.calls == row["calls"] and equal(ep.selected, row["selected_handle"]) and
            ep.prediction == row["prediction"], "Replay selection or prediction differs")
    require(sum(not e["observation"]["ok"] for e in ep.events[p:]) == row["invalid_calls"],
            "Only invalid continuation calls count")
    if "stop_reason" in row:
        reason = row["stop_reason"]
        require(reason in ("finished", "call_budget", "generation_budget", "context_budget")
                and (reason == "finished") == (ep.selected is not None)
                and (reason == "call_budget") == (ep.selected is None and ep.calls == MAX_CALLS),
                "Stop reason conflicts with submission or call count")
    return ep


def expressions(nodes, symbols):
    """Intern exact ordered subexpressions in one shared, per-question table."""
    ids = []
    for node in nodes:
        term = (node["function"], tuple(node["inputs"]), tuple(ids[d] for d in node["dependencies"]))
        ids.append(symbols.setdefault(term, len(symbols)))
    return ids


def lcs_length(ref, history):
    # Independent length-only dynamic program, with gaps on either side.
    prev = [0] * (len(history) + 1)
    for target in ref:
        cur = [0]
        for j, observed in enumerate(history):
            cur.append(prev[j] + 1 if target == observed else max(prev[j + 1], cur[-1]))
        prev = cur
    return prev[-1]


def score_one(executor, state, gold, row):
    ep = replay(executor, state, gold, row)
    symbols = {}
    ref = expressions(validate_program(gold["program"]), symbols)
    actual = expressions((vars(h) for h in ep.handles), symbols)
    # Rejected calls consume budget but produce no handle.
    h = sum(e["tool"] == "step" and e["observation"]["ok"] for e in state["events"])
    history = actual[:h]
    dag = 1 + len(set(ref) - set(history))
    lcs = 1 + len(ref) - lcs_length(ref, history)
    require(equal(gold["dag_calls"], dag) and equal(gold["lcs_calls"], lcs),
            "Frozen DAG or LCS budget disagrees with replay")

    finished = ep.selected is not None
    correct = finished and compare_answers(gold["answer"], ep.prediction)
    joint = correct and actual[ep.selected] == ref[-1]
    # Follow only the submitted result. A discarded operation cannot earn reuse.
    uses_history = []
    for i, handle in enumerate(ep.handles):
        uses_history.append(i < h or any(uses_history[j] for j in handle.dependencies))
    reused = finished and uses_history[ep.selected]
    metrics = dict(primary=joint and row["continuation_calls"] <= dag,
                   correct=correct, correct_expression=joint, finished=finished,
                   reused_history=reused, correct_reuse=correct and reused,
                   any_invalid=row["invalid_calls"] > 0)
    metrics.update({key: row[key] for key in CALL_FIELDS})
    metrics["prefix_wording_differences"] = len(row.get("replay_differences", []))
    if any(key in row for key in TOKENS):
        require(all(type(row.get(k)) is int and row[k] >= 0 for k in TOKENS[:2]),
                "Invalid or incomplete token counts")
        generated = row["generated_tokens"]
        require(generated <= min(2048, 192 * row["continuation_calls"])
                and (row.get("stop_reason") != "generation_budget" or generated == 2048),
                "Generation token budget differs")
        total = row["input_tokens"] + row["generated_tokens"]
        require(equal(row.get("total_tokens", total), total), "Token total differs")
        metrics.update(input_tokens=row["input_tokens"], generated_tokens=row["generated_tokens"],
                       total_tokens=total)
    return metrics


def paired(deltas, rate):
    """Keep both arms and all seeds attached to the same resampled question."""
    scale = (100 if rate else 1) / len(deltas)
    unit = "pp" if rate else "mean"
    rng = random.Random(BOOT_SEED)
    if min(deltas) == max(deltas):
        samples = [scale * sum(deltas)]
    else:
        samples = sorted(scale * sum(rng.choices(deltas, k=len(deltas))) for _ in range(RESAMPLES))
    return {f"delta_{unit}": scale * sum(deltas),
            f"ci95_{unit}": [percentile(samples, p) for p in (0.025, 0.975)]}


def summarize(scored, gold, indices):
    """A question may have several states with distinct condition-specific IDs."""
    clusters = {}
    for i in indices:
        clusters.setdefault(gold[i]["question"], []).append(i)

    def aggregate(observations):
        counts = {key: sum(r[key] for r in observations) for key in observations[0]}
        n = len(observations)
        return dict(observations=n, totals=counts, rates={k: counts[k]/n for k in RATES},
                    means={k: v/n for k, v in counts.items() if k not in RATES})

    per_seed = {}
    for tag, arms in scored.items():
        by_arm = {a: aggregate([arms[a][i] for i in indices]) for a in ARMS}
        for key in RATES:
            diff = [arms["G"][i][key] - arms["L"][i][key] for i in indices]
            by_arm.setdefault("G_minus_L", {})[key] = dict(
                wins=diff.count(1), ties=diff.count(0), losses=diff.count(-1),
                delta_pp=100 * sum(diff) / len(indices))
        per_seed[tag] = by_arm
    pooled = {a: aggregate([arms[a][i] for arms in scored.values() for i in indices]) for a in ARMS}
    contrasts = {}
    for key in pooled["G"]["totals"]:
        diffs = [sum(arms["G"][i][key] - arms["L"][i][key]
                     for i in group for arms in scored.values()) / (len(scored) * len(group))
                 for group in clusters.values()]
        contrasts[key] = paired(diffs, key in RATES)
    return dict(questions=len(clusters), states=len(indices), arms=pooled, by_seed=per_seed,
                G_minus_L=contrasts)


def evaluate(executor, states, gold, predictions):
    validate_states(states, 1)
    ids = [r["id"] for r in states]
    require(equal([g["id"] for g in gold], ids) and predictions, "Gold coverage or order differs")
    groups = {}
    for i, row in enumerate(gold):
        require(isinstance(row.get("group"), str) and row["group"], "Missing group")
        require(isinstance(row.get("question"), str) and row["question"], "Missing question")
        groups.setdefault(row["group"], []).append(i)
    scored = {}
    for tag, arms in predictions.items():
        require(set(arms) == set(ARMS), "Both G and L predictions are required")
        scored[tag] = {}
        for arm in ARMS:
            rows = arms[arm]
            require(equal([r["id"] for r in rows], ids), f"{tag} {arm} coverage or order differs")
            scores = []
            for i, (s, g, r) in enumerate(zip(states, gold, rows), 1):
                try:
                    scores.append(score_one(executor, s, g, r))
                except (ValueError, KeyError, TypeError, IndexError) as err:
                    raise ValueError(f"{tag} {arm} row {i}: {err}") from err
            scored[tag][arm] = scores
    require(len({tuple(m) for arms in scored.values() for rows in arms.values() for m in rows}) == 1,
            "Token fields missing from part of the evaluation")
    return dict(primary="correct answer and ordered reference expression with continuation_calls <= dag_calls",
                reuse="submitted handle or its ancestors include a successful pre-handoff result",
                bootstrap=dict(unit="question", seed=BOOT_SEED, resamples=RESAMPLES,
                               method="percentile 95% after averaging paired G-L differences over seeds and states per exact question",
                               descriptive_counts="arm rates and per-seed wins are by state, not question cluster",
                               scope="conditional on the evaluated checkpoints and selected questions"),
                replayed_rows=len(ids)*len(ARMS)*len(predictions),
                all=summarize(scored, gold, range(len(ids))),
                groups={g: summarize(scored, gold, indices) for g, indices in groups.items()})


def parse_pairs(specs):
    pairs = {}
    for spec in specs:
        tag, sep, files = spec.partition("=")
        paths = files.split(",")
        require(sep and tag and tag not in pairs and len(paths) == 2 and all(paths),
                "Expected unique TAG=G.jsonl,L.jsonl pairs")
        pairs[tag] = dict(zip(ARMS, map(Path, paths)))
    all_paths = [path.resolve() for arms in pairs.values() for path in arms.values()]
    require(len(set(all_paths)) == len(all_paths), "Reused prediction file")
    return pairs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--pairs", nargs="+", metavar="TAG=G.jsonl,L.jsonl", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    hashes = {}

    def read(path, name):
        data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return [json.loads(line, object_pairs_hook=_unique) for line in data.splitlines()]

    pairs = parse_pairs(args.pairs)
    states, gold = read(args.states, "states"), read(args.gold, "gold")
    predictions = {tag: {a: read(path, f"{tag}.{a}") for a, path in arms.items()}
                   for tag, arms in pairs.items()}
    ex = KoPLExecutor(Path(__file__).resolve().parents[2] / "datasets/kqa_pro/kb.json")
    report = evaluate(ex, states, gold, predictions)
    report["input_sha256"] = hashes
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(questions=report["all"]["questions"], replayed=report["replayed_rows"],
                          primary_G_minus_L_by_group={k: v["G_minus_L"]["primary"]
                                                      for k, v in report["groups"].items()})))


if __name__ == "__main__":
    main()
