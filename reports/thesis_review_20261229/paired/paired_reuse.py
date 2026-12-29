"""Post-hoc paired trace audit. Run from the project root, no model or KB needed.

python3 cache/review_20261229/paired/paired_reuse.py > cache/review_20261229/paired/summary.json

Inputs are bound to the frozen independent review. No record, answer or prompt
is exported. The new comparison does not change the registered endpoint.
"""
import json
import hashlib
from collections import Counter
from pathlib import Path


ROOT = Path("data/ace_20261212_v1")
REVIEW = Path("results/agent_feedback/ace_20261212_v1/independent_final_review.json")
EXPECTED = "7f884f4b4164026d280570074f0d59c832083ec7c4fe1010782f8645d0bcb8ad"
N, D = "clean", "divergent"
SEEDS = (20261003, 20261004)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(review, pins, name):
    path = ROOT / name
    data = path.read_bytes()
    pins[str(path)] = digest(data)
    require(pins[str(path)] == review["verified_sha256"][str(path)], "Input identity changed")
    return [json.loads(line) for line in data.splitlines()]


def backward(events):
    """Walk the graph backwards from the submitted answer to all ancestors."""
    if events[-1]["tool"] != "finish" or not events[-1]["observation"]["ok"]:
        return set()
    graph = {e["observation"]["handle"]: e["arguments"]["dependencies"]
             for e in events if e["tool"] == "step" and e["observation"]["ok"]}
    pending = [events[-1]["arguments"]["answer_handle"]]
    seen = set()
    while pending:
        h = pending.pop()
        if h not in seen:
            seen.add(h)
            pending.extend(graph[h])
    return seen


def forward(events):
    """Independently propagate every successful node's ancestor set in call order."""
    store = []
    for j, e in enumerate(events):
        if not e["observation"]["ok"]:
            continue
        if e["tool"] == "finish":
            require(j == len(events)-1, "Continuation past finish")
            return store[e["arguments"]["answer_handle"]]
        require(e["tool"] == "step" and e["observation"]["handle"] == len(store),
                "Unexpected result handle")
        touched = {len(store)}
        for h in e["arguments"]["dependencies"]:
            require(0 <= h < len(store), "Missing dependency")
            touched.update(store[h])
        store.append(touched)
    return set()


def analyze():
    review_data = REVIEW.read_bytes()
    require(digest(review_data) == EXPECTED, "Review mismatch")
    review = json.loads(review_data)
    require(review["status"] == "verified" and review["selected_pairs"] == 280, "Incomplete review")
    pins = {}
    rows = lambda name: read_inputs(review, pins, name)
    states = rows("accepted.states.jsonl")
    scores = rows("outcomes.private.jsonl")
    require(len(states) == 560 and len(scores) == len({s["id"] for s in scores}) == 280,
            "Incomplete or duplicate question inventory")
    pairs = []
    for j, score in enumerate(scores):
        n, d = states[2*j:2*j+2]
        require(n["id"] == d["id"] == score["id"] and n["condition"] == N and d["condition"] == D,
                "State order mismatch")
        require(n["events"] == d["events"][:-1] and n["messages"] == d["messages"][:-2]
                and n["remaining_calls"] == d["remaining_calls"]
                and n["remaining_generated_tokens"] == d["remaining_generated_tokens"],
                "Conditions not paired")
        require(all(e["tool"] == "step" and e["observation"]["ok"] and e["observation"]["handle"] == i
                    for i, e in enumerate(n["events"])), "Unexpected N prefix")
        latest_n = n["events"][-1]["observation"]["handle"]
        extra = d["events"][-1]
        if extra["observation"]["ok"]:
            require(extra["tool"] == "step" and extra["observation"]["handle"] == latest_n+1,
                    "D created a nonconsecutive result")
            pairs.append((j, latest_n, latest_n+1))
    require(len(pairs) == 272, "Inconsistent eligible subgroup")
    arms, pooled = {}, {}
    for group in "ACE":
        total = Counter()
        for seed in SEEDS:
            arm = f"{group}_{seed}"
            preds = rows(f"outputs/{arm}_part0.jsonl") + rows(f"outputs/{arm}_part1.jsonl")
            require(len(preds) == len(states), "Missing predictions")
            lineage, check_totals = [], Counter()
            for i, (row, state) in enumerate(zip(preds, states)):
                h = state["condition"]
                k = state["prefix_calls"]
                require(row["id"] == state["id"] and row["arm"] == arm and row["condition"] == h
                        and row["initial_state_sha256"] == state["state_sha256"]
                        and row["prefix_calls"] == k == len(state["events"])
                        and row["events"][:k] == state["events"]
                        and row["messages"][:len(state["messages"])] == state["messages"],
                        "Not the same handoff state")
                touched = backward(row["events"])
                require(touched == forward(row["events"]), "Path propagation mismatch")
                correct = scores[i//2]["correct"][arm][h]
                require(bool(touched) == (row["prediction"] is not None) and (not correct or touched),
                        "Finish mismatch")
                check_totals[h, "finished"] += int(bool(touched))
                check_totals[h, "correct"] += int(correct)
                lineage.append((touched, correct))
            for (h, label), value in check_totals.items():
                require(value == review["arm_totals"][arm][h][label], "Original outcome mismatch")
            count = Counter()
            for j, last, extra in pairs:
                ns, ny = lineage[j*2]
                ds, dy = lineage[j*2+1]
                count["paired_rows"] += 1
                for key, touched, y, latest in (("N", ns, ny, last), ("D", ds, dy, extra)):
                    count[key+"_submitted"] += int(bool(touched))
                    count[key+"_correct"] += int(y)
                    count[key+"_uses_latest"] += int(latest in touched)
                    count[key+"_uses_latest_and_correct"] += int(latest in touched and y)
                    count[key+"_new_only_and_correct"] += int(y and min(touched) > latest)
                count["D_uses_any_prefix_skips_extra_correct"] += int(dy and min(ds) <= last and extra not in ds)
                count["both_submitted"] += int(bool(ns) and bool(ds))
                count["both_correct"] += int(ny and dy)
                count["both_correct_use_same_last_prefix_skip_extra"] += int(
                    ny and dy and last in ns and last in ds and extra not in ds)
            require(count["D_uses_any_prefix_skips_extra_correct"] ==
                    review["arm_totals"][arm][D]["correct_reuse"], "Published reuse count changed")
            arms[arm] = dict(count)
            total.update(count)
        pooled[group] = dict(total)
    return {
        "study": "posthoc paired ancestry of final answers after a successful divergent action",
        "date": "2026-12-29", "primary_outcomes_known_before_analysis": True,
        "scope": "272 of 280 frozen question pairs. Eight rejected divergences created no new handle.",
        "denominator": "272 distinct questions per checkpoint. Each pooled group has 544 paired seed observations, not 544 independent questions. Unfinished rows retained.",
        "uses_latest": "Final submitted handle or its recursive inputs include the last handle available at handoff. N ends in a common-prefix handle, D ends in the new divergent handle.",
        "both_correct_use_same_last_prefix_skip_extra": "Both answers are correct for one question and seed. Both answer paths use the final common-prefix handle. The D path excludes the additional divergent handle.",
        "limit": "Descriptive only. Explicit dependencies do not establish feedback comprehension or semantic error recognition. No model run, executor replay, rescore, or selection using group outcomes.",
        "checks": "Bound 14 original inputs and verified all 3360 histories and correctness totals. Compared recursive and forward path tracing. Matched the original D correct_reuse count in all six arms.",
        "review_sha256": EXPECTED, "script_sha256": digest(Path(__file__).read_bytes()),
        "input_sha256": pins, "arms": arms, "pooled": pooled
    }


if __name__ == "__main__":
    print(json.dumps(analyze(), ensure_ascii=False, indent=2))
