"""Freeze two evaluation-only KQA Pro panels from unused train components.

Run from the project root with PYTHONHASHSEED=20261003 python3 -B -m
experiments.dag_training.fresh. Add --verify to reproduce both panels in
memory and compare them to the frozen files. The branch helper has no
project dependencies so the inference machine need not hold the raw data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

DATA = Path("data/dag_training_20261230")
MANIFEST = DATA / "fresh_manifest.json"
FILES = {arm: DATA / f"fresh_{arm}.jsonl" for arm in ("branch", "free")}
SIZE = 128
ORDER = "dag_training_20261230/{arm}/train:{i}"
ACE_MANIFEST = "dc3ff9b19b3d43eee8f2a5504debfbd578eaf4b5fcd970c700fce275f81596b1"


def _partition(program):
    """Return the independent ancestor sets of the first binary join, or a reason."""
    join = next((i for i, n in enumerate(program) if len(n["dependencies"]) == 2), None)
    if join is None:
        return None, "no_binary_operation"
    ancestors, expressions = [], set()
    for i, n in enumerate(program):
        deps = n["dependencies"]
        if any(type(d) is not int or not 0 <= d < i for d in deps):
            return None, "invalid_dependencies"
        ancestors.append({i}.union(*(ancestors[d] for d in deps)))
        if i == join:
            left, right = (ancestors[d] for d in deps)
            if left & right:
                return None, "shared_branch_nodes"
            if left | right != set(range(join)):
                return None, "unused_pre_join_nodes"
        # Until the first duplicate, original node indices are canonical
        # expression IDs, including for all nodes after the first join.
        signature = n["function"], tuple(n["inputs"]), tuple(deps)
        if signature in expressions:
            return None, "repeated_expression"
        expressions.add(signature)
    return (sorted(left), sorted(right)), None


def branches(program):
    """Return two nonempty lists of original indices in execution order, or None."""
    return _partition(program)[0]


def _swapped(executor, row, reference, plan):
    """Swap whole branches, preserving the argument order at every consumer."""
    from experiments.recovery_ace import repair_dag as d

    left, right = plan
    original = row["program"]
    order = right + left + list(range(len(left) + len(right), len(original)))
    positions = {old: new for new, old in enumerate(order)}
    program = [dict(original[i], dependencies=[positions[j] for j in original[i]["dependencies"]])
               for i in order]
    swapped, reason = d.reference(executor, dict(row, program=program))
    if reason:
        return "swapped_" + reason
    pool = d.Expressions()
    before, after = pool.build(reference.handles), pool.build(swapped.handles)
    if swapped.prediction != reference.prediction or any(
            before[i] != after[j] or not d.equal(reference.handles[i].value, swapped.handles[j].value)
            for i, j in positions.items()):
        return "swapped_expression_value_or_prediction_mismatch"
    return None


def _candidates():
    from experiments.condition_consistency import prepare_data as source
    from experiments.recovery_ace import protocol, repair_dag as d

    db = Path("datasets/kqa_pro")
    pins = {str(db / k): v for k, v in source.EXPECTED_SHA256.items()}
    pins.update(protocol.HISTORY)
    pins[str(protocol.MANIFEST)] = ACE_MANIFEST
    pins.update({name: h for name, h in d.PIN.items() if name.startswith(d.BASE)})
    pins.update(d.CODE)
    pins.update({
        "experiments/condition_consistency/prepare_data.py":
            "b23acbc3c68638543fe23328e7f67874e6b24e5f24b4da7272f14ce30fa6f95a",
        "experiments/recovery_ace/protocol.py":
            "e5f661cb4dc19447aae39ada4c74377552c93aa22bfa542a41d79b80a664e6c7",
        "experiments/recovery_ace/repair_dag.py":
            "918435f11a3ce323d5c90ab82c0ff03f7d4737e518074f81eb0b7609c644e63c",
    })
    for path, expected in pins.items():
        d.require(d.sha(path) == expected, f"Frozen input changed: {path}")
    historical, pilot = protocol.history_ids()
    ace = protocol.load(protocol.MANIFEST)
    raw = protocol.load(db / "train.json")
    # Validation contributes only exact duplicate keys. It never supplies
    # questions for evaluation, labels for execution, or candidate scores.
    val_keys = [{"question": r["question"], "program": r["program"]}
                for r in protocol.load(db / "val.json")]
    groups, stats = source.make_splits(raw, val_keys, pilot["seed"], {"all": 94177})
    d.require(stats == pilot["deduplication"] == ace["reported_groups"], "Component inventory changed")
    # Replay the ACE draw and check its ordered hash. No old gold rows needed.
    ace_ids = protocol.choose(groups["all"], historical)
    d.require(len(historical) == 12900 and len(ace_ids) == 2000
              and hashlib.sha256(json.dumps(ace_ids).encode()).hexdigest() == ace["id_sequence_sha256"],
              "Historical ACE group mismatch")
    excluded = historical | set(ace_ids)
    eligible = set(groups["all"])
    d.require(len(excluded) == 14900 and excluded <= eligible and len(eligible) == 94177,
              "Historical representatives changed")
    summary = dict(inputs_sha256=pins, components=stats, earlier_groups=len(historical),
                   ace_groups=len(ace_ids), excluded_groups=len(excluded),
                   excluded_groups_sha256=d.key(sorted(excluded)), remaining_groups=len(eligible - excluded))
    return raw, eligible - excluded, summary


def _sample(arm, candidates, raw, executor):
    from experiments.recovery_ace import repair_dag as d

    def rank(i):
        return hashlib.sha256(ORDER.format(arm=arm, i=i).encode()).digest(), i

    selected, rejected, first_join = [], Counter(), Counter()
    for i in sorted(candidates, key=rank):
        row = {"id": f"train:{i}", **{k: raw[i][k] for k in ("question", "answer", "program")}}
        if arm == "branch":
            plan, reason = _partition(row["program"])
            if reason:
                rejected[reason] += 1
                continue
        reference, reason = d.reference(executor, row)
        if not reason and arm == "branch":
            reason = _swapped(executor, row, reference, plan)
        if reason:
            rejected[reason] += 1
            continue
        if arm == "branch":
            join = len(plan[0]) + len(plan[1])
            first_join[row["program"][join]["function"]] += 1
        selected.append(row)
        if len(selected) == SIZE:
            break
    d.require(len(selected) == SIZE, f"Insufficient eligible {arm} questions")
    examined = len(selected) + sum(rejected.values())
    stats = dict(candidates=len(candidates), examined=examined, unexamined=len(candidates) - examined,
                 first_rejection_reason=dict(rejected), selected=len(selected),
                 reference_correct=len(selected))
    if arm == "branch":
        stats.update(first_binary_operation=dict(first_join), swapped_execution_verified=len(selected))
    return selected, stats


def build(verify=False):
    from experiments.agent_feedback.rebuilt_public_runs import write_new
    from experiments.recovery_ace import repair_dag as d

    d.require(os.getenv("PYTHONHASHSEED") == "20261003" and d.MAX_CALLS == 24,
              "Use PYTHONHASHSEED=20261003 and the original KoPL call budget")
    if not verify and any(p.exists() for p in (*FILES.values(), MANIFEST)):
        raise FileExistsError("Frozen evaluation files exist. Use --verify to reproduce them.")
    raw, candidates, inventory = _candidates()
    executor = d.KoPLExecutor(d.KB)
    panels, summaries = {}, {}
    used = set()
    for arm in FILES:
        rows, stats = _sample(arm, candidates - used, raw, executor)
        ids = {int(r["id"].split(":")[1]) for r in rows}
        d.require(len(ids) == SIZE and ids <= candidates - used, "Repeated or ineligible evaluation ID")
        panels[arm], summaries[arm] = rows, stats
        used.update(ids)

    for arm, path in FILES.items():
        if not verify:
            write_new(path, panels[arm], jsonl=True)
        d.require(d.equal(list(d.rows(path)), panels[arm]), f"Frozen {arm} panel differs")
        summaries[arm].update(file=path.name, sha256=d.sha(path))
    report = dict(purpose="evaluation only", training_permitted=False, source="KQA Pro train.json",
                  order="ascending SHA256 UTF-8 " + ORDER + ", then source index",
                  selection="First 128 passing per arm. Branch first, free reranked without branch IDs.",
                  branch="Distinct expressions globally. Independent exhaustive pre-join branches. "
                         "Original and swapped programs agree on ordered expressions, typed values and answer.",
                  pythonhashseed=20261003, max_calls=d.MAX_CALLS, builder_sha256=d.sha(__file__),
                  historical_overlap=0, cross_panel_overlap=0, inventory=inventory, panels=summaries)
    if not verify:
        write_new(MANIFEST, report)
    d.require(d.equal(json.loads(MANIFEST.read_text(encoding="utf-8")), report), "Frozen manifest differs")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(json.dumps(build(args.verify)["panels"], indent=2))
