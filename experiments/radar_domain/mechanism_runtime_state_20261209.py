"""Bind native Linux state hashes after an order-only portability audit.

The executor is unchanged. Entity/fact ordering is normalized solely for the
cross-platform audit; inference still restores the exact native ordered state.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

from experiments.agent_feedback.environment import ENTITY_FUNCTIONS
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import canonical, object_sha, replay_prefix, restore, state_sha
from experiments.condition_consistency.executor import KoPLExecutor
from experiments.radar_domain.table_runtime import sha, verify_files

ROOT = Path("results/radar_domain/mechanism_20261209_v1")
DATA = Path("data/radar_domain_mechanism_20261209/prepared_v1")
SELF = "experiments/radar_domain/mechanism_runtime_state_20261209.py"
PORTABLE = ROOT/"portable_state_review.json"
NATIVE_REVIEW = ROOT/"native_state_review.json"
NATIVE_STATES = DATA/"states.linux.jsonl"


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def desc(path, count=None):
    value = {"path": str(path), "sha256": sha(path)}
    if count is not None: value["rows"] = count
    return value
def write(path, value, lines=False):
    with Path(path).open("x") as stream:
        if lines:
            for row in value: stream.write(json.dumps(row, ensure_ascii=False)+"\n")
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2); stream.write("\n")


def logical_payload(episode):
    handles = []
    for handle in episode.handles:
        current = canonical(vars(handle))
        if handle.function in ENTITY_FUNCTIONS:
            if not isinstance(handle.value, tuple) or len(handle.value) != 2:
                raise ValueError("Original KoPL entity results must retain their two-item tuple type")
            ids, facts = handle.value
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError("Expected entity IDs in an original KoPL entity result")
            if facts is None:
                current["value"] = {"entity_ids_sorted_with_multiplicity": sorted(ids), "facts": None}
            else:
                if not isinstance(facts, list) or len(facts) != len(ids):
                    raise ValueError("Entity and fact alignment cannot be normalized separately")
                paired = [{"entity_id": i, "fact": canonical(f)} for i, f in zip(ids, facts)]
                paired.sort(key=lambda p: json.dumps(p, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
                current["value"] = {"entity_fact_pairs_sorted_with_multiplicity": paired}
        handles.append(current)
    return {"calls": episode.calls, "done": episode.done, "prediction": episode.prediction,
            "selected": episode.selected, "events": canonical(episode.events), "handles": handles}


def portable_review():
    if PORTABLE.exists(): raise FileExistsError("Preserve previous portability evidence")
    prep = read(ROOT/"preparation.json"); verify_files(prep["generation_inputs_sha256"])
    states = rows(prep["states"]["path"]); executor = KoPLExecutor(prep["kb"]["path"])
    reviewed = []
    for state in states:
        episode = restore(executor, state)
        reviewed.append({"id": state["id"], "condition": state["condition"],
            "source_ordered_state_sha256": state["state_sha256"], "logical_state_sha256": object_sha(logical_payload(episode))})
    inputs = {**prep["generation_inputs_sha256"], SELF: sha(SELF), str(ROOT/"preparation.json"): sha(ROOT/"preparation.json")}
    value = {"schema": "radar_kopl_portable_state_audit_v1", "status": "passed", "date": "2026-12-09",
        "source_states": prep["states"], "kb": prep["kb"], "states": reviewed,
        "normalization": "Sort entity IDs together with aligned facts, preserving multiplicity, typed values, handle metadata, events and control state; audit only.",
        "executor_modified": False, "inputs_sha256": inputs}
    write(PORTABLE, value)
    return value


def bind_linux_states(prep):
    if sys.platform != "linux" or sys.version_info[:2] != (3, 10) or os.environ.get("PYTHONHASHSEED") != "20261003":
        raise ValueError("Native binding requires the declared Linux/Python3.10/hash-seed environment")
    if NATIVE_STATES.exists() or NATIVE_REVIEW.exists(): raise FileExistsError("Preserve prior native state binding")
    portable = read(PORTABLE); verify_files(portable["inputs_sha256"])
    if (portable.get("schema") != "radar_kopl_portable_state_audit_v1" or portable.get("status") != "passed"
            or portable["source_states"] != prep["states"] or portable["kb"] != prep["kb"]):
        raise ValueError("Source preparation changed")
    source = rows(prep["states"]["path"]); oracle_spec = prep["outputs"]["oracle_replay.jsonl"]
    verify_files({oracle_spec["path"]: oracle_spec["sha256"]})
    oracle = rows(oracle_spec["path"])
    if len(source) != len(portable["states"]) or len(oracle) != len(source) or len(source) != 42:
        raise ValueError("Complete paired source and oracle inventory required")
    executor = KoPLExecutor(prep["kb"]["path"]); native, audit = [], []
    for row, old, expected in zip(source, portable["states"], oracle):
        if (row["id"], row["condition"]) != (old["id"], old["condition"]) or (row["id"],row["condition"]) != (expected["id"],expected["condition"]):
            raise ValueError("State or oracle order differs")
        episode = replay_prefix(executor, row["messages"], row["events"], row["prefix_calls"]+row["remaining_calls"])
        logical = object_sha(logical_payload(episode))
        if logical != old["logical_state_sha256"] or row["state_sha256"] != old["source_ordered_state_sha256"]:
            raise ValueError("Cross-platform state differs in more than entity/fact ordering")
        replacement = deepcopy(row); replacement["state_sha256"] = state_sha(episode)
        restore(executor, replacement)
        for i in range(row["prefix_calls"], len(expected["events"])):
            observation = execute_response(episode, expected["messages"][2+2*i]["content"])
            if episode.events[-1] != expected["events"][i] or observation != json.loads(expected["messages"][3+2*i]["content"]):
                raise ValueError("Native oracle observations differ")
        if episode.prediction != expected["prediction"]:
            raise ValueError("Native oracle answer changed")
        native.append(replacement)
        audit.append({"id": row["id"], "condition": row["condition"], "logical_state_sha256": logical,
            "source_ordered_state_sha256": row["state_sha256"], "native_ordered_state_sha256": replacement["state_sha256"],
            "ordered_hash_changed": row["state_sha256"] != replacement["state_sha256"]})
    write(NATIVE_STATES, native, lines=True)
    result = {"schema": "radar_kopl_native_state_binding_v1", "status": "passed", "date": "2026-12-09",
        "source_states": prep["states"], "runtime_states": desc(NATIVE_STATES, 42), "kb": prep["kb"],
        "state_mappings": audit, "all_non_hash_fields_identical": True, "all_visible_histories_replayed": True,
        "logical_states_match": True, "all_42_oracle_observations_and_answers_match": True,
        "changed_ordered_hashes": sum(a["ordered_hash_changed"] for a in audit),
        "executor_modified": False, "model_runs": 0, "gpu_used": False,
        "inputs_sha256": {**portable["inputs_sha256"], str(PORTABLE): sha(PORTABLE), oracle_spec["path"]: oracle_spec["sha256"]}}
    write(NATIVE_REVIEW, result)
    return result["runtime_states"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("command", choices=["portable-review"]); p.parse_args()
    value = portable_review(); print(json.dumps({"status": value["status"], "states": len(value["states"])}))
