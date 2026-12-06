"""CPU-only candidate: discover train-source schema before the original solution.

Reads only the admitted synthetic training partition. Original references and
answers remain intact. This is successful-trajectory adaptation, not model
failure collection or a recovery-method result.
"""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

from .catalog_visibility_20261205 import visible_catalog
from .table_program import action, execute_actions
from .table_runtime_executor import TableRuntimeExecutor
from .table_recovery_data import success
from .table_training_data import pack
from .table_training import (load_training_partition, load_tokenizer, validate_examples,
    write_new, binding, sha, verify_hashes, MAX_CONTEXT, CODE)

SELF = "experiments/radar_domain/discovery_curriculum_20261206.py"
OUTPUT = Path("data/radar_domain_recovery_v2/discovery_candidate_20261206_v1")
REPORT = Path("results/radar_domain/discovery_candidate_20261206_v1/preparation.json")


def with_discovery(reference):
    families = set()
    for item in reference["actions"]:
        args = item["arguments"]
        if item["name"] == "step" and args["function"] == "Scan":
            config = json.loads(args["inputs"][0])
            family = config.get("family_id")
            values = family if isinstance(family, list) else [family]
            if not values or any(not isinstance(x, str) or not x for x in values):
                raise ValueError("Training reference must identify explicit source families")
            families.update(values)
    if not families:
        raise ValueError("At least one source family required")
    prefix = [action("Scan", {"family_id": f}) for f in sorted(families)]
    shifted = deepcopy(reference["actions"])
    for item in shifted:
        args = item["arguments"]
        if item["name"] == "step":
            args["dependencies"] = [h + len(prefix) for h in args["dependencies"]]
        elif item["name"] == "finish":
            args["answer_handle"] += len(prefix)
        else:
            raise ValueError("Only registered step/finish actions are supported")
    if len(prefix) + len(shifted) > 24:
        raise ValueError("Candidate exceeds the original call budget")
    result = deepcopy(reference)
    result["id"] += ":discovery_v1"
    result["actions"] = prefix + shifted
    return result, len(prefix)


def prepare():
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("Keep previous candidate artifacts")
    _, train, references, _, catalog, inputs = load_training_partition()
    tokenizer, identity = load_tokenizer("cache/qwen2.5-3b-tokenizer")
    executor = TableRuntimeExecutor(catalog)
    examples, variants, trajectories = [], [], []
    calls, prefixes, directory_limits = Counter(), Counter(), Counter()
    with visible_catalog(catalog):
        for original in references:
            ref, n = with_discovery(original)
            # Execute twice independently to check the frozen original and the
            # new handle mapping, including complete evidence/selection objects.
            old = execute_actions(executor, original["question"], original["actions"])
            new = success(executor, ref)
            if old.answer != original["answer"] or new["answer"] != original["answer"]:
                raise ValueError("Candidate changed the complete reference answer: " + original["id"])
            if ref["question"] != original["question"]:
                raise ValueError("Candidate question changed")
            for event in new["events"][:n]:
                obs = event["observation"]
                if not obs["ok"] or obs.get("row_count", 0) <= 0:
                    raise ValueError("Discovery must retrieve the complete named source")
                directory_limits["sample_truncated"] += int(obs["sample_truncated"])
                directory_limits["name_directory_truncated"] += sum(int(v["truncated"]) for v in obs["schema_directory"].values())
            new.update(training_eligible=True, source_id=original["id"],
                source="synthetic_train_success_with_schema_discovery", model_failure=False)
            packed = pack(tokenizer, new, MAX_CONTEXT)
            packed.update(source_id=original["id"], kind="ordinary", origin=new["source"])
            examples.append(packed); variants.append(ref); trajectories.append(new)
            calls[new["calls"]] += 1; prefixes[n] += 1
    stats = validate_examples(examples)
    if len(examples) != 576 or [x["source_id"] for x in examples] != train["ids"]:
        raise ValueError("Keep all 576 original training identities and order")
    inputs.update({p: sha(p) for p in [SELF, "experiments/radar_domain/catalog_visibility_20261205.py", *CODE]})
    inputs.update({str(Path(identity["directory"])/n): h for n, h in identity["files_sha256"].items()})
    verify_hashes(inputs)
    for name, records in (("references.jsonl", variants), ("trajectories.jsonl", trajectories), ("packed.jsonl", examples)):
        write_new(OUTPUT/name, records, lines=True)
    value = {"schema": "radar_schema_discovery_candidate_v1", "status": "cpu_preparation_completed",
        "date": "2026-12-06", "source_split": "train", "model_runs": 0, "training_started": False,
        "runtime_admitted": False, "source_ids": train["ids"], "statistics": stats,
        "tokenizer": identity, "max_context": MAX_CONTEXT, "max_calls": 24,
        "full_reference_answers_identical": 576, "questions_identical": 576,
        "call_count_distribution": dict(calls), "discovery_prefix_lengths": dict(prefixes),
        "discovery_observation_limits": {"sample_rows": 3, "names_per_field": 64, **dict(directory_limits)},
        "interface": "catalog_visibility_20261205; original table runtime; no empty-scan augmentation",
        "interpretation": "Shared initial-model successful-trajectory adaptation candidate. No natural or injected failures; no A/C or method improvement claimed.",
        "remaining_coverage": "The original six task patterns and their detailed Scan filters remain; component/condition filtering and longer compositions are not newly supervised.",
        "evaluation_references_opened": False, "inputs_sha256": inputs,
        "outputs": {n: binding(OUTPUT/n) for n in ("references.jsonl", "trajectories.jsonl", "packed.jsonl")}}
    write_new(REPORT, value)
    print(json.dumps({"status": value["status"], "statistics": stats, "answers_unchanged": 576,
                      "calls": dict(calls), "runtime_admitted": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.parse_args()
    prepare()
