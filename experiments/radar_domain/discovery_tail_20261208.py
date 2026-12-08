"""Explicit fixed tail selection around the unchanged model generation loop."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path

from . import table_inference as inference
from .discovery_inference_20261206 import admitted_discovery
from .table_runtime import sha, verify_files

SELF = "experiments/radar_domain/discovery_tail_20261208.py"
ROOT = Path("results/radar_domain/discovery_tail_20261208_v1")
DATA = Path("data/radar_domain_recovery_v2/discovery_tail_20261208_v1")
RANGES = {"part0": (70, 90), "part1": (90, 108)}


def selection(value, name, questions):
    if value.get("schema") != "radar_discovery_tail_completion_v1" or name not in RANGES:
        raise ValueError("Registered fixed tail selection required")
    ids = [q["id"] for q in questions]
    if len(ids) != 108 or len(set(ids)) != 108 or value["question_ids"] != ids:
        raise ValueError("Use the complete frozen question order before slicing")
    item = value["segments"][name]
    if (item["start"], item["stop"]) != RANGES[name] or item["question_ids"] != ids[item["start"]:item["stop"]]:
        raise ValueError("Tail boundaries or IDs changed")
    return deepcopy(questions[item["start"]:item["stop"]])


def read_plan(path):
    if Path(path).resolve() != (ROOT/"plan.json").resolve():
        raise ValueError("Use the registered tail plan")
    value = inference.read(path)
    if (inference.read(ROOT/"freeze_record.json")["plan_sha256"] != sha(path)
            or value.get("schema") != "radar_discovery_tail_completion_v1"):
        raise ValueError("Tail plan identity changed")
    verify_files(value["inputs_sha256"])
    return value


@contextmanager
def selected_segment(plan_path, name):
    value = read_plan(plan_path)
    config = value["segments"][name]["config"]
    data = inference.load_partition(config["split_manifest"], "dev")
    selection(value, name, data["questions"])
    with admitted_discovery(data["catalog"]):
        original_partition, original_config, original_code = (
            inference.load_partition, inference.load_config, inference.implementation_files)
        def partition(manifest=inference.SPLIT, split="dev", supplement_manifest=inference.SUPPLEMENT):
            if split != "dev" or str(manifest) != config["split_manifest"]:
                raise ValueError("Only the frozen development source may be sliced")
            complete = original_partition(manifest, split, supplement_manifest)
            return {**complete, "questions": selection(value, name, complete["questions"])}
        def load_config(path):
            if Path(path).resolve() != Path(value["segments"][name]["config_path"]).resolve():
                raise ValueError("Use this segment's exact configuration")
            actual, selected, inputs = original_config(path)
            if actual != config:
                raise ValueError("Segment configuration changed")
            inputs[str(plan_path)] = sha(plan_path)
            return actual, selected, inputs
        def code():
            return {**original_code(), SELF: sha(SELF)}
        inference.load_partition, inference.load_config, inference.implementation_files = partition, load_config, code
        try:
            yield
        finally:
            inference.load_partition, inference.load_config, inference.implementation_files = original_partition, original_config, original_code


def write_segment(plan_path, name):
    value = read_plan(plan_path)
    item = value["segments"][name]
    output = Path(item["output_dir"])
    if output.resolve() != (DATA/name).resolve():
        raise ValueError("Unexpected segment output directory")
    generation = inference.read(output/"generation.json")
    rows = inference.rows(output/"rollouts.jsonl")
    if (generation.get("status") != "completed" or generation.get("origin") != "model_generated"
            or generation.get("completed_questions") != item["stop"]-item["start"]
            or [r["id"] for r in rows] != item["question_ids"]
            or generation.get("generation_id") != item["config"]["job_id"]
            or generation.get("implementation_sha256", {}).get(SELF) != sha(SELF)
            or not generation.get("model_gpu_smoke", {}).get("finite_logits")
            or generation.get("budgets") != inference.BUDGET or generation.get("batch_size") != 1
            or generation.get("decoding") != "greedy"):
        raise ValueError("Complete matching real-model segment required")
    expected = {"path": str(output/"rollouts.jsonl"), "sha256": sha(output/"rollouts.jsonl"), "rows": len(rows)}
    if generation["rollouts"] != expected or any(r["provenance"] != {
        "kind": "model_generated", "generation_id": generation["generation_id"]} for r in rows):
        raise ValueError("Segment content or provenance differs")
    result = {"schema": "radar_discovery_tail_segment_v1", "status": "completed", "segment": name,
        "selection": {"start": item["start"], "stop": item["stop"], "question_ids": item["question_ids"]},
        "generation": {"path": str(output/"generation.json"), "sha256": sha(output/"generation.json")},
        "rollouts": expected, "plan_sha256": sha(plan_path), "outer_job_path": item["outer_job"],
        "global_question_count": 108, "subset_only": True,
        "note": "The core manifest binds full source files; this explicit segment descriptor identifies generated rows. Whole-population scoring requires assembly."}
    with (output/"segment.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2); stream.write("\n")
    return result
