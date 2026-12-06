"""Evaluate the explicitly identified shared-success adapter on the frozen dev set."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from . import table_inference as inference, discovery_training_20261206 as training
from . import predicate_scoring_guard as guarded_scoring
from .catalog_visibility_20261205 import visible_catalog, catalog_directory, SELF as CATALOG_ADAPTER
from .table_runtime import sha, verify_files, model_files, directory_identity
from .table_program import digest

SELF = "experiments/radar_domain/discovery_inference_20261206.py"
MODEL_ROOT = Path("data/radar_domain_recovery_v2/discovery_train_20261206_v1")
TRAIN_ROOT = Path("results/radar_domain/discovery_train_20261206_v1")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def collector_identity(path, *, role, adapter_dir, parent_manifest, base_model_dir=None):
    require(role == "I_domain" and Path(path).resolve() == (MODEL_ROOT/"run_result.json").resolve()
            and Path(adapter_dir).resolve() == (MODEL_ROOT/"model").resolve()
            and base_model_dir == training.BASE, "Use the explicit shared-success checkpoint as domain I")
    result = inference.read(path)
    require(result.get("schema") == training.RESULT_SCHEMA and result.get("status") == "completed"
            and result.get("stage") == training.STAGE and result.get("arm") == training.ARM
            and result.get("global_steps") == 72 and result.get("actual_supervised_tokens") == 161923
            and result.get("actual_input_tokens") == 3191539, "Shared-success training identity or counts differ")
    proof = inference.read(TRAIN_ROOT/"complete.json")
    backup = inference.read(TRAIN_ROOT/"local_backup_review.json")
    require(proof.get("status") == "completed" and backup.get("status") == "passed"
            and backup.get("all_output_hashes_match") is True
            and backup.get("complete_sha256") == sha(TRAIN_ROOT/"complete.json")
            and proof["outputs_sha256"].get(str(MODEL_ROOT/"run_result.json")) == sha(path),
            "Completed training and verified local checkpoint backup required")
    verify_files(proof["outputs_sha256"])
    bound = result["preparation"]
    require(bound == {"path": str(training.PREPARATION), "sha256": sha(training.PREPARATION)},
            "Training must use the registered train-only discovery candidate")
    prepared, _ = training.verify_preparation(bound["path"])
    require(prepared["split_manifest"]["sha256"] == sha(parent_manifest)
            and prepared["source_ids"] == inference.read(parent_manifest)["splits"]["train"]["ids"],
            "Collector and evaluation must share the frozen split")
    verify_files({result["config"]["path"]: result["config"]["sha256"],
                  result["input_manifest"]["path"]: result["input_manifest"]["sha256"],
                  result["starting_training_result"]["path"]: result["starting_training_result"]["sha256"]})
    config = inference.read(result["config"]["path"])
    require(config == training.default_config(), "Shared-success training recipe changed")
    final = result["final_adapter_files_sha256"]
    require(all(Path(p).resolve().parent == Path(adapter_dir).resolve() for p in final)
            and {"adapter_config.json", "adapter_model.safetensors"} <= {Path(p).name for p in final},
            "Completed adapter files point elsewhere or are incomplete")
    verify_files(final)
    actual = directory_identity(model_files(base_model_dir), base_model_dir)
    trained = directory_identity(result["base_and_starting_model_files_sha256"], config["base_model_dir"])
    require(actual == trained, "Base model differs from actual shared-success training")
    ledger = inference.read(result["budget_ledger"])
    jobs = [j for j in ledger["jobs"] if j["job_id"] == result["job_id"]]
    require(len(jobs) == 1 and jobs[0]["status"] == "completed", "Training GPU budget must be terminal")
    return {"path": str(path), "sha256": sha(path)}, result


@contextmanager
def admitted_discovery(catalog):
    with visible_catalog(catalog):
        previous_identity, previous_code = inference.collector_training_identity, inference.implementation_files
        def implementation():
            return {**previous_code(), SELF: sha(SELF), training.SELF: sha(training.SELF)}
        inference.collector_training_identity = collector_identity
        inference.implementation_files = implementation
        try:
            yield
        finally:
            inference.collector_training_identity, inference.implementation_files = previous_identity, previous_code


def score(generation_path, tokenizer):
    generation = inference.read(generation_path)
    require(generation.get("split") == "dev" and generation.get("collector_role") == "I_domain",
            "This evaluation is limited to complete discovery-I development")
    for path in (SELF, training.SELF, CATALOG_ADAPTER):
        require(generation.get("implementation_sha256", {}).get(path) == sha(path), "Generation implementation differs")
    bound, trained = collector_identity(generation["collector_training_result"]["path"], role="I_domain",
        adapter_dir=generation["adapter_dir"], parent_manifest=generation["split_manifest"],
        base_model_dir=generation["base_model_dir"])
    require(bound == generation["collector_training_result"], "Bound training result changed")
    data = inference.load_partition(generation["split_manifest"], "dev")
    with admitted_discovery(data["catalog"]):
        report, scored = guarded_scoring.score(generation_path, tokenizer)
    report["shared_success_adaptation"] = {"model_variant": "I_discovery", "stage": trained["stage"],
        "arm": trained["arm"], "training_result": bound, "optimizer_steps": trained["global_steps"],
        "supervised_tokens": trained["actual_supervised_tokens"], "AC_method_comparison": False,
        "initial_prompt_matches_catalog_baseline": True, "empty_scan_feedback_used": False,
        "catalog_directory_sha256": digest(catalog_directory(data["catalog"]))}
    return report, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("command", choices=["score"])
    parser.add_argument("--generation", required=True); parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--scored-rows", type=Path, required=True)
    parser.add_argument("--tokenizer", default="cache/qwen2.5-3b-tokenizer")
    args = parser.parse_args()
    if args.summary.exists() or args.scored_rows.exists(): raise FileExistsError("Keep previous scores")
    require(args.scored_rows.resolve().is_relative_to(Path("data").resolve()), "Scored rows stay under private data")
    tokens = inference.read("results/radar_domain/frozen_20261107/token_preflight.json")["tokenizer_files_sha256"]
    verify_files({str(Path(args.tokenizer)/n): h for n, h in tokens.items()})
    from transformers import AutoTokenizer
    report, rows = score(args.generation, AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True))
    args.scored_rows.parent.mkdir(parents=True, exist_ok=True)
    with args.scored_rows.open("x") as stream:
        for row in rows: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["private_scored_rows"] = {"path": str(args.scored_rows), "sha256": sha(args.scored_rows)}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps({"status": report["status"], "overall": report["overall"], "by_population": report["by_population"]}))


if __name__ == "__main__": main()
