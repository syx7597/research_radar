"""Explicit shared-success adaptation of the existing I; no A/C training identity."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from . import table_training as core, table_runtime as runtime
from . import discovery_curriculum_20261206 as curriculum
from .table_job_budget import JobBudget

SELF = "experiments/radar_domain/discovery_training_20261206.py"
ENTRY = "scripts/radar_restart_20261201/training_entry.py"
STAGE, ARM = "shared_success_adaptation", "I_discovery"
SCHEMA = "radar_discovery_success_train_config_v1"
RESULT_SCHEMA = "radar_discovery_success_training_result_v1"
PREPARATION = curriculum.REPORT
START_RESULT = Path("data/radar_domain_recovery_v2/restart_20261201_v1/I/run_result.json")
START_ADAPTER = "data/radar_domain_recovery_v2/restart_20261201_v1/I/model"
BASE = "models/qwen2.5-3b-instruct"
ORIGIN = "synthetic_train_success_with_schema_discovery"
_base_validate_config = core.validate_config
_base_runtime_bindings = core.runtime_bindings


def require(ok, message):
    if not ok:
        raise ValueError(message)


def default_config():
    config = core.config_defaults("continuation")
    config.update(schema=SCHEMA, stage=STAGE, runtime_user="yxsong", base_model_dir=BASE,
                  adapter_dir=START_ADAPTER, max_gpu_hours=1.0,
                  job_id="radar_domain_discovery_20261206_v1_train",
                  configuration_status="shared_success_adaptation_requires_new_runtime_admission")
    return config


def validate_candidate_rows(candidate, examples, trajectories, variants, originals, train_ids):
    require(len(train_ids) == len(set(train_ids)) == 576 and candidate["source_ids"] == train_ids,
            "Use all 576 frozen training identities")
    require(len(examples) == len(trajectories) == len(variants) == len(originals) == 576,
            "Complete candidate material required")
    stats = core.validate_examples(examples, core.MAX_CONTEXT)
    require(stats == candidate["statistics"], "Candidate packed statistics changed")
    for source_id, packed, trace, variant, original in zip(train_ids, examples, trajectories, variants, originals):
        expected, _ = curriculum.with_discovery(original)
        require(original["id"] == source_id and variant == expected,
                "Candidate changed question, answer, source or the registered dependency mapping")
        require(packed["id"] == trace["id"] == variant["id"] == source_id + ":discovery_v1"
                and packed.get("source_id") == trace.get("source_id") == source_id,
                "Candidate source identities changed")
        require(packed.get("kind") == "ordinary" and packed.get("origin") == ORIGIN
                and trace.get("source") == ORIGIN and trace.get("training_eligible") is True
                and trace.get("model_failure") is False and trace["answer"] == original["answer"],
                "Only admitted unchanged-answer successful training trajectories are allowed")
    return stats


def verify_preparation(path):
    require(Path(path).resolve() == PREPARATION.resolve(), "Use the registered discovery candidate")
    candidate = core.read(path)
    require(candidate.get("schema") == "radar_schema_discovery_candidate_v1"
            and candidate.get("status") == "cpu_preparation_completed" and candidate.get("source_split") == "train"
            and candidate.get("runtime_admitted") is False and candidate.get("training_started") is False
            and candidate.get("evaluation_references_opened") is False and candidate.get("model_runs") == 0
            and candidate.get("max_context") == core.MAX_CONTEXT and candidate.get("max_calls") == 24
            and candidate.get("full_reference_answers_identical") == candidate.get("questions_identical") == 576,
            "An unchanged train-only CPU candidate requires separate runtime admission")
    _, train, originals, _, _, frozen = core.load_training_partition()
    expected_inputs = {**frozen, **{p: core.sha(p) for p in [curriculum.SELF,
        "experiments/radar_domain/catalog_visibility_20261205.py", *core.CODE]}}
    pinned_tokens = core.read(core.TOKEN_REPORT)["tokenizer_files_sha256"]
    require(candidate["tokenizer"] == {"directory": "cache/qwen2.5-3b-tokenizer",
            "files_sha256": pinned_tokens, "libraries": {"transformers": "5.18.0", "tokenizers": "0.23.2"}},
            "Candidate tokenizer identity differs")
    expected_inputs.update({str(Path(candidate["tokenizer"]["directory"])/name): h for name, h in pinned_tokens.items()})
    require(candidate["inputs_sha256"] == expected_inputs, "Candidate contains unregistered or changed inputs")
    core.verify_hashes(expected_inputs)
    require(set(candidate["outputs"]) == {"references.jsonl", "trajectories.jsonl", "packed.jsonl"}, "Unexpected candidate files")
    material = {}
    for name, bound in candidate["outputs"].items():
        require(Path(bound["path"]).resolve() == (curriculum.OUTPUT/name).resolve(), "Candidate output path changed")
        core.verify_hashes({bound["path"]: bound["sha256"]})
        material[name] = core.read_rows(bound["path"])
    examples = material["packed.jsonl"]
    stats = validate_candidate_rows(candidate, examples, material["trajectories.jsonl"], material["references.jsonl"], originals, train["ids"])
    return {"schema": "radar_discovery_training_admission_v1", "stage": STAGE, "status": "completed",
            "source_split": "train", "training_eligible": True, "max_context": core.MAX_CONTEXT,
            "source_ids": train["ids"], "tokenizer": candidate["tokenizer"],
            "split_manifest": core.binding(core.SPLIT), "candidate": core.binding(path),
            "arms": {ARM: {**candidate["outputs"]["packed.jsonl"], **stats}}}, {ARM: examples}


def starting_identity(config):
    require(config.get("base_model_dir") == BASE and config.get("adapter_dir") == START_ADAPTER,
            "Shared adaptation must start from the original completed I")
    previous = core.read(START_RESULT)
    require(previous.get("schema") == "radar_table_training_run_result_v1" and previous.get("status") == "completed"
            and previous.get("stage") == "initial" and previous.get("arm") == "I", "Original I training proof required")
    core.verify_hashes(previous["final_adapter_files_sha256"])
    core.verify_hashes({previous["config"]["path"]: previous["config"]["sha256"]})
    files = runtime.model_files(BASE, START_ADAPTER)
    expected_adapter = {p: h for p, h in previous["final_adapter_files_sha256"].items()
                        if Path(p).suffix in {".json", ".safetensors", ".txt", ".jinja"}}
    actual_adapter = {p: h for p, h in files.items() if Path(p).resolve().parent == Path(START_ADAPTER).resolve()}
    require(actual_adapter == expected_adapter, "Starting adapter identity differs")
    trained_config = core.read(previous["config"]["path"])
    require(runtime.directory_identity(files, BASE) == runtime.directory_identity(previous["base_and_starting_model_files_sha256"], trained_config["base_model_dir"]),
            "Starting base model differs from original I training")
    return files


def validate_config(config, prepared, arm):
    require(config == default_config() and arm == ARM and prepared.get("stage") == STAGE,
            "Use the explicit shared-success stage, arm and fixed one-pass recipe")
    _base_validate_config({**config, "schema": "radar_table_train_config_v1"}, prepared, arm)
    starting_identity(config)


def runtime_bindings(preparation, config):
    implementations, inputs = _base_runtime_bindings(preparation, config)
    implementations.update({p: core.sha(p) for p in [SELF, curriculum.SELF, ENTRY,
        "experiments/radar_domain/catalog_visibility_20261205.py"]})
    candidate = core.read(preparation)
    inputs.update(candidate["inputs_sha256"])
    inputs.update({d["path"]: d["sha256"] for d in candidate["outputs"].values()})
    inputs[str(START_RESULT)] = core.sha(START_RESULT)
    return implementations, inputs


@contextmanager
def admitted_curriculum():
    originals = core.verify_preparation, core.validate_config, core.runtime_bindings
    core.verify_preparation, core.validate_config, core.runtime_bindings = verify_preparation, validate_config, runtime_bindings
    try:
        yield
    finally:
        core.verify_preparation, core.validate_config, core.runtime_bindings = originals


def bind_environment():
    from scripts.radar_restart_20261201.training_entry import bind_installed_datasets
    bind_installed_datasets()


def preflight(preparation, config_path, runtime_output, gpu_index=0):
    bind_environment()
    with admitted_curriculum():
        return core.prepare_training_runtime(preparation, ARM, config_path, runtime_output, gpu_index)


def train(preparation, config_path, runtime_path, output):
    bind_environment()
    output = Path(output)
    require(output.resolve().is_relative_to(Path("data").resolve()), "Private training outputs stay under data")
    if output.exists():
        raise FileExistsError("Preserve earlier model runs")
    with admitted_curriculum():
        admitted = core.verify_training_run(preparation, ARM, config_path, runtime_path)
        prepared, _, config, files, evidence = admitted
        require(len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 1
                and os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit(), "One explicit visible GPU required")
        require(files == starting_identity(config), "Runtime starting model differs")
        environment = core.training_environment()
        require(evidence["probe"]["torch_version"] == environment["torch_runtime_version"]
                and evidence["probe"]["cuda_version"] == environment["cuda_runtime_version"], "Runtime environment changed")
        output.mkdir(parents=True)
        core.write_new(output/"input_manifest.json", {"schema": "radar_discovery_training_run_v1", "status": "starting",
            "stage": STAGE, "arm": ARM, "preparation": core.binding(preparation), "config": core.binding(config_path),
            "runtime_evidence": core.binding(runtime_path), "starting_training_result": core.binding(START_RESULT),
            "model_files_sha256": files, "implementation_sha256": runtime_bindings(preparation, config_path)[0],
            "expected_supervised_tokens": prepared["arms"][ARM]["supervised_tokens"], "gpu_count": 1,
            "training_environment": environment})
        started = time.monotonic()
        try:
            with JobBudget(ledger_path=config["ledger_path"], job_id=config["job_id"], phase="training",
                           max_gpu_hours=config["max_gpu_hours"], gpu_count=1) as budget:
                core.train_worker(preparation, ARM, config_path, runtime_path, output, admitted, budget, environment)
                result = core.read(output/"worker_result.json")
                require(result["stage"] == STAGE and result["arm"] == ARM, "Worker training identity differs")
                require(result["actual_supervised_tokens"] == prepared["arms"][ARM]["supervised_tokens"]
                        and result["actual_input_tokens"] == prepared["arms"][ARM]["input_tokens"]
                        and result["global_steps"] == 72, "One-pass sampled token or optimizer-step inventory differs")
                result.update(schema=RESULT_SCHEMA, wall_seconds=time.monotonic()-started, gpu_count=1,
                    max_gpu_hours=config["max_gpu_hours"], budget_ledger=config["ledger_path"], job_id=config["job_id"],
                    starting_training_result=core.binding(START_RESULT), input_manifest=core.binding(output/"input_manifest.json"))
                budget.check()
            job = next(j for j in core.read(config["ledger_path"])["jobs"] if j["job_id"] == config["job_id"])
            require(job["status"] == "completed", "Training budget did not complete")
            result["gpu_hours"] = job["gpu_hours"]
            core.write_new(output/"run_result.json", result)
        except Exception as exc:
            if not (output/"run_result.json").exists():
                core.write_new(output/"run_result.json", {"schema": RESULT_SCHEMA, "status": "failed", "stage": STAGE,
                    "arm": ARM, "error_type": type(exc).__name__, "detail": str(exc), "wall_seconds": time.monotonic()-started,
                    "input_manifest": core.binding(output/"input_manifest.json")})
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config-template")
    for name in ("preflight", "train"):
        p = sub.add_parser(name)
        p.add_argument("--preparation", required=True); p.add_argument("--config", required=True)
        if name == "preflight":
            p.add_argument("--output", required=True); p.add_argument("--gpu-index", type=int, required=True)
        else:
            p.add_argument("--output-dir", required=True); p.add_argument("--runtime-evidence", required=True)
    args = parser.parse_args()
    if args.command == "config-template": result = default_config()
    elif args.command == "preflight": result = preflight(args.preparation, args.config, args.output, args.gpu_index)
    else: result = train(args.preparation, args.config, args.runtime_evidence, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
