"""Bounded four-arm public recheck for the recreated adapters.

freeze/probe/generate never open gold. analyze first validates all four complete
outputs and replays execution, then reads answers. Historical files are immutable.
The CLI accepts real completed reconstruction evidence only; CPU fixtures are
supported solely by explicit internal test arguments, never by a CLI switch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pwd
import re
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from . import inference
from .compare import indexed, percentile, validate_prediction
from .holdout_analysis import GROUP_NAMES, compare_fixed, question_groups, seed_average_bootstrap
from .recovery import Excluded, replay_rollout
from .training_data import read_jsonl
from experiments.condition_consistency.executor import KoPLExecutor, compare_answers

PROJECT = Path(__file__).resolve().parents[2]
REBUILD = Path("results/agent_feedback/rebuild_20261130_v2")
SPLIT = Path("results/agent_feedback/split_manifest.json")
KB = Path("datasets/kqa_pro/kb.json")
BASE = Path("models/qwen2.5-3b-instruct")
JOBS = Path("results/agent_feedback/jobs")
ROLE_LABELS = {"A1": "A_20261003", "C1": "C_20261003",
               "A2": "A_20261004", "C2": "C_20261004"}
LABELS = tuple(ROLE_LABELS.values())
SEEDS = (20261003, 20261004)
INFERENCE = {"batch_size": 8, "seed": 20261003, "max_context": 8192,
             "max_generated": 2048, "program": False, "offset": 0}
STATISTICS = {"bootstrap_replicates": 5000, "bootstrap_seed": 20261003,
              "confidence_level": 0.95, "unit": "question, retaining both continuation seeds",
              "target_gain": None, "model_selection": False}
CAP_SECONDS = {"probe": 300, "generate": 9000}
STAGE_CAP_HOURS = 10.5
FOLLOWUP_RESERVATION_HOURS = 9 + 5 / 60 + 8
CORE_VERSIONS = {"torch": "2.6.0+cu124", "transformers": "5.18.0",
                 "tokenizers": "0.23.2", "peft": "0.21.2", "accelerate": "1.15.0",
                 "trl": "1.14.1", "datasets": "5.2.0"}
DEFERRED = tuple(f"data/agent_feedback/{s}.{k}.jsonl"
                 for s in ("dev", "holdout") for k in ("questions", "gold"))


def read(path):
    # Every control/metadata read is protected before opening, including aliases.
    guard_hash_paths([str(path)], DEFERRED)
    return json.loads(Path(path).read_text())


def digest(path, *, allow_deferred=False):
    path = Path(path)
    if not allow_deferred:
        for name in DEFERRED:
            forbidden = Path(name)
            if (path.resolve() == forbidden.resolve()
                    or path.exists() and forbidden.exists() and os.path.samefile(path, forbidden)):
                raise ValueError("Deferred question/gold file requires an explicit permitted phase")
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_new(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A first job registration is read concurrently by other supervisors.
    # Publish complete bytes atomically; link() also refuses existing targets.
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            if jsonl:
                for row in value:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def finite(value, *, nonnegative=True):
    return (type(value) in (int, float) and math.isfinite(value)
            and (not nonnegative or value >= 0))


def local_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Project-relative path required: " + str(value))
    resolved = path.resolve()
    if not resolved.is_relative_to(PROJECT.resolve()):
        raise ValueError("Path escapes project")
    current = PROJECT
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Project input/output paths must not be symlinks")
    return path


def guard_hash_paths(paths, deferred):
    """Check the entire map before hashing any entry, including resolved aliases."""
    forbidden = [Path(x).resolve() for x in deferred]
    for name in paths:
        path = local_path(name)
        if path.resolve() in forbidden:
            raise ValueError("Deferred question/gold file in eager hash map")
        if path.exists() and any(p.exists() and os.path.samefile(path, p) for p in forbidden):
            raise ValueError("Deferred data hardlink in eager hash map")


def check_hashes(expected, deferred=()):
    guard_hash_paths(expected, deferred)
    for path, expected_hash in expected.items():
        if not re.fullmatch(r"[a-f0-9]{64}", expected_hash) or digest(path) != expected_hash:
            raise ValueError("Missing or changed bound file: " + path)


def split_metadata(split, *, fixture=False):
    result = {}
    for name, count in (("dev", 500), ("holdout", 2000)):
        item = deepcopy(split["splits"][name])
        ids = item["ids"]
        if (not ids or any(type(x) not in (str, int) for x in ids)
                or len(set(ids)) != len(ids) or item["count"] != len(ids)
                or not fixture and len(ids) != count):
            raise ValueError("Invalid original split identity")
        for key in ("questions", "gold"):
            path = local_path(item[key]["path"])
            if not fixture and str(path) != f"data/agent_feedback/{name}.{'questions' if key == 'questions' else 'gold'}.jsonl":
                raise ValueError("Unexpected original split path")
            if not re.fullmatch(r"[a-f0-9]{64}", item[key]["sha256"]):
                raise ValueError("Invalid deferred data hash")
        result[name] = item
    if set(result["dev"]["ids"]) & set(result["holdout"]["ids"]):
        raise ValueError("Development and holdout IDs overlap")
    training_ids = set(split["splits"].get("train", {}).get("ids", []))
    if training_ids & (set(result["dev"]["ids"]) | set(result["holdout"]["ids"])):
        raise ValueError("Evaluation metadata overlaps training IDs")
    return result


def deferred_paths(splits):
    return [splits[s][k]["path"] for s in ("dev", "holdout") for k in ("questions", "gold")]


def runtime_identity():
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 10) or os.geteuid() == 0
            or pwd.getpwuid(os.geteuid()).pw_name != "yxsong"
            or os.environ.get("PYTHONHASHSEED") != "20261003" or os.environ.get("LD_PRELOAD")
            or Path.cwd().resolve() != PROJECT.resolve()):
        raise ValueError("Use yxsong, the registered Linux/Python3.10 project and fixed hash seed")
    expected_python = PROJECT / ".venv/bin/python"
    if (Path(sys.executable).absolute() != expected_python.absolute()
            or Path(sys.prefix).resolve() != (PROJECT / ".venv").resolve()
            or Path(sys.executable).resolve() != expected_python.resolve()):
        raise ValueError("Use the restored project interpreter")
    original_path = sys.path[:]
    try:
        sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != PROJECT.resolve()]
        modules = {name: importlib.import_module(name) for name in CORE_VERSIONS}
    finally:
        sys.path[:] = original_path
    installed = Path(importlib.metadata.distribution("datasets").locate_file("datasets/__init__.py")).resolve()
    if Path(modules["datasets"].__file__).resolve() != installed or not hasattr(modules["datasets"], "Dataset"):
        raise ValueError("The project datasets package shadows Hugging Face datasets")
    versions = {name: importlib.metadata.version(name) for name in CORE_VERSIONS}
    if versions != CORE_VERSIONS:
        raise ValueError("Runtime differs from the registered reconstructed environment")
    origins = {}
    for name, module in modules.items():
        expected = Path(importlib.metadata.distribution(name).locate_file(name + "/__init__.py")).resolve()
        if Path(module.__file__).resolve() != expected:
            raise ValueError("Unexpected installed module origin: " + name)
        origins[name] = {"path": str(expected), "sha256": digest(expected)}
    source = PROJECT / "external/kqa_pro_baselines"
    sys.path.insert(0, str(source))
    official = importlib.import_module("Program.executor_rule")
    values = importlib.import_module("utils.value_class")
    for module, filename in ((official, "Program/executor_rule.py"), (values, "utils/value_class.py")):
        if Path(module.__file__).resolve() != (source / filename).resolve():
            raise ValueError("Unexpected official executor module origin")
    from experiments.condition_consistency.executor import _official_equal
    if Path(_official_equal().__code__.co_filename).resolve() != (source / "evaluate.py").resolve():
        raise ValueError("Unexpected official answer comparator origin")
    distributions = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions()
                     if d.metadata.get("Name")}
    return {"user": "yxsong", "uid": os.geteuid(), "python_executable": sys.executable,
            "python_realpath": str(Path(sys.executable).resolve()), "python_prefix": sys.prefix,
            "python_version": sys.version,
            "python_hash_seed": "20261003", "versions": versions,
            "package_origins": origins, "installed_distributions": dict(sorted(distributions.items())),
            "executor_origin": str(source / "Program/executor_rule.py"),
            "answer_comparator_origin": str(source / "evaluate.py")}


def require_runtime(protocol):
    if runtime_identity() != protocol["runtime"]:
        raise ValueError("Actual runtime no longer matches the frozen binding")


def idle_gpu(index):
    if type(index) is not int or index not in range(4):
        raise ValueError("Explicit GPU index 0..3 required")
    root = ET.fromstring(subprocess.check_output(["nvidia-smi", "-i", str(index), "-q", "-x"], text=True, timeout=20))
    devices = root.findall("gpu")
    if len(devices) != 1 or devices[0].findtext("gpu_recovery_action") != "None":
        raise RuntimeError("GPU recovery state is unresolved")
    active = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-compute-apps=pid",
                                      "--format=csv,noheader"], text=True, timeout=20).strip()
    values = subprocess.check_output(["nvidia-smi", "-i", str(index),
        "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=20).strip().split(",")
    if (active or len(values) != 2 or not all(x.strip().isdigit() for x in values)
            or int(values[0]) > 128 or int(values[1]) > 5):
        raise RuntimeError("GPU is occupied; no existing process is interrupted")


def checkpoint_identity(plan, splits, *, allow_fixture=False):
    """Hash and validate completed assets; never construct missing identities."""
    root = local_path(plan["output_root"])
    if root != REBUILD:
        raise ValueError("Unexpected reconstruction output root")
    controller = read(root / "controller_status.json")
    if controller.get("evidence_kind") == "cpu_fixture" and not allow_fixture:
        raise ValueError("CPU fixture reconstruction cannot freeze a real model evaluation")
    plan_path = root / "plan.json"
    if controller.get("status") != "completed" or controller.get("plan_sha256") != digest(plan_path):
        raise ValueError("Five-model reconstruction is not fully completed")
    tasks = {x["name"]: x for x in plan["tasks"] if x["name"] != "smoke"}
    if set(tasks) != {"I", *ROLE_LABELS}:
        raise ValueError("Expected the shared I and four paired continuation models")
    hashes = {str(plan_path): digest(plan_path), str(root / "controller_status.json"): digest(root / "controller_status.json")}
    result = {}
    for name in ("I", *ROLE_LABELS):
        task = tasks[name]
        output = local_path(task["output"])
        if (output != root / name or controller["models"].get(name, {}).get("status") != "completed"
                or controller["models"][name].get("local_backup_verified") is not True):
            raise ValueError("Checkpoint role, directory or completion differs")
        manifest_path, ack_path = output / "artifact_manifest.json", root / "backup_acks" / f"{name}.json"
        artifact, ack = read(manifest_path), read(ack_path)
        if artifact.get("evidence_kind") == "cpu_fixture" and not allow_fixture:
            raise ValueError("CPU fixture checkpoint cannot enter a real model evaluation")
        if (artifact.get("schema") != "recreated_adapter_artifact_v1" or artifact.get("model") != name
                or artifact.get("output") != str(output) or artifact.get("training_result_validated") is not True
                or ack.get("verified") is not True or ack.get("model") != name
                or ack.get("verified_files") != len(artifact.get("files", []))
                or ack.get("artifact_manifest_sha256") != digest(manifest_path)):
            raise ValueError("Checkpoint artifact/backup verification is missing or differs")
        entries = {}
        for item in artifact["files"]:
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Invalid checkpoint member path")
            if relative.parts[0] != "model" and str(relative) not in {"input_manifest.json", "run_result.json"}:
                raise ValueError("Unexpected checkpoint artifact member")
            path = local_path(output / relative)
            if path.is_symlink() or str(path) in entries:
                raise ValueError("Symlink or duplicate checkpoint member")
            guard_hash_paths([str(path)], deferred_paths(splits))
            if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
                raise ValueError("Checkpoint file identity differs")
            entries[str(path)] = item["sha256"]
        weight, config = output / "model/adapter_model.safetensors", output / "model/adapter_config.json"
        if not {str(weight), str(config), str(output / "input_manifest.json"), str(output / "run_result.json")} <= set(entries):
            raise ValueError("Complete checkpoint/config/training metadata required")
        if artifact.get("new_adapter_sha256") != entries[str(weight)]:
            raise ValueError("Artifact weight declaration differs from its actual payload")
        inputs, trained = read(output / "input_manifest.json"), read(output / "run_result.json")
        if not allow_fixture and any(x.get("evidence_kind") == "cpu_fixture" for x in (inputs, trained)):
            raise ValueError("CPU fixture training metadata is not real model evidence")
        original_path = local_path(task["original_input_manifest"])
        original_hash = plan["inputs_sha256"][str(original_path)]
        check_hashes({str(original_path): original_hash}, deferred_paths(splits))
        expected_config = deepcopy(read(original_path)["config"])
        expected_config.update(output=str(output), adapter=None if name == "I" else str(root / "I/model"))
        if (inputs["config"] != expected_config or expected_config["data"] != task["data"]
                or trained.get("seed") != expected_config["seed"]
                or any(inputs["versions"].get(k) != CORE_VERSIONS[k]
                       for k in ("torch", "transformers", "peft", "accelerate", "trl"))):
            raise ValueError("Rebuilt recipe or actual package versions differ")
        entries[str(original_path)] = original_hash
        for key in ("examples", "input_tokens", "supervised_tokens", "token_cache_sha256"):
            if inputs[key] != task["expected"][key]:
                raise ValueError("Rebuilt training input differs: " + key)
        for key in ("actual_supervised_tokens", "actual_input_tokens"):
            if trained[key] != task["expected"][key]:
                raise ValueError("Actual training exposure differs")
        if (trained.get("status") != "completed" or trained.get("gpu_count") != 1
                or not finite(trained["metrics"]["train_loss"])
                or trained["script_sha256"] != plan["inputs_sha256"]["experiments/agent_feedback/train_sft.py"]
                or trained["data_sha256"] != plan["inputs_sha256"][task["data"]]):
            raise ValueError("Rebuilt training provenance differs")
        job_path = JOBS / (task["job_name"] + ".json")
        job = read(job_path)
        if job.get("evidence_kind") == "cpu_fixture" and not allow_fixture:
            raise ValueError("CPU fixture training job is not real model evidence")
        if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("finished_at") is None
                or job.get("command") != task["command"] or job.get("user") != plan["account"]):
            raise ValueError("Rebuilt training job is incomplete or mismatched")
        if name != "I":
            cfg, lineage = inputs["config"], inputs.get("continuation", {})
            if (cfg.get("adapter") != str(root / "I/model") or cfg.get("pretokenized") is not True
                    or cfg.get("seed") != int(ROLE_LABELS[name].split("_")[1])
                    or lineage.get("adapter_weights_sha256") != result["I"]["adapter_weight_sha256"]
                    or lineage.get("manifest_sha256") != plan["inputs_sha256"]["results/agent_feedback/continuation_data.json"]):
                raise ValueError("Four-arm shared-I or matched-corpus lineage differs")
        for path in (manifest_path, ack_path, job_path):
            entries[str(path)] = digest(path)
        hashes.update(entries)
        result[name] = {"adapter": str(output / "model"), "adapter_weight_sha256": entries[str(weight)],
                        "adapter_config_sha256": entries[str(config)],
                        "old_adapter_weight_sha256": task["old_adapter_sha256"],
                        "weight_bytes_match_old": entries[str(weight)] == task["old_adapter_sha256"],
                        "artifact_manifest_sha256": digest(manifest_path), "local_backup_verified": True}
    return result, hashes


def sources():
    fixed = ["experiments/agent_feedback/rebuilt_public_runs.py", "experiments/agent_feedback/inference.py",
            "experiments/agent_feedback/compare.py", "experiments/agent_feedback/holdout_analysis.py",
            "experiments/agent_feedback/recovery.py", "experiments/agent_feedback/environment.py",
            "experiments/agent_feedback/training_data.py", "experiments/agent_feedback/run_job.py",
            "experiments/condition_consistency/executor.py", "external/kqa_pro_baselines/utils/value_class.py",
            "external/kqa_pro_baselines/Program/executor_rule.py", "external/kqa_pro_baselines/evaluate.py"]
    return sorted(set(fixed) | {str(p.relative_to(PROJECT)) for p in
                  (PROJECT / "external/runtime_deps").rglob("*.py")})


def source_identity_map(plan, splits, *, allow_fixture=False):
    identities, hashes = checkpoint_identity(plan, splits, allow_fixture=allow_fixture)
    check_hashes(plan["implementation_sha256"], deferred_paths(splits))
    hashes.update(plan["implementation_sha256"])
    for name, expected in plan["inputs_sha256"].items():
        if Path(name).parent == BASE:
            check_hashes({name: expected}, deferred_paths(splits)); hashes[name] = expected
    lock = "reports/server_restore_20261130/requirements-linux.lock"
    if digest(lock) != plan["inputs_sha256"][lock]:
        raise ValueError("Environment lock changed")
    for path in [*sources(), str(SPLIT), str(KB), lock]:
        guard_hash_paths([path], deferred_paths(splits)); hashes[path] = digest(path)
    if hashes[str(KB)] != read(SPLIT)["source_sha256"]["kb.json"]:
        raise ValueError("Original knowledge base changed")
    return identities, hashes


def ledger_state(now):
    seconds, active = 0.0, []
    for path in JOBS.glob("*.json"):
        row = read(path)
        start = row.get("started_at")
        end = row.get("finished_at")
        devices = row.get("gpus")
        if (not finite(start) or not isinstance(devices, list) or not devices
                or any(type(g) is not int or g not in range(4) for g in devices)
                or len(set(devices)) != len(devices) or end is not None and not finite(end)):
            raise ValueError("Invalid project job ledger")
        if end is None:
            active.append(str(path)); end = now
        if end < start: raise ValueError("Project job clock moved backwards")
        seconds += (end - start) * len(devices)
    return seconds, active


def validate_budget_review(review, plan):
    if (review.get("schema") != "rebuilt_public_budget_review_v1" or review.get("status") != "reviewed"
            or review.get("source_rebuild_plan_sha256") != digest(Path(plan["output_root"]) / "plan.json")
            or review.get("documented_anchor_gpu_hours") != plan["documented_prior_gpu_hours"]
            or review.get("agent_ledger_anchor_seconds") != plan["agent_ledger_baseline_gpu_seconds"]):
        raise ValueError("Explicit current cross-task budget review required")
    for key in ("documented_anchor_gpu_hours", "agent_ledger_anchor_seconds", "outside_ledger_delta_gpu_hours",
                "reserved_followup_gpu_hours", "reviewed_at"):
        if not finite(review.get(key)):
            raise ValueError("Budget values must be finite and nonnegative")
    if review["reserved_followup_gpu_hours"] < FOLLOWUP_RESERVATION_HOURS:
        raise ValueError("Preserve the registered same-state and domain allowances")


def budget_state(protocol, reserve_seconds, *, now=None, ledger_seconds=None):
    if not finite(reserve_seconds):
        raise ValueError("Invalid reservation")
    now = time.time() if now is None else now
    ledger_seconds = ledger_state(now)[0] if ledger_seconds is None else ledger_seconds
    review = protocol["budget_review"]
    if not finite(ledger_seconds) or ledger_seconds + .001 < review["agent_ledger_anchor_seconds"]:
        raise ValueError("Job ledger regressed or is incomplete")
    used = review["documented_anchor_gpu_hours"] + review["outside_ledger_delta_gpu_hours"] + (
        ledger_seconds - review["agent_ledger_anchor_seconds"]) / 3600
    phase = 0.0
    for stage in CAP_SECONDS:
        for spec in protocol["models"]:
            path = JOBS / (job_name(protocol, stage, spec["label"]) + ".json")
            if path.exists():
                row = read(path)
                start, end = row.get("started_at"), row.get("finished_at", now)
                end = now if end is None else end
                if not finite(start) or not finite(end) or end < start or len(row.get("gpus", [])) != 1:
                    raise ValueError("Invalid stage job accounting")
                phase += end - start
    if (phase + reserve_seconds > STAGE_CAP_HOURS * 3600 + 1e-6
            or used + reserve_seconds / 3600 + review["reserved_followup_gpu_hours"] > 72 + 1e-9):
        raise RuntimeError("Insufficient registered project or stage allowance")
    return {"project_gpu_hours_before_reservation": used, "stage_gpu_seconds_before_reservation": phase,
            "reserved_gpu_seconds": reserve_seconds, "followup_gpu_hours_preserved": review["reserved_followup_gpu_hours"]}


def generation_config(protocol, spec, stage):
    split = protocol["splits"]["dev" if stage == "probe" else "holdout"]
    root = Path(protocol["output_root"]) / ("probe" if stage == "probe" else "predictions")
    return {"command": "generate", "model": str(BASE), "adapter": spec["adapter"],
            "questions": split["questions"]["path"], "output": str(root / (spec["label"] + ".jsonl")),
            "kb": str(KB), **INFERENCE, "limit": min(8, split["count"]) if stage == "probe" else 0}


def job_name(protocol, stage, label):
    return protocol["job_prefix"] + stage + "_" + label


def child_command(protocol, stage, label, protocol_path):
    return [protocol["runtime"]["python_executable"], "-u", "-m", "experiments.agent_feedback.rebuilt_public_runs",
            "child", "--protocol", str(protocol_path), "--stage", stage, "--arm", label]


def build_protocol(output_root, plan_path, plan, splits, runtime, identities, hashes, budget_review,
                   budget_review_path, *, fixture=False):
    models = [{"role": role, "label": label, **identities[role]} for role, label in ROLE_LABELS.items()]
    protocol = {"schema": "rebuilt_four_arm_public_v1", "status": "frozen_awaiting_probe",
                "ready": not fixture, "evidence_kind": "cpu_fixture" if fixture else "real_model",
                "output_root": str(output_root), "rebuild_plan": str(plan_path),
                "rebuild_plan_sha256": digest(plan_path), "runtime": runtime, "models": models,
                "collector_I": identities["I"], "splits": splits, "inputs_sha256": hashes,
                "inference": INFERENCE, "statistics": STATISTICS, "budget_review": budget_review,
                "budget_review_path": str(budget_review_path),
                "stage_cap_gpu_hours": STAGE_CAP_HOURS, "job_prefix": output_root.name + "_",
                "training": False, "model_selection": False, "automatic_next_round": False,
                "P_policy": "Historical contextual reference only; no P adapter or new P run required."}
    return protocol


def freeze(args):
    runtime = runtime_identity()
    plan_path = local_path(args.rebuild_plan)
    plan = read(plan_path)
    if plan_path != REBUILD / "plan.json" or plan["account"] != runtime["user"] or plan["remote_project"] != str(PROJECT):
        raise ValueError("Use the registered reconstruction plan and project")
    output = local_path(args.output_root)
    if output.parent != REBUILD or not re.fullmatch(r"public_recheck_[A-Za-z0-9_]+", output.name):
        raise ValueError("Use a new public_recheck_* directory under this reconstruction")
    if output.exists():
        raise FileExistsError("Keep every prior evaluation directory")
    splits = split_metadata(read(SPLIT))
    if digest(SPLIT) != plan["inputs_sha256"][str(SPLIT)]:
        raise ValueError("Original split metadata changed")
    identities, hashes = source_identity_map(plan, splits)
    review_path = local_path(args.budget_review)
    review = read(review_path); validate_budget_review(review, plan)
    hashes[str(review_path)] = digest(review_path)
    protocol = build_protocol(output, plan_path, plan, splits, runtime, identities, hashes, review, review_path)
    budget_state(protocol, STAGE_CAP_HOURS * 3600)
    output.mkdir(parents=True)
    write_new(output / "protocol.json", protocol)
    write_new(output / "freeze_record.json", {"protocol_sha256": digest(output / "protocol.json"),
                "frozen_at": time.time(), "gold_opened": False, "questions_opened": False})
    print("FOUR_ARM_BINDING_FROZEN; RUN PROBE BEFORE FULL GENERATION")


def validate_protocol(protocol, *, allow_fixture=False):
    fixture = protocol.get("evidence_kind") == "cpu_fixture"
    if (protocol.get("schema") != "rebuilt_four_arm_public_v1" or fixture and not allow_fixture
            or not fixture and (protocol.get("evidence_kind") != "real_model" or protocol.get("ready") is not True)):
        raise ValueError("A real frozen binding is required")
    if ([x["label"] for x in protocol["models"]] != list(LABELS)
            or [x["role"] for x in protocol["models"]] != list(ROLE_LABELS)
            or protocol["inference"] != INFERENCE or protocol["statistics"] != STATISTICS
            or protocol["stage_cap_gpu_hours"] != STAGE_CAP_HOURS
            or any(protocol.get(k) is not False for k in ("training", "model_selection", "automatic_next_round"))):
        raise ValueError("Four-arm design differs from the registered comparison")
    root = local_path(protocol["output_root"])
    if not fixture and (root.parent != REBUILD or not re.fullmatch(r"public_recheck_[A-Za-z0-9_]+", root.name)):
        raise ValueError("Unexpected output namespace")
    for spec in protocol["models"]:
        if spec["adapter"] != str(Path(protocol["rebuild_plan"]).parent / spec["role"] / "model"):
            raise ValueError("Arm adapter path or role differs")
    split_metadata({"splits": protocol["splits"]}, fixture=fixture)


def read_protocol(path, *, allow_fixture=False):
    path = local_path(path); protocol = read(path)
    validate_protocol(protocol, allow_fixture=allow_fixture)
    if path != Path(protocol["output_root"]) / "protocol.json":
        raise ValueError("Protocol path differs from its output namespace")
    seal = read(path.parent / "freeze_record.json")
    if seal.get("protocol_sha256") != digest(path) or seal.get("gold_opened") is not False:
        raise ValueError("Frozen protocol identity differs")
    plan_path = local_path(protocol["rebuild_plan"])
    if plan_path != REBUILD / "plan.json" or digest(plan_path) != protocol["rebuild_plan_sha256"]:
        raise ValueError("Reconstruction plan identity differs")
    plan = read(plan_path)
    expected_splits = split_metadata(read(SPLIT), fixture=allow_fixture)
    if (protocol["splits"] != expected_splits or digest(SPLIT) != plan["inputs_sha256"][str(SPLIT)]
            or protocol["job_prefix"] != Path(protocol["output_root"]).name + "_"):
        raise ValueError("Split metadata or job namespace differs")
    review_path = local_path(protocol["budget_review_path"])
    review = read(review_path); validate_budget_review(review, plan)
    if review != protocol["budget_review"]:
        raise ValueError("Embedded budget differs from the reviewed record")
    identities, required = source_identity_map(plan, expected_splits, allow_fixture=allow_fixture)
    required[str(review_path)] = digest(review_path)
    expected_models = [{"role": role, "label": label, **identities[role]} for role, label in ROLE_LABELS.items()]
    if (protocol["models"] != expected_models or protocol["collector_I"] != identities["I"]
            or protocol["inputs_sha256"] != required):
        raise ValueError("Required checkpoint/source bindings differ or are missing")
    check_hashes(protocol["inputs_sha256"], deferred_paths(protocol["splits"]))
    return protocol


def require_questions(protocol, stage):
    split = protocol["splits"]["dev" if stage == "probe" else "holdout"]
    path = split["questions"]["path"]
    guard_hash_paths([path], [protocol["splits"][s]["gold"]["path"] for s in ("dev", "holdout")])
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != split["questions"]["sha256"]:
        raise ValueError("Question file changed")
    rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    inference.validate_questions(rows)
    if [x["id"] for x in rows] != split["ids"]:
        raise ValueError("Question order differs from the frozen split")
    return rows[:8] if stage == "probe" else rows


def output_paths(protocol, spec, stage):
    prediction = Path(generation_config(protocol, spec, stage)["output"])
    return prediction, prediction.with_suffix(".runtime.json"), JOBS / (job_name(protocol, stage, spec["label"]) + ".json")


def validate_output(protocol, spec, stage, started, protocol_path):
    path, runtime_path, job_path = output_paths(protocol, spec, stage)
    guard_hash_paths([str(path), str(runtime_path), str(job_path)], deferred_paths(protocol["splits"]))
    job, runtime = read(job_path), read(runtime_path)
    label = spec["label"]
    if (job.get("name") != job_name(protocol, stage, label) or job.get("status") != "completed"
            or job.get("returncode") != 0 or job.get("stop_reason")
            or job.get("evidence_kind") != protocol["evidence_kind"]
            or job.get("cap_gpu_seconds") != CAP_SECONDS[stage]
            or job.get("protocol_sha256") != started["protocol_sha256"]
            or job.get("user") != protocol["runtime"]["user"] or type(job.get("uid")) is not int
            or job["uid"] != protocol["runtime"]["uid"] or job["uid"] <= 0
            or job.get("gpus") != [started["gpu_by_label"][label]]
            or job.get("command") != child_command(protocol, stage, label, protocol_path)):
        raise ValueError("Incomplete, wrong-owner or mismatched evaluation job")
    if (not all(finite(job.get(k)) for k in ("started_at", "finished_at", "gpu_seconds"))
            or job["finished_at"] < job["started_at"]
            or job["started_at"] < started["started_at"]
            or not math.isclose(job["gpu_seconds"], job["finished_at"] - job["started_at"], abs_tol=.001)
            or job["gpu_seconds"] > CAP_SECONDS[stage] + .001):
        raise ValueError("Invalid or over-limit evaluation GPU accounting")
    rows = read_jsonl(path)
    split = protocol["splits"]["dev" if stage == "probe" else "holdout"]
    ids = split["ids"][:8] if stage == "probe" else split["ids"]
    if list(indexed(rows, label)) != ids:
        raise ValueError("Complete ordered coverage required")
    for row in rows:
        if row.get("evidence_kind", "real_model") != protocol["evidence_kind"]:
            raise ValueError("CPU fixture predictions cannot enter a real model run")
        validate_prediction(row, label)
        if row["calls"] > 24 or row["generated_tokens"] > 2048:
            raise ValueError("Inference budget exceeded")
    totals = {k: sum(x[k] for x in rows) for k in ("calls", "input_tokens", "generated_tokens", "total_tokens", "invalid_calls")}
    if (runtime.get("evidence_kind", "real_model") != protocol["evidence_kind"]
            or runtime.get("status") != "completed" or runtime.get("config") != generation_config(protocol, spec, stage)
            or runtime.get("selected_questions") != len(ids) or runtime.get("source_questions") != split["count"]
            or runtime.get("totals") != {**totals, "questions": len(ids)} or not finite(runtime.get("seconds"))):
        raise ValueError("Runtime configuration, coverage or counters differ")
    return rows, {str(p): digest(p) for p in (path, runtime_path, job_path)}


def replay_four(predictions, questions, executor):
    if set(predictions) != set(LABELS):
        raise ValueError("All four agents required for execution replay")
    q = indexed(questions, "questions"); inference.validate_questions(questions)
    errors = []; counts = {}
    for label in LABELS:
        rows = predictions[label]
        if list(indexed(rows, label)) != list(q):
            raise ValueError("Replay requires complete ordered coverage")
        counts[label] = {"trajectories": len(rows), "mismatches": 0}
        for row in rows:
            try:
                _, episode = replay_rollout(executor, row, q[row["id"]], 24)
                if (episode.selected != row["selected_handle"] or episode.calls != row["calls"]
                        or sum(not event["observation"]["ok"] for event in row["events"]) != row["invalid_calls"]
                        or episode.done and row["stop_reason"] != ("finished" if episode.prediction is not None else "call_budget")
                        or not episode.done and row["stop_reason"] not in {"context_budget", "generation_budget"}):
                    raise ValueError("Final state or stop reason differs")
            except (Excluded, ValueError, TypeError, KeyError, IndexError) as error:
                errors.append({"arm": label, "id": row["id"], "reason": getattr(error, "reason", str(error))})
                counts[label]["mismatches"] += 1
    return {"audit_passed": not errors, "mismatch_count": len(errors), "mismatches": errors,
            "models": counts, "questions": len(questions), "gold_opened": False}


def require_complete(protocol_path, protocol, stage, *, allow_fixture=False):
    root = Path(protocol["output_root"])
    started, complete = read(root / f"{stage}.started.json"), read(root / f"{stage}.complete.json")
    if (started.get("stage") != stage or complete.get("stage") != stage
            or started.get("evidence_kind") != protocol["evidence_kind"]
            or complete.get("evidence_kind") != protocol["evidence_kind"]
            or started.get("gold_opened") is not False
            or set(started.get("gpu_by_label", {})) != set(LABELS)
            or any(type(g) is not int or g not in range(4) for g in started["gpu_by_label"].values())
            or started.get("protocol_sha256") != digest(protocol_path)
            or complete.get("protocol_sha256") != digest(protocol_path)
            or complete.get("started_sha256") != digest(root / f"{stage}.started.json")
            or complete.get("status") != "completed" or complete.get("gold_opened") is not False):
        raise ValueError("Bound complete generation required")
    required = {str(p) for s in protocol["models"] for p in output_paths(protocol, s, stage)}
    if set(complete["outputs_sha256"]) != required:
        raise ValueError("Completion must bind exactly twelve output/runtime/job files")
    check_hashes(complete["outputs_sha256"], deferred_paths(protocol["splits"]))
    predictions, hashes = {}, {}
    for spec in protocol["models"]:
        predictions[spec["label"]], bound = validate_output(protocol, spec, stage, started, protocol_path)
        hashes.update(bound)
    if hashes != complete["outputs_sha256"]:
        raise ValueError("Complete output bindings differ")
    if stage == "probe":
        audit = read(root / "probe.replay.json")
        if (complete.get("replay_sha256") != digest(root / "probe.replay.json")
                or audit.get("audit_passed") is not True or audit.get("mismatch_count") != 0):
            raise ValueError("Successful probe replay is required")
    elif started.get("probe_completion_sha256") != digest(root / "probe.complete.json"):
        raise ValueError("Generation did not retain the checked probe identity")
    return predictions, hashes, started, complete


def save_job(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def terminate_owned(process):
    """The process object is created here with its own session; no external PID is accepted."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def supervise_job(protocol, spec, stage, gpu, protocol_path):
    """Stage already owns the shared project admission lock; no old run_job is mutated."""
    name = job_name(protocol, stage, spec["label"])
    path, log_path = JOBS / (name + ".json"), JOBS / (name + ".log")
    command = child_command(protocol, stage, spec["label"], protocol_path)
    started, monotonic_start = time.time(), time.monotonic()
    record = {"name": name, "supervisor_pid": os.getpid(), "child_pid": None,
              "user": protocol["runtime"]["user"], "uid": os.geteuid(), "gpus": [gpu],
              "command": command, "started_at": started, "heartbeat_at": started,
              "finished_at": None, "status": "starting", "protocol_sha256": digest(protocol_path),
              "evidence_kind": protocol["evidence_kind"], "cap_gpu_seconds": CAP_SECONDS[stage]}
    write_new(path, record)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", WANDB_DISABLED="true")
    process = None
    try:
        with log_path.open("x") as log:
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record.update(child_pid=process.pid, status="running"); save_job(path, record)
            while process.poll() is None:
                record["heartbeat_at"] = time.time(); save_job(path, record)
                try:
                    budget_state(protocol, 0)
                    if time.monotonic() - monotonic_start >= CAP_SECONDS[stage] - 35:
                        raise RuntimeError("per_job_cap")
                except (ValueError, RuntimeError) as error:
                    record["stop_reason"] = str(error)
                    terminate_owned(process)
                    break
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: pass
            code = process.wait()
            record.update(returncode=code, status="completed" if code == 0 and not record.get("stop_reason") else "failed")
    except BaseException as error:
        if process is not None: terminate_owned(process)
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["finished_at"] = time.time()
        record["gpu_seconds"] = record["finished_at"] - started
        save_job(path, record)
    if record["status"] != "completed":
        raise RuntimeError("Bounded inference job failed: " + name)


def run_stage(protocol_path, stage, gpus, *, launcher=None, executor_factory=KoPLExecutor, allow_fixture=False):
    if stage not in CAP_SECONDS:
        raise ValueError("Unknown generation stage")
    JOBS.mkdir(parents=True, exist_ok=True)
    # Legacy run_job uses the same lock for admission. Holding it through this
    # stage prevents another cooperative task from spending this reservation.
    # New children use the local bounded supervisor above, avoiding recursive lock acquisition.
    with (JOBS / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_stage_locked(protocol_path, stage, gpus, launcher=launcher,
                                 executor_factory=executor_factory, allow_fixture=allow_fixture, lock_fd=lock.fileno())


def _run_stage_locked(protocol_path, stage, gpus, *, launcher=None, executor_factory=KoPLExecutor,
                      allow_fixture=False, lock_fd=None):
    protocol = read_protocol(protocol_path, allow_fixture=allow_fixture)
    if allow_fixture and launcher is None:
        raise ValueError("CPU fixtures require an explicit fake launcher")
    require_runtime(protocol)
    root = Path(protocol["output_root"])
    if stage == "generate":
        require_complete(protocol_path, protocol, "probe", allow_fixture=allow_fixture)
    paths = [root / f"{stage}.{suffix}.json" for suffix in ("started", "complete", "failed")]
    paths += [p for s in protocol["models"] for p in output_paths(protocol, s, stage)]
    paths += [JOBS / (job_name(protocol, stage, s["label"]) + ".log") for s in protocol["models"]]
    paths += [JOBS / (job_name(protocol, stage, s["label"]) + ".supervisor.log") for s in protocol["models"]]
    if stage == "probe": paths.append(root / "probe.replay.json")
    if any(p.exists() for p in paths):
        raise FileExistsError("Stage already has artifacts; keep all prior runs")
    if not gpus or len(set(gpus)) != len(gpus) or any(type(g) is not int or g not in range(4) for g in gpus):
        raise ValueError("Select distinct explicit GPUs")
    if ledger_state(time.time())[1]:
        raise RuntimeError("Other project jobs remain unresolved; wait before reserving the stage")
    questions = require_questions(protocol, stage)
    for gpu in gpus: idle_gpu(gpu)
    reserve = STAGE_CAP_HOURS * 3600 if stage == "probe" else 4 * CAP_SECONDS[stage]
    budget = budget_state(protocol, reserve)
    assignments = {s["label"]: gpus[i % len(gpus)] for i, s in enumerate(protocol["models"])}
    marker = {"stage": stage, "protocol_sha256": digest(protocol_path), "started_at": time.time(),
              "gpu_by_label": assignments, "budget": budget, "gold_opened": False,
              "evidence_kind": protocol["evidence_kind"], "controller_pid": os.getpid()}
    if stage == "generate": marker["probe_completion_sha256"] = digest(root / "probe.complete.json")
    write_new(root / f"{stage}.started.json", marker)

    def execute(spec):
        gpu = assignments[spec["label"]]
        idle_gpu(gpu)
        if launcher is not None:
            return launcher(protocol, spec, stage, gpu, protocol_path)
        if lock_fd is None:
            raise RuntimeError("Shared project budget lease is missing")
        command = [protocol["runtime"]["python_executable"], "-u", "-m", "experiments.agent_feedback.rebuilt_public_runs",
                   "supervisor", "--protocol", str(protocol_path), "--stage", stage,
                   "--arm", spec["label"], "--lock-fd", str(lock_fd)]
        # Each watchdog is independent of the parent controller and inherits the
        # same open-file-description lease. Parent death therefore leaves both
        # the per-job deadline and project admission lock in force.
        with (JOBS / (job_name(protocol, stage, spec["label"]) + ".supervisor.log")).open("x") as log:
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log,
                           stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock_fd,))

    errors = []
    for offset in range(0, 4, len(gpus)):
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = {pool.submit(execute, s): s["label"] for s in protocol["models"][offset:offset + len(gpus)]}
            for future in as_completed(futures):
                try: future.result()
                except Exception as error: errors.append({"arm": futures[future], "error": str(error)})
        if errors: break
    if errors:
        write_new(root / f"{stage}.failed.json", {"errors": errors, "gold_opened": False,
                                                  "protocol_sha256": digest(protocol_path)})
        raise RuntimeError("A bounded inference job failed; preserve artifacts")
    predictions, bound = {}, {}
    for spec in protocol["models"]:
        predictions[spec["label"]], hashes = validate_output(protocol, spec, stage, marker, protocol_path)
        bound.update(hashes)
    read_protocol(protocol_path, allow_fixture=allow_fixture)
    if digest(protocol_path) != marker["protocol_sha256"]:
        raise ValueError("Protocol changed during generation")
    require_questions(protocol, stage)
    completion = {"status": "completed", "stage": stage, "protocol_sha256": digest(protocol_path),
                  "started_sha256": digest(root / f"{stage}.started.json"), "outputs_sha256": bound,
                  "gold_opened": False, "evidence_kind": protocol["evidence_kind"]}
    if stage == "probe":
        audit = replay_four(predictions, questions, executor_factory(str(KB)))
        write_new(root / "probe.replay.json", audit)
        if not audit["audit_passed"]: raise ValueError("Probe replay failed; no full generation")
        completion["replay_sha256"] = digest(root / "probe.replay.json")
    budget_state(protocol, 0)
    write_new(root / f"{stage}.complete.json", completion)


def supervisor(args):
    def interrupted(signum, _frame):
        raise InterruptedError("Supervisor received signal " + str(signum))
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupted)
    descriptor = os.fstat(args.lock_fd)
    target = (JOBS / "budget.lock").stat()
    if (descriptor.st_dev, descriptor.st_ino) != (target.st_dev, target.st_ino):
        raise ValueError("Wrong project budget lease descriptor")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = read_protocol(args.protocol); require_runtime(protocol)
    started = read(Path(protocol["output_root"]) / f"{args.stage}.started.json")
    if (started.get("controller_pid") != os.getppid()
            or started.get("protocol_sha256") != digest(args.protocol)
            or started.get("stage") != args.stage or started.get("gold_opened") is not False):
        raise ValueError("Supervisor must be admitted by its registered stage controller")
    spec = next(s for s in protocol["models"] if s["label"] == args.arm)
    gpu = started["gpu_by_label"][args.arm]
    idle_gpu(gpu); budget_state(protocol, CAP_SECONDS[args.stage])
    supervise_job(protocol, spec, args.stage, gpu, args.protocol)


def child(args):
    protocol = read_protocol(args.protocol)
    require_runtime(protocol)
    spec = next(s for s in protocol["models"] if s["label"] == args.arm)
    root = Path(protocol["output_root"])
    started = read(root / f"{args.stage}.started.json")
    if started["protocol_sha256"] != digest(args.protocol):
        raise ValueError("A registered stage start is required")
    gpu = started["gpu_by_label"][args.arm]
    job = read(JOBS / (job_name(protocol, args.stage, args.arm) + ".json"))
    if (job.get("supervisor_pid") != os.getppid() or job.get("command") != child_command(protocol, args.stage, args.arm, args.protocol)
            or job.get("gpus") != [gpu] or job.get("user") != "yxsong"
            or job.get("uid") != os.geteuid() or job.get("evidence_kind") != "real_model"
            or job.get("protocol_sha256") != digest(args.protocol)
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu)):
        raise ValueError("Child must be launched by its registered bounded supervisor")
    if args.stage == "generate": require_complete(args.protocol, protocol, "probe")
    require_questions(protocol, args.stage); idle_gpu(gpu)
    config = generation_config(protocol, spec, args.stage)
    prediction = Path(config["output"])
    if prediction.exists() or prediction.with_suffix(".runtime.json").exists():
        raise FileExistsError("Never overwrite prediction or runtime evidence")
    inference.generate(SimpleNamespace(**config))


def analyze_four(predictions, gold, replicates=5000):
    if set(predictions) != set(LABELS):
        raise ValueError("Exactly four A/C arms are required; no P substitution")
    references = indexed(gold, "gold")
    indexed_arms = {label: indexed(predictions[label], label) for label in LABELS}
    if any(set(rows) != set(references) for rows in indexed_arms.values()):
        raise ValueError("Four-arm coverage differs")
    comparisons = {f"C_vs_A_{seed}": compare_fixed(predictions[f"A_{seed}"], predictions[f"C_{seed}"], gold, replicates)
                   for seed in SEEDS}
    summaries = {}
    for seed in SEEDS:
        pair = comparisons[f"C_vs_A_{seed}"]["arms"]
        summaries[f"A_{seed}"], summaries[f"C_{seed}"] = pair["baseline"], pair["candidate"]
    groups = {n: {"questions": 0, "correct": {a: 0 for a in LABELS}} for n in GROUP_NAMES}
    differences, scored = [], []
    for ident, reference in references.items():
        correct = {label: int(compare_answers(reference["answer"], indexed_arms[label][ident]["prediction"])) for label in LABELS}
        differences.append(sum(correct[f"C_{s}"] - correct[f"A_{s}"] for s in SEEDS) / 2)
        scored.append({"id": ident, "correct": correct})
        for name in question_groups(reference):
            groups[name]["questions"] += 1
            for label in LABELS: groups[name]["correct"][label] += correct[label]
    for group in groups.values():
        n = group["questions"]
        group["accuracy"] = {a: k / n if n else None for a, k in group["correct"].items()}
        group["C_minus_A_pp_by_seed"] = {
            str(seed): 100 * (group["correct"][f"C_{seed}"] - group["correct"][f"A_{seed}"]) / n if n else None
            for seed in SEEDS}
    primary = seed_average_bootstrap(differences, replicates=replicates, seed=20261003)
    primary.update(A_mean_accuracy=sum(summaries[f"A_{s}"]["accuracy"] for s in SEEDS) / 2,
                   C_mean_accuracy=sum(summaries[f"C_{s}"]["accuracy"] for s in SEEDS) / 2)
    tails = {}
    for label, rows in predictions.items():
        tails[label] = {}
        for key in ("calls", "input_tokens", "generated_tokens", "total_tokens", "invalid_calls"):
            values = sorted(r["input_tokens"] + r["generated_tokens"] if key == "total_tokens" else r[key] for r in rows)
            tails[label][key] = {"p50": percentile(values, .5), "p95": percentile(values, .95), "max": values[-1]}
    return {"schema": "rebuilt_four_arm_public_analysis_v1", "questions": len(gold), "primary": primary,
            "evaluation_split": "project_holdout_not_official_hidden_test",
            "arms": summaries, "paired_comparisons": comparisons, "descriptive_overlapping_groups": groups,
            "cost_distribution": tails, "model_selection": False, "automatic_next_round": False,
            "group_inference": "descriptive only; no subgroup winner selection or multiplicity-adjusted claims",
            "P_policy": "Original historical reference remains separate; no new P result produced.",
            "interpretation": "Question-paired uncertainty conditions on four fixed checkpoints sharing I and corpus."}, scored


def analyze(protocol_path, *, executor_factory=KoPLExecutor, allow_fixture=False):
    protocol = read_protocol(protocol_path, allow_fixture=allow_fixture)
    require_runtime(protocol)
    root = Path(protocol["output_root"]); output = root / "analysis"
    if output.exists(): raise FileExistsError("Keep prior analysis, including failed audits")
    require_complete(protocol_path, protocol, "probe", allow_fixture=allow_fixture)
    predictions, hashes, _, complete = require_complete(protocol_path, protocol, "generate", allow_fixture=allow_fixture)
    questions = require_questions(protocol, "generate")
    output.mkdir()
    write_new(output / "started.json", {"protocol_sha256": digest(protocol_path),
              "generation_complete_sha256": digest(root / "generate.complete.json"), "gold_opened": False,
              "evidence_kind": protocol["evidence_kind"]})
    audit = replay_four(predictions, questions, executor_factory(str(KB)))
    write_new(output / "execution_audit.json", audit)
    if not audit["audit_passed"]: raise ValueError("Replay failed; gold remains unopened")
    # Recheck after replay and before first answer access, not only after scoring.
    read_protocol(protocol_path, allow_fixture=allow_fixture)
    if digest(root / "generate.complete.json") != read(output / "started.json")["generation_complete_sha256"]:
        raise ValueError("Completion changed during replay")
    check_hashes(hashes, deferred_paths(protocol["splits"]))
    require_questions(protocol, "generate")
    gold_meta = protocol["splits"]["holdout"]["gold"]
    gold_bytes = Path(gold_meta["path"]).read_bytes()
    if hashlib.sha256(gold_bytes).hexdigest() != gold_meta["sha256"]: raise ValueError("Frozen gold differs")
    gold = [json.loads(line) for line in gold_bytes.decode("utf-8").splitlines() if line.strip()]
    if list(indexed(gold, "gold")) != protocol["splits"]["holdout"]["ids"]:
        raise ValueError("Gold coverage/order differs")
    report, scored = analyze_four(predictions, gold, STATISTICS["bootstrap_replicates"])
    read_protocol(protocol_path, allow_fixture=allow_fixture)
    check_hashes(hashes, deferred_paths(protocol["splits"]))
    if digest(gold_meta["path"], allow_deferred=True) != gold_meta["sha256"]:
        raise ValueError("Gold changed during scoring")
    report.update(evidence_kind=protocol["evidence_kind"], protocol_sha256=digest(protocol_path),
                  checkpoint_identities={s["label"]: s["adapter_weight_sha256"] for s in protocol["models"]},
                  execution_audit_sha256=digest(output / "execution_audit.json"),
                  original_outputs_sha256=hashes, gold_sha256=gold_meta["sha256"])
    write_new(output / "question_results.private.jsonl", scored, jsonl=True)
    write_new(output / "summary.json", report)
    for label, metrics in report["arms"].items():
        write_new(output / (label + ".metrics.json"), {**metrics, "evidence_kind": protocol["evidence_kind"]})
    print(json.dumps(report["primary"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--rebuild-plan", type=Path, default=REBUILD / "plan.json")
    p.add_argument("--output-root", type=Path, default=REBUILD / "public_recheck_v1")
    p.add_argument("--budget-review", type=Path, required=True)
    for name in ("probe", "generate", "analyze", "child", "supervisor"):
        p = commands.add_parser(name); p.add_argument("--protocol", type=Path, required=True)
        if name in ("probe", "generate"): p.add_argument("--gpus", default="0,1,2,3")
        if name in ("child", "supervisor"):
            p.add_argument("--stage", choices=CAP_SECONDS, required=True); p.add_argument("--arm", choices=LABELS, required=True)
        if name == "supervisor": p.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    if args.command == "freeze": return freeze(args)
    path = local_path(args.protocol)
    if (path.name != "protocol.json" or path.parent.parent != REBUILD
            or not re.fullmatch(r"public_recheck_[A-Za-z0-9_]+", path.parent.name)):
        raise ValueError("Use a protocol in a new registered public_recheck_* namespace")
    if args.command == "child": return child(args)
    if args.command == "supervisor": return supervisor(args)
    with (args.protocol.parent / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "analyze": return analyze(args.protocol)
        return run_stage(args.protocol, args.command, [int(g) for g in args.gpus.split(",")])


if __name__ == "__main__":
    main()
