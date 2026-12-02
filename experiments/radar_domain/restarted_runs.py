"""Seven fixed domain development tasks behind the completed public diagnostic.

No automatic sequence, retry, final-evaluation command or data editing. One
ordinary-account supervised job charges CUDA preflight and its main task to the
shared project ledger; the unchanged domain ledger also enforces its 8h limit.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments.agent_feedback import rebuilt_public_runs as public
from experiments.agent_feedback import rebuilt_same_state_runs as same
from . import table_training as training
from . import table_runtime as runtime
from .table_job_budget import ROUND_LEDGER_PATH

ROOT = Path("results/radar_domain/restart_20261201_v1")
DATA = Path("data/radar_domain_recovery_v2/restart_20261201_v1")
CONFIG = Path("experiments/radar_domain/configs/restart_20261201_v1")
OLD_CONFIG = Path("experiments/radar_domain/configs/table_runtime_v1")
ENTRY = Path("scripts/radar_restart_20261201/training_entry.py")
PREPARE_SCRIPT = Path("scripts/radar_restart_20261201/prepare.py")
INITIAL = Path("data/radar_domain_recovery_v2/runtime_readiness_20261108/initial_v5/preparation.json")
INITIAL_SHA = "1cdaeb6c0b62b5c9fc4e941b451fccf95c96079870a678389567f19f87d837db"
PAIRED = DATA / "paired_data/preparation.json"
DIAGNOSTIC = same.REBUILD / "same_state_final_20261202_v3"
VERIFIER = Path("scripts/same_state_recheck_20261201/verify_results.py")
COMPLETION_VERIFIER = Path("scripts/same_state_completion_20261201/verify_results.py")
FINAL_VERIFIER = Path("scripts/same_state_final_20261202/verify_results.py")
SELF = Path("experiments/radar_domain/restarted_runs.py")
MODULE = "experiments.radar_domain.restarted_runs"
NAMES = ("train_I", "generate_I_dev", "generate_I_train", "train_A", "train_C", "generate_A_dev", "generate_C_dev")
CAPS = {"train_I": 2., "generate_I_dev": .25, "generate_I_train": 1., "train_A": 1., "train_C": 1., "generate_A_dev": .25, "generate_C_dev": .25}
DEPENDENCIES = {"train_I": (), "generate_I_dev": ("train_I",), "generate_I_train": ("generate_I_dev",),
                "train_A": ("generate_I_train",), "train_C": ("generate_I_train",),
                "generate_A_dev": ("train_A",), "generate_C_dev": ("train_C",)}
ANCHOR_HOURS = 24.205480915484326
ANCHOR_SECONDS = 85223.37118554115
OUTSIDE_HOURS = 0.0010921646000002106
DEFERRED = same.DEFERRED


def guard(paths):
    public.guard_hash_paths([str(p) for p in paths], DEFERRED)


def read(path):
    guard([path]); return json.loads(Path(path).read_text())


def sha(path):
    guard([path]); return public.digest(path)


def hashes(paths):
    paths = list(paths); guard(paths)
    return {str(p): sha(p) for p in paths}


def check(expected):
    guard(expected)
    for path, value in expected.items():
        if sha(path) != value: raise ValueError("Changed domain binding: " + path)


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def diagnostic_gate(*, fixture=False):
    """Read only the completed same-state experiment, never radar evaluation data."""
    plan_path = DIAGNOSTIC / "plan.json"
    if read(plan_path).get("schema") == "same_state_final_plan_v3":
        return final_diagnostic_gate(fixture=fixture)
    if read(plan_path).get("schema") == "same_state_completion_plan_v2":
        return completion_diagnostic_gate(fixture=fixture)
    plan = same.read_plan(plan_path, fixture=fixture)
    same.read_execution_binding(DIAGNOSTIC / "execution_binding.json", fixture=fixture)
    same.stage_complete(plan_path, "resume", fixture=fixture)
    complete_path = DIAGNOSTIC / "analysis.complete.json"
    summary_path = DIAGNOSTIC / "analysis/summary.json"
    private_path = DIAGNOSTIC / "analysis/question_results.private.jsonl"
    review_path = DIAGNOSTIC / "parent_result_review.json"
    complete, review, summary = read(complete_path), read(review_path), read(summary_path)
    expected_kind = "cpu_fixture" if fixture else "real_model"
    if (complete.get("evidence_kind") != expected_kind or complete.get("plan_sha256") != sha(plan_path)
            or complete.get("analysis_sha256") != sha("experiments/agent_feedback/same_state_analysis.py")
            or set(complete.get("outputs_sha256", {})) != {str(summary_path), str(private_path)}
            or summary.get("continuation_replay_passed") is not True
            or review.get("schema") != "same_state_independent_result_review_v1" or review.get("status") != "passed"
            or review.get("evidence_kind") != expected_kind or review.get("independent_recompute") is not True
            or not review.get("reviewer") or review.get("plan_sha256") != sha(plan_path)
            or review.get("analysis_sha256") != sha(summary_path) or review.get("summary_sha256") != sha(summary_path)
            or review.get("question_results_sha256") != sha(private_path)
            or review.get("analysis_complete_sha256") != sha(complete_path)
            or review.get("verifier_sha256") != sha(VERIFIER)):
        raise ValueError("Complete same-state analysis and passed independent result review required")
    check(complete["outputs_sha256"])
    inputs = dict(plan["inputs_sha256"])
    inputs.update(read(DIAGNOSTIC / "execution_binding.json")["inputs_sha256"])
    inputs.update(read(DIAGNOSTIC / "resume.complete.json")["outputs_sha256"])
    inputs.update(hashes([plan_path, DIAGNOSTIC / "freeze_record.json", DIAGNOSTIC / "execution_binding.json",
                         DIAGNOSTIC / "resume.started.json", DIAGNOSTIC / "resume.complete.json",
                         complete_path, summary_path, private_path, review_path, VERIFIER]))
    repaired = read(DIAGNOSTIC / "resume.complete.json").get("operational_repair")
    if repaired or review.get("operational_repair") is not None:
        from scripts.same_state_recheck_20261201.verify_results import verify_repair
        if review.get("operational_repair") != verify_repair(DIAGNOSTIC):
            raise ValueError("Independent repair review differs from the completed operational repair")
        admission = read(DIAGNOSTIC / "repair_admission.json")
        inputs.update(admission["preserved_before_sha256"])
        inputs.update(hashes([DIAGNOSTIC / "repair_admission.json", DIAGNOSTIC / "repair_sequence_status.json",
                             "scripts/same_state_recheck_20261201/complete_unstarted_arm.py"]))
        check(inputs)
    return inputs


def final_diagnostic_gate(*, fixture=False):
    """Admit the fixed A2 tail completion after its independent complete review."""
    from experiments.agent_feedback import same_state_final_runs as final
    if not fixture and final.ROOT != DIAGNOSTIC: raise ValueError("Use the registered final completion directory")
    plan = final.read_plan(fixture=fixture)
    plan_path, complete_path = DIAGNOSTIC / "plan.json", DIAGNOSTIC / "analysis.complete.json"
    summary_path, scored_path = DIAGNOSTIC / "analysis/summary.json", DIAGNOSTIC / "analysis/question_results.private.jsonl"
    review_path = DIAGNOSTIC / "parent_result_review.json"
    complete, review, summary = read(complete_path), read(review_path), read(summary_path)
    binding_path = DIAGNOSTIC / "execution_binding.json"
    binding, assembly, tails = read(binding_path), read(DIAGNOSTIC / "assembly_manifest.json"), read(DIAGNOSTIC / "tails.complete.json")
    kind = "cpu_fixture" if fixture else "real_model"
    if (complete.get("evidence_kind") != kind or complete.get("plan_sha256") != sha(plan_path)
            or complete.get("analysis_sha256") != sha("experiments/agent_feedback/same_state_analysis.py")
            or set(complete.get("outputs_sha256", {})) != {str(summary_path), str(scored_path)}
            or summary.get("continuation_replay_passed") is not True or summary.get("questions") != plan["questions"]
            or review.get("schema") != "same_state_final_result_review_v3" or review.get("status") != "passed"
            or review.get("evidence_kind") != kind or review.get("independent_recompute") is not True or not review.get("reviewer")
            or review.get("plan_sha256") != sha(plan_path) or review.get("summary_sha256") != sha(summary_path)
            or review.get("question_results_sha256") != sha(scored_path) or review.get("analysis_complete_sha256") != sha(complete_path)
            or review.get("verifier_sha256") != sha(FINAL_VERIFIER) or review.get("assembly_helper_sha256") != sha(COMPLETION_VERIFIER)
            or review.get("statistic_helper_sha256") != sha(VERIFIER) or review.get("questions") != plan["questions"]
            or review.get("assembled_rows") != 4 * plan["states"]
            or any(not public.finite(review.get(k)) or not public.finite(complete.get(k)) for k in
                   ("source_same_state_gpu_seconds", "additional_gpu_seconds", "same_state_gpu_seconds"))
            or any(not math.isclose(review[k], complete[k], abs_tol=.001) for k in
                   ("source_same_state_gpu_seconds", "additional_gpu_seconds", "same_state_gpu_seconds"))
            or not math.isclose(review["source_same_state_gpu_seconds"], 32667.667358398438, abs_tol=.001)
            or review["additional_gpu_seconds"] > 5400 + 1e-6
            or not math.isclose(review["same_state_gpu_seconds"], review["source_same_state_gpu_seconds"]+review["additional_gpu_seconds"], abs_tol=.001)
            or binding.get("schema") != "same_state_execution_binding_v1" or binding.get("derived_from_fragments") is not True
            or binding.get("ready") is not (not fixture) or binding.get("evidence_kind") != kind
            or binding.get("protocol_sha256") != sha(plan_path) or binding.get("states_sha256") != plan["source_states"]["sha256"]
            or assembly.get("schema") != "same_state_final_assembly_v3" or set(assembly.get("arms", {})) != set(same.ARMS)
            or tails.get("status") != "completed" or tails.get("evidence_kind") != kind or len(tails.get("outputs_sha256", {})) != 9):
        raise ValueError("Full final-state assembly and independent result review required")
    required = {**plan["inputs_sha256"], **tails["outputs_sha256"], **complete["outputs_sha256"]}
    required.update(hashes([plan_path, DIAGNOSTIC / "freeze_record.json", binding_path, DIAGNOSTIC / "assembly_manifest.json",
        DIAGNOSTIC / "tails.complete.json", complete_path, summary_path, scored_path,
        *[DIAGNOSTIC / (a + ext) for a in same.ARMS for ext in (".jsonl", ".runtime.json")]]))
    checked = review.get("verified_inputs_sha256", {})
    if any(checked.get(p) != h for p, h in required.items()): raise ValueError("Independent final review omitted or changed source evidence")
    check(checked); check(binding["inputs_sha256"])
    result = {**checked, **binding["inputs_sha256"]}
    result.update(hashes([review_path, FINAL_VERIFIER, COMPLETION_VERIFIER, VERIFIER]))
    return result


def completion_diagnostic_gate(*, fixture=False):
    """Admit the registered complete assembly and its independent full recount."""
    from experiments.agent_feedback import same_state_completion_runs as completion
    if not fixture and completion.ROOT != DIAGNOSTIC:
        raise ValueError("Use the registered completion directory")
    plan = completion.read_plan(fixture=fixture)
    plan_path = DIAGNOSTIC / "plan.json"
    complete_path = DIAGNOSTIC / "analysis.complete.json"
    summary_path = DIAGNOSTIC / "analysis/summary.json"
    scored_path = DIAGNOSTIC / "analysis/question_results.private.jsonl"
    review_path = DIAGNOSTIC / "parent_result_review.json"
    complete, review, summary = read(complete_path), read(review_path), read(summary_path)
    binding_path = DIAGNOSTIC / "execution_binding.json"
    binding, assembly = read(binding_path), read(DIAGNOSTIC / "assembly_manifest.json")
    segments = read(DIAGNOSTIC / "segments.complete.json")
    expected_kind = "cpu_fixture" if fixture else "real_model"
    if (complete.get("evidence_kind") != expected_kind or complete.get("plan_sha256") != sha(plan_path)
            or complete.get("analysis_sha256") != sha("experiments/agent_feedback/same_state_analysis.py")
            or set(complete.get("outputs_sha256", {})) != {str(summary_path), str(scored_path)}
            or summary.get("continuation_replay_passed") is not True
            or summary.get("questions") != plan["questions"]
            or review.get("schema") != "same_state_completion_result_review_v2" or review.get("status") != "passed"
            or review.get("evidence_kind") != expected_kind or review.get("independent_recompute") is not True
            or not review.get("reviewer") or review.get("plan_sha256") != sha(plan_path)
            or review.get("summary_sha256") != sha(summary_path) or review.get("question_results_sha256") != sha(scored_path)
            or review.get("analysis_complete_sha256") != sha(complete_path)
            or review.get("verifier_sha256") != sha(COMPLETION_VERIFIER) or review.get("statistic_helper_sha256") != sha(VERIFIER)
            or review.get("questions") != plan["questions"] or review.get("assembled_rows") != 4 * plan["states"]
            or not public.finite(review.get("same_state_gpu_seconds")) or not public.finite(complete.get("same_state_gpu_seconds"))
            or not math.isclose(review.get("same_state_gpu_seconds", math.inf), complete.get("same_state_gpu_seconds", -1), abs_tol=.001)
            or review["same_state_gpu_seconds"] > 32700 + 1e-6
            or binding.get("schema") != "same_state_execution_binding_v1" or binding.get("derived_from_fragments") is not True
            or binding.get("ready") is not (not fixture) or binding.get("evidence_kind") != expected_kind
            or binding.get("protocol_sha256") != sha(plan_path) or binding.get("states_sha256") != plan["source_states"]["sha256"]
            or assembly.get("schema") != "same_state_assembly_v2" or set(assembly.get("arms", {})) != set(same.ARMS)
            or segments.get("status") != "completed" or segments.get("evidence_kind") != expected_kind
            or len(segments.get("outputs_sha256", {})) != 12):
        raise ValueError("Complete fixed-cohort assembly and passed independent recount required")
    required = {**plan["inputs_sha256"], **segments["outputs_sha256"], **complete["outputs_sha256"]}
    required.update(hashes([plan_path, DIAGNOSTIC / "freeze_record.json", binding_path,
        DIAGNOSTIC / "assembly_manifest.json", DIAGNOSTIC / "segments.complete.json", complete_path, summary_path, scored_path,
        *[DIAGNOSTIC / (a + ext) for a in same.ARMS for ext in (".jsonl", ".runtime.json")]]))
    checked = review.get("verified_inputs_sha256", {})
    if any(checked.get(path) != value for path, value in required.items()):
        raise ValueError("Independent review must bind all sources, fragments, assembled rows and runtimes")
    check(checked); check(binding["inputs_sha256"])
    inputs = {**checked, **binding["inputs_sha256"]}
    inputs.update(hashes([review_path, COMPLETION_VERIFIER, VERIFIER]))
    return inputs


def configurations():
    report = read(ROOT / "preparation.json")
    if (report.get("schema") != "radar_restart_preparation_v1" or report.get("ready_to_launch") is not False
            or report.get("account") != "yxsong" or report.get("project") != "/home/yxsong/research_radar"
            or report.get("python") != "/home/yxsong/research_radar/.venv/bin/python"
            or set(report["configs"]) != set(NAMES) or report.get("script_sha256") != sha(PREPARE_SCRIPT)):
        raise ValueError("Use the fixed seven prepared domain configurations")
    result = {}
    for name in NAMES:
        path, old_path = CONFIG / (name + ".json"), OLD_CONFIG / (name + ".json")
        bound = report["configs"][name]
        if (bound["prepared"] != str(path) or bound["source"] != str(old_path)
                or bound["prepared_sha256"] != sha(path) or bound["source_sha256"] != sha(old_path)):
            raise ValueError("Configuration identity differs")
        old, new = read(old_path), read(path)
        expected = dict(old, runtime_user="yxsong", job_id="radar_restart_20261201_v1_" + name)
        for field in ("adapter_dir", "collector_training_result"):
            if isinstance(expected.get(field), str): expected[field] = expected[field].replace("data/radar_domain_recovery_v2/table_runs_v1", str(DATA))
        if name.startswith("train_"): expected["configuration_status"] = "prepared_pending_same_state_and_project_budget_binding"
        if (new != expected or new["max_gpu_hours"] != CAPS[name] or new["ledger_path"] != str(ROUND_LEDGER_PATH)
                or new["seed"] != 20261003 or new["base_model_dir"] != str(public.BASE)):
            raise ValueError("Configuration recipe or resource limit changed")
        result[name] = new
    return result


def inventory(*, fixture=False):
    configs = configurations()
    if not fixture and sha(INITIAL) != INITIAL_SHA: raise ValueError("Original domain preparation identity changed")
    prepared = read(INITIAL)
    if (prepared.get("status") != "completed" or prepared.get("stage") != "initial"
            or prepared.get("training_eligible") is not True or prepared["arms"]["I"]["records"] != 576
            or prepared["arms"]["I"]["supervised_tokens"] != 138883):
        raise ValueError("Original completed domain initial preparation required")
    loader = read(ROOT / "cpu_loader_check.json")
    if (loader.get("status") != "passed" or loader.get("cuda_initialized") is not False
            or loader.get("pretrained_model_loaded") is not False or loader.get("model_forward_calls") != 0
            or loader.get("optimizer_steps") != 0 or loader.get("actual_training_examples_loaded") != 2
            or loader.get("preparation_sha256") != sha(INITIAL) or loader.get("entry_sha256") != sha(ENTRY)
            or loader.get("training_code_sha256") != sha("experiments/radar_domain/table_training.py")):
        raise ValueError("Verified CPU import/data-loader record required")
    inputs = {**prepared["inputs_sha256"], prepared["arms"]["I"]["path"]: prepared["arms"]["I"]["sha256"]}
    check(inputs)
    paths = [SELF, ENTRY, PREPARE_SCRIPT, INITIAL, ROOT / "preparation.json", ROOT / "cpu_loader_check.json",
             "experiments/radar_domain/table_runtime.py", "experiments/radar_domain/table_job_budget.py",
             "experiments/radar_domain/table_inference.py", "experiments/radar_domain/table_evaluation.py",
             *training.CODE, *[CONFIG / (n + ".json") for n in NAMES], *[OLD_CONFIG / (n + ".json") for n in NAMES]]
    inputs.update(hashes(paths))
    inputs.update(runtime.model_files(public.BASE))
    inputs.update(diagnostic_gate(fixture=fixture))
    check(inputs)
    return configs, inputs


def cap_seconds(task): return CAPS[task] * 3600 + 60
def job_name(task): return "radar_restart_20261201_v1_" + task + "_supervised"
def job_path(task): return public.JOBS / (job_name(task) + ".json")
def task_root(task): return ROOT / "tasks" / task


def budget(reserve=0, *, now=None):
    if not public.finite(reserve): raise ValueError("Finite nonnegative reservation required")
    now = time.time() if now is None else now
    guard(public.JOBS.glob("*.json"))
    total, active = public.ledger_state(now)
    if total + .001 < ANCHOR_SECONDS: raise ValueError("Project ledger predates the fixed budget anchor")
    used = ANCHOR_HOURS + (total - ANCHOR_SECONDS) / 3600 + OUTSIDE_HOURS
    phase = 0.
    for task in NAMES:
        path = job_path(task)
        if path.exists():
            row = read(path); end = now if row.get("finished_at") is None else row["finished_at"]
            if (not public.finite(row.get("started_at")) or not public.finite(end)
                    or end < row["started_at"] or len(row.get("gpus", [])) != 1):
                raise ValueError("Invalid domain job accounting")
            phase += end - row["started_at"]
    if phase + reserve > 8 * 3600 + 1e-6 or used + reserve / 3600 > 72 + 1e-9:
        raise RuntimeError("Domain 8h or project 72h allowance unavailable")
    return {"project_gpu_hours": used, "domain_gpu_seconds": phase, "reserved_seconds": reserve, "active_jobs": active}


def inner_ledger_check(configs, *, freezing=False):
    if not ROUND_LEDGER_PATH.exists(): return
    ledger = read(ROUND_LEDGER_PATH)
    if (ledger.get("schema") != "radar_domain_gpu_budget_v1" or ledger.get("round_cap_gpu_hours") != 8
            or ledger.get("prior_project_gpu_hours") != 24.192471 or ledger.get("project_cap_gpu_hours") != 72):
        raise ValueError("Original domain ledger identity differs")
    allowed = {configs[t]["job_id"] + suffix: t for t in NAMES for suffix in ("", "_cuda_preflight")}
    if freezing and ledger["jobs"]:
        raise ValueError("Existing domain expenditure needs explicit reconciliation before new freeze")
    for row in ledger["jobs"]:
        if row["job_id"] not in allowed or not job_path(allowed[row["job_id"]]).exists():
            raise ValueError("Domain ledger contains a task absent from the outer project ledger")
    from .table_job_budget import JobBudget
    if JobBudget._charged(ledger) > 8 + 1e-9: raise ValueError("Inner domain allowance exceeded")


def freeze(*, fixture=False, identity=None):
    path = ROOT / "run_binding.json"
    if path.exists() or (ROOT / "freeze_record.json").exists(): raise FileExistsError("Keep prior domain binding")
    identity = identity if fixture else public.runtime_identity()
    configs, inputs = inventory(fixture=fixture)
    inner_ledger_check(configs, freezing=True)
    state = budget(8 * 3600)
    if state["active_jobs"]: raise RuntimeError("Other project jobs must finish before domain freeze")
    binding = {"schema": "radar_restart_run_binding_v1", "ready": not fixture,
        "evidence_kind": "cpu_fixture" if fixture else "real_model", "runtime": identity,
        "configs": configs, "inputs_sha256": inputs, "tasks": list(NAMES),
        "budget": {"anchor_gpu_hours": ANCHOR_HOURS, "anchor_ledger_seconds": ANCHOR_SECONDS,
                   "outside_ledger_gpu_hours": OUTSIDE_HOURS, "domain_cap_gpu_hours": 8, "project_cap_gpu_hours": 72},
        "snapshot": state, "automatic_sequence": False, "final_evaluation": False}
    public.write_new(path, binding)
    public.write_new(ROOT / "freeze_record.json", {"binding_sha256": sha(path), "same_state_result_review_passed": True,
        "evidence_kind": binding["evidence_kind"]})
    return binding


def read_binding(*, fixture=False):
    path = ROOT / "run_binding.json"; binding = read(path); seal = read(ROOT / "freeze_record.json")
    expected_budget = {"anchor_gpu_hours": ANCHOR_HOURS, "anchor_ledger_seconds": ANCHOR_SECONDS,
        "outside_ledger_gpu_hours": OUTSIDE_HOURS, "domain_cap_gpu_hours": 8, "project_cap_gpu_hours": 72}
    if (binding.get("schema") != "radar_restart_run_binding_v1" or binding.get("evidence_kind") != ("cpu_fixture" if fixture else "real_model")
            or binding.get("ready") is not (not fixture) or binding.get("tasks") != list(NAMES)
            or binding.get("budget") != expected_budget or binding.get("automatic_sequence") is not False
            or binding.get("final_evaluation") is not False or seal.get("binding_sha256") != sha(path)
            or seal.get("same_state_result_review_passed") is not True):
        raise ValueError("Real frozen domain binding required")
    configs, inputs = inventory(fixture=fixture)
    if binding["configs"] != configs or binding["inputs_sha256"] != inputs: raise ValueError("Domain source/configuration binding changed")
    inner_ledger_check(configs)
    return binding


def specification(task):
    if task not in NAMES: raise ValueError("Only the seven fixed development tasks are supported")
    kind, role, *split = task.split("_")
    output = DATA / (role if kind == "train" else role + "_" + split[0])
    return {"task": task, "kind": kind, "arm": role, "output": str(output),
        "preparation": str(INITIAL if role == "I" else PAIRED), "config": str(CONFIG / (task + ".json")),
        "runtime_evidence": str(DATA / (task + ".runtime.json")), "cap_seconds": cap_seconds(task)}


def task_commands(binding, task, gpu):
    spec = specification(task); python = binding["runtime"]["python_executable"]
    if spec["kind"] == "train":
        prefix = [python, "-u", str(ENTRY)]
        common = ["--preparation", spec["preparation"], "--arm", spec["arm"], "--config", spec["config"]]
        return [prefix + ["preflight", *common, "--gpu-index", str(gpu), "--output", spec["runtime_evidence"]],
                prefix + ["train", *common, "--runtime-evidence", spec["runtime_evidence"], "--output", spec["output"]]]
    prefix = [python, "-u", "-m", "experiments.radar_domain.table_inference"]
    return [prefix + ["preflight", "--config", spec["config"], "--output", spec["runtime_evidence"]],
            prefix + ["generate", "--config", spec["config"], "--runtime-evidence", spec["runtime_evidence"], "--output-dir", spec["output"]]]


def completed(task, binding):
    root = task_root(task); result = read(root / "complete.json")
    if (result.get("task") != task or result.get("status") != "completed"
            or result.get("binding_sha256") != sha(ROOT / "run_binding.json")
            or result.get("started_sha256") != sha(root / "started.json")):
        raise ValueError("Bound prior task completion required")
    check(result["outputs_sha256"])
    check(read(root / "started.json")["inputs_sha256"])
    job = read(job_path(task))
    if job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason"):
        raise ValueError("Prior supervised task failed or incomplete")
    inner = read(ROUND_LEDGER_PATH)
    config = binding["configs"][task]
    expected = {config["job_id"], config["job_id"] + "_cuda_preflight"}
    matches = [r for r in inner["jobs"] if r["job_id"] in expected]
    if (len(matches) != 2 or set(result["inner_job_hashes"]) != expected
            or any(r.get("status") != "completed" or object_sha(r) != result["inner_job_hashes"].get(r["job_id"]) for r in matches)):
        raise ValueError("Prior task inner ledger entries changed")
    return result


def task_inputs(task, binding):
    inputs = {}
    for prior in DEPENDENCIES[task]:
        result = completed(prior, binding)
        inputs.update(result["outputs_sha256"])
        inputs.update(hashes([task_root(prior) / "complete.json", task_root(prior) / "started.json"]))
    spec = specification(task); config = binding["configs"][task]
    if spec["kind"] == "train":
        prepared, _ = training.verify_preparation(spec["preparation"])
        training.validate_config(config, prepared, spec["arm"])
        inputs.update(prepared["inputs_sha256"])
        inputs.update({d["path"]: d["sha256"] for d in prepared["arms"].values()})
        inputs[str(spec["preparation"])] = sha(spec["preparation"])
    else:
        from .table_inference import load_config
        actual, _, references = load_config(spec["config"])
        if actual != config: raise ValueError("Fixed generation configuration changed")
        inputs.update(references)
    inputs.update(runtime.model_files(config["base_model_dir"], config["adapter_dir"]))
    check(inputs)
    return inputs


def worker_command(binding, task):
    return [binding["runtime"]["python_executable"], "-u", "-m", MODULE, "child", "--task", task]


def task_result(task, binding, started):
    spec = specification(task); output = Path(spec["output"])
    terminal = output / ("run_result.json" if spec["kind"] == "train" else "generation.json")
    result, job = read(terminal), read(job_path(task))
    if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason")
            or job.get("name") != job_name(task) or job.get("evidence_kind") != binding["evidence_kind"]
            or job.get("cap_gpu_seconds") != cap_seconds(task) or type(job.get("uid")) is not int
            or job["uid"] <= 0 or job["uid"] != binding["runtime"]["uid"] or job.get("user") != "yxsong"
            or job.get("gpus") != [started["gpu"]] or job.get("command") != worker_command(binding, task)
            or job.get("binding_sha256") != sha(ROOT / "run_binding.json")
            or job.get("task_started_sha256") != sha(task_root(task) / "started.json")
            or any(not public.finite(job.get(k)) for k in ("started_at", "finished_at", "gpu_seconds"))
            or job["started_at"] < started["started_at"] or job["finished_at"] < job["started_at"]
            or not math.isclose(job["gpu_seconds"], job["finished_at"]-job["started_at"], abs_tol=.001)
            or job["gpu_seconds"] > cap_seconds(task) or result.get("status") != "completed"):
        raise ValueError("Complete bounded ordinary-account model result required")
    config = binding["configs"][task]
    inner = read(ROUND_LEDGER_PATH)
    expected_jobs = [config["job_id"] + "_cuda_preflight", config["job_id"]]
    inner_rows = [r for r in inner["jobs"] if r["job_id"] in expected_jobs]
    if len(inner_rows) != 2 or {r["job_id"] for r in inner_rows} != set(expected_jobs) or any(r["status"] != "completed" for r in inner_rows):
        raise ValueError("Both inner CUDA preflight and main task must finish")
    paths = [terminal, Path(spec["runtime_evidence"]), job_path(task), *[p for p in output.rglob("*") if p.is_file()]]
    if spec["kind"] == "train":
        if (result.get("arm") != spec["arm"] or result.get("job_id") != config["job_id"]
                or result.get("config") != {"path": spec["config"], "sha256": sha(spec["config"])}
                or result.get("preparation") != {"path": spec["preparation"], "sha256": sha(spec["preparation"])}
                or result.get("global_steps", 0) < 1):
            raise ValueError("Training result identity differs")
    else:
        from .table_inference import load_partition
        if (result.get("origin") != "model_generated" or result.get("generation_id") != config["job_id"]
                or result.get("split") != config["split"] or result.get("collector_role") != config["model_role"]
                or result.get("completed_questions") != (576 if config["split"] == "train" else 108)
                or result.get("rollouts", {}).get("rows") != result["completed_questions"]
                or result["rollouts"].get("path") != str(output / "rollouts.jsonl")):
            raise ValueError("Complete fixed development/training generation required")
        check({result["rollouts"]["path"]: result["rollouts"]["sha256"]})
        data = load_partition(config["split_manifest"], config["split"], config["supplement_manifest"])
        rows = training.read_rows(result["rollouts"]["path"])
        if ([r["id"] for r in rows] != [q["id"] for q in data["questions"]]
                or any(r.get("provenance") != {"kind": "model_generated", "generation_id": config["job_id"]} for r in rows)):
            raise ValueError("Actual generated row coverage/provenance differs")
    return hashes(set(paths)), {r["job_id"]: object_sha(r) for r in inner_rows}


def live_group(pgid):
    """Ignore reaped/no-resource zombies; inspect only the owned group's identity."""
    if sys.platform == "linux":
        for directory in Path("/proc").iterdir():
            if not directory.name.isdigit(): continue
            try:
                fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) == pgid and fields[0] != "Z": return True
            except (FileNotFoundError, ProcessLookupError): pass
        return False
    rows = subprocess.check_output(["/bin/ps", "-axo", "pgid=,stat="], text=True)
    return any(int(fields[0]) == pgid and not fields[1].startswith("Z")
               for fields in (r.split() for r in rows.splitlines()) if len(fields) == 2)


def terminate_group(process, pending, *, grace=20):
    """All descendants inherit this worker's own session; keep charging until none live."""
    def send(sig):
        try: os.killpg(process.pid, sig)
        except ProcessLookupError: pass
    send(signal.SIGTERM); deadline = time.monotonic() + grace
    while live_group(process.pid) and time.monotonic() < deadline:
        process.poll(); time.sleep(.1)
    if live_group(process.pid): send(signal.SIGKILL)
    while live_group(process.pid):
        pending(); process.poll(); time.sleep(.1)
    process.wait()


def supervise(task, binding, started):
    path = job_path(task); begin, mono = time.time(), time.monotonic()
    row = {"name": job_name(task), "supervisor_pid": os.getpid(), "child_pid": None, "user": "yxsong",
        "uid": os.geteuid(), "gpus": [started["gpu"]], "command": worker_command(binding, task),
        "started_at": begin, "heartbeat_at": begin, "finished_at": None, "status": "starting",
        "binding_sha256": sha(ROOT / "run_binding.json"), "task_started_sha256": sha(task_root(task) / "started.json"),
        "evidence_kind": binding["evidence_kind"], "cap_gpu_seconds": cap_seconds(task)}
    public.write_new(path, row)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(started["gpu"]), PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", WANDB_DISABLED="true")
    child = None
    def pending():
        row.update(status="cleanup_pending", heartbeat_at=time.time()); public.save_job(path, row)
    try:
        with path.with_suffix(".log").open("x") as log:
            child = subprocess.Popen(row["command"], env=env, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            row.update(child_pid=child.pid, status="running"); public.save_job(path, row)
            while child.poll() is None:
                row["heartbeat_at"] = time.time(); public.save_job(path, row)
                try:
                    budget(0)
                    if time.monotonic() - mono >= cap_seconds(task) - 35: raise RuntimeError("per_job_cap")
                except (ValueError, RuntimeError) as error:
                    row["stop_reason"] = str(error); terminate_group(child, pending); break
                try: child.wait(timeout=5)
                except subprocess.TimeoutExpired: pass
            code = child.wait()
            if live_group(child.pid):
                row["stop_reason"] = "worker_exited_with_live_descendants"; terminate_group(child, pending)
            row.update(returncode=code, status="completed" if code == 0 and not row.get("stop_reason") else "failed")
    except BaseException as error:
        if child is not None: terminate_group(child, pending)
        row.update(status="failed", error=f"{type(error).__name__}: {error}"); raise
    finally:
        row["finished_at"] = time.time(); row["gpu_seconds"] = row["finished_at"] - begin
        public.save_job(path, row)
    if row["status"] != "completed": raise RuntimeError("Domain task failed; retain every artifact")


def launch(task, *, fixture=False, launcher=None):
    if task not in NAMES: raise ValueError("Unknown fixed domain task")
    if fixture and launcher is None: raise ValueError("CPU fixtures require an explicit fake launcher")
    with (public.JOBS / "budget.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = read_binding(fixture=fixture); public.require_runtime(binding)
        spec = specification(task); root = task_root(task)
        paths = [root, Path(spec["runtime_evidence"]), Path(spec["output"]), job_path(task), job_path(task).with_suffix(".log")]
        if any(p.exists() or p.is_symlink() for p in paths): raise FileExistsError("Keep partial or completed domain evidence")
        state = budget(cap_seconds(task))
        if state["active_jobs"]: raise RuntimeError("Other project jobs must finish before this task")
        inputs = task_inputs(task, binding)
        gpu = binding["configs"][task].get("gpu_index", 1 if task == "train_C" else 0)
        public.idle_gpu(gpu)
        started = {"task": task, "specification": spec, "gpu": gpu, "controller_pid": os.getpid(), "started_at": time.time(),
            "binding_sha256": sha(ROOT / "run_binding.json"), "inputs_sha256": inputs,
            "commands": task_commands(binding, task, gpu), "budget": state, "evidence_kind": binding["evidence_kind"]}
        public.write_new(root / "started.json", started)
        try:
            if launcher is not None: launcher(task, binding, started)
            else:
                command = [binding["runtime"]["python_executable"], "-u", "-m", MODULE, "supervisor", "--task", task,
                    "--lock-fd", str(lease.fileno()), "--started-sha256", sha(root / "started.json")]
                with (root / "supervisor.log").open("x") as log:
                    # The watchdog keeps the lease and child deadline if this controller exits.
                    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=(lease.fileno(),))
            check(inputs); read_binding(fixture=fixture)
            outputs, inner = task_result(task, binding, started)
            budget(0)
            public.write_new(root / "complete.json", {"task": task, "status": "completed", "evidence_kind": binding["evidence_kind"],
                "binding_sha256": sha(ROOT / "run_binding.json"), "started_sha256": sha(root / "started.json"),
                "outputs_sha256": outputs, "inner_job_hashes": inner})
        except BaseException as error:
            public.write_new(root / "failed.json", {"task": task, "error": f"{type(error).__name__}: {error}",
                "evidence_kind": binding["evidence_kind"], "automatic_retry": False})
            raise


def child(task):
    binding = read_binding(); public.require_runtime(binding)
    started = read(task_root(task) / "started.json"); job = read(job_path(task))
    if (started.get("task") != task or started.get("binding_sha256") != sha(ROOT / "run_binding.json")
            or started.get("specification") != specification(task)
            or started.get("commands") != task_commands(binding, task, started["gpu"])
            or job.get("supervisor_pid") != os.getppid() or job.get("uid") != os.geteuid() or job.get("user") != "yxsong"
            or job.get("command") != worker_command(binding, task) or job.get("gpus") != [started["gpu"]]
            or job.get("task_started_sha256") != sha(task_root(task) / "started.json")
            or job.get("binding_sha256") != sha(ROOT / "run_binding.json")
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(started["gpu"])):
        raise ValueError("Child must belong to its registered ordinary-account supervisor")
    check(started["inputs_sha256"])
    if task_inputs(task, binding) != started["inputs_sha256"]: raise ValueError("Stage input provenance changed")
    public.idle_gpu(started["gpu"])
    for command in started["commands"]:
        # Children inherit this worker's session; its supervisor owns this whole group.
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
    check(started["inputs_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "child", "supervisor"))
    parser.add_argument("--task", choices=NAMES)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--started-sha256")
    args = parser.parse_args()
    if args.command == "freeze": return freeze()
    if args.task is None: raise ValueError("A fixed task is required")
    if args.command == "run": return launch(args.task)
    if args.command == "child": return child(args.task)
    def interrupted(signum, _): raise InterruptedError("Domain supervisor interrupted: " + str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, interrupted)
    actual, expected = os.fstat(args.lock_fd), (public.JOBS / "budget.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino): raise ValueError("Wrong inherited budget lease")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    binding = read_binding(); public.require_runtime(binding)
    started = read(task_root(args.task) / "started.json")
    if (sha(task_root(args.task) / "started.json") != args.started_sha256 or started["controller_pid"] != os.getppid()
            or started["binding_sha256"] != sha(ROOT / "run_binding.json")):
        raise ValueError("Registered supervisor admission required")
    public.idle_gpu(started["gpu"]); budget(cap_seconds(args.task))
    return supervise(args.task, binding, started)


if __name__ == "__main__": main()
