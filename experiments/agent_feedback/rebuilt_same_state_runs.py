"""Recreated-checkpoint adaptation of the frozen same-state diagnostic.

New namespaces and ordinary-account bindings; original cohort and analysis
functions are reused. Freeze never opens question, gold or trajectory files.
Offline old-dev preflight and post-collection cohort construction are explicit
reference-reading phases. Resume accepts state-only inputs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from . import rebuilt_public_runs as public
from . import inference, same_state_analysis
from .compare import validate_prediction
from .environment import tool_schemas
from .recovery import replay_rollout
from .same_state import restore, object_sha, token_check
from .same_state_cohort import construct_cohort
from .same_state_inference import ARMS, validate_inventory
from experiments.condition_consistency.executor import KoPLExecutor

REBUILD = public.REBUILD
OLD = Path("results/agent_feedback/same_state_v1")
DESIGN, POOL = OLD / "design_protocol.json", OLD / "pool_manifest.json"
DESIGN_SHA = "1d50e6bfa01fbdb53fc66d1234ea61346886e32816f955066ba1f978af13ce34"
POOL_SHA = "81d6ffc88cb1f6400db0a307330eddad6d30d3bb800e619355805b4730fc5e84"
DATA = Path("data/agent_feedback/same_state_v1")
QUESTIONS, GOLD = DATA / "pool.questions.jsonl", DATA / "pool.gold.jsonl"
DEV_STATES = DATA / "linux_dev.states.jsonl"
DEV_PREDICTIONS = Path("results/agent_feedback/initial_dev_v1.jsonl")
DEV_GOLD = Path("data/agent_feedback/dev.gold.jsonl")
DEV_REPLAY, DEV_TOKENS = OLD / "linux_dev_replay_preflight.json", OLD / "linux_dev_token_preflight.json"
DEV_STATES_SHA = "b98b269cff9653f3ed9463eeb09487d7d1350d2fbe58fcd6693a968472459b79"
DEV_PREDICTIONS_SHA = "e6130169940f5b8efdc5085266a08bd87dda6e32aefb96925ad7c06a7e9def2e"
DEFERRED = tuple(dict.fromkeys((*public.DEFERRED, str(QUESTIONS), str(GOLD), str(DEV_STATES), str(DEV_PREDICTIONS))))
CAPS = {"probe": 300, "collect": 5400, "resume": 5400}
ROUND_SECONDS = 32700
MODULE = "experiments.agent_feedback.rebuilt_same_state_runs"
INFERENCE_FILE = "experiments/agent_feedback/rebuilt_same_state_inference.py"
CONTROLLER_FILE = "experiments/agent_feedback/rebuilt_same_state_runs.py"


def guard(paths, allowed=()):
    public.guard_hash_paths([str(p) for p in paths], [p for p in DEFERRED if p not in set(map(str, allowed))])


def digest(path):
    guard([path])
    return public.digest(path)


def read(path):
    guard([path])
    return json.loads(Path(path).read_text())


def check_hashes(expected):
    guard(expected)
    for path, value in expected.items():
        if not re.fullmatch(r"[a-f0-9]{64}", value) or digest(path) != value:
            raise ValueError("Changed same-state input: " + path)


def load_jsonl(path, expected, *, allowed=()):
    path = public.local_path(path)
    guard([path], allowed)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Changed registered JSONL: " + str(path))
    return [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]


def pool_metadata(pool, *, fixture=False):
    ids = pool["ids"]
    if (pool.get("schema") != "same_state_pool_v1" or pool.get("seed") != 20261018
            or pool.get("questions") != len(ids) or not ids or len(ids) % 2
            or any(type(i) is not str for i in ids) or len(set(ids)) != len(ids)
            or not fixture and len(ids) != 2400
            or pool.get("historical_overlap") != 0 or pool.get("no_adaptive_expansion") is not True
            or set(pool["artifacts"]) != {str(QUESTIONS), str(GOLD)}
            or any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in pool["artifacts"].values())):
        raise ValueError("Original fixed pool metadata required")
    return deepcopy(pool)


def source_inventory(rebuild, *, fixture=False):
    # Public helpers are frozen. Guard the added diagnostic files before calling
    # them, including every checkpoint member they will hash eagerly.
    paths = list(rebuild["implementation_sha256"]) + list(public.sources())
    paths += [REBUILD / "controller_status.json", REBUILD / "plan.json", public.SPLIT, public.KB,
              "reports/server_restore_20261130/requirements-linux.lock"]
    paths += [p for p in rebuild["inputs_sha256"] if p not in DEFERRED]
    for task in rebuild["tasks"]:
        if task["name"] == "smoke": continue
        out = public.local_path(task["output"])
        meta = out / "artifact_manifest.json"
        artifact = read(meta)
        paths += [meta, out / "input_manifest.json", out / "run_result.json",
                  REBUILD / "backup_acks" / (task["name"] + ".json"),
                  public.JOBS / (task["job_name"] + ".json")]
        paths += [out / item["path"] for item in artifact["files"]]
    guard(paths)
    split = public.split_metadata(public.read(public.SPLIT), fixture=fixture)
    identities, hashes = public.source_identity_map(rebuild, split, allow_fixture=fixture)
    design, pool = read(DESIGN), pool_metadata(read(POOL), fixture=fixture)
    if not fixture and (digest(DESIGN) != DESIGN_SHA or digest(POOL) != POOL_SHA):
        raise ValueError("Original diagnostic design or pool differs")
    if design["models"] != list(ARMS) or design["pool"]["manifest_sha256"] != digest(POOL):
        raise ValueError("Fixed four-arm diagnostic differs")
    check_hashes(design["inputs_sha256"])
    check_hashes(pool["inputs_sha256"])
    extra = [DESIGN, POOL, DEV_REPLAY, DEV_TOKENS, CONTROLLER_FILE, INFERENCE_FILE,
             "experiments/agent_feedback/same_state.py", "experiments/agent_feedback/same_state_inference.py",
             "experiments/agent_feedback/same_state_cohort.py", "experiments/agent_feedback/same_state_analysis.py"]
    hashes.update(design["inputs_sha256"]); hashes.update(pool["inputs_sha256"])
    hashes.update({str(p): digest(p) for p in extra})
    if not fixture:
        replay, tokens = read(DEV_REPLAY), read(DEV_TOKENS)
        if (replay.get("state_file_sha256") != DEV_STATES_SHA
                or tokens.get("inputs_sha256", {}).get(str(DATA / "dev.states.jsonl")) != DEV_STATES_SHA
                or replay["inputs_sha256"].get(str(DEV_PREDICTIONS)) != DEV_PREDICTIONS_SHA
                or replay["inputs_sha256"].get(str(DEV_GOLD)) != split["dev"]["gold"]["sha256"]
                or any(tokens["inputs_sha256"].get(p) != h for p, h in replay["inputs_sha256"].items())):
            raise ValueError("Original Linux archive/reference metadata identity differs")
    if digest(public.KB) != pool["source_sha256"]["kb.json"]:
        raise ValueError("Diagnostic KB differs")
    return identities, hashes, design, pool


def validate_budget(review, rebuild):
    if (review.get("schema") != "rebuilt_same_state_budget_v1" or review.get("status") != "reviewed"
            or review.get("rebuild_plan_sha256") != digest(REBUILD / "plan.json")
            or review.get("documented_anchor_gpu_hours") != rebuild["documented_prior_gpu_hours"]
            or review.get("agent_ledger_anchor_seconds") != rebuild["agent_ledger_baseline_gpu_seconds"]
            or any(not public.finite(review.get(k)) for k in (
                "documented_anchor_gpu_hours", "agent_ledger_anchor_seconds", "outside_ledger_delta_gpu_hours",
                "reserved_followup_gpu_hours", "reviewed_at"))
            or review["reserved_followup_gpu_hours"] < 8):
        raise ValueError("Current cross-task budget review preserving domain allowance required")


def model_map(identities):
    return {label: {"role": role, **identities[role]} for role, label in public.ROLE_LABELS.items()}


def make_plan(output, runtime, rebuild, identities, hashes, design, pool, review, review_path, *, fixture=False):
    return {"schema": "rebuilt_same_state_plan_v1", "ready": not fixture,
            "evidence_kind": "cpu_fixture" if fixture else "real_model", "output_root": str(output),
            "rebuild_plan": str(REBUILD / "plan.json"), "rebuild_plan_sha256": digest(REBUILD / "plan.json"),
            "design_path": str(DESIGN), "design_sha256": digest(DESIGN), "design": deepcopy(design),
            "pool": {"manifest_sha256": digest(POOL)}, "pool_metadata": pool,
            "models": model_map(identities), "collector_I": identities["I"], "runtime": runtime,
            "versions": {k: runtime["versions"][k] for k in ("torch", "transformers", "peft")},
            "inputs_sha256": hashes, "budget_review": review, "budget_review_path": str(review_path),
            "caps_seconds": CAPS, "round_cap_seconds": ROUND_SECONDS, "job_prefix": output.name + "_",
            "training": False, "adaptive_pool": False, "model_selection": False, "automatic_next_round": False}


def read_plan(path, *, fixture=False):
    path = public.local_path(path); plan = read(path)
    root = public.local_path(plan["output_root"])
    if (plan.get("schema") != "rebuilt_same_state_plan_v1"
            or plan.get("evidence_kind") != ("cpu_fixture" if fixture else "real_model")
            or not fixture and plan.get("ready") is not True
            or root.parent != REBUILD or not re.fullmatch(r"same_state_recheck_[A-Za-z0-9_]+", root.name)
            or path != root / "plan.json" or plan["caps_seconds"] != CAPS or plan["round_cap_seconds"] != ROUND_SECONDS
            or plan["job_prefix"] != root.name + "_"
            or any(plan.get(k) is not False for k in ("training", "adaptive_pool", "model_selection", "automatic_next_round"))):
        raise ValueError("Registered new same-state plan required")
    seal = read(root / "freeze_record.json")
    if seal.get("plan_sha256") != digest(path) or seal.get("raw_data_opened") is not False:
        raise ValueError("Same-state plan seal differs")
    if plan["rebuild_plan"] != str(REBUILD / "plan.json") or digest(plan["rebuild_plan"]) != plan["rebuild_plan_sha256"]:
        raise ValueError("Reconstruction plan differs")
    rebuild = read(plan["rebuild_plan"])
    identities, hashes, design, pool = source_inventory(rebuild, fixture=fixture)
    review_path = public.local_path(plan["budget_review_path"])
    review = read(review_path); validate_budget(review, rebuild)
    hashes[str(review_path)] = digest(review_path)
    expected = make_plan(root, plan["runtime"], rebuild, identities, hashes, design, pool, review, review_path, fixture=fixture)
    if plan != expected:
        raise ValueError("Frozen identities, design, pool or budget binding differs")
    check_hashes(plan["inputs_sha256"])
    return plan


def budget_state(plan, reserve_seconds, *, now=None, ledger_seconds=None):
    if not public.finite(reserve_seconds): raise ValueError("Invalid budget reservation")
    now = time.time() if now is None else now
    # Validate aliases before the existing ledger helper opens any metadata.
    guard(public.JOBS.glob("*.json"))
    total = public.ledger_state(now)[0] if ledger_seconds is None else ledger_seconds
    review = plan["budget_review"]
    if not public.finite(total) or total + .001 < review["agent_ledger_anchor_seconds"]:
        raise ValueError("Incomplete project ledger")
    used = review["documented_anchor_gpu_hours"] + review["outside_ledger_delta_gpu_hours"] + (total - review["agent_ledger_anchor_seconds"]) / 3600
    phase = 0.0
    for stage in CAPS:
        for task in tasks(plan, stage):
            path = public.JOBS / (task["name"] + ".json")
            if path.exists():
                row = read(path); end = row.get("finished_at")
                end = now if end is None else end
                if not public.finite(row.get("started_at")) or not public.finite(end) or end < row["started_at"] or len(row["gpus"]) != 1:
                    raise ValueError("Invalid diagnostic job accounting")
                phase += end - row["started_at"]
    if phase + reserve_seconds > ROUND_SECONDS + 1e-6 or used + reserve_seconds / 3600 + review["reserved_followup_gpu_hours"] > 72 + 1e-9:
        raise RuntimeError("Same-state or total project budget insufficient")
    return {"project_gpu_hours": used, "same_state_gpu_seconds": phase, "reserved_seconds": reserve_seconds}


def freeze(args):
    runtime = public.runtime_identity()
    output = public.local_path(args.output_root)
    if output.parent != REBUILD or not re.fullmatch(r"same_state_recheck_[A-Za-z0-9_]+", output.name):
        raise ValueError("Use a new same_state_recheck_* namespace")
    if output.exists(): raise FileExistsError("Keep previous diagnostic runs")
    rebuild = read(REBUILD / "plan.json")
    if rebuild["account"] != runtime["user"] or rebuild["remote_project"] != str(public.PROJECT):
        raise ValueError("Actual account/project differs")
    identities, hashes, design, pool = source_inventory(rebuild)
    review_path = public.local_path(args.budget_review); review = read(review_path)
    validate_budget(review, rebuild); hashes[str(review_path)] = digest(review_path)
    plan = make_plan(output, runtime, rebuild, identities, hashes, design, pool, review, review_path)
    budget_state(plan, ROUND_SECONDS)
    output.mkdir(parents=True)
    public.write_new(output / "plan.json", plan)
    public.write_new(output / "freeze_record.json", {"plan_sha256": digest(output / "plan.json"), "raw_data_opened": False})


def binding_path(plan, stage):
    return Path(plan["output_root"]) / {"probe": "probe_binding.json", "collect": "collection_binding.json", "resume": "execution_binding.json"}[stage]


def states_path(plan, stage):
    return Path(plan["output_root"]) / ("probe.states.jsonl" if stage == "probe" else "cohort.states.jsonl")


def collector_config(plan, shard):
    if type(shard) is not int or shard not in (0, 1): raise ValueError("Exactly two fixed I shards")
    half = len(plan["pool_metadata"]["ids"]) // 2
    return {"command": "generate", "model": str(public.BASE), "adapter": plan["collector_I"]["adapter"],
            "questions": str(QUESTIONS), "output": str(Path(plan["output_root"]) / f"collector_{shard}.jsonl"),
            "kb": str(public.KB), **public.INFERENCE, "limit": half, "offset": half * shard}


def tasks(plan, stage):
    keys = ["A_20261003"] if stage == "probe" else ["0", "1"] if stage == "collect" else list(ARMS) if stage == "resume" else None
    if keys is None: raise ValueError("Unknown diagnostic stage")
    root = Path(plan["output_root"])
    return [{"key": key, "stage": stage, "cap_seconds": CAPS[stage],
             "name": plan["job_prefix"] + stage + "_" + key,
             "output": str(root / ("probe.jsonl" if stage == "probe" else f"collector_{key}.jsonl" if stage == "collect" else key + ".jsonl"))}
            for key in keys]


def binding_record(plan, plan_path, stage, extra, *, state_file=None, prompt_hashes=None):
    inputs = {**plan["inputs_sha256"], str(plan_path): digest(plan_path), **extra}
    result = {"schema": "same_state_collection_binding_v1" if stage == "collect" else "same_state_execution_binding_v1",
              "ready": plan["ready"], "evidence_kind": plan["evidence_kind"], "stage": stage,
              "protocol_path": str(plan_path), "protocol_sha256": digest(plan_path), "versions": plan["versions"],
              "runtime": plan["runtime"], "models": plan["models"], "collector_I": plan["collector_I"],
              "inputs_sha256": inputs, "inference_sha256": digest(INFERENCE_FILE),
              "analysis_sha256": digest("experiments/agent_feedback/same_state_analysis.py")}
    if stage == "collect": result.update(shards=[collector_config(plan, i) for i in (0, 1)], old_dev_gpu_probe_replay_passed=True)
    else:
        result.update(states_path=str(state_file), states_sha256=digest(state_file), state_replay_passed=True,
                      token_budget_passed=True, initial_prompt_ids_sha256=prompt_hashes)
    return result


def read_execution_binding(path, *, fixture=False):
    path = public.local_path(path); binding = read(path)
    plan = read_plan(binding["protocol_path"], fixture=fixture)
    stage = binding["stage"]
    if (stage not in CAPS or path != binding_path(plan, stage)
            or binding.get("ready") is not plan["ready"] or binding.get("evidence_kind") != plan["evidence_kind"]
            or binding.get("protocol_sha256") != digest(binding["protocol_path"])
            or binding.get("runtime") != plan["runtime"] or binding.get("versions") != plan["versions"]
            or binding.get("models") != plan["models"] or binding.get("collector_I") != plan["collector_I"]
            or binding.get("inference_sha256") != digest(INFERENCE_FILE)
            or binding.get("analysis_sha256") != digest("experiments/agent_feedback/same_state_analysis.py")
            or any(binding["inputs_sha256"].get(p) != h for p, h in plan["inputs_sha256"].items())
            or binding["inputs_sha256"].get(binding["protocol_path"]) != digest(binding["protocol_path"])):
        raise ValueError("Complete same-state runtime/model/source binding required")
    expected_schema = "same_state_collection_binding_v1" if stage == "collect" else "same_state_execution_binding_v1"
    if binding.get("schema") != expected_schema: raise ValueError("Wrong binding schema")
    if stage == "collect":
        if binding.get("shards") != [collector_config(plan, i) for i in (0, 1)] or binding.get("old_dev_gpu_probe_replay_passed") is not True:
            raise ValueError("Collection identity differs")
    elif (binding.get("states_path") != str(states_path(plan, stage)) or binding.get("state_replay_passed") is not True
          or binding.get("token_budget_passed") is not True or binding["inputs_sha256"].get(binding["states_path"]) != binding.get("states_sha256")):
        raise ValueError("State replay/token identity missing")
    check_hashes(binding["inputs_sha256"])
    if set(binding["inputs_sha256"]) != required_binding_paths(plan, stage):
        raise ValueError("Incomplete or extra binding provenance")
    if stage != "collect":
        validate_state_selection(binding)
    return binding


def load_states(binding, path):
    if str(path) != binding["states_path"]: raise ValueError("Wrong registered state file")
    states = load_jsonl(path, binding["states_sha256"]); validate_inventory(states)
    prompts = binding["initial_prompt_ids_sha256"]
    if set(prompts) != {s["id"] for s in states} or any(set(v) != {"clean", "divergent"} for v in prompts.values()):
        raise ValueError("Prompt identities do not cover the complete cohort")
    expected_ids = validate_state_selection(binding)
    if [s["id"] for s in states[::2]] != expected_ids:
        raise ValueError("Resume states must retain every frozen eligible pair in order")
    return states


def validate_state_selection(binding):
    root = Path(binding["protocol_path"]).parent
    if binding["stage"] == "probe":
        preflight = read(root / "old_dev_preflight.json")
        checks = preflight["checks"][:2]
        if (preflight.get("all_within_budgets") is not True or preflight.get("state_restore_passed") is not True
                or len(checks) != 2 or checks[0]["id"] != checks[1]["id"]
                or [c["condition"] for c in checks] != ["clean", "divergent"]
                or not all(c["within_budgets"] for c in checks)
                or binding["initial_prompt_ids_sha256"] != {checks[0]["id"]: {
                    c["condition"]: c["initial_prompt_ids_sha256"] for c in checks}}):
            raise ValueError("Probe must retain the first original development pair")
        return [checks[0]["id"]]
    report = read(root / "cohort.json")
    complete = read(root / "collect.complete.json")
    plan = read(binding["protocol_path"])
    if (report.get("AC_predictions_used") is not False or report.get("all_source_questions_accounted_for") is not True
            or report.get("all_source_rollouts_replayed") is not True or report.get("evaluation_possible") is not True
            or report.get("states_sha256") != binding["states_sha256"]
            or report.get("initial_prompt_ids_sha256") != binding["initial_prompt_ids_sha256"]
            or report.get("source_questions") != len(plan["pool_metadata"]["ids"])
            or report.get("eligible_pairs") != len(report.get("eligible_ids", []))
            or report.get("source_collection_sha256") != complete["outputs_sha256"]
            or report.get("plan_sha256") != binding["protocol_sha256"]):
        raise ValueError("Cohort selection binding differs from full fixed collection")
    return report["eligible_ids"]


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(public.BASE, local_files_only=True, padding_side="left")


def prepare_probe(plan_path, *, fixture=False, executor_factory=KoPLExecutor, tokenizer_factory=tokenizer):
    plan = read_plan(plan_path, fixture=fixture); public.require_runtime(plan)
    root = Path(plan["output_root"])
    targets = [binding_path(plan, "probe"), states_path(plan, "probe"), root / "old_dev_preflight.json"]
    if any(p.exists() for p in targets): raise FileExistsError("Keep previous/partial preflight")
    replay, tokens = read(DEV_REPLAY), read(DEV_TOKENS)
    if (replay.get("code_sha256") != digest("experiments/agent_feedback/same_state.py")
            or tokens.get("implementation_sha256") != replay["code_sha256"]
            or tokens.get("all_within_budgets") is not True):
        raise ValueError("Original Linux old-development preflight differs")
    states = load_jsonl(DEV_STATES, replay["state_file_sha256"], allowed=[DEV_STATES])
    validate_inventory(states)
    if not fixture and len(states) != 138: raise ValueError("Use all original Linux development states")
    gold = load_jsonl(DEV_GOLD, replay["inputs_sha256"][str(DEV_GOLD)], allowed=[DEV_GOLD])
    rollouts = load_jsonl(DEV_PREDICTIONS, replay["inputs_sha256"][str(DEV_PREDICTIONS)], allowed=[DEV_PREDICTIONS])
    checks = token_check(executor_factory(public.KB), tokenizer_factory(), states, gold, rollouts)
    if (len(checks) != len(states) or not all(c["within_budgets"] for c in checks)
            or [(c["id"], c["condition"]) for c in checks] != [(s["id"], s["condition"]) for s in states]):
        raise ValueError("Full Linux development replay/token preflight failed")
    selected = states[:2]; selected_checks = checks[:2]
    public.write_new(states_path(plan, "probe"), selected, jsonl=True)
    public.write_new(root / "old_dev_preflight.json", {"evidence_kind": plan["evidence_kind"], "states_checked": len(states),
        "all_within_budgets": True, "state_restore_passed": True, "checks": checks,
        "dev_reference_access": True, "pool_data_opened": False,
        "deferred_sources_sha256": {str(DEV_STATES): replay["state_file_sha256"], **replay["inputs_sha256"]}})
    extra = {str(p): digest(p) for p in [states_path(plan, "probe"), root / "old_dev_preflight.json"]}
    prompts = {selected[0]["id"]: {c["condition"]: c["initial_prompt_ids_sha256"] for c in selected_checks}}
    public.write_new(binding_path(plan, "probe"), binding_record(plan, plan_path, "probe", extra,
                     state_file=states_path(plan, "probe"), prompt_hashes=prompts))


def task_paths(task):
    output = Path(task["output"])
    return output, output.with_suffix(".runtime.json"), public.JOBS / (task["name"] + ".json")


def child_command(plan, stage, key, plan_path):
    return [plan["runtime"]["python_executable"], "-u", "-m", MODULE, "child", "--plan", str(plan_path),
            "--stage", stage, "--key", key]


def validate_job(plan, task, marker, plan_path):
    path = task_paths(task)[2]; job = read(path)
    if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason")
            or job.get("name") != task["name"] or job.get("evidence_kind") != plan["evidence_kind"]
            or job.get("user") != "yxsong" or type(job.get("uid")) is not int or job["uid"] != plan["runtime"]["uid"] or job["uid"] <= 0
            or job.get("gpus") != [marker["gpu_by_key"][task["key"]]]
            or job.get("command") != child_command(plan, task["stage"], task["key"], plan_path)
            or job.get("plan_sha256") != digest(plan_path) or job.get("cap_gpu_seconds") != task["cap_seconds"]
            or any(not public.finite(job.get(k)) for k in ("started_at", "finished_at", "gpu_seconds"))
            or job["started_at"] < marker["started_at"] or job["finished_at"] < job["started_at"]
            or abs(job["gpu_seconds"] - job["finished_at"] + job["started_at"]) > .001
            or job["gpu_seconds"] > task["cap_seconds"]):
        raise ValueError("Incomplete, mismatched or over-budget diagnostic job")
    return job


def validate_outputs(plan, binding, stage, marker, plan_path):
    predictions, hashes = {}, {}
    for task in tasks(plan, stage):
        paths = task_paths(task); guard(paths)
        validate_job(plan, task, marker, plan_path)
        hashes.update({str(p): digest(p) for p in paths})
        rows = load_jsonl(paths[0], hashes[str(paths[0])]); runtime = read(paths[1])
        if (runtime.get("status") != "completed" or runtime.get("evidence_kind", "real_model") != plan["evidence_kind"]
                or not public.finite(runtime.get("seconds"))
                or any(r.get("evidence_kind", "real_model") != plan["evidence_kind"] for r in rows)):
            raise ValueError("Incomplete or fixture-mismatched runtime")
        if stage == "collect":
            shard = int(task["key"]); config = collector_config(plan, shard)
            expected = plan["pool_metadata"]["ids"][config["offset"]:config["offset"] + config["limit"]]
            if (runtime.get("config") != config or [r["id"] for r in rows] != expected
                    or runtime.get("selected_questions") != len(expected)
                    or runtime.get("source_questions") != len(plan["pool_metadata"]["ids"])):
                raise ValueError("Complete ordered fixed-I shard required")
            for row in rows:
                validate_prediction(row, "I")
                if row["calls"] > 24 or row["generated_tokens"] > 2048: raise ValueError("Collector budget exceeded")
            totals = {"questions": len(rows), **{k: sum(r[k] for r in rows) for k in (
                "calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")}}
            if runtime.get("totals") != totals: raise ValueError("Collector counters differ")
        else:
            states = load_states(binding, binding["states_path"])
            if (runtime.get("arm") != task["key"] or runtime.get("binding_sha256") != digest(binding_path(plan, stage))
                    or runtime.get("predictions_sha256") != hashes[str(paths[0])]
                    or runtime.get("states") != len(states) or runtime.get("versions") != plan["versions"]
                    or [(r["id"], r["condition"]) for r in rows] != [(r["id"], r["condition"]) for r in states]):
                raise ValueError("Complete ordered state-only resume required")
        predictions[task["key"]] = rows
    return predictions, hashes


def stage_complete(plan_path, stage, *, fixture=False):
    plan = read_plan(plan_path, fixture=fixture)
    binding = read_execution_binding(binding_path(plan, stage), fixture=fixture)
    root = Path(plan["output_root"])
    marker, complete = read(root / f"{stage}.started.json"), read(root / f"{stage}.complete.json")
    if (marker.get("stage") != stage or marker.get("plan_sha256") != digest(plan_path)
            or marker.get("binding_sha256") != digest(binding_path(plan, stage))
            or marker.get("evidence_kind") != plan["evidence_kind"] or marker.get("gold_opened") is not False
            or set(marker.get("gpu_by_key", {})) != {t["key"] for t in tasks(plan, stage)}
            or any(type(x) is not int or x not in range(4) for x in marker["gpu_by_key"].values())
            or complete.get("stage") != stage or complete.get("status") != "completed"
            or complete.get("plan_sha256") != digest(plan_path) or complete.get("binding_sha256") != digest(binding_path(plan, stage))
            or complete.get("started_sha256") != digest(root / f"{stage}.started.json")
            or complete.get("evidence_kind") != plan["evidence_kind"] or complete.get("gold_opened") is not False):
        raise ValueError("Bound completed stage required")
    predictions, hashes = validate_outputs(plan, binding, stage, marker, plan_path)
    if hashes != complete.get("outputs_sha256"): raise ValueError("Stage output bindings differ")
    return predictions, hashes


def supervise(plan, task, gpu, plan_path):
    path = task_paths(task)[2]
    command = child_command(plan, task["stage"], task["key"], plan_path)
    start, monotonic = time.time(), time.monotonic()
    row = {"name": task["name"], "supervisor_pid": os.getpid(), "child_pid": None,
           "user": "yxsong", "uid": os.geteuid(), "gpus": [gpu], "command": command,
           "started_at": start, "heartbeat_at": start, "finished_at": None, "status": "starting",
           "plan_sha256": digest(plan_path), "evidence_kind": plan["evidence_kind"], "cap_gpu_seconds": task["cap_seconds"]}
    public.write_new(path, row)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_DISABLED="true")
    process = None
    try:
        with path.with_suffix(".log").open("x") as log:
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            row.update(child_pid=process.pid, status="running"); public.save_job(path, row)
            while process.poll() is None:
                row["heartbeat_at"] = time.time(); public.save_job(path, row)
                try:
                    budget_state(plan, 0)
                    if time.monotonic() - monotonic >= task["cap_seconds"] - 35: raise RuntimeError("per_job_cap")
                except (ValueError, RuntimeError) as error:
                    row["stop_reason"] = str(error); public.terminate_owned(process); break
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: pass
            code = process.wait()
            row.update(returncode=code, status="completed" if code == 0 and not row.get("stop_reason") else "failed")
    except BaseException as error:
        if process is not None: public.terminate_owned(process)
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        row["finished_at"] = time.time(); row["gpu_seconds"] = row["finished_at"] - start
        public.save_job(path, row)
    if row["status"] != "completed": raise RuntimeError("Bounded diagnostic task failed")


def launch(plan_path, stage, gpus, *, fixture=False, launcher=None):
    if fixture and launcher is None: raise ValueError("Fixtures require an explicit CPU fake launcher")
    public.JOBS.mkdir(parents=True, exist_ok=True)
    with (public.JOBS / "budget.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read_plan(plan_path, fixture=fixture); public.require_runtime(plan)
        binding = read_execution_binding(binding_path(plan, stage), fixture=fixture)
        root = Path(plan["output_root"]); work = tasks(plan, stage)
        paths = [root / f"{stage}.{s}.json" for s in ("started", "complete", "failed")]
        paths += [p for task in work for p in task_paths(task)]
        paths += [public.JOBS / (task["name"] + suffix) for task in work for suffix in (".log", ".supervisor.log")]
        if any(p.exists() for p in paths): raise FileExistsError("Stage already has evidence; never overwrite/retry")
        if not gpus or len(set(gpus)) != len(gpus) or any(type(g) is not int or g not in range(4) for g in gpus):
            raise ValueError("Explicit distinct GPU indices required")
        guard(public.JOBS.glob("*.json"))
        if public.ledger_state(time.time())[1]: raise RuntimeError("Other project jobs remain unresolved")
        if stage == "collect":
            questions = load_jsonl(QUESTIONS, plan["pool_metadata"]["artifacts"][str(QUESTIONS)], allowed=[QUESTIONS])
            inference.validate_questions(questions)
            if [q["id"] for q in questions] != plan["pool_metadata"]["ids"]: raise ValueError("Pool question order differs")
        else: load_states(binding, states_path(plan, stage))
        for gpu in gpus: public.idle_gpu(gpu)
        reserve = ROUND_SECONDS if stage == "probe" else sum(t["cap_seconds"] for t in work)
        budget = budget_state(plan, reserve)
        assignments = {t["key"]: gpus[i % len(gpus)] for i, t in enumerate(work)}
        marker = {"stage": stage, "plan_sha256": digest(plan_path), "binding_sha256": digest(binding_path(plan, stage)),
                  "evidence_kind": plan["evidence_kind"], "gold_opened": False, "started_at": time.time(),
                  "controller_pid": os.getpid(), "gpu_by_key": assignments, "budget": budget}
        public.write_new(root / f"{stage}.started.json", marker)
        def run(task):
            gpu = assignments[task["key"]]; public.idle_gpu(gpu)
            if launcher is not None: return launcher(plan, binding, task, gpu, plan_path)
            command = [plan["runtime"]["python_executable"], "-u", "-m", MODULE, "supervisor", "--plan", str(plan_path),
                       "--stage", stage, "--key", task["key"], "--lock-fd", str(lease.fileno())]
            with (public.JOBS / (task["name"] + ".supervisor.log")).open("x") as log:
                subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, pass_fds=(lease.fileno(),))
        errors = []
        for offset in range(0, len(work), len(gpus)):
            with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                futures = {pool.submit(run, t): t["key"] for t in work[offset:offset + len(gpus)]}
                for future in as_completed(futures):
                    try: future.result()
                    except Exception as error: errors.append({"key": futures[future], "error": str(error)})
            if errors: break
        if errors:
            public.write_new(root / f"{stage}.failed.json", {"errors": errors, "gold_opened": False, "evidence_kind": plan["evidence_kind"]})
            raise RuntimeError("Diagnostic task failed; preserve partial records")
        _, hashes = validate_outputs(plan, binding, stage, marker, plan_path)
        read_plan(plan_path, fixture=fixture); read_execution_binding(binding_path(plan, stage), fixture=fixture)
        budget_state(plan, 0)
        public.write_new(root / f"{stage}.complete.json", {"stage": stage, "status": "completed", "plan_sha256": digest(plan_path),
            "binding_sha256": digest(binding_path(plan, stage)), "started_sha256": digest(root / f"{stage}.started.json"),
            "outputs_sha256": hashes, "gold_opened": False, "evidence_kind": plan["evidence_kind"]})


def registered_child(plan, plan_path, stage, key):
    task = next((t for t in tasks(plan, stage) if t["key"] == key), None)
    if task is None: raise ValueError("Unknown registered task")
    started = read(Path(plan["output_root"]) / f"{stage}.started.json")
    job = read(task_paths(task)[2]); gpu = started["gpu_by_key"][key]
    if (started.get("plan_sha256") != digest(plan_path) or started.get("binding_sha256") != digest(binding_path(plan, stage))
            or job.get("supervisor_pid") != os.getppid() or job.get("command") != child_command(plan, stage, key, plan_path)
            or job.get("uid") != os.geteuid() or job.get("user") != "yxsong" or job.get("evidence_kind") != "real_model"
            or job.get("plan_sha256") != digest(plan_path) or job.get("gpus") != [gpu]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu)):
        raise ValueError("Child requires its registered ordinary-account bounded supervisor")
    public.idle_gpu(gpu)
    return task


def validate_resume_invocation(path, state_file, arm, output):
    binding = read_execution_binding(path); plan = read_plan(binding["protocol_path"])
    public.require_runtime(plan)
    if binding["stage"] not in ("probe", "resume"): raise ValueError("State-only resume binding required")
    task = registered_child(plan, binding["protocol_path"], binding["stage"], arm)
    if str(state_file) != binding["states_path"] or str(output) != task["output"]:
        raise ValueError("Resume paths differ from registered task")
    return binding


def child(args):
    plan = read_plan(args.plan); public.require_runtime(plan)
    binding = read_execution_binding(binding_path(plan, args.stage))
    task = registered_child(plan, args.plan, args.stage, args.key)
    if any(p.exists() for p in task_paths(task)[:2]): raise FileExistsError("Never overwrite partial inference")
    if args.stage == "collect":
        questions = load_jsonl(QUESTIONS, plan["pool_metadata"]["artifacts"][str(QUESTIONS)], allowed=[QUESTIONS])
        inference.validate_questions(questions)
        if [r["id"] for r in questions] != plan["pool_metadata"]["ids"]: raise ValueError("Pool differs")
        inference.generate(SimpleNamespace(**collector_config(plan, int(args.key))))
    else:
        from .rebuilt_same_state_inference import generate
        generate(binding_path(plan, args.stage), Path(binding["states_path"]), args.key, Path(task["output"]))


def supervisor(args):
    def interrupted(signum, _): raise InterruptedError("Supervisor interrupted: " + str(signum))
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(signum, interrupted)
    actual, expected = os.fstat(args.lock_fd), (public.JOBS / "budget.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino): raise ValueError("Wrong budget lease")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read_plan(args.plan); public.require_runtime(plan)
    marker = read(Path(plan["output_root"]) / f"{args.stage}.started.json")
    if marker.get("controller_pid") != os.getppid() or marker.get("plan_sha256") != digest(args.plan):
        raise ValueError("Supervisor must descend from registered controller")
    task = next(t for t in tasks(plan, args.stage) if t["key"] == args.key)
    gpu = marker["gpu_by_key"][args.key]; public.idle_gpu(gpu); budget_state(plan, task["cap_seconds"])
    supervise(plan, task, gpu, args.plan)


def stage_paths(plan, stage):
    root = Path(plan["output_root"])
    return [root / f"{stage}.started.json", root / f"{stage}.complete.json",
            *[p for task in tasks(plan, stage) for p in task_paths(task)]]


def required_binding_paths(plan, stage):
    root = Path(plan["output_root"])
    base = set(plan["inputs_sha256"]) | {str(root / "plan.json"), str(root / "old_dev_preflight.json"), str(states_path(plan, "probe"))}
    if stage in ("collect", "resume"):
        base |= {str(binding_path(plan, "probe")), str(root / "probe_replay.json"), *map(str, stage_paths(plan, "probe"))}
    if stage == "resume":
        base |= {str(binding_path(plan, "collect")), *map(str, stage_paths(plan, "collect")),
                 str(states_path(plan, "resume")), str(root / "cohort.ledger.jsonl"), str(root / "cohort.json")}
    return base


def freeze_collection(plan_path, *, fixture=False, executor_factory=KoPLExecutor):
    plan = read_plan(plan_path, fixture=fixture); public.require_runtime(plan)
    root = Path(plan["output_root"])
    if binding_path(plan, "collect").exists() or (root / "probe_replay.json").exists():
        raise FileExistsError("Keep prior collection binding or probe audit")
    binding = read_execution_binding(binding_path(plan, "probe"), fixture=fixture)
    predictions, _ = stage_complete(plan_path, "probe", fixture=fixture)
    states = load_states(binding, states_path(plan, "probe"))
    same_state_analysis.validate_resumes(executor_factory(public.KB), states, predictions, probe=True)
    if len(states) != 2 or any(r[k] < 1 for r in predictions["A_20261003"] for k in ("continuation_calls", "input_tokens", "generated_tokens")):
        raise ValueError("Two-state GPU probe must actually generate and execute")
    public.write_new(root / "probe_replay.json", {"passed": True, "states": 2, "evidence_kind": plan["evidence_kind"], "pool_data_opened": False})
    extra = {p: digest(p) for p in required_binding_paths(plan, "collect") - set(plan["inputs_sha256"]) - {str(plan_path)}}
    public.write_new(binding_path(plan, "collect"), binding_record(plan, plan_path, "collect", extra))


def replay_collection(executor, rows, questions):
    if [r["id"] for r in rows] != [r["id"] for r in questions]: raise ValueError("Complete source replay required")
    for row, question in zip(rows, questions):
        _, episode = replay_rollout(executor, row, question, 24)
        if (episode.calls != row["calls"] or episode.selected != row["selected_handle"]
                or sum(not e["observation"]["ok"] for e in episode.events) != row["invalid_calls"]
                or episode.done and row["stop_reason"] != ("finished" if episode.prediction is not None else "call_budget")
                or not episode.done and row["stop_reason"] not in {"context_budget", "generation_budget"}):
            raise ValueError("Fixed-I rollout replay differs")


def cohort(plan_path, *, fixture=False, executor_factory=KoPLExecutor, tokenizer_factory=tokenizer):
    plan = read_plan(plan_path, fixture=fixture); public.require_runtime(plan)
    root = Path(plan["output_root"])
    paths = [binding_path(plan, "resume"), states_path(plan, "resume"), root / "cohort.ledger.jsonl", root / "cohort.json", root / "cohort.started.json"]
    if any(p.exists() for p in paths): raise FileExistsError("Cohort already exists or is partial; no resampling")
    rows_by_shard, hashes = stage_complete(plan_path, "collect", fixture=fixture)
    rows = rows_by_shard["0"] + rows_by_shard["1"]
    questions = load_jsonl(QUESTIONS, plan["pool_metadata"]["artifacts"][str(QUESTIONS)], allowed=[QUESTIONS])
    inference.validate_questions(questions)
    if [r["id"] for r in rows] != plan["pool_metadata"]["ids"] or [q["id"] for q in questions] != plan["pool_metadata"]["ids"]:
        raise ValueError("Full fixed collection coverage required")
    public.write_new(root / "cohort.started.json", {"plan_sha256": digest(plan_path), "evidence_kind": plan["evidence_kind"], "gold_opened": False})
    executor = executor_factory(public.KB)
    replay_collection(executor, rows, questions)
    read_plan(plan_path, fixture=fixture); check_hashes(hashes)
    gold = load_jsonl(GOLD, plan["pool_metadata"]["artifacts"][str(GOLD)], allowed=[GOLD])
    if [r["id"] for r in gold] != plan["pool_metadata"]["ids"]: raise ValueError("Fixed pool gold coverage differs")
    states, ledger, report = construct_cohort(executor, tokenizer_factory(), rows, gold)
    if ([r["id"] for r in ledger] != plan["pool_metadata"]["ids"]
            or report.get("AC_predictions_used") is not False or report.get("all_source_questions_accounted_for") is not True):
        raise ValueError("Complete outcome-blind source ledger required")
    public.write_new(states_path(plan, "resume"), states, jsonl=True)
    public.write_new(root / "cohort.ledger.jsonl", ledger, jsonl=True)
    report.update(evidence_kind=plan["evidence_kind"], all_source_rollouts_replayed=all("free_run_failed" in r["construction"] for r in ledger),
                  source_collection_sha256=hashes, states_sha256=digest(states_path(plan, "resume")),
                  deferred_gold_sha256=plan["pool_metadata"]["artifacts"][str(GOLD)], plan_sha256=digest(plan_path))
    public.write_new(root / "cohort.json", report)
    if not report["all_source_rollouts_replayed"]: raise ValueError("Source replay failed; preserve ledger without execution binding")
    if not report["evaluation_possible"]:
        print("NO_ELIGIBLE_STATES; no automatic pool expansion")
        return
    validate_inventory(states)
    if [s["id"] for s in states[::2]] != report["eligible_ids"]: raise ValueError("Frozen eligible cohort differs")
    read_plan(plan_path, fixture=fixture); check_hashes(hashes)
    extra = {p: digest(p) for p in required_binding_paths(plan, "resume") - set(plan["inputs_sha256"]) - {str(plan_path)}}
    public.write_new(binding_path(plan, "resume"), binding_record(plan, plan_path, "resume", extra,
                     state_file=states_path(plan, "resume"), prompt_hashes=report["initial_prompt_ids_sha256"]))


def analyze(plan_path, *, fixture=False, executor_factory=KoPLExecutor):
    plan = read_plan(plan_path, fixture=fixture); public.require_runtime(plan)
    root = Path(plan["output_root"]); output = root / "analysis"
    if output.exists() or (root / "analysis.started.json").exists(): raise FileExistsError("Keep prior/partial analysis")
    binding = read_execution_binding(binding_path(plan, "resume"), fixture=fixture)
    predictions, hashes = stage_complete(plan_path, "resume", fixture=fixture)
    states = load_states(binding, states_path(plan, "resume"))
    public.write_new(root / "analysis.started.json", {"plan_sha256": digest(plan_path), "evidence_kind": plan["evidence_kind"], "gold_opened": False})
    same_state_analysis.validate_resumes(executor_factory(public.KB), states, predictions)
    read_plan(plan_path, fixture=fixture); check_hashes(hashes)
    read_execution_binding(binding_path(plan, "resume"), fixture=fixture)
    if fixture:
        gold = load_jsonl(GOLD, plan["pool_metadata"]["artifacts"][str(GOLD)], allowed=[GOLD])
        report, rows = same_state_analysis.summarize(predictions, gold, states)
        report.update(evidence_kind="cpu_fixture", continuation_replay_passed=True)
        public.write_new(output / "summary.json", report)
        public.write_new(output / "question_results.private.jsonl", rows, jsonl=True)
    else:
        # Frozen original CLI performs its own replay, then reference validation
        # and the original paired question bootstrap. Its inputs contain no gold.
        subprocess.run([plan["runtime"]["python_executable"], "-m", "experiments.agent_feedback.same_state_analysis",
            "--binding", str(binding_path(plan, "resume")), "--states", str(states_path(plan, "resume")),
            "--predictions-dir", str(root), "--output-dir", str(output)], check=True)
    read_plan(plan_path, fixture=fixture); check_hashes(hashes)
    public.write_new(root / "analysis.complete.json", {"evidence_kind": plan["evidence_kind"], "plan_sha256": digest(plan_path),
        "analysis_sha256": digest("experiments/agent_feedback/same_state_analysis.py"),
        "outputs_sha256": {str(p): digest(p) for p in (output / "summary.json", output / "question_results.private.jsonl")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--output-root", type=Path, default=REBUILD / "same_state_recheck_v1")
    freeze_parser.add_argument("--budget-review", type=Path, required=True)
    for command in ("prepare-probe", "probe", "freeze-collection", "collect", "cohort", "resume", "analyze", "child", "supervisor"):
        p = commands.add_parser(command); p.add_argument("--plan", type=Path, required=True)
        if command in CAPS: p.add_argument("--gpus", default="0,1,2,3")
        if command in ("child", "supervisor"):
            p.add_argument("--stage", choices=CAPS, required=True); p.add_argument("--key", required=True)
        if command == "supervisor": p.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    if args.command == "freeze": return freeze(args)
    path = public.local_path(args.plan)
    if path.name != "plan.json" or path.parent.parent != REBUILD or not re.fullmatch(r"same_state_recheck_[A-Za-z0-9_]+", path.parent.name):
        raise ValueError("Use a new registered diagnostic namespace")
    if args.command == "child": return child(args)
    if args.command == "supervisor": return supervisor(args)
    with (path.parent / "controller.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command in CAPS: return launch(path, args.command, [int(g) for g in args.gpus.split(",")])
        return {"prepare-probe": prepare_probe, "freeze-collection": freeze_collection, "cohort": cohort, "analyze": analyze}[args.command](path)


if __name__ == "__main__":
    main()
