"""Complete four-arm conditional-recovery evaluation on source-backed KoPL cases.

Every runtime must be complete before any prediction or reference rows are read.
Question vectors retain both conditions and both training seeds. No new model
selection, training, bootstrap significance claim, or end-to-end claim is made.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path

from experiments.agent_feedback.environment import compact, prompt_messages
from experiments.agent_feedback.inference import execute_response, response_tokens
from experiments.agent_feedback.rebuilt_same_state_inference import prompt_ids
from experiments.agent_feedback.same_state import restore, object_sha
from experiments.agent_feedback.same_state_inference import validate_inventory
from experiments.condition_consistency.executor import KoPLExecutor, compare_answers
from .table_runtime import sha
from .mechanism_runtime_state_20261209 import logical_payload

ROOT = Path("results/radar_domain/mechanism_20261209_v1")
DATA = Path("data/radar_domain_mechanism_20261209/prepared_v1")
SELF = "experiments/radar_domain/mechanism_evaluation_20261209.py"
MODEL_SOURCE = "results/agent_feedback/rebuild_20261130_v2/same_state_final_20261202_v3/plan.json"
ARMS = ("A_20261003", "C_20261003", "A_20261004", "C_20261004")
CONDITIONS = ("clean", "divergent")
SEEDS = (20261003, 20261004)
BUDGETS = {"context_tokens": 8192, "per_turn_generated_tokens": 192,
           "total_generated_tokens": 2048, "max_calls": 24}
COSTS = ("continuation_calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")
PRIMARY_TERMINALS = {"QueryAttr", "QueryAttrUnderCondition"}
PRIOR_DOMAIN_SECONDS = 11750.053972005844


def require(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


class Bindings:
    def __init__(self): self.files = {}
    def bind(self, path, expected=None):
        actual = sha(path)
        require(expected is None or actual == expected, "Bound file differs: " + str(path))
        require(str(path) not in self.files or self.files[str(path)] == actual, "Conflicting source identity")
        self.files[str(path)] = actual
        return actual
    def many(self, values):
        for path, expected in values.items(): self.bind(path, expected)
    def descriptor(self, descriptor):
        self.bind(descriptor["path"], descriptor["sha256"])
        return read(descriptor["path"])


def completed_markers(plan_path):
    """This gate performs metadata reads only, never prediction reads/hashes."""
    require(Path(plan_path) == ROOT/"plan.json", "Use the fixed mechanism plan")
    plan = read(plan_path)
    require(plan.get("schema") == "radar_kopl_mechanism_execution_v1" and plan.get("ready") is True
            and plan.get("evidence_kind") == "real_model" and set(plan.get("arms", {})) == set(ARMS),
            "A complete fixed real-model four-arm plan is required")
    complete_path = ROOT/"generation.complete.json"
    require(complete_path.is_file(), "All four model runs must finish before scoring")
    complete = read(complete_path)
    require(complete.get("status") == "completed" and complete.get("plan_sha256") == sha(plan_path),
            "Four-arm generation completion does not match its plan")
    metadata = {}
    expected_files = set()
    for arm in ARMS:
        spec = plan["arms"][arm]
        expected_files.update(spec[k] for k in ("output_path", "runtime_path", "outer_job"))
        require(all(Path(spec[k]).is_file() for k in ("output_path", "runtime_path", "outer_job")),
                "A complete output/runtime/job triple is required for every arm")
        runtime, job = read(spec["runtime_path"]), read(spec["outer_job"])
        require(runtime.get("schema") == "radar_kopl_mechanism_runtime_v1"
                and runtime.get("status") == "completed" and runtime.get("arm") == arm
                and runtime.get("states") == 42 and runtime.get("predictions", {}).get("rows") == 42
                and job.get("status") == "completed" and job.get("finished_at") is not None
                and job.get("returncode") == 0 and not job.get("stop_reason"),
                "Partial or failed model runs cannot produce performance results")
        metadata[arm] = (runtime, job)
    require(set(complete.get("outputs_sha256", {})) == expected_files,
            "Generation completion must bind exactly four output/runtime/job triples")
    return plan, complete, metadata


def actual_gpu_seconds(job):
    require(job.get("finished_at") is not None and isinstance(job.get("gpus"), list)
            and len(job["gpus"]) == 1 and job.get("status") in {"completed", "failed"},
            "A terminal single-GPU job is required")
    value = job["finished_at"] - job["started_at"]
    require(math.isfinite(value) and value >= 0 and math.isclose(value, job["gpu_seconds"], abs_tol=1e-6),
            "GPU duration differs from actual supervisor timestamps")
    return value


def validate_native_state_rows(original, native, native_review, portable_review):
    """Only the platform-specific opaque hash may differ; no executable input may."""
    validate_inventory(original); validate_inventory(native)
    mappings, portable = native_review["state_mappings"], portable_review["states"]
    require(len(original) == len(native) == len(mappings) == len(portable) == 42,
            "All 42 original/native state bindings are required")
    changed = 0
    for source, actual, mapping, prior in zip(original, native, mappings, portable):
        key = (source["id"], source["condition"])
        require(key == (actual["id"], actual["condition"]) == (mapping["id"], mapping["condition"])
                == (prior["id"], prior["condition"]), "Original/native state order or identity differs")
        source_fields = {k: v for k, v in source.items() if k != "state_sha256"}
        actual_fields = {k: v for k, v in actual.items() if k != "state_sha256"}
        require(object_sha(source_fields) == object_sha(actual_fields),
                "Native state binding changed messages, events, budgets or another non-hash field")
        require(mapping["source_ordered_state_sha256"] == prior["source_ordered_state_sha256"] == source["state_sha256"]
                and mapping["native_ordered_state_sha256"] == actual["state_sha256"]
                and mapping["logical_state_sha256"] == prior["logical_state_sha256"],
                "Portable/native state fingerprints are not linked to the original state")
        different = source["state_sha256"] != actual["state_sha256"]
        require(mapping["ordered_hash_changed"] is different, "Changed-hash inventory differs")
        changed += different
    require(native_review["changed_ordered_hashes"] == changed, "Native changed-hash total differs")


def validate_native_binding(plan, prepared, bindings):
    cpu = bindings.descriptor(plan["linux_cpu_review"])
    native = bindings.descriptor(plan["native_state_review"])
    independent = bindings.descriptor(plan["independent_runtime_review"])
    require(cpu.get("status") == "passed" and cpu.get("questions") == 21 and cpu.get("states") == 42
            and cpu.get("state_replay_passed") is True and cpu.get("token_accounting_verified") is True
            and cpu.get("runtime_states") == plan["states"]
            and cpu.get("native_state_review") == plan["native_state_review"]
            and cpu.get("question_ids") == prepared["question_ids"] == plan["question_ids"]
            and cpu.get("initial_prompt_ids_sha256") == prepared["initial_prompt_ids_sha256"] == plan["initial_prompt_ids_sha256"],
            "Linux state/token preparation differs from the original model-visible task")
    require(plan.get("source_states") == prepared["states"]
            and native.get("schema") == "radar_kopl_native_state_binding_v1" and native.get("status") == "passed"
            and native.get("source_states") == prepared["states"] and native.get("runtime_states") == plan["states"]
            and native.get("kb") == prepared["kb"] == plan["kb"]
            and all(native.get(k) is True for k in ("all_non_hash_fields_identical", "all_visible_histories_replayed",
                    "logical_states_match", "all_42_oracle_observations_and_answers_match"))
            and native.get("executor_modified") is False and native.get("model_runs") == 0 and native.get("gpu_used") is False,
            "Native state binding must preserve the original visible histories and oracle semantics")
    require(Path(plan["states"]["path"]).resolve() == (DATA/"states.linux.jsonl").resolve()
            and plan["states"].get("rows") == 42, "Use the explicitly bound Linux-native state file")
    independent_inputs = independent.get("source_files_sha256", independent.get("inputs_sha256", {}))
    expected = {plan["linux_cpu_review"]["path"]: plan["linux_cpu_review"]["sha256"],
                plan["states"]["path"]: plan["states"]["sha256"],
                plan["native_state_review"]["path"]: plan["native_state_review"]["sha256"]}
    require(independent.get("status") == "passed"
            and all(independent_inputs.get(p) == h for p, h in expected.items()),
            "Independent runtime review must bind this CPU review, native proof and native states")
    bindings.many(cpu["inputs_sha256"]); bindings.many(native["inputs_sha256"]); bindings.many(independent_inputs)
    portable_path = str(ROOT/"portable_state_review.json")
    require(portable_path in native["inputs_sha256"], "Native proof lacks the original portable-state review")
    bindings.bind(portable_path, native["inputs_sha256"][portable_path])
    portable = read(portable_path)
    require(portable.get("schema") == "radar_kopl_portable_state_audit_v1" and portable.get("status") == "passed"
            and portable.get("source_states") == prepared["states"] and portable.get("kb") == plan["kb"]
            and portable.get("executor_modified") is False, "Original portable-state evidence differs")
    bindings.many(portable["inputs_sha256"])
    bindings.bind(plan["states"]["path"], plan["states"]["sha256"])
    validate_native_state_rows(rows(prepared["states"]["path"]), rows(plan["states"]["path"]), native, portable)


def validate_sources(plan_path):
    plan, complete, metadata = completed_markers(plan_path)
    require(plan.get("questions") == 21 and plan.get("states_per_arm") == 42
            and len(plan["question_ids"]) == len(set(plan["question_ids"])) == 21
            and plan.get("budgets") == BUDGETS and plan.get("seed") == 20261003
            and plan.get("decoding") == "greedy" and plan.get("batch_size") == 1
            and plan.get("per_arm_cap_seconds") == 1800 and plan.get("aggregate_cap_gpu_seconds") == 7200
            and plan.get("training") is False and plan.get("gold_opened_by_generation") is False
            and plan.get("automatic_retry") is False and plan.get("automatic_followup") is False,
            "Registered cohort, decoding, budgets and no-training conditions changed")
    bindings = Bindings(); plan_sha = bindings.bind(plan_path)
    bindings.bind(ROOT/"freeze_record.json")
    require(read(ROOT/"freeze_record.json").get("plan_sha256") == plan_sha, "Plan freeze changed")
    bindings.bind(ROOT/"generation.complete.json"); bindings.many(complete["outputs_sha256"])
    bindings.many(plan["generation_inputs_sha256"])
    bindings.many(plan["evaluation_implementation_sha256"])
    require(plan["evaluation_implementation_sha256"].get(SELF) == sha(SELF), "Evaluator identity is not frozen")
    source_models = read(MODEL_SOURCE); bindings.bind(MODEL_SOURCE)
    require(plan["models"] == {a: source_models["models"][a] for a in ARMS},
            "Use the same previously evaluated public A/C checkpoints")
    require(plan["versions"] == source_models["versions"], "Public model runtime versions differ")
    prepared = bindings.descriptor(plan["preparation"])
    require(prepared.get("status") == "cpu_prepared" and prepared.get("questions") == 21
            and prepared["states"] == plan["source_states"] and prepared["kb"] == plan["kb"]
            and prepared["question_ids"] == plan["question_ids"]
            and prepared.get("reference_assisted_prefix") is True and prepared.get("controlled_perturbation") is True
            and prepared.get("natural_failure_claimed") is False and prepared.get("final_holdout_opened") is False
            and prepared.get("old_results_replaced") is False,
            "CPU preparation differs from the fixed conditional task")
    bindings.many(prepared["inputs_sha256"])
    for name in ("states", "kb", "references"):
        descriptor = prepared[name]
        require(Path(descriptor["path"]).resolve() == (DATA/(name+".jsonl" if name != "kb" else "kb.json")).resolve(),
                "Unexpected prepared input path: " + name)
        bindings.bind(descriptor["path"], descriptor["sha256"])
    require(prepared["references"]["path"] not in plan["generation_inputs_sha256"],
            "Generation must not receive reference rows")
    validate_native_binding(plan, prepared, bindings)
    charges = {}
    for arm in ARMS:
        runtime, job = metadata[arm]; spec = plan["arms"][arm]
        require(runtime.get("plan_sha256") == job.get("plan_sha256") == plan_sha
                and runtime.get("predictions") == {"path": spec["output_path"],
                    "sha256": complete["outputs_sha256"][spec["output_path"]], "rows": 42}
                and runtime.get("versions") == plan["versions"]
                and runtime.get("seed") == 20261003 and runtime.get("decoding") == "greedy"
                and runtime.get("batch_size") == 1 and runtime.get("evidence_kind") == "real_model"
                and runtime.get("training") is False and runtime.get("gold_opened") is False,
                "Actual model runtime identity differs")
        smoke = runtime.get("model_smoke", {})
        require(smoke.get("finite_logits") is True and smoke.get("model_forward_executed") is True
                and smoke.get("task_questions_used") is False, "A real finite model forward is required")
        require(runtime.get("model_files_sha256") == plan["model_files_sha256"][arm], "Actual model files differ")
        bindings.many(runtime["model_files_sha256"])
        adapter = Path(plan["models"][arm]["adapter"])
        require(runtime["model_files_sha256"].get(str(adapter/"adapter_model.safetensors")) == plan["models"][arm]["adapter_weight_sha256"]
                and runtime["model_files_sha256"].get(str(adapter/"adapter_config.json")) == plan["models"][arm]["adapter_config_sha256"],
                "Wrong adapter was bound to this arm")
        require(job.get("gpus") == [spec["gpu_index"]] and job.get("user") == "yxsong"
                and job.get("uid") == plan["runtime"]["uid"], "GPU/account identity differs")
        charges[arm] = actual_gpu_seconds(job)
        require(charges[arm] <= 1800, "Arm exceeded its fixed allowance")
    bindings.many(plan["old_outer_sha256"])
    prior = sum(actual_gpu_seconds(read(path)) for path in plan["old_outer_sha256"])
    additional, budget = sum(charges.values()), complete["budget"]
    require(math.isclose(prior, PRIOR_DOMAIN_SECONDS, abs_tol=.001)
            and math.isclose(plan["prior_domain_gpu_seconds"], prior, abs_tol=.001)
            and math.isclose(budget["prior_domain_gpu_seconds"], prior, abs_tol=.001)
            and math.isclose(budget["additional_gpu_seconds"], additional, abs_tol=.001)
            and all(math.isclose(budget["arms_gpu_seconds"][a], charges[a], abs_tol=.001) for a in ARMS)
            and math.isclose(budget["domain_gpu_seconds"], prior+additional, abs_tol=.001)
            and additional <= 7200 and prior+additional <= 8*3600
            and math.isfinite(budget["project_gpu_hours"]) and 0 <= budget["project_gpu_hours"] <= 72,
            "Actual four-arm fees or fixed budget bounds differ")
    return plan, prepared, bindings, budget


def validate_inventory_rows(states, predictions):
    validate_inventory(states)
    expected = [(s["id"], s["condition"]) for s in states]
    require(set(predictions) == set(ARMS), "All four complete arms are required")
    for arm, predicted in predictions.items():
        require([(r["id"], r["condition"]) for r in predicted] == expected,
                "Missing, duplicated, extra or reordered continuation states: " + arm)


def supported_answer(episode, reference):
    scalar = compare_answers(reference["answer"], episode.prediction)
    source_ids, terminal, field = [], None, None
    require(reference.get("value_field") == "value_text", "Primary endpoint must explicitly name the original value_text field")
    if episode.selected is not None:
        handle = episode.handles[episode.selected]; terminal = handle.function
        if terminal in PRIMARY_TERMINALS and len(handle.dependencies) == 1:
            field = handle.inputs[0] if handle.inputs else None
            value = episode.handles[handle.dependencies[0]].value
            if isinstance(value, tuple) and isinstance(value[0], list): source_ids = list(value[0])
    expected = ["reading:"+x for x in reference["target_record_ids"]]
    require(len(expected) == 1, "This diagnostic requires a unique target reading")
    supported = bool(scalar and terminal in PRIMARY_TERMINALS and field == reference["value_field"] and source_ids == expected)
    reason = ("supported_correct" if supported else "not_finished" if episode.prediction is None else
              "wrong_scalar" if not scalar else "unsupported_terminal" if terminal not in PRIMARY_TERMINALS else
              "wrong_value_field" if field != reference["value_field"] else
              "nonunique_or_wrong_source_reading")
    return {"scalar_correct": bool(scalar), "supported_correct": supported,
            "completed": episode.prediction is not None, "support_reason": reason,
            "selected_terminal": terminal, "selected_value_field": field, "selected_reading_ids": source_ids}


def score_row(executor, tokenizer, state, row, reference, arm, *, evidence_kind="real_model"):
    require(row.get("id") == state["id"] == reference["id"] and row.get("condition") == state["condition"]
            and row.get("arm") == arm and row.get("evidence_kind") == evidence_kind
            and row.get("initial_state_sha256") == state["state_sha256"]
            and row.get("prefix_calls") == state["prefix_calls"]
            and row.get("remaining_calls") == state["remaining_calls"], "Prediction state/arm identity differs")
    require(state["messages"][:2] == prompt_messages(reference["question"]), "Question or public tool prompt changed")
    n, start = row.get("continuation_calls"), len(state["messages"])
    require(type(n) is int and 0 <= n <= state["remaining_calls"] and row["calls"] == state["prefix_calls"]+n
            and row["messages"][:start] == state["messages"] and len(row["messages"]) == start+2*n
            and row["events"][:state["prefix_calls"]] == state["events"] and len(row["events"]) == row["calls"]
            and len(row.get("turn_tokens", [])) == n, "History, turn or call inventory differs")
    episode = restore(executor, state)
    inputs = generated = 0
    for i, evidence in enumerate(row["turn_tokens"]):
        require(not episode.done, "Recorded action follows episode termination")
        before = row["messages"][:start+2*i]
        ids = prompt_ids(tokenizer, before)
        allowance = min(192, 2048-generated, 8192-len(ids))
        require(allowance > 0 and evidence.get("input_tokens") == len(ids)
                and evidence.get("granted_tokens") == allowance, "Full-history input or granted budget differs")
        raw = evidence.get("generated_token_ids")
        require(isinstance(raw, list) and len(raw) <= allowance and all(type(x) is int and x >= 0 for x in raw),
                "Actual bounded generated token IDs required")
        counted, content = response_tokens(raw, tokenizer.eos_token_id, tokenizer.pad_token_id)
        require(evidence.get("generated_tokens") == len(counted), "Counted generated tokens differ from raw IDs")
        assistant, tool = row["messages"][start+2*i:start+2*i+2]
        require(assistant == {"role": "assistant", "content": tokenizer.decode(content, skip_special_tokens=False)},
                "Assistant text differs from its actual generated IDs")
        observation = execute_response(episode, assistant["content"])
        require(tool == {"role": "tool", "content": compact(observation)}, "Tool observation differs on replay")
        inputs += len(ids); generated += len(counted)
    require(episode.events == row["events"] and episode.prediction == row["prediction"]
            and episode.calls == row["calls"], "Complete replay or final prediction differs")
    require(row["invalid_calls"] == sum(not e["observation"]["ok"] for e in episode.events[state["prefix_calls"]:])
            and row["input_tokens"] == inputs and row["generated_tokens"] == generated
            and row["total_tokens"] == inputs+generated and generated <= 2048, "Continuation accounting differs")
    reason = row.get("stop_reason")
    require(reason in {"finished", "call_budget", "context_budget", "generation_budget"}, "Unknown stop reason")
    if reason == "finished": require(episode.prediction is not None and episode.done, "Finished without an executed answer")
    else: require(episode.prediction is None, "An executed answer needs finished status")
    if reason == "call_budget": require(n == state["remaining_calls"], "Unused calls in a call-budget stop")
    if reason == "generation_budget": require(generated == 2048, "Unused tokens in a generation-budget stop")
    if reason == "context_budget": require(len(prompt_ids(tokenizer, row["messages"])) >= 8192, "Context budget was not exhausted")
    judged = supported_answer(episode, reference)
    return {"id": row["id"], "parent_question_id": reference["parent_question_id"],
        "family_id": reference["family_id"], "primary_type": reference["primary_type"], "arm": arm,
        "condition": state["condition"], **judged, "prediction": episode.prediction,
        "stop_reason": reason, **{k: row[k] for k in COSTS}}


def aggregate(scored):
    require(bool(scored), "Cannot aggregate empty states")
    return {"questions": len(scored), "supported_correct": sum(r["supported_correct"] for r in scored),
        "scalar_correct": sum(r["scalar_correct"] for r in scored), "completed": sum(r["completed"] for r in scored),
        "supported_accuracy": sum(r["supported_correct"] for r in scored)/len(scored),
        "scalar_accuracy": sum(r["scalar_correct"] for r in scored)/len(scored),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in scored)),
        "support_reasons": dict(Counter(r["support_reason"] for r in scored)),
        "totals": {k: sum(r[k] for r in scored) for k in COSTS}}


def paired_statistics(scored, question_ids):
    require(bool(question_ids) and len(question_ids) == len(set(question_ids)), "Unique question units required")
    index = {(r["id"], r["arm"], r["condition"]): r for r in scored}
    expected = {(q, a, c) for q in question_ids for a in ARMS for c in CONDITIONS}
    require(len(index) == len(scored) and set(index) == expected, "Every question needs both conditions and four arms")
    seeds, mean = {}, {}
    for metric in ("supported_correct", "scalar_correct"):
        seed_results = {}
        for seed in SEEDS:
            conditions = {}
            for condition in CONDITIONS:
                pairs = [(index[(q, f"A_{seed}", condition)][metric], index[(q, f"C_{seed}", condition)][metric]) for q in question_ids]
                a, c = sum(x for x, _ in pairs), sum(y for _, y in pairs)
                conditions[condition] = {"questions": len(pairs), "A_correct": a, "C_correct": c,
                    "corrected": sum(not x and y for x, y in pairs), "regressed": sum(x and not y for x, y in pairs),
                    "delta_percentage_points": 100*(c-a)/len(pairs)}
            conditions["difference_of_differences_pp"] = conditions["divergent"]["delta_percentage_points"]-conditions["clean"]["delta_percentage_points"]
            seed_results[str(seed)] = conditions
        seeds[metric] = seed_results
        means = {}
        for condition in CONDITIONS:
            a = sum(v[condition]["A_correct"] for v in seed_results.values())/2
            c = sum(v[condition]["C_correct"] for v in seed_results.values())/2
            means[condition] = {"question_units": len(question_ids), "A_mean_correct": a, "C_mean_correct": c,
                "A_mean_accuracy": a/len(question_ids), "C_mean_accuracy": c/len(question_ids),
                "delta_percentage_points": 100*(c-a)/len(question_ids)}
        means["difference_of_differences_pp"] = means["divergent"]["delta_percentage_points"]-means["clean"]["delta_percentage_points"]
        mean[metric] = means
    return {"question_units": len(question_ids), "by_seed": seeds, "mean_across_two_continuation_seeds": mean,
            "independence_note": "Both conditions and both continuation seeds share each question; repeated model/state continuations do not create independent question units.",
            "significance_claim": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("PYTHONHASHSEED") == "20261003", "Use the registered executor hash seed")
    destinations = [ROOT/"scored.private.jsonl", ROOT/"score.json", ROOT/"result_review.json", ROOT/"complete.json"]
    require(not any(p.exists() for p in destinations), "Preserve existing scoring outputs")
    plan, prepared, bindings, budget = validate_sources(args.plan)
    states = rows(plan["states"]["path"]); references = rows(prepared["references"]["path"])
    require(len(states) == 42 and len(references) == 21 and [r["id"] for r in references] == plan["question_ids"],
            "Complete fixed references and states required")
    predictions = {arm: rows(plan["arms"][arm]["output_path"]) for arm in ARMS}
    validate_inventory_rows(states, predictions)
    require([s["id"] for s in states[::2]] == plan["question_ids"], "State population differs")
    ref_map = {r["id"]: r for r in references}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("models/qwen2.5-3b-instruct", local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    executor = KoPLExecutor(plan["kb"]["path"])
    native_review = read(plan["native_state_review"]["path"])
    for state, mapping in zip(states, native_review["state_mappings"]):
        require(state["prefix_calls"] == {"clean": 3, "divergent": 4}[state["condition"]]
                and state["remaining_calls"] == 20 and state["remaining_generated_tokens"] == 2048,
                "Registered source-family prefix or matched remaining budget changed")
        require(object_sha(prompt_ids(tokenizer, state["messages"])) == plan["initial_prompt_ids_sha256"][state["id"]][state["condition"]],
                "Starting full-history prompt IDs changed")
        native_episode = restore(executor, state)
        require(object_sha(logical_payload(native_episode)) == mapping["logical_state_sha256"],
                "Actual native execution state differs from its audited logical state")
    scored = [score_row(executor, tokenizer, state, prediction, ref_map[state["id"]], arm)
              for arm in ARMS for state, prediction in zip(states, predictions[arm])]
    by_arm = {a: {c: aggregate([r for r in scored if r["arm"] == a and r["condition"] == c]) for c in CONDITIONS} for a in ARMS}
    paired = paired_statistics(scored, plan["question_ids"])
    family_ids = defaultdict(list)
    for r in references: family_ids[r["family_id"]].append(r["id"])
    by_family = {f: paired_statistics([r for r in scored if r["family_id"] == f], ids) for f, ids in sorted(family_ids.items())}
    bindings.bind(SELF)
    summary = {"schema": "radar_kopl_mechanism_evaluation_v1", "status": "complete_replay_and_score", "date": "2026-12-09",
        "questions": 21, "states_per_arm": 42, "arms": 4, "model_continuations": 168,
        "primary_metric": "correct_original_value_text_from_unique_target_reading", "secondary_metric": "scalar_correct",
        "primary_terminal_rule": "QueryAttr or QueryAttrUnderCondition must read value_text from exactly the target reading. Other fields, numeric projections, qualifiers and Count remain secondary even when their scalar happens to match.",
        "by_arm": by_arm, "paired": paired, "by_family": by_family,
        "all_execution_and_token_replay_passed": True, "controlled_reference_assisted_prefix": True,
        "native_state_binding": {"source_states": prepared["states"], "runtime_states": plan["states"],
            "native_state_review": plan["native_state_review"], "independent_runtime_review": plan["independent_runtime_review"],
            "all_non_hash_fields_identical": True, "executor_order_modified": False},
        "controlled_extra_query_perturbation": True, "end_to_end_question_answering_claim": False,
        "training_performed": False, "automatic_followup": False, "final_24_plus_12_opened": False,
        "old_typed_development_results_replaced": False, "budget": budget,
        "source_files_sha256": bindings.files,
        "interpretation": "Conditional A/C continuation on the same fixed real-source knowledge states. Normal and controlled-divergent histories are paired; report limited selected-task/source coverage."}
    ROOT.mkdir(parents=True, exist_ok=True)
    with destinations[0].open("x") as stream:
        for row in scored: stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    summary["private_scored_rows"] = {"path": str(destinations[0]), "sha256": sha(destinations[0]), "rows": 168}
    for path, value in ((destinations[1], summary), (destinations[2], {
        "schema": "radar_kopl_mechanism_result_review_v1", "status": "passed", "date": "2026-12-09",
        "review_kind": "same-process full execution/token replay and paired recount", "independent_human_review": False,
        "questions": 21, "continuations": 168, "paired": paired, "budget": budget,
        "source_files_sha256": bindings.files, "score_sha256": None})):
        if path == destinations[2]: value["score_sha256"] = sha(destinations[1])
        with path.open("x") as stream: json.dump(value, stream, ensure_ascii=False, indent=2); stream.write("\n")
    proof = {"schema": "radar_kopl_mechanism_scoring_complete_v1", "status": "completed", "plan_sha256": sha(args.plan),
             "outputs_sha256": {str(p): sha(p) for p in destinations[:-1]}, "budget": budget}
    with destinations[3].open("x") as stream: json.dump(proof, stream, indent=2); stream.write("\n")
    print(json.dumps({"status": "completed", "questions": 21, "paired": paired, "budget": budget}, ensure_ascii=False))


if __name__ == "__main__": main()
