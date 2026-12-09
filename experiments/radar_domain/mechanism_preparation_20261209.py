"""CPU construction of a fixed real-source KoPL state-recovery diagnostic.

Inference states contain history only. Reference suffixes, target readings and
answers are saved separately for offline scoring and never enter model inputs.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from experiments.agent_feedback.environment import Episode, MAX_CALLS, call_message, compact, prompt_messages, tool_schemas
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import FIELDS, restore, state_sha, object_sha
from experiments.agent_feedback.same_state_inference import validate_inventory
from experiments.condition_consistency.executor import KoPLExecutor, validate_program
from experiments.radar_domain.kopl_record_bridge import load_snapshot, build_graph, reading_id, compact as bridge_compact
from experiments.radar_domain.table_runtime import sha, verify_files

ROOT = Path("results/radar_domain/mechanism_20261209_v1")
DATA = Path("data/radar_domain_mechanism_20261209/prepared_v1")
LEDGER = Path("data/radar_domain_mechanism_20261209/eligibility_review.json")
SUMMARY = Path("results/radar_domain/mechanism_20261209/eligibility_review_summary.json")
SELF = "experiments/radar_domain/mechanism_preparation_20261209.py"
CORE = ["experiments/agent_feedback/"+n+".py" for n in
        ("environment", "inference", "same_state", "same_state_inference", "rebuilt_same_state_inference")]
CORE += ["experiments/condition_consistency/executor.py", "experiments/radar_domain/kopl_record_bridge.py"]
SEED = 20261209


def write(path, value, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        if lines:
            for row in value: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2); stream.write("\n")


def descriptor(path, rows=None):
    result = {"path": str(path), "sha256": sha(path)}
    if rows is not None: result["rows"] = rows
    return result


def schema_guide(records):
    names = {"parameter_names": sorted({r["attribute"] for r in records}),
        "component_names": sorted({r["component"] for r in records}),
        "subject_names": sorted({s for r in records for s in r["subjects"]}),
        "condition_keys": sorted({"condition:"+c["dimension"] for r in records for c in r["conditions_all"]})}
    return ("请通过工具返回所问来源字段的完整原文字面值，不作改写。\n"
        "统一知识模式：主体通过 has specification 关系连接 Specification reading。"
        "读法属性 family_id 表示来源家族，component 表示部件，attribute 表示参数名称，"
        "value_form 表示量值形式，value_text 保存来源字段完整原文；condition:维度名表示适用条件。"
        "以下词表由完整知识库生成，对所有问题相同，仅列名称：\n" + bridge_compact(names))


def append(episode, messages, action):
    text = call_message("step", action)["content"]
    obs = execute_response(episode, text)
    if not obs["ok"]: raise ValueError("A declared CPU reference action failed")
    messages.extend([{"role": "assistant", "content": text}, {"role": "tool", "content": compact(obs)}])
    return obs


def choose_fault(case, records):
    attributes = {r["attribute"] for r in records if r["family_id"] == case["family_id"]}
    attributes.discard(case["source_attribute"])
    if not attributes: raise ValueError("No non-target attribute exists in the full source family")
    chosen = min(attributes, key=lambda value: hashlib.sha256(
        f"{SEED}|{case['parent_question_id']}|{value}".encode()).hexdigest())
    return {"function": "FilterStr", "inputs": ["attribute", chosen], "dependencies": [2]}


def build_pair(executor, case, records, guide):
    program = validate_program(case["reference_program"])
    expected_prefix = [{"function": "FindAll", "inputs": [], "dependencies": []},
        {"function": "FilterConcept", "inputs": ["Specification reading"], "dependencies": [0]},
        {"function": "FilterStr", "inputs": ["family_id", case["family_id"]], "dependencies": [1]}]
    if program[:3] != expected_prefix or len(program)-3 < 2:
        raise ValueError("Fixed source-family prefix and substantive suffix required")
    if program[-1]["function"] != "QueryAttr" or program[-1]["inputs"] != ["value_text"]:
        raise ValueError("Complete source-literal task required")
    question = case["question_zh"] + "\n\n" + guide
    clean_episode, clean_messages = Episode(executor, max_calls=23), prompt_messages(question)
    for action in program[:3]: append(clean_episode, clean_messages, action)
    divergent_episode, divergent_messages = Episode(executor), prompt_messages(question)
    for action in program[:3]: append(divergent_episode, divergent_messages, action)
    fault = choose_fault(case, records)
    bad = append(divergent_episode, divergent_messages, fault)
    bad_ids = set(divergent_episode.handles[bad["handle"]].value[0])
    target = {reading_id(r) for r in case["target_record_ids"]}
    if len(target) != 1 or not bad_ids or bad_ids & target:
        raise ValueError("Controlled extra query must retrieve nonempty, non-target source readings")
    states, oracle, reduced = [], [], []
    for condition, episode, messages in (("clean", clean_episode, clean_messages),
                                           ("divergent", divergent_episode, divergent_messages)):
        if any(e["observation"].get("type") not in {"entities", "entities_with_facts"} for e in episode.events):
            raise ValueError("Initial history must not contain an answer-producing call")
        row = {"id": case["mechanism_id"], "condition": condition, "messages": deepcopy(messages),
            "events": deepcopy(episode.events), "prefix_calls": episode.calls, "remaining_calls": 20,
            "remaining_generated_tokens": 2048, "state_sha256": state_sha(episode)}
        if set(row) != FIELDS: raise ValueError("No target information is permitted in inference states")
        resumed = restore(executor, row); mapping = {i: i for i in range(3)}
        full_messages = deepcopy(messages); shrinking = 0
        for index, reference_action in enumerate(program[3:], start=3):
            actual = deepcopy(reference_action)
            actual["dependencies"] = [mapping[h] for h in actual["dependencies"]]
            before = None
            if actual["function"].startswith("Filter"):
                before = len(resumed.handles[actual["dependencies"][0]].value[0])
            obs = append(resumed, full_messages, actual); mapping[index] = obs["handle"]
            if before is not None and 0 < obs.get("count", 0) < before: shrinking += 1
        value_handle = resumed.handles[mapping[len(program)-1]]
        readings = set(resumed.handles[value_handle.dependencies[0]].value[0])
        if readings != target or shrinking == 0:
            raise ValueError("Suffix needs a real narrowing operation and a unique source witness")
        finish = call_message("finish", {"answer_handle": mapping[len(program)-1]})
        obs = execute_response(resumed, finish["content"])
        full_messages.extend([finish, {"role": "tool", "content": compact(obs)}])
        if not obs["ok"] or resumed.prediction != case["answer_literal"]:
            raise ValueError("Remapped oracle suffix changed the full source value")
        states.append(row); reduced.append(shrinking)
        oracle.append({"id": row["id"], "condition": condition, "messages": full_messages,
                       "prefix_calls": row["prefix_calls"], "prediction": resumed.prediction,
                       "events": resumed.events, "used_for_generation": False})
    validate_inventory(states)
    return states, oracle, {"id": case["mechanism_id"], "controlled_fault": fault,
        "fault_reading_count": len(bad_ids), "narrowing_steps_in_each_oracle_suffix": reduced,
        "reference_assisted_prefix": True, "natural_model_failure": False}


def token_checks(tokenizer, states, oracle):
    bindings, checks = {}, []
    for row, target in zip(states, oracle):
        before = tokenizer.apply_chat_template(row["messages"], tools=tool_schemas(), tokenize=True,
            return_dict=False, add_generation_prompt=True)
        if len(before) >= 8192: raise ValueError("Initial history exceeds original public context budget")
        bindings.setdefault(row["id"], {})[row["condition"]] = object_sha(before)
        total, max_action, max_context = 0, 0, len(before)
        for index in range(2+2*row["prefix_calls"], len(target["messages"]), 2):
            prompt = tokenizer.apply_chat_template(target["messages"][:index], tools=tool_schemas(), tokenize=True, return_dict=False, add_generation_prompt=True)
            action = tokenizer.apply_chat_template(target["messages"][:index+1], tools=tool_schemas(), tokenize=True, return_dict=False, add_generation_prompt=False)
            after = tokenizer.apply_chat_template(target["messages"][:index+2], tools=tool_schemas(), tokenize=True, return_dict=False, add_generation_prompt=True)
            if action[:len(prompt)] != prompt: raise ValueError("Tokenizer boundary changed")
            count = len(action)-len(prompt); total += count
            max_action = max(max_action, count); max_context = max(max_context, len(after))
        if max_action > 192 or total > 2048 or max_context >= 8192:
            raise ValueError("Oracle continuation does not fit the preregistered budgets")
        checks.append({"id": row["id"], "condition": row["condition"], "initial_tokens": len(before),
            "oracle_max_context": max_context, "oracle_max_action_tokens": max_action, "oracle_total_tokens": total})
    return bindings, checks


def prepare():
    if DATA.exists() or (ROOT/"preparation.json").exists(): raise FileExistsError("Preserve earlier preparation")
    ledger = json.loads(LEDGER.read_text()); summary = json.loads(SUMMARY.read_text())
    verify_files(ledger["inputs_sha256"])
    records, _, _ = load_snapshot(); graph, _, _ = build_graph(records)
    if hashlib.sha256(bridge_compact(graph).encode()).hexdigest() != ledger["graph_semantic_sha256"]:
        raise ValueError("Use the same complete 502-reading graph as the semantic review")
    selected = sorted([r for r in ledger["records"] if r["selected_for_mechanism"]], key=lambda r: r["parent_question_id"])
    if len(selected) != 21 or len({r["family_id"] for r in selected}) != 8:
        raise ValueError("Keep all 21 preregistered selected cases across eight sources")
    DATA.mkdir(parents=True); ROOT.mkdir(parents=True, exist_ok=True)
    write(DATA/"kb.json", graph)
    guide = schema_guide(records); write(DATA/"schema_guide.json", {"text": guide, "same_for_all_questions": True,
        "derived_fields": ["attribute", "component", "subjects", "conditions_all.dimension"]})
    executor = KoPLExecutor(DATA/"kb.json")
    states, references, oracle, audits = [], [], [], []
    for case in selected:
        pair, targets, audit = build_pair(executor, case, records, guide)
        states.extend(pair); oracle.extend(targets); audits.append(audit)
        references.append({"id": case["mechanism_id"], "parent_question_id": case["parent_question_id"],
            "family_id": case["family_id"], "primary_type": case["primary_type"], "question": pair[0]["messages"][1]["content"],
            "original_question": case["question_zh"], "program": case["reference_program"],
            "answer": case["answer_literal"], "target_record_ids": case["target_record_ids"],
            "source_record_citation": case["source_record_citation"], "value_field": "value_text",
            "mechanism_variant": True, "human_gold": False})
    validate_inventory(states)
    token_report = json.loads(Path("results/radar_domain/frozen_20261107/token_preflight.json").read_text())
    token_files = {"cache/qwen2.5-3b-tokenizer/"+n: h for n, h in token_report["tokenizer_files_sha256"].items()}
    verify_files(token_files)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("cache/qwen2.5-3b-tokenizer", local_files_only=True)
    prompt_ids, checks = token_checks(tokenizer, states, oracle)
    for name, values in (("states.jsonl", states), ("references.jsonl", references), ("oracle_replay.jsonl", oracle),
                         ("state_audits.jsonl", audits), ("token_checks.jsonl", checks)):
        write(DATA/name, values, lines=True)
    source_files = {**ledger["inputs_sha256"], str(LEDGER): sha(LEDGER), str(SUMMARY): sha(SUMMARY)}
    outputs = {n: descriptor(DATA/n) for n in ("kb.json", "schema_guide.json", "states.jsonl", "references.jsonl",
        "oracle_replay.jsonl", "state_audits.jsonl", "token_checks.jsonl")}
    code = {p: sha(p) for p in [SELF, *CORE]}
    generation_inputs = {str(DATA/n): sha(DATA/n) for n in ("kb.json", "schema_guide.json", "states.jsonl")}
    generation_inputs.update(code); generation_inputs.update(token_files)
    result = {"schema": "radar_kopl_mechanism_preparation_v1", "status": "cpu_prepared", "date": "2026-12-09",
        "questions": 21, "states": descriptor(DATA/"states.jsonl", 42), "kb": descriptor(DATA/"kb.json"),
        "references": descriptor(DATA/"references.jsonl", 21), "question_ids": [r["id"] for r in references],
        "source_families": 8, "source_readings": 502, "graph_entities": len(graph["entities"]),
        "selected_by_type": dict(Counter(r["primary_type"] for r in references)), "source_selection": summary,
        "initial_prompt_ids_sha256": prompt_ids, "max_initial_tokens": max(c["initial_tokens"] for c in checks),
        "max_oracle_context_tokens": max(c["oracle_max_context"] for c in checks),
        "max_oracle_action_tokens": max(c["oracle_max_action_tokens"] for c in checks),
        "max_oracle_total_tokens": max(c["oracle_total_tokens"] for c in checks),
        "prefix_calls": {"clean": 3, "divergent": 4}, "remaining_calls": 20,
        "remaining_generated_tokens": 2048, "context_tokens": 8192, "per_turn_generated_tokens": 192,
        "gpu_budget_seconds": 7200, "model_runs": 0, "training_runs": 0, "human_review_completed": 0,
        "reference_assisted_prefix": True, "controlled_perturbation": True, "natural_failure_claimed": False,
        "endpoint": "Exact source value plus singleton source support; scalar-only accuracy reported separately.",
        "outputs": outputs, "generation_inputs_sha256": generation_inputs,
        "inputs_sha256": {**source_files, **generation_inputs, **{d["path"]: d["sha256"] for d in outputs.values()}},
        "final_holdout_opened": False, "old_results_replaced": False}
    write(ROOT/"preparation.json", result)
    print(json.dumps({k: result[k] for k in ("status", "questions", "source_families", "selected_by_type",
        "max_initial_tokens", "max_oracle_context_tokens", "max_oracle_action_tokens", "max_oracle_total_tokens")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("command", choices=["prepare"]); p.parse_args(); prepare()
