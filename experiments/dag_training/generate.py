"""Greedy CUDA continuations from question-only or replayed KoPL states.

Run from the project root with PYTHONHASHSEED=20261003. Each JSONL input
contains only id, messages and events. Scoring is a separate offline step.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from experiments.agent_feedback.environment import Episode, MAX_CALLS, compact, prompt_messages, tool_schemas
from experiments.agent_feedback.inference import execute_response, generation_groups, response_tokens
from experiments.condition_consistency.executor import KoPLExecutor

BASE = "models/qwen2.5-3b-instruct"
KB = "datasets/kqa_pro/kb.json"
SEED = 20261003
BUDGET = SimpleNamespace(max_generated=2048, max_context=8192, program=False)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def validate_states(rows, batch_size):
    if not rows or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Nonempty states and a positive batch size required")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "messages", "events"}:
            raise ValueError("Only id, messages and events are permitted")
        if type(row["id"]) not in (str, int) or row["id"] in seen:
            raise ValueError("Unique string or integer state IDs required")
        seen.add(row["id"])
        messages, events = row["messages"], row["events"]
        if (not isinstance(messages, list) or not isinstance(events, list) or len(events) >= MAX_CALLS
                or len(messages) != 2 + 2 * len(events)
                or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                       or not isinstance(m["content"], str) for m in messages)
                or messages[:2] != prompt_messages(messages[1]["content"])):
            raise ValueError(f"Invalid prompt, history or call budget for {row['id']}")


def _same(a, b):
    # JSON equality must distinguish a boolean from a handle such as 0 or 1.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def _python_wording(saved, actual):
    """Only the two archived Python 3.10/3.12 UnboundLocalError variants."""
    for variable in ("v", "v1"):
        old = f"local variable '{variable}' referenced before assignment"
        new = f"cannot access local variable '{variable}' where it is not associated with a value"
        if (saved, actual) in ((old, new), (new, old)):
            return True
    return False


def replay(executor, row):
    """Rebuild handles from assistant text. Preserve the source feedback verbatim."""
    ep, differences = Episode(executor), []
    for index, saved in enumerate(row["events"]):
        action, response = row["messages"][2 + 2 * index:4 + 2 * index]
        where = f"{row['id']} call {index + 1}"
        if (ep.done or action["role"] != "assistant" or response["role"] != "tool"
                or not isinstance(saved, dict) or not isinstance(saved.get("observation"), dict)
                or not _same(json.loads(response["content"], object_pairs_hook=_unique), saved["observation"])):
            raise ValueError(f"Malformed history or saved tool mismatch at {where}")
        obs = execute_response(ep, action["content"])
        actual = ep.events[-1]
        if _same(saved, actual):
            continue
        detail = saved["observation"].get("detail")
        if (obs["ok"] or obs["error"] != "UnboundLocalError"
                or not _python_wording(detail, obs["detail"])
                or not _same(saved, dict(actual, observation=dict(obs, detail=detail)))):
            raise ValueError(f"Replay mismatch at {where}")
        differences.append({"call": index + 1, "error": obs["error"],
                            "saved_detail": detail, "replayed_detail": obs["detail"]})
    if ep.done:
        raise ValueError(f"Cannot continue terminal history for {row['id']}")
    return ep, differences


def _begin(executor, row):
    ep, differences = replay(executor, row)
    return {"id": row["id"], "messages": deepcopy(row["messages"]), "episode": ep,
            "prefix_calls": ep.calls, "remaining_calls": MAX_CALLS - ep.calls,
            "replay_differences": differences, "stop_reason": None, "generated_tokens": 0, "input_tokens": 0}


def _advance(state, prompt, tail, limit, tokenizer):
    if not 0 < len(tail) <= limit or any(type(i) is not int or i < 0 for i in tail):
        raise ValueError("Invalid or over-budget generation")
    tokens, content = response_tokens(tail, tokenizer.eos_token_id, tokenizer.pad_token_id)
    text = tokenizer.decode(content, skip_special_tokens=False)
    state["input_tokens"] += len(prompt)
    state["generated_tokens"] += len(tokens)
    ep = state["episode"]
    observation = execute_response(ep, text)
    state["messages"].extend([{"role": "assistant", "content": text},
                              {"role": "tool", "content": compact(observation)}])
    if ep.done:
        state["stop_reason"] = "finished" if ep.prediction is not None else "call_budget"


def infer_rows(executor, tokenizer, generate_batch, rows, batch_size=8):
    """Yield complete trajectories in input order. Callback returns only token tails."""
    validate_states(rows, batch_size)
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        states = [_begin(executor, row) for row in batch]
        for _ in range(MAX_CALLS):
            active, prompts = [], []
            for state in states:
                if state["stop_reason"]:
                    continue
                ids = tokenizer.apply_chat_template(state["messages"], tools=tool_schemas(), tokenize=True,
                                                    return_dict=False, add_generation_prompt=True)
                if len(ids) >= BUDGET.max_context:
                    state["stop_reason"] = "context_budget"
                elif state["generated_tokens"] >= BUDGET.max_generated:
                    state["stop_reason"] = "generation_budget"
                else:
                    active.append(state)
                    prompts.append(ids)
            if not active:
                break
            # The original grouping applies the 192-token turn cap independently
            # of other rows' remaining context and continuation allowances.
            for limit, group in generation_groups(active, prompts, BUDGET).items():
                tails = generate_batch([ids for _, ids in group], limit)
                if len(tails) != len(group):
                    raise ValueError("Incomplete generation batch")
                for (state, ids), tail in zip(group, tails):
                    _advance(state, ids, tail, limit, tokenizer)
        for state, source in zip(states, batch):
            ep = state.pop("episode")
            suffix = ep.events[state["prefix_calls"]:]
            if not state["stop_reason"]:
                raise RuntimeError("Missing stopping condition")
            yield dict(state, events=source["events"] + suffix, prediction=ep.prediction, selected_handle=ep.selected,
                       calls=ep.calls, continuation_calls=len(suffix),
                       invalid_calls=sum(not e["observation"]["ok"] for e in suffix),
                       total_tokens=state["input_tokens"] + state["generated_tokens"])


def _cuda_model(adapter):
    # Resolve installed HF modules before the project's same-named datasets package.
    root = Path(__file__).resolve().parents[2]
    original = sys.path[:]
    try:
        sys.path[:] = [p for p in original if Path(p or ".").resolve() != root]
        import torch
        import transformers
        import peft
    finally:
        sys.path[:] = original
    transformers.set_seed(SEED)
    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = peft.PeftModel.from_pretrained(model, str(adapter), local_files_only=True).eval()

    def generate_batch(prompts, limit):
        inputs = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to("cuda")
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        if not torch.equal(output[:, :width], inputs["input_ids"]):
            raise ValueError("Generated prompt was changed")
        return output[:, width:].tolist()

    versions = {lib.__name__: lib.__version__ for lib in (torch, transformers, peft)}
    return tokenizer, generate_batch, versions


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(args):
    output = args.output
    runtime = output.with_suffix(".runtime.json")
    if output.exists() or runtime.exists():
        raise FileExistsError("Preserve existing predictions and runtime")
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise ValueError(f"Use PYTHONHASHSEED={SEED} for KoPL execution")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    states_sha = _sha(args.states)
    with args.states.open(encoding="utf-8") as handle:
        rows = [json.loads(line, object_pairs_hook=_unique) for line in handle]
    validate_states(rows, args.batch_size)
    executor = KoPLExecutor(KB)
    # Check all rows before allocating the GPU. Rebuild a batch at a time later
    # to avoid retaining large FindAll results for the whole inventory.
    for row in rows:
        replay(executor, row)
    adapter_sha = _sha(args.adapter / "adapter_model.safetensors")
    tokenizer, generate_batch, versions = _cuda_model(args.adapter)
    output.parent.mkdir(parents=True, exist_ok=True)
    start, totals = time.monotonic(), Counter()
    with output.open("x", encoding="utf-8") as handle:
        for row in infer_rows(executor, tokenizer, generate_batch, rows, args.batch_size):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            for key in ("calls", "continuation_calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens"):
                totals[key] += row[key]
            totals["replay_differences"] += len(row["replay_differences"])
            totals["rows"] += 1
            if totals["rows"] % args.batch_size == 0 or totals["rows"] == len(rows):
                handle.flush()
                print(json.dumps({"completed": totals["rows"], "seconds": time.monotonic() - start}), flush=True)
    if states_sha != _sha(args.states) or adapter_sha != _sha(args.adapter / "adapter_model.safetensors"):
        raise ValueError("States or adapter changed during generation")
    report = {"status": "completed", "seconds": time.monotonic() - start, "totals": dict(totals),
              "model": BASE, "kb": KB, "adapter": str(args.adapter), "versions": versions,
              "states_sha256": states_sha, "adapter_sha256": adapter_sha, "predictions_sha256": _sha(output),
              "worker_sha256": _sha(__file__), "seed": SEED, "do_sample": False, "batch_size": args.batch_size,
              "max_calls": MAX_CALLS, "per_turn": 192, "max_generated": BUDGET.max_generated,
              "max_context": BUDGET.max_context, "evidence_kind": "real_model",
              "token_accounting": "Unpadded full prefills on new turns. Generation includes EOS and excludes padding."}
    with runtime.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
