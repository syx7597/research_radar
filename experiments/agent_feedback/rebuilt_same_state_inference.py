"""Resume rebuilt A/C adapters from bound histories without reference inputs.

The controller validates runtime, supervisor and file identity. This module
preserves the original single-state continuation loop and exposes that loop for
CPU fixtures without importing torch or loading a model.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import time

from . import rebuilt_public_runs as public
from .environment import compact, tool_schemas
from .inference import execute_response, response_tokens
from .same_state import object_sha, restore
from .same_state_inference import ARMS, validate_inventory


def prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tools=tool_schemas(), tokenize=True,
                                         return_dict=False, add_generation_prompt=True)


def validate_initial_states(executor, tokenizer, states, initial_prompt_ids_sha256):
    """Replay every complete pair and check exact prompt IDs before model load."""
    validate_inventory(states)
    expected_ids = {row["id"] for row in states}
    if set(initial_prompt_ids_sha256) != expected_ids:
        raise ValueError("Initial prompt binding must cover exactly the frozen questions")
    for row in states:
        restore(executor, row)
        conditions = initial_prompt_ids_sha256[row["id"]]
        if set(conditions) != {"clean", "divergent"}:
            raise ValueError("Initial prompt binding must cover both conditions")
        ids = prompt_ids(tokenizer, row["messages"])
        if object_sha(ids) != conditions[row["condition"]] or len(ids) >= 8192:
            raise ValueError("Initial prompt IDs or context budget differ")


def resume_rows(executor, tokenizer, generate_tokens, states, arm, *, evidence_kind="cpu_fixture"):
    """Yield continuations in frozen order, with no I/O or model dependency.

    generate_tokens(prompt_ids, max_new_tokens) returns one complete generated
    token sequence, including the unchanged prompt, as model.generate does.
    The default evidence label is deliberately restricted to CPU fixtures;
    the validated production entry explicitly supplies real_model.
    """
    if arm not in ARMS or evidence_kind not in {"cpu_fixture", "real_model"}:
        raise ValueError("Registered arm and explicit evidence identity required")
    validate_inventory(states)
    for row in states:
        episode = restore(executor, row)
        messages = deepcopy(row["messages"])
        generated, input_tokens, stop = 0, 0, None
        for _ in range(row["remaining_calls"]):
            ids = prompt_ids(tokenizer, messages)
            if len(ids) >= 8192:
                stop = "context_budget"
                break
            if generated >= 2048:
                stop = "generation_budget"
                break
            allowance = min(192, 2048 - generated, 8192 - len(ids))
            output = list(generate_tokens(list(ids), allowance))
            if (output[:len(ids)] != list(ids) or len(output) - len(ids) > allowance
                    or any(type(token) is not int or token < 0 for token in output)):
                raise ValueError("Generation callback returned an invalid bounded token sequence")
            tokens, content = response_tokens(output[len(ids):], tokenizer.eos_token_id, tokenizer.pad_token_id)
            generated += len(tokens)
            input_tokens += len(ids)
            text = tokenizer.decode(content, skip_special_tokens=False)
            observation = execute_response(episode, text)
            messages.extend([{"role": "assistant", "content": text},
                             {"role": "tool", "content": compact(observation)}])
            if episode.done:
                stop = "finished" if episode.prediction is not None else "call_budget"
                break
        continuation = episode.events[row["prefix_calls"]:]
        yield {"id": row["id"], "condition": row["condition"], "arm": arm,
               "initial_state_sha256": row["state_sha256"], "prefix_calls": row["prefix_calls"],
               "remaining_calls": row["remaining_calls"], "calls": episode.calls,
               "continuation_calls": len(continuation), "prediction": episode.prediction,
               "stop_reason": stop or "call_budget", "messages": messages, "events": episode.events,
               "invalid_calls": sum(not event["observation"]["ok"] for event in continuation),
               "input_tokens": input_tokens, "generated_tokens": generated,
               "total_tokens": input_tokens + generated, "evidence_kind": evidence_kind}


def generate(binding_path, states_path, arm, output_path):
    """Production entry; the controller must admit a real bounded GPU child."""
    control = importlib.import_module("experiments.agent_feedback.rebuilt_same_state_runs")
    binding_path, states_path, output_path = map(Path, (binding_path, states_path, output_path))
    binding = control.validate_resume_invocation(binding_path, states_path, arm, output_path)
    if binding.get("evidence_kind") != "real_model":
        raise ValueError("CPU fixture bindings cannot enter real model inference")
    runtime_path = output_path.with_suffix(".runtime.json")
    if output_path.exists() or runtime_path.exists():
        raise FileExistsError("Never overwrite or resume prediction/runtime evidence")
    states = control.load_states(binding, states_path)
    binding_hash = public.digest(binding_path)

    import torch
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import PeftModel
    from experiments.condition_consistency.executor import KoPLExecutor

    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    if binding["versions"] != versions:
        raise ValueError("Runtime differs from the frozen three-package version binding")
    set_seed(20261003)
    tokenizer = AutoTokenizer.from_pretrained(public.BASE, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    executor = KoPLExecutor(str(public.KB))
    validate_initial_states(executor, tokenizer, states, binding["initial_prompt_ids_sha256"])

    model = AutoModelForCausalLM.from_pretrained(public.BASE, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(model, binding["models"][arm]["adapter"]).eval()

    def generate_tokens(ids, allowance):
        inputs = tokenizer.pad({"input_ids": [ids]}, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=allowance, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                                    use_cache=True)
        return output[0].tolist()

    start = time.monotonic()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep a partial file after failure, so the controller cannot silently retry.
    with output_path.open("x") as handle:
        for index, row in enumerate(resume_rows(executor, tokenizer, generate_tokens, states, arm,
                                               evidence_kind="real_model")):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(json.dumps({"states_completed": index + 1, "seconds": time.monotonic() - start}), flush=True)
    if public.digest(binding_path) != binding_hash:
        raise ValueError("Execution binding changed during continuation")
    public.write_new(runtime_path, {"status": "completed", "arm": arm, "states": len(states),
        "seconds": time.monotonic() - start, "binding_sha256": binding_hash,
        "predictions_sha256": public.digest(output_path), "versions": versions,
        "token_accounting": "New assistant generation only; input counts full unpadded prefills including fixed history.",
        "training": False, "evidence_kind": "real_model"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.binding, args.states, args.arm, args.output)


if __name__ == "__main__":
    main()
