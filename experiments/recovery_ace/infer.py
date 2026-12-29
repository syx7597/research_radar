"""Offline one-GPU A/C/E worker. The supervisor owns GPU time and the job ledger.

collect: question-only I trajectories or complete A/C/E question answering.
resume: frozen clean/divergent pairs, with [start, stop) indexing state rows.
The original controller pins A/C and the original pool. This separate worker
keeps the same execution, decoding and accounting without renaming E as A/C.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

from experiments.agent_feedback import inference, rebuilt_public_runs as public
from experiments.agent_feedback.environment import Episode, MAX_CALLS, compact, prompt_messages
from experiments.agent_feedback.rebuilt_same_state_inference import prompt_ids, validate_initial_states
from experiments.agent_feedback.same_state import object_sha, restore
from experiments.agent_feedback.same_state_inference import validate_inventory
from experiments.condition_consistency.executor import KoPLExecutor
from experiments.condition_consistency.prepare_data import EXPECTED_SHA256

ARMS = tuple(f"{arm}_{seed}" for arm in "ACE" for seed in public.SEEDS)
CONFIG = SimpleNamespace(**public.INFERENCE)
BASE_MANIFEST = public.REBUILD / "plan.json"
BASE_MANIFEST_SHA = "c453f4185fe5f48b43494e8c579ffb411dac87ceb774ff9f852e2cb2757b6bfe"
CONFIG_SHA = "f6fbd1800d82b35e27be7658c99723218fdb63fa3481e45da6b86c65868b3807"
REBUILT = {
    "I": "6803d9629a6e2fcd8f8421ff63bfef3c8b9ac1eba27ebda50bf33a16e3fcc591",
    "A_20261003": "74eb66331929a9d05f2de13f8f0ac5cbfd7ab446446bd4f6daac04193a96468d",
    "A_20261004": "f75073ada22c9d450af5a048c1ea81980f8409c66c4ac2e86f59ec20a81ae4e4",
    "C_20261003": "c1d349c81f4faaab7f37e2962bf7b0be20e7042c8eaf9c2d2ff5d56f19584531",
    "C_20261004": "5e58656e91e7529481f428ff101f114f957b42b2f70e8ab72f2ae4a59c04961a",
}


def _guard_file(path):
    path = Path(path)
    if (any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file()
            or path.stat().st_nlink != 1 or ".." in path.parts
            or re.search(r"(^|[._/-])(gold|answers?|references?|targets?|labels?)([._/-]|$)", str(path), re.I)):
        raise ValueError("Expected a regular input with no gold, aliases or hidden targets")
    return path


def _read_bound(path, expected=None):
    data = _guard_file(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Input differs from its registered SHA-256")
    return data, digest


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys in input")
    return result


def _validate_rows(rows, mode, arm, start, stop):
    if mode not in ("collect", "resume") or not (arm in ARMS or (mode == "collect" and arm == "I")):
        raise ValueError("Choose the registered arm for this mode")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(rows):
        raise ValueError("Nonempty [start, stop) row range required")
    if mode == "collect":
        inference.validate_questions(rows)
        return
    validate_inventory(rows)
    for row in rows:
        k = row["prefix_calls"]
        if (type(k) is not int or k < 1 or k != len(row["events"])
                or type(row["remaining_calls"]) is not int or row["remaining_calls"] <= 0
                or row["remaining_calls"] != MAX_CALLS - k - int(row["condition"] == "clean")
                or type(row["remaining_generated_tokens"]) is not int
                or row["remaining_generated_tokens"] != CONFIG.max_generated
                or any(set(m) != {"role", "content"} or not isinstance(m["content"], str)
                       for m in row["messages"])):
            raise ValueError("Unexpected state history, labels or remaining budget")


def load_input(args):
    kind = "states" if args.mode == "resume" else "questions"
    if not re.search(r"(?:^|[._-])" + kind + r"\.jsonl$", args.input.name):
        raise ValueError(f"Only a {kind}.jsonl input is allowed")
    raw, sha = _read_bound(args.input, args.input_sha256)
    rows = [json.loads(line, object_pairs_hook=_unique) for line in raw.decode("utf-8").splitlines()]
    if args.stop is None:
        args.stop = len(rows)
    _validate_rows(rows, args.mode, args.arm, args.start, args.stop)
    return rows, sha


def _check_arm(arm, actual, expected=None):
    if arm in REBUILT:
        if actual != REBUILT[arm]:
            raise ValueError("Rebuilt checkpoint identity does not match arm")
    elif arm not in ARMS or actual in REBUILT.values():
        raise ValueError("E requires a separate training result")
    if expected is not None and actual != expected:
        raise ValueError("Adapter hash differs from its frozen identity")


def _check_e_training(adapter, arm, adapter_sha):
    """Verify E's own training completion marker, including its actual seed."""
    path = adapter.parent / "complete.json"
    raw, digest = _read_bound(path)
    run = json.loads(raw, object_pairs_hook=_unique)
    if (run.get("status") != "completed" or run.get("arm") != "E"
            or run.get("seed") != int(arm.split("_")[1]) or adapter.name != "model"
            or run.get("files_sha256", {}).get("model/adapter_model.safetensors") != adapter_sha
            or run.get("files_sha256", {}).get("model/adapter_config.json") != CONFIG_SHA):
        raise ValueError("E checkpoint and training completion record must match arm and seed")
    return {str(path): digest}


def verify_assets(args):
    raw, _ = _read_bound(BASE_MANIFEST, BASE_MANIFEST_SHA)
    files = {Path(p).name: h for p, h in json.loads(raw)["inputs_sha256"].items()
             if Path(p).parent == public.BASE}
    if len(files) != 9:
        raise ValueError("Incomplete base identity")
    hashes = {}
    for name, expected in files.items():
        path = _guard_file(args.model / name)
        if public.digest(path) != expected:
            raise ValueError(f"Pinned base file changed: {name}")
        hashes[str(path)] = expected
    if any((args.model / name).exists() for name in ("chat_template.jinja", "adapter_config.json",
                                                    "model.safetensors", "added_tokens.json")):
        raise ValueError("Unregistered base-model override")
    for path, expected in ((args.kb, EXPECTED_SHA256["kb.json"]),
                           (args.adapter / "adapter_config.json", CONFIG_SHA)):
        if public.digest(_guard_file(path)) != expected:
            raise ValueError("KB or LoRA configuration does not match the protocol")
        hashes[str(path)] = expected
    adapter = _guard_file(args.adapter / "adapter_model.safetensors")
    hashes[str(adapter)] = public.digest(adapter)
    _check_arm(args.arm, hashes[str(adapter)], args.adapter_sha256)
    if args.arm.startswith("E_"):
        hashes.update(_check_e_training(args.adapter, args.arm, hashes[str(adapter)]))
    return hashes


def _begin(executor, row, mode):
    if mode == "resume":
        episode = restore(executor, row)
        messages = deepcopy(row["messages"])
    else:
        episode = Episode(executor)
        messages = prompt_messages(row["question"])
    return {"id": row["id"], "messages": messages, "episode": episode, "stop_reason": None,
            "generated_tokens": 0, "input_tokens": 0}


def _finish(state, source, mode, arm, evidence_kind):
    ep = state.pop("episode")
    prefix = source["prefix_calls"] if mode == "resume" else 0
    state.update(arm=arm, evidence_kind=evidence_kind, events=ep.events, prediction=ep.prediction,
                 calls=ep.calls, invalid_calls=sum(not e["observation"]["ok"] for e in ep.events[prefix:]),
                 total_tokens=state["input_tokens"] + state["generated_tokens"])
    if mode == "collect":
        state["selected_handle"] = ep.selected
    else:
        state.update(condition=source["condition"], initial_state_sha256=source["state_sha256"],
                     prefix_calls=prefix, remaining_calls=source["remaining_calls"],
                     continuation_calls=ep.calls-prefix)
    if not state["stop_reason"]:
        raise RuntimeError("Execution ended before an explicit stopping condition")
    return state


def infer_rows(executor, tokenizer, generate_batch, rows, *, mode, arm, start=0, stop=None,
               evidence_kind="cpu_fixture"):
    """Run an absolute slice. The callback returns token tails, including EOS/padding.

    For full questions, retain the original batch-of-eight active-row grouping.
    For resumed states use one row per batch, fresh generated-token counters and
    only the remaining call budget. No prefill or loss masking truncates history.
    """
    if evidence_kind not in ("cpu_fixture", "real_model"):
        raise ValueError("Unknown evidence identity")
    stop = len(rows) if stop is None else stop
    _validate_rows(rows, mode, arm, start, stop)
    size = CONFIG.batch_size if mode == "collect" else 1
    for offset in range(start, stop, size):
        batch = rows[offset:min(stop, offset+size)]
        states = [_begin(executor, row, mode) for row in batch]
        for _ in range(MAX_CALLS):
            active, prompts = [], []
            for state in states:
                if state["stop_reason"]:
                    continue
                ids = prompt_ids(tokenizer, state["messages"])
                if len(ids) >= CONFIG.max_context:
                    state["stop_reason"] = "context_budget"
                elif state["generated_tokens"] >= CONFIG.max_generated:
                    state["stop_reason"] = "generation_budget"
                else:
                    active.append(state)
                    prompts.append(ids)
            if not active:
                break
            for limit, group in inference.generation_groups(active, prompts, CONFIG).items():
                tails = generate_batch([list(ids) for _, ids in group], limit)
                if len(tails) != len(group):
                    raise ValueError("Incomplete decoded batch")
                for (state, ids), tail in zip(group, tails):
                    if not 0 < len(tail) <= limit or any(type(i) is not int or i < 0 for i in tail):
                        raise ValueError("Generated tokens outside frozen budget")
                    tokens, content = inference.response_tokens(tail, tokenizer.eos_token_id, tokenizer.pad_token_id)
                    text = tokenizer.decode(content, skip_special_tokens=False)
                    state["input_tokens"] += len(ids)
                    state["generated_tokens"] += len(tokens)
                    ep = state["episode"]
                    obs = inference.execute_response(ep, text)
                    state["messages"].extend([{"role": "assistant", "content": text},
                                              {"role": "tool", "content": compact(obs)}])
                    if ep.done:
                        state["stop_reason"] = "finished" if ep.prediction is not None else "call_budget"
        for state, row in zip(states, batch):
            yield _finish(state, row, mode, arm, evidence_kind)


def _check_output(output):
    if output.suffix != ".jsonl" or ".." in output.parts or any(p.is_symlink() for p in output.parents):
        raise ValueError("Use a new regular .jsonl output location")
    runtime = output.with_suffix(".runtime.json")
    if any(p.exists() or p.is_symlink() for p in (output, runtime)):
        raise FileExistsError("Preserve existing predictions and runtime, including partial runs")
    return runtime


def _preflight(args, rows, executor, tokenizer):
    if args.mode == "collect":
        if args.cohort is not None:
            raise ValueError("Collection must not read a cohort")
        return {}
    if args.cohort is not None:
        if args.cohort.suffix != ".json":
            raise ValueError("Expected a cohort JSON manifest")
        raw, sha = _read_bound(args.cohort)
        prompts = json.loads(raw, object_pairs_hook=_unique)["initial_prompt_ids_sha256"]
        metadata = {"cohort_sha256": sha}
    else:
        prompts, metadata = {}, {}
        for row in rows:
            prompts.setdefault(row["id"], {})[row["condition"]] = object_sha(prompt_ids(tokenizer, row["messages"]))
    validate_initial_states(executor, tokenizer, rows, prompts)
    metadata["initial_prompt_inventory_sha256"] = object_sha(prompts)
    return metadata


def run(args):
    runtime = _check_output(args.output)
    rows, input_sha = load_input(args)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu not in ("0", "1", "2", "3"):
        raise ValueError("One dedicated CUDA_VISIBLE_DEVICES index is required")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Resolves the installed HF datasets before the same-named local directory.
    environment = public.runtime_identity()
    hashes = verify_assets(args)
    public.idle_gpu(int(gpu))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import PeftModel

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One visible BF16-capable GPU is required")
    set_seed(CONFIG.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    executor = KoPLExecutor(str(args.kb))
    metadata = _preflight(args, rows, executor, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(str(args.model), local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True).eval()

    def generate_batch(prompts, limit):
        inputs = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to("cuda")
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        if not torch.equal(output[:, :width], inputs["input_ids"]):
            raise ValueError("Generated prompt was changed")
        return output[:, width:].tolist()

    begin = time.monotonic()
    total = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        for row in infer_rows(executor, tokenizer, generate_batch, rows, mode=args.mode, arm=args.arm,
                              start=args.start, stop=args.stop, evidence_kind="real_model"):
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            for key in ("calls", "input_tokens", "generated_tokens", "total_tokens", "invalid_calls"):
                total[key] += row[key]
            if args.mode == "resume":
                total["continuation_calls"] += row["continuation_calls"]
            total["rows"] += 1
            if total["rows"] % 8 == 0:
                print(json.dumps({"rows": total["rows"], "seconds": time.monotonic()-begin}), flush=True)
    if total["rows"] != args.stop - args.start:
        raise ValueError("Prediction coverage changed")
    _read_bound(args.input, input_sha)
    if args.cohort:
        _read_bound(args.cohort, metadata["cohort_sha256"])
    if verify_assets(args) != hashes:
        raise ValueError("Model or execution assets changed")
    public.write_new(runtime, {
        "schema": "ace_inference_v1", "status": "completed", "evidence_kind": "real_model",
        "arm": args.arm, "mode": args.mode, "start": args.start, "stop": args.stop,
        "source_rows": len(rows), "selected_rows": total["rows"], "totals": dict(total),
        "seconds": time.monotonic()-begin, "versions": environment["versions"], "gpu": int(gpu),
        "batch_size": CONFIG.batch_size if args.mode == "collect" else 1,
        "max_context": CONFIG.max_context, "max_generated": CONFIG.max_generated,
        "max_calls": MAX_CALLS, "per_turn": 192, "seed": CONFIG.seed, "do_sample": False,
        "input_sha256": input_sha, "predictions_sha256": public.digest(args.output),
        "adapter_sha256": hashes[str(args.adapter / "adapter_model.safetensors")],
        "assets_sha256": hashes, "worker_sha256": public.digest(__file__), **metadata,
        "training": False, "gold_opened": False,
        "token_accounting": "Full unpadded prefills on every new call. EOS included, batch padding excluded.",
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("collect", "resume"), required=True)
    parser.add_argument("--arm", choices=("I", *ARMS), required=True)
    for name in ("input", "output", "model", "adapter", "kb"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, help="exclusive absolute row index; defaults to full inventory")
    parser.add_argument("--input-sha256")
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--cohort", type=Path, help="optional frozen same_state_cohort JSON prompt hashes")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
