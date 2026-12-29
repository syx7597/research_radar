"""Build and train E (duplicate-prefix control), leaving the historical A/C files intact.

Run from the research root. Build requires the tokenizer, the read-only KoPL
engine, and the original C material only. Train is one worker inside the
project's GPU supervisor. Its only input checkpoint is the reconstructed I.
"""
from __future__ import annotations

import argparse
import collections
from copy import deepcopy
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REBUILD = Path("results/agent_feedback/rebuild_20261130_v2")
MODEL = Path("models/qwen2.5-3b-instruct")
ADAPTER = REBUILD / "I/model"
C = Path("data/agent_feedback/continuation/C.jsonl")
PAIRS = Path("data/agent_feedback/recovery.recovery.jsonl")
KB = Path("datasets/kqa_pro/kb.json")
ORIGINAL = Path("results/agent_feedback/continuation_data.json")
PLAN = REBUILD / "plan.json"
SFT = Path("experiments/agent_feedback/train_sft.py")
COMPAT = Path("scripts/model_rebuild_compat_20261130/train_entry.py")
SEEDS = (20261003, 20261004)
TOKEN_LIBS = {"transformers": "5.18.0", "tokenizers": "0.23.2"}
TRAIN_LIBS = {**TOKEN_LIBS, "torch": "2.6.0+cu124", "peft": "0.21.2",
              "accelerate": "1.15.0", "trl": "1.14.1", "datasets": "5.2.0"}
# Independent byte-level prediction from C's chat-message boundaries. Only
# the duplicate observation's handle digits change in the copied block.
E_SHA256 = "b26964bbba361c41813f267fa544968e42a507b821c90870c543bdfb4eeae2e2"
CHECKS = {
    str(PAIRS): "291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88",
    str(C): "58b7360b5c3f58db6c669075a5541888d011556a496ede2171aa4d24978fb48d",
    str(KB): "04da7408320c5cb7023c44372cce32846d56d369d8865d2e61a18c3956661a7c",
    str(ORIGINAL): "0791fd6bcf9e7e59b87161ad226e198ca28740a6c4e66c5e9ea2cf47cab67487",
    str(PLAN): "c453f4185fe5f48b43494e8c579ffb411dac87ceb774ff9f852e2cb2757b6bfe",
    str(REBUILD/"I/artifact_manifest.json"): "0cfa03e798d43408fbd29918ce4b8e0135a6c4d270b3ca3aedaf1bf9f76447e4",
    "experiments/agent_feedback/continuation_data.py": "f33c662be4259aa728bf98ff739593c479fb101a92514cd4d4ce82643c51863d",
    "experiments/agent_feedback/inference.py": "c16a656cb971b38c3edd723b970662b198b5805b697fa13fd05def1319fffa28",
    "experiments/condition_consistency/executor.py": "63601ff84e5f3ffdf93e6810f95d38934ffa6cc5923a0b5a92a1775ecdc2f8fc",
    "external/kqa_pro_baselines/Program/executor_rule.py": "eca7bfdd6c4a8648de186e4922e0e4be09c9f64bb8aa1b066e5d542336e54dc6",
    "external/kqa_pro_baselines/utils/value_class.py": "83dcc227b5028dcc8835b68cc88ebc23d8a47c2c5b0259a5ce4adfd3451631a6",
}
COUNTS = {"insertions": 414, "repeat_equals_real_action": 1, "repeat_equals_next_action": 1,
          "repeat_occurs_in_suffix": 9, "e_replays_ok": 414, "rejections_unmodified": 4,
          "changed_paired_records": 3246, "paired_suffix": 3286, "ordinary": 2486}
SPEC = {"path": "E.jsonl", "sha256": E_SHA256, "records": 5772, "input_tokens": 9674986,
        "max_input_length": 3456, "supervised_tokens": 788534, "masked_by_budget": 321,
        "ordinary_supervised_tokens": 394267, "paired_suffix_supervised_tokens": 394267}
META = ("id", "source_id", "kind", "pool_cycle", "supervised_token_cap")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(hashes):
    for name, expected in hashes.items():
        require(digest(name) == expected, f"Frozen input mismatch: {name}")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def json_at(path):
    return json.loads(read(path))


def save(path, record):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def new_dir(path):
    # The local working copy has links to original data and model archives.
    require(path.resolve().is_relative_to(ROOT) and path.absolute() == path.resolve(),
            "Use a fresh, non-symlink directory under the project")
    path.mkdir(mode=0o700, parents=True, exist_ok=False)


def versions(expected):
    for name, wanted in expected.items():
        require(md.version(name) == wanted, f"Expected {name}=={wanted}")


def inputs():
    checked(CHECKS)
    plan = json_at(PLAN)
    additional = {p: v for p, v in plan["inputs_sha256"].items()
                  if p.startswith("experiments/agent_feedback/") or
                  p in {str(MODEL / name) for name in ("tokenizer.json", "tokenizer_config.json")}}
    additional[str(COMPAT)] = plan["implementation_sha256"][str(COMPAT)]
    checked(additional)
    require(str(SFT) in additional and len(additional) >= 6, "Missing training dependencies")
    require(not (MODEL / "chat_template.jinja").exists(), "Unexpected external chat template")
    return {**CHECKS, **additional, "experiments/recovery_ace/training.py": digest(__file__)}


def model_hashes():
    base = {k: h for k, h in json_at(PLAN)["inputs_sha256"].items() if k.startswith(str(MODEL)+"/")}
    files = json_at(REBUILD / "I/artifact_manifest.json")["files"]
    adapter = {str(REBUILD / "I" / f["path"]): f["sha256"] for f in files
               if f["path"] in {"model/adapter_config.json", "model/adapter_model.safetensors"}}
    require(len(base) == 9 and len(adapter) == 2, "Incomplete checkpoint pin")
    return {**base, **adapter}


def duplicate(c, executor, counts):
    """One intervention in the masked context. All suffix events stay fixed."""
    from experiments.agent_feedback.environment import Episode, compact
    from experiments.agent_feedback.inference import execute_response
    k = c["selection"]["shared_prefix_calls"]
    start = 2 + 2*k
    events = c["events"]
    require(k >= 1 and k+1 < len(events) and not any(c["supervise"][:start+2]), "Prefix/mask")
    require(events[k]["observation"]["ok"] is c["selection"]["divergence_executable"],
            "Unexpected divergence status")
    if not events[k]["observation"]["ok"]:
        # Preserve the four historical error strings byte for byte across Python versions.
        counts["rejections_unmodified"] += 1
        return c
    counts["insertions"] += 1
    e = deepcopy(c)
    e["messages"][start] = deepcopy(c["messages"][start-2])
    ep = Episode(executor)
    for i, original in enumerate(events):
        obs = execute_response(ep, e["messages"][2+2*i]["content"])
        require(obs["ok"], "Replay failed")
        if i == k:
            previous = events[k-1]
            require(previous["tool"] == "step" and previous["observation"]["handle"] == k-1,
                    "Previous successful step missing")
            require(ep.events[i]["arguments"] == previous["arguments"] and
                    obs == {**previous["observation"], "handle": k}, "Duplicate mismatch")
            e["messages"][start+1]["content"] = compact(obs)
            counts["repeat_equals_real_action"] += int(original["arguments"] == previous["arguments"])
            counts["repeat_equals_next_action"] += int(events[k+1]["arguments"] == previous["arguments"])
            counts["repeat_occurs_in_suffix"] += int(any(x["arguments"] == previous["arguments"]
                                                         for x in events[k+1:]))
        else:
            require(ep.events[i] == original, "A non-intervened action or observation changed")
    require(ep.done and ep.prediction == c["prediction"] and c["correct"], "Final answer mismatch")
    require(c["messages"][start+2:] == e["messages"][start+2:], "Suffix changed")
    counts["e_replays_ok"] += 1
    e["events"] = ep.events
    return e


def targets(row):
    return [v for v in row["labels"] if v != -100]


def encode(executor, tokenizer, counts):
    from experiments.agent_feedback.training_data import tokenize_trajectory
    enc, deltas = {}, []
    with PAIRS.open(encoding="utf-8") as f:
        for c in map(json.loads, f):
            q = c["id"]
            require(q not in enc, "Repeated pair")
            e = duplicate(c, executor, counts)
            ct, et = tokenize_trajectory(tokenizer, c), tokenize_trajectory(tokenizer, e)
            require(targets(ct) == targets(et), "Uncapped target sequence changed")
            if c["messages"] != e["messages"]:
                deltas.append(len(et["input_ids"])-len(ct["input_ids"]))
            enc[q] = ct, et
    require(len(enc) == 418 and len(deltas) == 413, "Unexpected pair population")
    return enc, [min(deltas), statistics.median(deltas), max(deltas)]


def match(c, e):
    require(all(e[k] == c[k] for k in META), "Changed schedule or supervision cap")
    require(e["kind"] in ("ordinary", "paired_suffix"), "Unrecognized record type")
    require(e["kind"] != "ordinary" or c == e, "Ordinary example changed")
    require(len(e["input_ids"]) == len(e["labels"]) <= 8192, "Invalid context length")
    require(targets(c) == targets(e) and len(targets(e)) == e["supervised_tokens"] ==
            e["supervised_token_cap"], "Target mismatch")


def materialize(path, enc, counts):
    from experiments.agent_feedback.continuation_data import cap_supervision
    seen, before, length, longest, masked = set(), 0, 0, 0, 0
    target = collections.Counter()
    with C.open("rb") as inp, path.open("xb") as out:
        for ix, line in enumerate(inp):
            c = json.loads(line)
            require(c["id"] == f"continuation:{ix:07d}", "Schedule order")
            kind, q, cap = c["kind"], c["source_id"], c["supervised_token_cap"]
            e = c
            if kind == "paired_suffix":
                seen.add(q)
                ct, et = enc[q]
                require(all(c[k] == v for k, v in cap_supervision(ct, cap).items()), "Frozen C mismatch")
                e = {**c, **cap_supervision(et, cap)}
                counts["changed_paired_records"] += int(c["input_ids"] != e["input_ids"])
            match(c, e)
            counts[kind] += 1
            target[kind] += cap
            before += len(c["input_ids"])
            length += len(e["input_ids"])
            longest = max(longest, len(e["input_ids"]))
            masked += e["masked_by_budget"]
            out.write(line if c == e else (json.dumps(e, ensure_ascii=False, separators=(",", ":"))+"\n").encode())
    require(seen == set(enc) and before == 9520876 and dict(counts) == COUNTS, "Coverage mismatch")
    actual = dict(path=path.name, sha256=digest(path), records=ix+1, input_tokens=length,
                  max_input_length=longest, masked_by_budget=masked, supervised_tokens=sum(target.values()),
                  ordinary_supervised_tokens=target["ordinary"], paired_suffix_supervised_tokens=target["paired_suffix"])
    require(actual == SPEC, f"Expected frozen E data identity, got {actual}")


def manifest(sources):
    return {"schema": "ace_duplicate_prefix_control_v1", "arm": "E", "status": "ready",
            "intervention": "Replace accepted divergence with a repeat of the last shared step. "
                            "Keep 4 rejected divergences unchanged. Preserve C suffix and labels.",
            "counts": COUNTS, "distinct_pairs": 418, "changed_pairs": 413, "unchanged_pairs": 5,
            "changed_pair_token_delta_min_median_max": [-172, 50, 235], "input_tokens_C": 9520876,
            "unchanged_ordinary_records": 2486, "paired_records_identical_to_C": 40,
            "max_context": 8192, "supervised_token_sequences_identical": True,
            "replayed_accepted_only": True, "rejected_error_text_preserved": True,
            "input_tokens_matched": False, "tokenizer": json_at(ORIGINAL)["tokenizer"],
            "tokenizer_versions": TOKEN_LIBS, "seeds": list(SEEDS), "E": SPEC,
            "inputs_sha256": sources, "training_model_pins_sha256": model_hashes()}


def build(out):
    from experiments.condition_consistency.executor import KoPLExecutor
    require(os.getenv("PYTHONHASHSEED") == "20261003", "Use PYTHONHASHSEED=20261003")
    require(not out.exists(), "Output directory already exists")
    sources = inputs()
    versions(TOKEN_LIBS)
    with tempfile.TemporaryDirectory() as hf:
        os.environ["HF_HOME"] = hf
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        counts = collections.Counter()
        enc, delta = encode(KoPLExecutor(KB), tk, counts)
    data = manifest(sources)
    require(delta == data["changed_pair_token_delta_min_median_max"], "Length changes differ")
    new_dir(out)
    materialize(out / SPEC["path"], enc, counts)
    save(out / "manifest.json", data)  # sole completion marker
    print(json.dumps({"status": "E_ready", "dir": str(out), "E": SPEC, "counts": counts}))


def validate_data(directory, sources):
    m = directory / "manifest.json"
    require(json_at(m) == manifest(sources), "E manifest is incomplete or stale")
    checked({directory / SPEC["path"]: E_SHA256})
    return digest(m)


def train_args(directory, seed, output):
    require(seed in SEEDS, "Unregistered seed")
    return ["ace-E", "--model", str(MODEL), "--data", str(directory / SPEC["path"]),
            "--adapter", str(ADAPTER), "--pretokenized", "--output", str(output),
            "--continuation-manifest", str(directory / "manifest.json"),
            "--epochs", "1.0", "--batch-size", "2", "--accumulation", "8",
            "--max-length", "8192", "--learning-rate", "0.0001", "--seed", str(seed)]


def validate_e(args, examples, tokenizer_identity, transformers_version):
    """E-specific contract for the isolated frozen trainer instance."""
    directory = Path(args.data).parent
    require(Path(args.data).name == SPEC["path"] and args.adapter == str(ADAPTER) and
            args.model == str(MODEL) and Path(args.continuation_manifest) == directory / "manifest.json"
            and args.seed in SEEDS and args.max_length == 8192 and args.epochs == 1 and
            args.batch_size == 2 and args.accumulation == 8 and args.learning_rate == 1e-4 and
            args.pretokenized and not args.program and not args.tokenize_only, "Wrong training setup")
    pin = validate_data(directory, inputs())
    expected = json_at(ORIGINAL)["tokenizer"]
    files = {k: v for k, v in tokenizer_identity.items() if k in expected["files_sha256"]}
    require(files == expected["files_sha256"] and transformers_version == expected["transformers"]
            and not (set(tokenizer_identity) - set(files) - {"merges.txt", "vocab.json"}), "Tokenizer mismatch")
    require(len(examples) == SPEC["records"], "Wrong E record count")
    with C.open("rb") as f:
        for c, e in zip(map(json.loads, f), examples, strict=True):
            match(c, e)
    pins = model_hashes()
    return {"arm": "E", "manifest_sha256": pin, "artifact_sha256": E_SHA256,
            "expected_supervised_tokens": SPEC["supervised_tokens"],
            "adapter_config_sha256": pins[str(ADAPTER / "adapter_config.json")],
            "adapter_weights_sha256": pins[str(ADAPTER / "adapter_model.safetensors")],
            "tokenizer_files_sha256": files}


def run_frozen(argv):
    """Reuse the unedited SFT implementation with E's validator in a private module."""
    from scripts.model_rebuild_compat_20261130.train_entry import bind_installed_datasets
    bind_installed_datasets()
    import torch
    require(torch.cuda.device_count() == 1, "One assigned GPU required")
    spec = importlib.util.spec_from_file_location("experiments.agent_feedback._ace_e_sft", SFT)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.validate_continuation_manifest = validate_e
    old = sys.argv
    try:
        sys.argv = argv
        worker.main()
    finally:
        sys.argv = old


def complete(output, seed, manifest_hash):
    im = json_at(output / "input_manifest.json")
    r = json_at(output / "run_result.json")
    require(im["continuation"]["arm"] == "E" and im["continuation"]["manifest_sha256"] == manifest_hash
            and im["token_cache_sha256"] == r["data_sha256"] == E_SHA256
            and r["status"] == "completed" and r["seed"] == seed and r["gpu_count"] == 1
            and r["actual_input_tokens"] == SPEC["input_tokens"]
            and r["actual_supervised_tokens"] == SPEC["supervised_tokens"]
            and r["microbatches"] == 2886 and r["metrics"]["epoch"] == 1
            and math.isfinite(r["metrics"]["train_loss"]) and r["script_sha256"] == digest(SFT),
            "Training output mismatch")
    artifacts = {str(p.relative_to(output)): digest(p) for p in
                 [output/"input_manifest.json", output/"run_result.json", *(output/"model").glob("*")] if p.is_file()}
    require("model/adapter_config.json" in artifacts and
            artifacts["model/adapter_model.safetensors"] != im["continuation"]["adapter_weights_sha256"],
            "Unchanged or incomplete adapter")
    save(output/"complete.json", {"status": "completed", "arm": "E", "seed": seed,
         "manifest_sha256": manifest_hash, "files_sha256": artifacts, "entry_sha256": digest(__file__)})


def train(directory, seed, output):
    argv = train_args(directory, seed, output)
    require(not output.exists(), "Refuse to reuse an output directory")
    require(os.environ.get("WORLD_SIZE", "1") == "1", "Use one training worker")
    pin = validate_data(directory, inputs())
    checked(model_hashes())
    versions(TRAIN_LIBS)
    new_dir(output)
    run_frozen(argv)
    complete(output, seed, pin)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = cli.add_subparsers(required=True, dest="command")
    subs.add_parser("build", allow_abbrev=False).add_argument("--out", type=Path, required=True)
    tr = subs.add_parser("train", allow_abbrev=False)
    tr.add_argument("--data-dir", type=Path, required=True)
    tr.add_argument("--seed", type=int, choices=SEEDS, required=True)
    tr.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require(Path.cwd() == ROOT, "Run from the project root")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if os.environ.get("PYTHONHASHSEED") != "20261003":
        os.environ["PYTHONHASHSEED"] = "20261003"
        os.execv(sys.executable, [sys.executable, "-B", "-m", "experiments.recovery_ace.training", *sys.argv[1:]])
    if args.command == "build":
        build(args.out)
    else:
        train(args.data_dir, args.seed, args.output)


if __name__ == "__main__":
    main()
