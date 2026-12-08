"""Descriptive error and target-format audit after complete 108-question scoring."""
from collections import Counter
import json
from pathlib import Path

from experiments.radar_domain.table_runtime import sha, verify_files
from experiments.radar_domain.catalog_visibility_20261205 import catalog_directory, directory_prompt

ROOT = Path("results/radar_domain/discovery_tail_20261208_v1")
DATA = Path("data/radar_domain_recovery_v2/discovery_tail_20261208_v1")
BASE = Path("data/radar_domain_recovery_v2/restart_20261201_v1/catalog_dev_20261205_v1")


def category(event):
    obs = event["observation"]; detail = obs.get("detail", "")
    if detail == "Scan accepts source semantics, not record-ID or answer selection": return "scan_unsupported_keys"
    if event["tool"] == "invalid": return "outer_tool_call_parse"
    if event["tool"] == "finish": return "invalid_finish"
    if obs.get("error") == "JSONDecodeError": return "inner_config_json"
    if detail == "step requires one JSON-config string and existing handles" or "table dependencies" in detail or detail == "Scan has no dependencies":
        return "dependency_or_call_structure_requirement"
    return "other_parameters_fields_operations"


def has_source_id(event):
    try:
        return "source_id" in json.loads(event["arguments"]["inputs"][0])
    except (ValueError, TypeError, KeyError, IndexError):
        return False


def summarize(rows):
    counts, first, repeated_q, repeated_extra, bad_source = Counter(), Counter(), 0, 0, 0
    for row in rows:
        seen = Counter()
        for i, event in enumerate(row["events"]):
            if event["observation"]["ok"]: continue
            group = category(event); counts[group] += 1
            if group == "scan_unsupported_keys" and has_source_id(event):
                bad_source += 1
                if i == 0: first["synthetic" if row["id"].startswith("SYN-") else "real_development"] += 1
            seen[json.dumps([event["tool"], event["arguments"], event["observation"]], sort_keys=True)] += 1
        repeated_q += any(n > 1 for n in seen.values())
        repeated_extra += sum(n-1 for n in seen.values())
    return {"questions": len(rows), "calls": sum(r["calls"] for r in rows), "invalid_calls": sum(counts.values()),
        "invalid_categories": dict(counts), "unsupported_scan_with_source_id": bad_source,
        "first_call_rejected_source_id": dict(first), "questions_with_repeated_identical_error": repeated_q,
        "additional_repeated_identical_errors": repeated_extra}


def main():
    read = lambda p: json.loads(Path(p).read_text())
    rows = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines()]
    proof = read(ROOT/"complete.json"); assert proof["status"] == "completed"
    verify_files(proof["outputs_sha256"])
    source_files = dict(proof["outputs_sha256"])
    generated = read(BASE/"generation.json")
    for key in ("rollouts", "questions", "catalog"):
        descriptor = generated[key]
        verify_files({descriptor["path"]: descriptor["sha256"]})
        source_files[descriptor["path"]] = descriptor["sha256"]
    baseline, adapted = rows(BASE/"rollouts.jsonl"), rows(DATA/"assembled.jsonl")
    questions = rows(generated["questions"]["path"])
    assert [r["id"] for r in baseline] == [r["id"] for r in adapted] == [q["id"] for q in questions]
    assert len(questions) == 108
    directory = catalog_directory(read(generated["catalog"]["path"]))
    for q, a, b in zip(questions, baseline, adapted):
        assert a["messages"][:2] == b["messages"][:2] == directory_prompt(q["question"], directory)
    preparation_path = Path("results/radar_domain/discovery_candidate_20261206_v1/preparation.json")
    preparation = read(preparation_path)
    for entry in preparation["outputs"].values(): source_files[entry["path"]] = entry["sha256"]
    verify_files({d["path"]: d["sha256"] for d in preparation["outputs"].values()})
    traces, packed = rows(preparation["outputs"]["trajectories.jsonl"]["path"]), rows(preparation["outputs"]["packed.jsonl"]["path"])
    assert len(traces) == len(packed) == 576
    catalog_path = "data/radar_domain_recovery_v2/frozen_20261107/train/catalog.json"
    train_directory = catalog_directory(read(catalog_path))
    token_files = read("results/radar_domain/frozen_20261107/token_preflight.json")["tokenizer_files_sha256"]
    source_files.update({"cache/qwen2.5-3b-tokenizer/"+n: h for n, h in token_files.items()})
    verify_files({"cache/qwen2.5-3b-tokenizer/"+n: h for n, h in token_files.items()})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("cache/qwen2.5-3b-tokenizer", local_files_only=True)
    training_source_id_parameters = 0
    for trace, example in zip(traces, packed):
        assert trace["id"] == example["id"]
        assert trace["messages"][:2] == directory_prompt(trace["messages"][1]["content"], train_directory)
        first = trace["events"][0]
        assert first["arguments"]["function"] == "Scan" and first["observation"]["ok"]
        assert set(json.loads(first["arguments"]["inputs"][0])) == {"family_id"}
        span = example["spans"][0]
        assert span["message"] == 2 and all(example["labels"][i] == example["input_ids"][i] for i in range(span["start"], span["end"]))
        decoded = tokenizer.decode(example["input_ids"][span["start"]:span["end"]], skip_special_tokens=False)
        assert decoded.startswith(trace["messages"][2]["content"])
        training_source_id_parameters += sum(has_source_id(e) for e in trace["events"] if e["tool"] == "step")
    assert training_source_id_parameters == 0
    for path in (preparation_path, catalog_path, Path(__file__).relative_to(Path.cwd())): source_files[str(path)] = sha(path)
    result = {"schema": "radar_discovery_failure_mode_review_v1", "status": "passed", "date": "2026-12-08",
        "baseline": summarize(baseline), "adapted": summarize(adapted),
        "training_first_legal_family_only_scan_and_supervised_span_verified": 576,
        "training_source_id_parameters": 0, "training_prompts_verified": 576, "development_prompts_verified": 216,
        "representative_question_ids": ["SYN-D-0001:Q01", "RDR-DEV-01"],
        "interpretation": "The observed regression includes unsupported source_id Scan keys and repeated invalid operations. Training targets and inference prompts match the registered interface. The causal training mechanism is not established by training loss.",
        "final_holdout_opened": False, "gpu_used": False, "source_files_sha256": source_files}
    destination = ROOT/"failure_modes_review.json"
    with destination.open("x") as stream: json.dump(result, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "baseline", "adapted", "training_first_legal_family_only_scan_and_supervised_span_verified")}))


if __name__ == "__main__": main()
