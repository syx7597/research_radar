"""Validate a preserved 71-row real-model prefix without scoring its answers."""
import json
from pathlib import Path

from experiments.radar_domain import table_inference as science
from experiments.radar_domain.table_runtime import sha, verify_files
from experiments.radar_domain.table_runtime_executor import TableRuntimeExecutor
from experiments.radar_domain.table_recovery_data import replay
from experiments.radar_domain.table_evaluation import validate_token_accounting
from experiments.radar_domain.catalog_visibility_20261205 import visible_catalog

ROOT = Path("results/radar_domain/discovery_tail_20261208_preparation")
OLD_ROOT = Path("results/radar_domain/discovery_dev_20261206_v1")
OLD_DATA = Path("data/radar_domain_recovery_v2/discovery_dev_20261206_v1")
OLD_JOB = Path("results/agent_feedback/jobs/radar_domain_discovery_dev_20261206_v1_outer.json")


def main():
    remote = science.read(ROOT/"remote_source_audit.json")
    verify_files(remote["source_files_sha256"])
    generation = science.read(OLD_DATA/"generation.json")
    plan, job = science.read(OLD_ROOT/"plan.json"), science.read(OLD_JOB)
    verify_files(plan["inputs_sha256"])
    assert remote["status"] == "source_verified_on_server" and remote["rows"] == 71
    assert job == remote["old_outer"] and job["status"] == "failed" and job["returncode"] == -15
    assert 2665 <= job["gpu_seconds"] < 2700 and job["gpu_seconds"] + 35 > 2700
    assert generation["status"] == "running" and generation["origin"] == "model_generated"
    data = science.load_partition(generation["split_manifest"], "dev")
    assert len(data["questions"]) == 108 and generation["questions"] == data["descriptor"]["questions"]
    rows = science.rows(OLD_DATA/"rollouts.jsonl")
    assert len(rows) == 71 and [r["id"] for r in rows] == plan["question_ids"][:71]
    assert all(r["provenance"] == {"kind": "model_generated", "generation_id": generation["generation_id"]} for r in rows)
    token_report = science.read("results/radar_domain/frozen_20261107/token_preflight.json")
    token_files = {"cache/qwen2.5-3b-tokenizer/"+n: h for n, h in token_report["tokenizer_files_sha256"].items()}
    verify_files(token_files)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("cache/qwen2.5-3b-tokenizer", local_files_only=True)
    executor, calls = TableRuntimeExecutor(data["catalog"]), 0
    with visible_catalog(data["catalog"]):
        for question, row in zip(data["questions"], rows):
            episode = replay(executor, question, row, 24)
            validate_token_accounting(row, question["question"], tokenizer)
            assert episode.selected == row["selected_handle"]
            assert row["invalid_calls"] == sum(not e["observation"]["ok"] for e in episode.events)
            calls += episode.calls
    sources = {**remote["source_files_sha256"], **token_files,
        str(ROOT/"remote_source_audit.json"): sha(ROOT/"remote_source_audit.json"),
        "scripts/radar_restart_20261208/audit_discovery_prefix.py": sha(__file__)}
    for name in ("questions", "catalog"):
        sources[generation[name]["path"]] = generation[name]["sha256"]
    for p, h in generation["implementation_sha256"].items():
        assert sha(p) == h; sources[p] = h
    audit = {"schema": "radar_discovery_prefix_source_audit_v1", "status": "terminal_time_cap_with_preserved_prefix",
        "date": "2026-12-08", "completed_rows": 71, "full_questions": 108,
        "source_processes_checked_dead": remote["source_processes_checked_dead"],
        "old_outer_job": {"path": str(OLD_JOB), "sha256": sha(OLD_JOB)},
        "old_generation": {"path": str(OLD_DATA/"generation.json"), "sha256": sha(OLD_DATA/"generation.json")},
        "old_rollouts": {"path": str(OLD_DATA/"rollouts.jsonl"), "sha256": sha(OLD_DATA/"rollouts.jsonl"), "rows": 71},
        "source_files_sha256": sources, "old_inner_entry": remote["inner_preserved"],
        "old_model_smoke": "not_persisted_in_interrupted_manifest",
        "execution_evidence": "71 complete token-recorded rows came from the frozen real-model generation code path; that code checks finite model logits before emitting rows. No completed status or smoke flag is retroactively written.",
        "original_files_modified": False, "predictions_scored": False}
    proof = {"schema": "radar_discovery_prefix_replay_v1", "status": "passed", "date": "2026-12-08",
        "rows": 71, "events_replayed": calls, "predictions_scored": False,
        "token_accounting_verified": True, "full_frozen_order_prefix": True,
        "reference_answers_opened": False, "source_files_sha256": sources}
    for name, value in (("source_audit.json", audit), ("prefix_replay_review.json", proof)):
        with (ROOT/name).open("x") as stream: json.dump(value, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps({"status": "passed", "rows": 71, "events_replayed": calls, "predictions_scored": False}))


if __name__ == "__main__": main()
