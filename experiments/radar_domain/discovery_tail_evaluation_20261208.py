"""Complete CPU replay/score of a preserved prefix and two registered tail runs.

No prediction rows are parsed until both tail completions are admitted. Original
JSONL lines and per-row generation identities remain unchanged in the assembly.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from . import table_evaluation as evaluation, table_inference as inference
from .discovery_inference_20261206 import admitted_discovery, collector_identity
from .predicate_scoring_guard import reject_nonobject_predicates
from .table_program import digest
from .table_runtime import sha
from .table_scoring import CatalogIndex
from .restarted_runs import object_sha
from scripts.radar_restart_20261206.review_discovery_results import (
    paired_statistics, directory_prompt, catalog_directory, BASE_ROOT, BASE_DATA)

ROOT = Path("results/radar_domain/discovery_tail_20261208_v1")
DATA = Path("data/radar_domain_recovery_v2/discovery_tail_20261208_v1")
SELF = "experiments/radar_domain/discovery_tail_evaluation_20261208.py"
PARTS = {"part0": (70, 90), "part1": (90, 108)}
SOURCE_DOMAIN_SECONDS = 10041.783054828644
COMMON_FIELDS = ("split", "split_sha256", "parent_split_sha256", "split_manifest", "parent_split_manifest",
    "collector_role", "base_model_dir", "adapter_dir", "model_files_sha256", "base_model_identity",
    "collector_training_result", "questions", "references", "catalog", "metadata", "budgets", "max_calls",
    "seed", "decoding", "batch_size")


def require(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())


class Bindings:
    def __init__(self): self.files = {}

    def bind(self, path, expected=None):
        path = str(path); actual = sha(path)
        require(expected is None or actual == expected, "File identity differs: " + path)
        require(path not in self.files or self.files[path] == actual, "Conflicting binding: " + path)
        self.files[path] = actual
        return actual

    def many(self, files):
        for path, expected in files.items(): self.bind(path, expected)

    def descriptor(self, value):
        self.bind(value["path"], value["sha256"])
        return read(value["path"])


def validate_plan(plan):
    require(plan.get("schema") == "radar_discovery_tail_completion_v1" and plan.get("ready") is True,
            "Registered tail-completion plan required")
    ids = plan.get("question_ids", [])
    require(len(ids) == len(set(ids)) == 108 and plan.get("old_rollouts", {}).get("rows") == 71,
            "Full 108-question plan and preserved 71-row prefix required")
    require(set(plan.get("segments", {})) == set(PARTS), "Both fixed segments are required")
    require(plan.get("per_segment_cap_seconds") == 2700 and plan.get("aggregate_cap_gpu_seconds") == 5400,
            "Fixed bounded tail allowance required")
    require(plan.get("domain_cap_hours") == 8 and plan.get("project_cap_hours") == 72
            and plan.get("automatic_retry") is False and plan.get("automatic_followup") is False
            and plan.get("partial_scores_used_for_selection") is False, "Unchanged caps and fixed nonselective completion required")
    require(math.isclose(plan.get("prior_domain_gpu_seconds", -1), SOURCE_DOMAIN_SECONDS, abs_tol=.001),
            "Historical domain cost differs")
    for name, (start, stop) in PARTS.items():
        spec = plan["segments"][name]
        require((spec.get("start"), spec.get("stop")) == (start, stop)
                and spec.get("question_ids") == ids[start:stop], "Segment range/order changed")
        require(Path(spec["output_dir"]) == DATA/name, "Unexpected segment output path")
    assembly = plan["assembly"]
    require(assembly.get("old_prefix_stop") == 71 and assembly.get("overlap_indices") == [70]
            and assembly.get("segments") == [{"name": "part0", "keep_start": 71, "keep_stop": 90},
                                               {"name": "part1", "keep_start": 90, "keep_stop": 108}],
            "Keep all original rows and the registered fixed tails")


def actual_seconds(job, *, status):
    require(job.get("status") == status and job.get("finished_at") is not None
            and isinstance(job.get("gpus"), list) and len(job["gpus"]) == 1,
            "A terminal single-GPU supervisor record is required")
    seconds = job["finished_at"] - job["started_at"]
    require(math.isfinite(seconds) and seconds >= 0 and math.isclose(seconds, job["gpu_seconds"], abs_tol=1e-6),
            "Supervisor actual GPU accounting differs")
    return seconds


def validate_generation(old, generated, segment, spec, *, name, plan_sha):
    require(generated.get("schema") == "radar_table_rollout_manifest_v1"
            and generated.get("status") == "completed" and generated.get("origin") == "model_generated",
            "Complete real-model segment generation required")
    require(segment.get("schema") == "radar_discovery_tail_segment_v1" and segment.get("status") == "completed"
            and segment.get("segment") == name and segment.get("plan_sha256") == plan_sha,
            "Bound completed segment marker required")
    require(segment.get("selection") == {"start": spec["start"], "stop": spec["stop"], "question_ids": spec["question_ids"]}
            and segment.get("outer_job_path") == spec["outer_job"], "Segment selection or supervisor differs")
    require(generated.get("generation_id") == spec["config"]["job_id"]
            and generated.get("completed_questions") == spec["stop"]-spec["start"]
            and generated.get("rollouts", {}).get("rows") == spec["stop"]-spec["start"]
            and segment.get("rollouts") == generated["rollouts"], "Complete fixed segment coverage required")
    smoke = generated.get("model_gpu_smoke") or {}
    require(smoke.get("finite_logits") is True and smoke.get("model_forward_executed") is True
            and smoke.get("task_questions_used") is False and generated.get("runtime_versions"),
            "Actual finite model forward and runtime identity required")
    for key in COMMON_FIELDS:
        require(old.get(key) == generated.get(key), "Segment differs from preserved model/task: " + key)
    require(generated.get("budgets") == inference.BUDGET and generated.get("decoding") == "greedy"
            and generated.get("batch_size") == 1, "Original budgets and deterministic settings required")
    for path, expected in old["implementation_sha256"].items():
        require(generated["implementation_sha256"].get(path) == expected, "Shared executed code differs")


def validate_sources(plan_path):
    """Gate every termination proof before opening any generated JSONL rows."""
    require(Path(plan_path) == ROOT/"plan.json", "Use the registered completion plan")
    bindings = Bindings(); plan_sha = bindings.bind(plan_path); plan = read(plan_path); validate_plan(plan)
    bindings.bind(ROOT/"freeze_record.json")
    require(read(ROOT/"freeze_record.json").get("plan_sha256") == plan_sha, "Plan freeze changed")
    require((ROOT/"tails.complete.json").is_file(), "Both complete tails are required; no partial scoring")
    terminal = read(ROOT/"tails.complete.json"); bindings.bind(ROOT/"tails.complete.json")
    require(terminal.get("status") == "completed" and terminal.get("plan_sha256") == plan_sha,
            "Both completed tails must bind the frozen plan")
    bindings.many(plan["inputs_sha256"]); bindings.many(terminal["outputs_sha256"])
    audit = bindings.descriptor(plan["source_audit"])
    prefix_review = bindings.descriptor(plan["prefix_replay_review"])
    require(audit.get("status") == "terminal_time_cap_with_preserved_prefix" and audit.get("completed_rows") == 71
            and audit.get("full_questions") == 108, "Preserved time-cap source audit required")
    require(prefix_review.get("status") == "passed" and prefix_review.get("rows") == 71
            and prefix_review.get("predictions_scored") is False and prefix_review.get("token_accounting_verified") is True,
            "Independent prefix replay without partial scoring required")
    bindings.many(audit["source_files_sha256"]); bindings.many(prefix_review["source_files_sha256"])
    require(audit["old_generation"] == plan["old_generation"] and audit["old_rollouts"] == plan["old_rollouts"],
            "Audited prefix identity differs")
    old = bindings.descriptor(plan["old_generation"])
    bindings.bind(plan["old_rollouts"]["path"], plan["old_rollouts"]["sha256"])
    require(old.get("schema") == "radar_table_rollout_manifest_v1" and old.get("origin") == "model_generated" and old.get("split") == "dev"
            and old.get("status") == "running" and old.get("model_gpu_smoke") is None,
            "Preserve the original unfinalized manifest and missing persisted smoke")
    old_job = bindings.descriptor(audit["old_outer_job"])
    old_eval_seconds = actual_seconds(old_job, status="failed")
    require(old_job.get("stop_reason") == "per_job_cap", "Original supervised time-cap failure required")
    old_charges = []
    require(len(plan["old_outer_sha256"]) == 7 and audit["old_outer_job"]["path"] in plan["old_outer_sha256"],
            "All seven historical domain jobs must be bound once")
    for path, expected in plan["old_outer_sha256"].items():
        bindings.bind(path, expected); job = read(path)
        require(job.get("status") in {"completed", "failed"}, "Historical job must be terminal")
        old_charges.append(actual_seconds(job, status=job["status"]))
    require(math.isclose(sum(old_charges), SOURCE_DOMAIN_SECONDS, abs_tol=.001), "Historical fees were omitted or duplicated")
    bindings.many(old["model_files_sha256"]); bindings.many(old["implementation_sha256"])
    original_runtime = bindings.descriptor(old["runtime_evidence"])
    require(original_runtime.get("status") == "passed", "Original actual runtime preflight required")
    data = inference.load_partition(old["split_manifest"], "dev")
    require([q["id"] for q in data["questions"]] == plan["question_ids"], "Frozen development order differs")
    for key in ("questions", "references", "metadata", "catalog"):
        require(old[key] == data["descriptor"][key], "Original source descriptor differs")
        bindings.bind(old[key]["path"], old[key]["sha256"])
    bound, _ = collector_identity(old["collector_training_result"]["path"], role="I_domain", adapter_dir=old["adapter_dir"],
        parent_manifest=old["split_manifest"], base_model_dir=old["base_model_dir"])
    require(bound == old["collector_training_result"], "Preserved adapted checkpoint proof differs")
    sources, charges = {"prefix": old}, {}
    for name, spec in plan["segments"].items():
        segment_path = Path(spec["output_dir"])/"segment.json"
        bindings.bind(segment_path); segment = read(segment_path)
        generated = bindings.descriptor(segment["generation"])
        validate_generation(old, generated, segment, spec, name=name, plan_sha=plan_sha)
        require(generated["config"] == {"path": spec["config_path"], "sha256": sha(spec["config_path"])}
                and read(spec["config_path"]) == spec["config"], "Segment configuration differs")
        require(generated["runtime_evidence"] == {"path": spec["runtime_path"], "sha256": sha(spec["runtime_path"])},
                "Segment runtime binding differs")
        runtime = bindings.descriptor(generated["runtime_evidence"])
        require(runtime.get("status") == "passed", "Segment runtime preflight failed")
        require(generated["runtime_versions"]["torch"] == original_runtime["probe"]["torch_version"]
                and generated["runtime_versions"]["cuda"] == original_runtime["probe"]["cuda_version"],
                "Tail software runtime differs from the original actual preflight")
        bindings.many(generated["input_files_sha256"]); bindings.many(generated["implementation_sha256"])
        bindings.bind(generated["rollouts"]["path"], generated["rollouts"]["sha256"])
        require(Path(generated["rollouts"]["path"]) == Path(spec["output_dir"])/"rollouts.jsonl", "Segment rollout path differs")
        for path in (str(segment_path), segment["generation"]["path"], generated["rollouts"]["path"],
                     spec["runtime_path"], spec["outer_job"]):
            require(terminal["outputs_sha256"].get(path) == sha(path), "Tail completion omits an actual artifact")
        bindings.bind(spec["outer_job"]); job = read(spec["outer_job"])
        seconds = actual_seconds(job, status="completed")
        require(job.get("returncode") == 0 and not job.get("stop_reason") and job.get("gpus") == [spec["gpu_index"]]
                and job.get("plan_sha256") == plan_sha and seconds <= plan["per_segment_cap_seconds"],
                "Segment supervisor identity or allowance differs")
        completion = generated["gpu_budget_completion"]
        ledger = read(completion["ledger_path"])
        require(ledger.get("round_cap_gpu_hours") == 8 and ledger.get("project_cap_gpu_hours") == 72,
                "Shared domain/project ledger limits changed")
        all_jobs = {j["job_id"]: j for j in ledger["jobs"]}
        require(len(all_jobs) == len(ledger["jobs"]) and all(k in all_jobs and object_sha(all_jobs[k]) == value
                for k, value in plan["legacy_inner_entries"].items()), "An archived inner ledger entry changed")
        require(all_jobs.get(generated["generation_id"] + "_cuda_preflight", {}).get("status") == "completed",
                "Segment CUDA preflight budget did not complete")
        rows = [j for j in ledger["jobs"] if j["job_id"] == generated["generation_id"]]
        require(completion.get("status") == "completed" and completion.get("job_id") == generated["generation_id"]
                and len(rows) == 1 and rows[0]["status"] == "completed" and digest(rows[0]) == completion["job_sha256"],
                "Actual segment inner budget did not complete")
        sources[name] = generated; charges[name] = seconds
    require(sources["part0"]["runtime_versions"] == sources["part1"]["runtime_versions"], "Tail runtime versions differ")
    additional = sum(charges.values()); fees = terminal["budget"]
    require(additional <= plan["aggregate_cap_gpu_seconds"] and SOURCE_DOMAIN_SECONDS + additional <= 8*3600,
            "Fixed tail or domain allowance exceeded")
    require(math.isclose(fees["prior_domain_gpu_seconds"], SOURCE_DOMAIN_SECONDS, abs_tol=.001)
            and math.isclose(fees["additional_gpu_seconds"], additional, abs_tol=.001)
            and math.isclose(fees["domain_gpu_seconds"], SOURCE_DOMAIN_SECONDS + additional, abs_tol=.001)
            and all(math.isclose(fees["segments_gpu_seconds"][k], v, abs_tol=.001) for k, v in charges.items())
            and math.isfinite(fees["project_gpu_hours"]) and 0 <= fees["project_gpu_hours"] <= 72,
            "Tail completion fee inventory differs")
    return plan, data, sources, bindings, {**fees, "preserved_prefix_attempt_gpu_seconds": old_eval_seconds}


def load_lines(path):
    lines = Path(path).read_bytes().splitlines(keepends=True)
    require(bool(lines) and all(line.endswith(b"\n") and line.strip() for line in lines), "Complete JSONL rows required")
    return [json.loads(line) for line in lines], lines


def assemble_rows(expected_ids, source_rows, generation_ids):
    require(len(expected_ids) == len(set(expected_ids)) == 108, "Full fixed development IDs required")
    ranges = {"prefix": (0, 71), **PARTS}
    require(set(source_rows) == set(ranges), "Three complete preserved/generated sources required")
    for name, (start, stop) in ranges.items():
        rows = source_rows[name]
        require([r["id"] for r in rows] == expected_ids[start:stop], "Source row coverage or order differs")
        require(all(r.get("provenance") == {"kind": "model_generated", "generation_id": generation_ids[name]} for r in rows),
                "Keep actual per-source generation identities")
    assembled = source_rows["prefix"] + source_rows["part0"][1:] + source_rows["part1"]
    require([r["id"] for r in assembled] == expected_ids, "Assembled population is incomplete")
    def stripped(row):
        item = deepcopy(row); item["provenance"].pop("generation_id"); return item
    old_boundary, new_boundary = stripped(source_rows["prefix"][70]), stripped(source_rows["part0"][0])
    identical = old_boundary == new_boundary
    overlap = {"global_index": 70, "id": expected_ids[70], "identical_except_generation_id": identical,
        "status": "matched" if identical else "different_diagnostic_only",
        "differing_top_level_fields": sorted(k for k in set(old_boundary) | set(new_boundary)
                                               if old_boundary.get(k) != new_boundary.get(k)),
        "interpretation": "Boundary continuity verified" if identical else
            "Boundary differs; report the discrepancy. The original row is retained by the frozen rule regardless of either answer.",
        "kept_source": "prefix", "selection_based_on_outcome": False,
        "compared_fields": "all fields except provenance.generation_id"}
    return assembled, overlap


def evaluate_sources(plan, data, source_rows, generation_ids, tokenizer):
    require(tokenizer is not None, "Pinned real tokenizer required for full-history verification")
    assemble_rows(plan["question_ids"], source_rows, generation_ids)  # Full coverage before any scoring.
    references = inference.rows(data["descriptor"]["references"]["path"])
    metadata = inference.rows(data["descriptor"]["metadata"]["path"])
    groups = {}
    with admitted_discovery(data["catalog"]), reject_nonobject_predicates() as rejected:
        for name, (start, stop) in {"prefix": (0, 71), **PARTS}.items():
            groups[name] = evaluation.evaluate_records(source_rows[name], references[start:stop], metadata[start:stop],
                data["catalog"], "dev", tokenizer=tokenizer, expected_origin="model_generated", generation_id=generation_ids[name])
    # The repeated boundary is verified/scored but never selected into the population.
    scored = groups["prefix"] + groups["part0"][1:] + groups["part1"]
    require([r["id"] for r in scored] == plan["question_ids"], "Scored full population order differs")
    return scored, dict(rejected)


def baseline(plan, data, old, scored, assembled, bindings):
    require(all((BASE_ROOT/name).is_file() for name in ("complete.json", "generation.complete.json", "score.json")),
            "Completed catalog baseline required")
    for name in ("complete.json", "generation.complete.json"):
        bindings.bind(BASE_ROOT/name); proof = read(BASE_ROOT/name)
        require(proof.get("status") == "completed", "Baseline completion marker differs")
        bindings.many(proof["outputs_sha256"])
    bindings.bind(BASE_ROOT/"score.json"); score = read(BASE_ROOT/"score.json")
    generation = bindings.descriptor(score["generation"])
    require(generation.get("status") == "completed" and generation.get("origin") == "model_generated"
            and generation.get("completed_questions") == 108 and score.get("status") == "complete_replay_and_score",
            "Complete model-generated baseline required")
    for key in ("questions", "references", "metadata", "catalog", "split_sha256", "budgets", "seed", "decoding", "batch_size", "base_model_identity", "runtime_versions"):
        require(generation[key] == old[key], "Baseline task/input/decoding differs: " + key)
    for path in ("table_inference", "table_runtime", "table_runtime_executor", "table_program", "table_job_budget", "catalog_visibility_20261205"):
        filename = "experiments/radar_domain/" + path + ".py"
        require(generation["implementation_sha256"].get(filename) == old["implementation_sha256"].get(filename) == sha(filename),
                "Baseline core executor or prompt differs")
    require(score["scorer_sha256"] == sha("experiments/radar_domain/table_evaluation.py")
            and score["answer_scoring_sha256"] == sha("experiments/radar_domain/table_scoring.py")
            and score["scoring_adapter"]["sha256"] == sha("experiments/radar_domain/predicate_scoring_guard.py"),
            "Baseline scoring semantics differ")
    bindings.bind(generation["rollouts"]["path"], generation["rollouts"]["sha256"])
    bindings.bind(score["private_scored_rows"]["path"], score["private_scored_rows"]["sha256"])
    previous = inference.rows(score["private_scored_rows"]["path"])
    previous_rollouts = inference.rows(generation["rollouts"]["path"])
    require(evaluation.aggregate(previous) == score["overall"], "Baseline overall recount differs")
    directory = catalog_directory(data["catalog"])
    for population in (previous_rollouts, assembled):
        require([r["id"] for r in population] == plan["question_ids"], "Baseline comparison order differs")
        for question, row in zip(data["questions"], population):
            require(row["messages"][:2] == directory_prompt(question["question"], directory), "Shared initial prompt differs")
            require(not any("available_source_schema" in e["observation"] for e in row["events"]), "Unexpected empty-scan feedback")
    return paired_statistics(previous, scored, previous_rollouts, assembled, plan["question_ids"])


def write_new(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2); stream.write("\n")


def run(plan_path):
    destinations = [DATA/"assembled.jsonl", DATA/"scored.jsonl", ROOT/"assembly_manifest.json",
                    ROOT/"score.json", ROOT/"result_review.json", ROOT/"complete.json"]
    require(not any(p.exists() for p in destinations), "Preserve all earlier assembly/score artifacts")
    plan, data, sources, bindings, fees = validate_sources(plan_path)
    token_files = read("results/radar_domain/frozen_20261107/token_preflight.json")["tokenizer_files_sha256"]
    bindings.bind("results/radar_domain/frozen_20261107/token_preflight.json")
    for name, expected in token_files.items(): bindings.bind(Path("cache/qwen2.5-3b-tokenizer")/name, expected)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("cache/qwen2.5-3b-tokenizer", local_files_only=True)
    source_rows, raw_lines = {}, {}
    for name, generated in sources.items():
        path = plan["old_rollouts"]["path"] if name == "prefix" else generated["rollouts"]["path"]
        source_rows[name], raw_lines[name] = load_lines(path)
    ids = {name: generated["generation_id"] for name, generated in sources.items()}
    assembled, overlap = assemble_rows(plan["question_ids"], source_rows, ids)
    scored, rejected = evaluate_sources(plan, data, source_rows, ids, tokenizer)
    paired = baseline(plan, data, sources["part0"], scored, assembled, bindings)
    fees = {**fees, "adapted_evaluation_gpu_seconds": fees["preserved_prefix_attempt_gpu_seconds"] + fees["additional_gpu_seconds"],
        "selected_108_complete_row_totals": evaluation.aggregate(scored)["totals"],
        "all_109_recorded_complete_row_totals": {key: sum(row[key] for rows in source_rows.values() for row in rows)
            for key in ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")},
        "unpersisted_interrupted_question_tokens": "Unavailable; original actual supervisor GPU cost remains included."}
    groups = {}
    for field in ("population", "source_group", "task_type"):
        populations = defaultdict(list)
        for row in scored: populations[row[field]].append(row)
        groups["by_" + field] = {key: evaluation.aggregate(rows) for key, rows in sorted(populations.items())}
    lines = raw_lines["prefix"] + raw_lines["part0"][1:] + raw_lines["part1"]
    mapping = []
    for global_index, row in enumerate(assembled):
        name, source_index = ("prefix", global_index) if global_index < 71 else (
            ("part0", global_index-70) if global_index < 90 else ("part1", global_index-90))
        mapping.append({"global_index": global_index, "id": row["id"], "source": name, "source_index": source_index,
                        "generation_id": ids[name], "raw_line_sha256": hashlib.sha256(lines[global_index]).hexdigest()})
    for path in (SELF, "scripts/radar_restart_20261206/review_discovery_results.py",
                 "experiments/radar_domain/table_evaluation.py", "experiments/radar_domain/table_scoring.py",
                 "experiments/radar_domain/predicate_scoring_guard.py"):
        bindings.bind(path)
    # Write only after both sources, all 109 rows, tokens and baseline comparison pass.
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/"assembled.jsonl").open("xb") as stream: stream.write(b"".join(lines))
    with (DATA/"scored.jsonl").open("x") as stream:
        for row in scored: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    assembly = {"schema": "radar_discovery_tail_assembly_v1", "status": "completed", "origin": "assembled_multi_source",
        "plan_sha256": sha(plan_path), "questions": 108, "rows_replayed_including_overlap": 109,
        "preserved_prefix_rows": 71, "new_selected_rows": 37, "selected_source_mapping": mapping,
        "overlap_diagnostic": overlap, "old_manifest_status_preserved": "running", "old_persisted_model_smoke": None,
        "prefix_origin_basis": "Bound original real-model execution path and supervised time-cap source audit; complete token/execution replay. The old smoke field was not persisted and is not rewritten.",
        "assembled": {"path": str(DATA/"assembled.jsonl"), "sha256": sha(DATA/"assembled.jsonl"), "rows": 108},
        "source_files_sha256": bindings.files, "budget": fees}
    write_new(ROOT/"assembly_manifest.json", assembly)
    summary = {"schema": "radar_discovery_tail_evaluation_v1", "status": "complete_replay_and_score",
        "origin": "assembled_multi_source", "split": "dev", "model_performance_result": True,
        "model_variant": "I_discovery", "training_stage": "shared_success_adaptation", "AC_method_comparison": False,
        "questions": 108, "overall": evaluation.aggregate(scored), **groups,
        "budgets": inference.BUDGET, "decoding": "greedy", "batch_size": 1,
        "catalog_semantic_sha256": CatalogIndex(data["catalog"]).sha256,
        "assembly": {"path": str(ROOT/"assembly_manifest.json"), "sha256": sha(ROOT/"assembly_manifest.json")},
        "private_scored_rows": {"path": str(DATA/"scored.jsonl"), "sha256": sha(DATA/"scored.jsonl")},
        "source_files_sha256": bindings.files, "budget": fees, "failed_episodes_retained": True,
        "per_row_provenance_preserved": True, "full_history_token_accounting_verified": True,
        "all_source_execution_replay_passed": True, "predicates_rejected_by_guard": rejected,
        "predicate_rejection_scope": "All 109 replayed source rows, including the unselected overlap",
        "deterministic_boundary_agreement": overlap["identical_except_generation_id"],
        "scorer_sha256": sha("experiments/radar_domain/table_evaluation.py"),
        "answer_scoring_sha256": sha("experiments/radar_domain/table_scoring.py"),
        "scoring_guard_sha256": sha("experiments/radar_domain/predicate_scoring_guard.py"),
        "final_holdout_opened": False, "partial_results_reported": False}
    write_new(ROOT/"score.json", summary)
    review = {"schema": "radar_discovery_tail_result_review_v1", "status": "passed", "date": "2026-12-08",
        "questions": 108, "score_sha256": sha(ROOT/"score.json"), "source_files_sha256": bindings.files,
        "assembly_sha256": sha(ROOT/"assembly_manifest.json"), "by_population": paired, "budget": fees,
        "overlap_diagnostic": overlap, "model_variant": "I_discovery", "AC_method_comparison": False,
        "review_kind": "complete source replay, aggregate recount and paired comparison in the scoring process",
        "interpretation": "Compare original I and shared-success adapted I on the complete frozen development set; synthetic and real results remain separate.",
        "scan_interpretation": "A nonempty Scan establishes retrieval of some records, not their relevance to the question.",
        "final_holdout_opened": False, "partial_results_reported": False}
    write_new(ROOT/"result_review.json", review)
    proof = {"schema": "radar_discovery_tail_scoring_complete_v1", "status": "completed", "plan_sha256": sha(plan_path),
        "outputs_sha256": {str(p): sha(p) for p in destinations[:-1]}, "budget": fees}
    write_new(ROOT/"complete.json", proof)
    print(json.dumps({"status": "completed", "overall": summary["overall"], "by_population": paired, "budget": fees}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--plan", type=Path, required=True)
    run(parser.parse_args().plan)
