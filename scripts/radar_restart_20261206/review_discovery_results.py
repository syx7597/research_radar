"""Review complete discovery-I dev output; partial runs never yield scores."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.radar_domain.catalog_visibility_20261205 import catalog_directory, directory_prompt
from experiments.radar_domain.table_program import digest

ROOT = Path("results/radar_domain/discovery_dev_20261206_v1")
DATA = Path("data/radar_domain_recovery_v2/discovery_dev_20261206_v1")
BASE_ROOT = Path("results/radar_domain/catalog_dev_20261205_v1")
BASE_DATA = Path("data/radar_domain_recovery_v2/restart_20261201_v1/catalog_dev_20261205_v1")
SELF = Path("scripts/radar_restart_20261206/review_discovery_results.py")
POPULATIONS = ("synthetic_development", "real_development")
CORE_CODE = ["experiments/radar_domain/" + name + ".py" for name in
             ("table_inference", "table_runtime", "table_runtime_executor", "table_program", "table_job_budget",
              "catalog_visibility_20261205")]
NEW_CODE = ["experiments/radar_domain/" + name + ".py" for name in
            ("discovery_inference_20261206", "discovery_training_20261206")]


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok: raise ValueError(message)


def complete_markers(root, data):
    """No prediction file is opened before every completion marker is present."""
    paths = {"generation": data/"generation.json", "generation_complete": root/"generation.complete.json",
             "complete": root/"complete.json", "score": root/"score.json", "backup": root/"local_mirror_status.json"}
    require(all(p.is_file() for p in paths.values()), "Full generation, scoring and verified local backup are required; partial results are not reviewed")
    docs = {name: read(path) for name, path in paths.items()}
    generation, score, backup = docs["generation"], docs["score"], docs["backup"]
    require(generation.get("status") == "completed" and generation.get("completed_questions") == 108
            and generation.get("rollouts", {}).get("rows") == 108 and generation.get("split") == "dev"
            and docs["generation_complete"].get("status") == docs["complete"].get("status") == "completed"
            and score.get("status") == "complete_replay_and_score" and score.get("overall", {}).get("questions") == 108
            and backup.get("status") == "completed" and backup.get("all_output_hashes_match") is True,
            "Run is incomplete; no partial performance report is permitted")
    require(backup.get("complete_sha256") == sha(paths["complete"]), "Backup completion hash differs")
    return paths, docs


def validate_ids(expected_ids, *populations):
    require(bool(expected_ids) and len(expected_ids) == len(set(expected_ids)), "Expected IDs must be nonempty and unique")
    for population in populations:
        require([r["id"] for r in population] == expected_ids, "Complete ordered row IDs differ")


def scan_inventory(rollout):
    scans = [e for e in rollout["events"] if e.get("arguments", {}).get("function") == "Scan"]
    nonempty = [e for e in scans if e["observation"].get("ok") is True and e["observation"].get("row_count", 0) > 0]
    family_only = False
    if scans:
        try:
            config = json.loads(scans[0]["arguments"]["inputs"][0])
            family_only = isinstance(config, dict) and set(config) == {"family_id"}
        except (ValueError, TypeError, KeyError, IndexError): pass
    return {"questions_with_scan": int(bool(scans)), "scan_calls": len(scans),
            "first_scan_family_only": int(family_only),
            "first_scan_family_only_and_nonempty": int(family_only and scans[0] in nonempty),
            "nonempty_scan_calls": len(nonempty), "questions_with_nonempty_scan": int(bool(nonempty))}


def aggregate(scored):
    return {"questions": len(scored), "correct": sum(r["correct"] for r in scored),
            "completed": sum(r["completed"] for r in scored), "well_formed": sum(r["well_formed"] for r in scored)}


def paired_statistics(old_scored, new_scored, old_rollouts, new_rollouts, expected_ids):
    validate_ids(expected_ids, old_scored, new_scored, old_rollouts, new_rollouts)
    output = {}
    for old, new in zip(old_scored, new_scored):
        require(old["population"] == new["population"] and new["population"] in POPULATIONS, "Paired population assignment differs")
    for population in POPULATIONS:
        selected = [(a, b, ar, br) for a, b, ar, br in zip(old_scored, new_scored, old_rollouts, new_rollouts)
                    if b["population"] == population]
        if not selected: continue
        old = [x[0] for x in selected]; new = [x[1] for x in selected]
        result = {"baseline": aggregate(old), "adapted": aggregate(new),
                  "corrected": sum(not a["correct"] and b["correct"] for a, b, _, _ in selected),
                  "regressed": sum(a["correct"] and not b["correct"] for a, b, _, _ in selected)}
        result["delta_percentage_points"] = 100*(result["corrected"]-result["regressed"])/len(selected)
        for label, score_index, rollout_index in (("baseline_scan_behavior", 0, 2), ("adapted_scan_behavior", 1, 3)):
            total = Counter()
            for item in selected:
                inventory = scan_inventory(item[rollout_index]); total.update(inventory)
                correct, retrieved = item[score_index]["correct"], bool(inventory["questions_with_nonempty_scan"])
                total["nonempty_scan_but_incorrect_questions"] += int(retrieved and not correct)
                total["no_nonempty_scan_and_incorrect_questions"] += int(not retrieved and not correct)
                total["correct_without_nonempty_scan_questions"] += int(correct and not retrieved)
            result[label] = dict(total)
        output[population] = result
    return output


def review():
    # Gate both runs before opening any generated or scored rows.
    marker_pairs = [complete_markers(root, data) for root, data in ((BASE_ROOT, BASE_DATA), (ROOT, DATA))]
    bindings = {}
    def bind(path, expected=None):
        value = sha(path)
        require(expected is None or value == expected, "Artifact hash differs: " + str(path))
        require(str(path) not in bindings or bindings[str(path)] == value, "Conflicting file binding")
        bindings[str(path)] = value
    runs = []
    for (root, data), (paths, docs) in zip(((BASE_ROOT, BASE_DATA), (ROOT, DATA)), marker_pairs):
        for name in ("generation", "generation_complete", "complete", "score"): bind(paths[name])
        for name in ("generation_complete", "complete"):
            for path, value in docs[name]["outputs_sha256"].items(): bind(path, value)
        generation, score = docs["generation"], docs["score"]
        require(generation["origin"] == "model_generated" and score["origin"] == "model_generated", "Actual model generations required")
        bind(generation["split_manifest"], generation["split_sha256"])
        frozen = read(generation["split_manifest"])["splits"]["dev"]
        require(all(generation[k] == frozen[k] for k in ("questions", "references", "metadata", "catalog")), "Registered dev source binding differs")
        for descriptor in (generation["rollouts"], score["generation"], score["private_scored_rows"],
                           *[generation[k] for k in ("questions", "references", "metadata", "catalog")]):
            bind(descriptor["path"], descriptor["sha256"])
        generated, scored = rows(data/"rollouts.jsonl"), rows(data/"scored.jsonl")
        questions, metadata = rows(generation["questions"]["path"]), rows(generation["metadata"]["path"])
        ids = [q["id"] for q in questions]
        require(len(ids) == 108 and ids == frozen["ids"], "Exactly 108 frozen development questions required")
        validate_ids(ids, generated, scored, metadata)
        require(aggregate(scored) == {k: score["overall"][k] for k in aggregate(scored)}, "Overall recount differs")
        directory = catalog_directory(read(generation["catalog"]["path"]))
        for q, meta, rollout, judged in zip(questions, metadata, generated, scored):
            require(rollout["messages"][:2] == directory_prompt(q["question"], directory), "Catalog-visible initial prompt changed")
            population = "synthetic_development" if meta["origin"] == "synthetic" else "real_development"
            require(judged["population"] == population and judged["completed"] == (rollout["answer"] is not None), "Population or completion differs")
            require(rollout["provenance"] == {"kind": "model_generated", "generation_id": generation["generation_id"]}, "Generation identity differs")
            require(not any("available_source_schema" in e["observation"] for e in rollout["events"]), "Empty-scan feedback is outside this comparison")
            for key in ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens", "stop_reason"):
                require(judged[key] == rollout[key], "Scored accounting differs from generation")
        for population in POPULATIONS:
            grouped = [r for r in scored if r["population"] == population]
            require(len(grouped) == (96 if population == "synthetic_development" else 12), "Population coverage differs")
            require(aggregate(grouped) == {k: score["by_population"][population][k] for k in aggregate(grouped)}, "Population recount differs")
        totals = {key: sum(r[key] for r in scored) for key in ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")}
        require(totals == score["overall"]["totals"], "Total costs differ")
        runs.append((generation, score, generated, scored, ids, docs))
    old, new = runs
    for key in ("questions", "references", "metadata", "catalog", "split_sha256", "budgets", "seed", "decoding", "batch_size", "base_model_identity", "runtime_versions"):
        require(old[0][key] == new[0][key], "Controlled evaluation setting differs: " + key)
    for key in ("scorer_sha256", "answer_scoring_sha256"):
        require(old[1][key] == new[1][key], "Answer scoring implementation differs")
    for key in ("sha256", "base_scoring_sha256", "base_evaluation_sha256", "rule"):
        require(old[1]["scoring_adapter"][key] == new[1]["scoring_adapter"][key], "Scoring guard semantics differ")
    for path in CORE_CODE:
        require(old[0]["implementation_sha256"].get(path) == new[0]["implementation_sha256"].get(path) == sha(path), "Common executor/prompt code differs")
        bind(path)
    require(set(new[0]["implementation_sha256"]) - set(old[0]["implementation_sha256"]) == set(NEW_CODE), "Unexpected implementation intervention")
    for path in NEW_CODE: bind(path, new[0]["implementation_sha256"][path])
    for run in (old, new):
        bound = run[0]["collector_training_result"]; bind(bound["path"], bound["sha256"])
        trained = read(bound["path"])
        require(trained["status"] == "completed", "Unfinished training identity")
        for path, value in trained["final_adapter_files_sha256"].items(): bind(path, value)
        for path, value in run[0]["model_files_sha256"].items():
            if Path(path).resolve().parent == Path(run[0]["adapter_dir"]).resolve(): bind(path, value)
    trained = read(new[0]["collector_training_result"]["path"])
    require(trained.get("schema") == "radar_discovery_success_training_result_v1" and trained.get("stage") == "shared_success_adaptation"
            and trained.get("arm") == "I_discovery" and trained.get("global_steps") == 72
            and trained.get("actual_supervised_tokens") == 161923 and trained.get("actual_input_tokens") == 3191539,
            "Adapted checkpoint training identity differs")
    require(sha(Path(old[0]["adapter_dir"])/"adapter_model.safetensors") != sha(Path(new[0]["adapter_dir"])/"adapter_model.safetensors"), "Adapter weights did not change")
    metadata = new[1].get("shared_success_adaptation", {})
    require(metadata.get("model_variant") == "I_discovery" and metadata.get("AC_method_comparison") is False
            and metadata.get("initial_prompt_matches_catalog_baseline") is True and metadata.get("empty_scan_feedback_used") is False,
            "Evaluation must identify successful-trajectory adaptation")
    costs = {}
    for label, run in (("baseline", old), ("adapted", new)):
        proof = run[5]["generation_complete"]
        job_paths = [p for p in proof["outputs_sha256"] if p.startswith("results/agent_feedback/jobs/")]
        require(len(job_paths) == 1, "Exactly one generation supervisor record required")
        job = read(job_paths[0]); seconds = (job["finished_at"]-job["started_at"])*len(job["gpus"])
        require(job["status"] == "completed" and math.isclose(seconds, job["gpu_seconds"], abs_tol=1e-6)
                and math.isclose(seconds, proof["budget"]["attempt_gpu_seconds"], abs_tol=1e-6), "GPU accounting differs")
        costs[label] = {"generation_gpu_seconds": seconds, "generation_gpu_hours": seconds/3600,
                        "totals": run[1]["overall"]["totals"], "budget_after_generation": proof["budget"]}
    bind(SELF)
    return {"schema": "radar_discovery_result_review_v1", "status": "passed", "date": "2026-12-06", "questions": 108,
            "score_sha256": sha(ROOT/"score.json"), "source_files_sha256": dict(sorted(bindings.items())),
            "model_variant": "I_discovery", "training_stage": "shared_success_adaptation", "AC_method_comparison": False,
            "by_population": paired_statistics(old[3], new[3], old[2], new[2], new[4]), "costs": costs,
            "catalog_directory_sha256": digest(catalog_directory(read(new[0]["catalog"]["path"]))),
            "initial_prompts_verified": 216, "common_executor_verified": True, "local_backups_verified": True,
            "scan_interpretation": "Nonempty Scan means some catalog records were retrieved; it does not establish their relevance to the question.",
            "interpretation": "Same fixed dev task and catalog-visible interface; compare original I with its shared successful-trajectory adaptation. Synthetic and real development results are separate. This is not an A/C recovery-method comparison.",
            "final_holdout_opened": False, "partial_results_reported": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try: report = review()
    except (ValueError, FileNotFoundError) as exc: raise SystemExit("Review unavailable: " + str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps({k: report[k] for k in ("status", "questions", "by_population", "costs", "AC_method_comparison")}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
