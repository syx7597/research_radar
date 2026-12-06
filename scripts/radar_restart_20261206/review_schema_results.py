"""Read-only recount of completed dev runs and fixed train/dev program coverage."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("results/radar_domain/schema_dev_20261205_v1")
DATA = Path("data/radar_domain_recovery_v2/restart_20261201_v1/schema_dev_20261205_v1")
BASE_ROOT = Path("results/radar_domain/catalog_dev_20261205_v1")
BASE_DATA = Path("data/radar_domain_recovery_v2/restart_20261201_v1/catalog_dev_20261205_v1")
SELF = Path("scripts/radar_restart_20261206/review_schema_results.py")
JOB = Path("results/agent_feedback/jobs/radar_domain_schema_20261205_v1_outer.json")


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def counts(items):
    n = len(items)
    return {"questions": n, "correct": sum(r["correct"] for r in items),
            "accuracy": sum(r["correct"] for r in items) / n,
            "completed": sum(r["completed"] for r in items),
            "well_formed": sum(r["well_formed"] for r in items),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in items)),
            "totals": {key: sum(r[key] for r in items) for key in
                       ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")}}


def program_coverage(references, metadata):
    require([r["id"] for r in references] == [r["id"] for r in metadata], "Reference/metadata order differs")
    functions, scans, task_types, patterns = Counter(), Counter(), Counter(), Counter()
    lengths = []
    family_only = 0
    for ref, meta in zip(references, metadata):
        require(ref["actions"][-1]["name"] == "finish" and
                all(a["name"] == "step" for a in ref["actions"][:-1]), "Expected one final finish")
        sequence = []
        task_types[meta["task_type"]] += 1
        lengths.append(len(ref["actions"]))
        for action in ref["actions"]:
            function = action["arguments"]["function"] if action["name"] == "step" else action["name"]
            functions[function] += 1
            sequence.append(function)
            if function == "Scan":
                config = json.loads(action["arguments"]["inputs"][0])
                scans.update(config.keys())
                family_only += set(config) == {"family_id"}
        patterns[tuple(sequence)] += 1
    return {"questions": len(references), "source_groups": len({m.get("source_group", m.get("family_id")) for m in metadata}),
            "task_types": dict(sorted(task_types.items())), "function_calls": dict(sorted(functions.items())),
            "function_sequence_patterns": len(patterns),
            "action_count_including_finish": {"minimum": min(lengths), "maximum": max(lengths),
                                             "histogram": dict(sorted(Counter(lengths).items()))},
            "execution_steps_excluding_finish": {"minimum": min(lengths)-1, "maximum": max(lengths)-1},
            "scan_config_key_occurrences": {key: scans[key] for key in sorted(set(scans) | {
                "family_id", "subject", "component", "attribute", "conditions", "condition_absent", "explode_subjects"})},
            "family_only_scan_calls": family_only}


def review():
    checked = {}

    def bind(path, expected=None):
        actual = sha(path)
        require(expected is None or expected == actual, "Hash mismatch: " + str(path))
        require(str(path) not in checked or checked[str(path)] == actual, "Conflicting binding")
        checked[str(path)] = actual

    runs = []
    for root, data in ((BASE_ROOT, BASE_DATA), (ROOT, DATA)):
        for name in ("generation.complete.json", "complete.json"):
            proof = read(root / name)
            require(proof["status"] == "completed", "Incomplete run")
            bind(root / name)
            for path, expected in proof["outputs_sha256"].items():
                bind(path, expected)
        score, generation = read(root / "score.json"), read(data / "generation.json")
        require(score["status"] == "complete_replay_and_score" and generation["status"] == "completed", "Incomplete evaluation")
        require(generation["split"] == "dev" and generation["completed_questions"] == 108, "Full dev required")
        for descriptor in (score["generation"], score["private_scored_rows"], generation["rollouts"],
                           generation["questions"], generation["references"], generation["metadata"], generation["catalog"]):
            bind(descriptor["path"], descriptor["sha256"])
        scored, generated = rows(data / "scored.jsonl"), rows(data / "rollouts.jsonl")
        ids = [q["id"] for q in rows(generation["questions"]["path"])]
        require(len(ids) == len(set(ids)) == len(scored) == len(generated) == 108, "Incomplete/duplicate IDs")
        require([r["id"] for r in scored] == [r["id"] for r in generated] == ids, "Ordered coverage differs")
        require(counts(scored) == score["overall"], "Overall recount differs")
        for population, expected in score["by_population"].items():
            require(counts([r for r in scored if r["population"] == population]) == expected, "Population recount differs")
        for row, rollout in zip(scored, generated):
            require(row["completed"] == (rollout["answer"] is not None), "Completion differs")
            for key in ("calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens", "stop_reason"):
                require(row[key] == rollout[key], "Scored/rollout accounting differs")
        runs.append((score, generation, scored, generated))
    old_score, old_generation, old_scored, old_rows = runs[0]
    score, generation, scored, generated = runs[1]
    require([r["id"] for r in old_scored] == [r["id"] for r in scored], "Paired population differs")
    for key in ("model_files_sha256", "questions", "references", "metadata", "catalog", "budgets", "decoding", "batch_size", "seed"):
        require(old_generation[key] == generation[key], "Controlled setting differs: " + key)
    paired = {"corrected": sum(not a["correct"] and b["correct"] for a, b in zip(old_scored, scored)),
              "regressed": sum(a["correct"] and not b["correct"] for a, b in zip(old_scored, scored))}
    behavior = defaultdict(Counter)
    for old, new, judgment in zip(old_rows, generated, scored):
        group = behavior[judgment["population"]]
        indices = [i for i, event in enumerate(new["events"]) if "available_source_schema" in event["observation"]]
        if not indices:
            group["untriggered_questions"] += 1
            require({k: v for k, v in old.items() if k != "provenance"} ==
                    {k: v for k, v in new.items() if k != "provenance"}, "Untriggered episode differs")
            group["untriggered_identical_except_provenance"] += 1
            continue
        first = indices[0]
        require(old["messages"][:3 + 2*first] == new["messages"][:3 + 2*first], "Pre-feedback messages differ")
        require(old["events"][:first] == new["events"][:first], "Pre-feedback events differ")
        before, after = old["events"][first], new["events"][first]
        require({k: v for k, v in before.items() if k != "observation"} ==
                {k: v for k, v in after.items() if k != "observation"}, "Trigger action differs")
        require(before["observation"] == {k: v for k, v in after["observation"].items() if k != "available_source_schema"},
                "Trigger original observation differs")
        scans = [e for e in new["events"][first + 1:] if e.get("arguments", {}).get("function") == "Scan"]
        group.update({"triggered_questions": 1, "feedback_events": len(indices), "prefix_through_trigger_action_identical": 1,
                      "triggered_correct": int(judgment["correct"]), "post_feedback_scan_calls": len(scans),
                      "post_feedback_nonempty_scan_calls": sum(e["observation"].get("ok") and e["observation"].get("row_count", 0) > 0 for e in scans)})
    mirror = read(ROOT / "local_mirror_status.json")
    require(mirror["status"] == "completed" and mirror["all_output_hashes_match"] is True, "Backup incomplete")
    require(mirror["complete_sha256"] == sha(ROOT / "complete.json"), "Backup terminal identity differs")
    totals = Counter()
    for group in behavior.values():
        totals.update(group)
    require(paired == {"corrected": 0, "regressed": 0} and totals["untriggered_identical_except_provenance"] == 94
            and totals["triggered_questions"] == totals["feedback_events"] == totals["prefix_through_trigger_action_identical"] == 14
            and totals["triggered_correct"] == totals["post_feedback_scan_calls"] == totals["post_feedback_nonempty_scan_calls"] == 0,
            "Fixed-run behavioral conclusion differs")
    manifest_path = generation["split_manifest"]
    bind(manifest_path, generation["split_sha256"])
    manifest = read(manifest_path)
    coverage = {}
    for split in ("train", "dev"):
        descriptor = manifest["splits"][split]
        for key in ("questions", "references", "metadata", "catalog"):
            bind(descriptor[key]["path"], descriptor[key]["sha256"])
        refs, meta = rows(descriptor["references"]["path"]), rows(descriptor["metadata"]["path"])
        require([r["id"] for r in refs] == descriptor["ids"], "Frozen program coverage differs")
        if split == "train":
            coverage["synthetic_train"] = program_coverage(refs, meta)
        else:
            for origin in ("synthetic", "real_development"):
                selected = [(r, m) for r, m in zip(refs, meta) if (m["origin"] == "synthetic") == (origin == "synthetic")]
                coverage[origin + ("_development" if origin == "synthetic" else "")] = program_coverage(
                    [r for r, _ in selected], [m for _, m in selected])
    job = read(JOB)
    require(job["status"] == "completed" and job["gpus"] == [0], "Unexpected GPU terminal record")
    cost = (job["finished_at"] - job["started_at"]) * len(job["gpus"])
    budget = read(ROOT / "generation.complete.json")["budget"]
    require(math.isclose(cost, job["gpu_seconds"], abs_tol=1e-6) and
            math.isclose(cost, budget["attempt_gpu_seconds"], abs_tol=1e-6), "GPU accounting differs")
    require(math.isclose(budget["old_domain_gpu_seconds"] + cost, budget["domain_gpu_seconds"], abs_tol=1e-6), "Domain total differs")
    for path in (SELF, "experiments/radar_domain/schema_feedback_20261205.py", "experiments/radar_domain/catalog_visibility_20261205.py"):
        bind(path)
    return {"schema": "radar_schema_result_review_v1", "status": "passed", "date": "2026-12-06", "questions": 108,
            "score_sha256": sha(ROOT / "score.json"), "source_files_sha256": dict(sorted(checked.items())),
            "overall": counts(scored), "by_population": score["by_population"], "paired_with_catalog_v1": paired,
            "feedback_behavior_by_population": {k: dict(v) for k, v in sorted(behavior.items())},
            "feedback_behavior_total": dict(totals),
            "fixed_reference_program_coverage": coverage, "gpu_cost": {**budget, "attempt_gpu_hours": cost / 3600},
            "local_backup_complete": True, "new_model_predictions_produced_by_review": False, "final_holdout_opened": False,
            "interpretation": "Identical I model: 14 episodes received metadata feedback; none issued another structured Scan or became correct. Synthetic 86/96 and real 0/12 remain unchanged. This is an interface diagnostic, not an A/C recovery-training comparison."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = review()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps({key: report[key] for key in ("status", "questions", "paired_with_catalog_v1",
                       "feedback_behavior_by_population", "gpu_cost")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
