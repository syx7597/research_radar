"""Complete baseline recount and a CPU-only empty-feedback invariance audit."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from experiments.radar_domain.table_evaluation import aggregate
from experiments.radar_domain.table_runtime import sha, verify_files
from experiments.radar_domain.table_runtime_executor import TableRuntimeExecutor
from experiments.radar_domain.table_program import compact, execute_response
from experiments.radar_domain.schema_feedback_20261205 import SchemaFeedbackEpisode

ROOT = Path("results/radar_domain/catalog_dev_20261205_v1")


def main():
    output = ROOT / "result_review.json"
    if output.exists():
        raise FileExistsError("Keep previous review")
    read = lambda p: json.loads(Path(p).read_text())
    report = read(ROOT / "score.json")
    generation = read(report["generation"]["path"])
    bindings = {**read(ROOT / "generation.complete.json")["outputs_sha256"],
                **read(ROOT / "complete.json")["outputs_sha256"]}
    bindings.update({str(ROOT / n): sha(ROOT / n) for n in ("score.json", "complete.json")})
    for key in ("rollouts", "references", "metadata", "questions", "catalog"):
        spec = generation[key]
        bindings[spec["path"]] = spec["sha256"]
    bindings[report["generation"]["path"]] = report["generation"]["sha256"]
    verify_files(bindings)
    rows = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines()]
    predictions = rows(generation["rollouts"]["path"])
    scored = rows(report["private_scored_rows"]["path"])
    metadata = rows(generation["metadata"]["path"])
    questions = rows(generation["questions"]["path"])
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)) == 108
    assert all([r["id"] for r in x] == ids for x in (predictions, scored, metadata))
    assert aggregate(scored) == report["overall"]
    for population, expected in report["by_population"].items():
        assert aggregate([r for r in scored if r["population"] == population]) == expected
    catalog = read(generation["catalog"]["path"])
    executor = TableRuntimeExecutor(catalog)
    counts = defaultdict(Counter)
    for row, meta in zip(predictions, metadata):
        c = counts[meta["origin"]]
        c["questions"] += 1
        episode, triggered = SchemaFeedbackEpisode(executor), False
        for i, event in enumerate(row["events"]):
            observation = execute_response(episode, row["messages"][2 + 2*i]["content"])
            copy = deepcopy(observation)
            extra = copy.pop("available_source_schema", None)
            assert copy == event["observation"], row["id"]
            if extra is not None:
                triggered = True
                c["feedback_eligible_scan_events"] += 1
            if event["arguments"].get("function") == "Scan":
                c["scan_events"] += 1
                c["scan_rejected"] += int(not observation["ok"])
                c["scan_nonempty"] += int(observation["ok"] and observation.get("row_count", 0) > 0)
            c["events_identical_except_added_metadata"] += 1
        assert episode.answer == row["answer"] and episode.calls == row["calls"], row["id"]
        c["episodes_with_identical_answer_and_call_count"] += 1
        c["questions_eligible_for_feedback"] += int(triggered)
    code = ["scripts/radar_restart_20261205/review_catalog_results.py",
            "experiments/radar_domain/schema_feedback_20261205.py",
            "experiments/radar_domain/catalog_visibility_20261205.py",
            "experiments/radar_domain/table_program.py",
            "experiments/radar_domain/table_runtime_executor.py"]
    bindings.update({p: sha(p) for p in code})
    value = {"schema": "radar_catalog_result_review_v1", "status": "passed", "date": "2026-12-05",
        "questions": 108, "score_sha256": sha(ROOT / "score.json"), "source_files_sha256": bindings,
        "by_population": report["by_population"], "cpu_fixed_action_audit": dict(counts),
        "new_model_predictions_produced_by_audit": False, "final_holdout_opened": False,
        "interpretation": "Source-directory intervention improved synthetic dev from 0/96 to 86/96; real dev remains 0/12. This is unchanged-model interface evidence.",
        "next_intervention": "One same-I full-dev evaluation with metadata after accepted empty Scan; initial prompt/query semantics/scoring unchanged."}
    with output.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": "passed", "cpu_fixed_action_audit": dict(counts)}))


if __name__ == "__main__":
    main()
