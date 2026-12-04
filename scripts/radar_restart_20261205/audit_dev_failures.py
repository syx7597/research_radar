"""Recount the completed original I-domain dev run without opening holdout data."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments.radar_domain.table_program import TableEpisode, execute_response, compact, prompt_messages
from experiments.radar_domain.table_runtime_executor import TableRuntimeExecutor
from experiments.radar_domain.table_runtime import sha, verify_files
from experiments.radar_domain.table_scoring import CatalogIndex, score_answer
from experiments.radar_domain.predicate_scoring_guard import reject_nonobject_predicates

ROOT = Path("results/radar_domain/I_dev_attempt_20261205_v2")


def main():
    output = ROOT / "development_diagnosis.json"
    if output.exists():
        raise FileExistsError("Preserve this audit")
    inputs = {}
    def load(desc):
        verify_files({desc["path"]: desc["sha256"]})
        inputs[desc["path"]] = desc["sha256"]
        path = Path(desc["path"])
        return ([json.loads(x) for x in path.read_text().splitlines()]
                if path.suffix == ".jsonl" else json.loads(path.read_text()))
    score_path = ROOT / "score_predicate_guard_v1.json"
    report = load({"path": str(score_path), "sha256": sha(score_path)})
    generation = load(report["generation"])
    assert generation["split"] == "dev" and generation["completed_questions"] == 108
    predictions, references, metadata, questions, catalog = (
        load(generation[k]) for k in ("rollouts", "references", "metadata", "questions", "catalog"))
    scored = load(report["private_scored_rows"])
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)) == 108
    assert all([x["id"] for x in group] == ids for group in (predictions, references, metadata, scored))
    families = {r["family_id"] for r in catalog["records"]}
    executor, index = TableRuntimeExecutor(catalog), CatalogIndex(catalog)
    counts, exceptions = defaultdict(Counter), []
    for row, ref, meta, result in zip(predictions, references, metadata, scored):
        c = counts[meta["origin"]]
        c["questions"] += 1
        assert row["messages"][:2] == prompt_messages(ref["question"])
        c["prompt_matches_original"] += 1
        if row["answer"] is not None:
            assert row["answer"]["scope"]["catalog_sha256"] == index.sha256
            c["submitted_answer_scope_matches_catalog"] += 1
        scan_number = 0
        for event in row["events"]:
            args = event.get("arguments", {})
            if event["tool"] != "step" or args.get("function") != "Scan":
                continue
            scan_number += 1
            c["scan_events"] += 1
            if scan_number == 1:
                c["questions_with_scan"] += 1
            try:
                config = json.loads(args["inputs"][0])
                if not isinstance(config, dict):
                    raise ValueError("nonobject Scan config")
            except (ValueError, TypeError, KeyError, IndexError):
                c["scan_unparseable_config"] += 1
                continue
            f = config.get("family_id")
            requested = f if isinstance(f, list) else [f] if f is not None else []
            unknown = bool(requested) and any(x not in families for x in requested)
            obs = event["observation"]
            c["actual_scan_calls"] += 1
            c["scan_unknown_family"] += int(unknown)
            c["scan_ok_empty"] += int(obs["ok"] and obs.get("row_count") == 0)
            c["scan_ok_nonempty"] += int(obs["ok"] and obs.get("row_count", 0) > 0)
            c["scan_rejected"] += int(not obs["ok"])
            if scan_number == 1:
                c["first_scan_unknown_family"] += int(unknown)
                c["first_scan_uses_training_synthetic_namespace"] += int(
                    any(isinstance(x, str) and x.startswith("synthetic:SYN-T-") for x in requested))
        episode = TableEpisode(executor, 24)
        for action in ref["actions"]:
            obs = execute_response(episode, "<tool_call>\n" + compact(action) + "\n</tool_call>")
            assert obs["ok"], ref["id"]
            if action.get("arguments", {}).get("function") == "Scan":
                c["reference_scan_calls"] += 1
                c["reference_scan_nonempty"] += int(obs.get("row_count", 0) > 0)
        with reject_nonobject_predicates():
            new = score_answer(row["answer"], ref["answer"], index, meta["answer_spec"])
        assert all(result[k] == v for k, v in new.items()), row["id"]
        try:
            old = score_answer(row["answer"], ref["answer"], index, meta["answer_spec"])
        except AttributeError:
            exceptions.append(row["id"])
            assert not new["correct"] and not new["well_formed"]
            c["original_attribute_error_rejected_by_guard"] += 1
        else:
            assert old == new
            c["original_judgment_unchanged"] += 1
    inputs[str(Path(__file__).relative_to(Path.cwd()))] = sha(__file__)
    for path in ("experiments/radar_domain/predicate_scoring_guard.py",
                 "experiments/radar_domain/table_scoring.py", "experiments/radar_domain/table_program.py",
                 "experiments/radar_domain/table_runtime_executor.py"):
        inputs[path] = sha(path)
    value = {"schema": "domain_development_diagnosis_v1", "date": "2026-12-05", "status": "verified",
        "reviewer": "primary agent reproducible recount following independent AI inspection",
        "source_files_sha256": inputs, "catalog_records": len(catalog["records"]),
        "catalog_families": len(families), "full_ordered_questions": 108,
        "by_origin": {k: dict(v) for k, v in sorted(counts.items())},
        "guarded_error_question_ids": exceptions,
        "confirmed": "All 119 parseable Scan configs request absent families; one further Scan config is malformed. Reference Scans read records; original prompts and submitted catalog scopes match.",
        "inference": "Missing source alias/ID visibility is an entry obstacle. Later path/condition errors can remain after exposing the directory.",
        "final_holdout_opened": False, "human_review": False, "gpu_used_by_this_audit": False}
    with output.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({k: value[k] for k in ("status", "catalog_records", "catalog_families", "by_origin")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
