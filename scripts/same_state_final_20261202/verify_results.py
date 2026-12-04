"""Independently reassemble the fixed final tail and recount all 357 questions."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.same_state_completion_20261201.verify_results import descriptor, read, rows, sha, recount
from scripts.same_state_recheck_20261201.verify_results import ARMS

BASE = Path("results/agent_feedback/rebuild_20261130_v2")
V1, V2 = BASE / "same_state_recheck_v1", BASE / "same_state_completion_20261201_v2"
DEFAULT = BASE / "same_state_final_20261202_v3"
JOBS = Path("results/agent_feedback/jobs")
SOURCE_SECONDS = 32667.667358398438
SLICES = ((494, 568), (568, 642), (642, 714))


def expected_fragments(root, arm):
    if arm == "A_20261004":
        return [(V2 / "segments" / (arm + ".jsonl"), 495, 0, [0, 495]),
                *[(root / "tails" / f"{arm}.slice_{i}.jsonl", end-start, start, [1 if i == 0 else 0, end-start])
                  for i, (start, end) in enumerate(SLICES)]]
    n = {"A_20261003": 686, "C_20261003": 570, "C_20261004": 567}[arm]
    start = n // 2 * 2
    return [(V1 / (arm + ".jsonl"), n, 0, [0, n]),
            (V2 / "segments" / (arm + ".jsonl"), 714-start, start, [n-start, 714-start])]


def literal_assembly(arm, item, states, checked):
    """Verify a complete contiguous selection and always retain earlier rows."""
    keys = [(s["id"], s["condition"]) for s in states]
    selected, seen, overlaps = [], {}, []
    for number, fragment in enumerate(item["fragments"]):
        data = rows(descriptor(fragment, checked))
        start, take = fragment["state_start"], fragment["take"]
        if (type(start) is not int or start < 0 or len(data) != fragment["rows"]
                or len(take) != 2 or any(type(i) is not int for i in take) or not 0 <= take[0] <= take[1] <= len(data)
                or [(r["id"], r["condition"]) for r in data] != keys[start:start+len(data)]
                or any(r.get("arm") != arm for r in data)):
            raise ValueError("Fragment coverage, range or arm differs")
        for index, row in enumerate(data):
            global_index = start + index
            if global_index in seen:
                earlier, original = seen[global_index]
                overlaps.append({"global_index": global_index, "earlier_fragment": earlier,
                    "later_fragment": number, "equal": original == row, "policy": "keep_earlier"})
                if take[0] <= index < take[1]: raise ValueError("A later fragment cannot replace an earlier state")
            else:
                seen[global_index] = (number, row)
        part = data[take[0]:take[1]]
        if [(r["id"], r["condition"]) for r in part] != keys[len(selected):len(selected)+len(part)]:
            raise ValueError("Selected ranges must retain every state in fixed order")
        selected.extend(part)
    if len(selected) != len(states) or overlaps != item["overlap_checks"]:
        raise ValueError("Incomplete assembly or incorrect overlap diagnosis")
    actual = rows(descriptor(item["assembled"], checked))
    if item["assembled"]["rows"] != len(states) or actual != selected:
        raise ValueError("Complete predictions differ from literal source selection")
    return actual


def verify(root):
    mirror, sequence = read(root / "local_mirror_status.json"), read(root / "sequence_status.json")
    if (mirror.get("status") != "completed" or mirror.get("all_result_hashes_match") is not True
            or sequence.get("status") != "completed" or sequence.get("phase") != "analysis_completed"):
        raise ValueError("Wait for complete analysis and its verified local mirror")
    checked = {}
    for name, expected in mirror["final_result_hashes"].items():
        descriptor({"path": str(root / name), "sha256": expected}, checked)
    plan = read(root / "plan.json")
    if plan.get("schema") != "same_state_final_plan_v3": raise ValueError("Explicit final-tail plan required")
    for path, expected in plan["inputs_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    audit = read(descriptor(plan["source_audit"], checked))
    if (audit.get("schema") != "same_state_final_source_audit_v3" or audit.get("A2_prefix_rows") != 495
            or audit.get("all_server_local_hashes_match") is not True):
        raise ValueError("The pre-registered terminal source audit differs")
    for path, expected in audit["source_files_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    source_jobs = [JOBS / (V1.name + "_" + suffix + ".json") for suffix in
                   ("probe_A_20261003", "collect_0", "collect_1", "resume_A_20261003", "resume_C_20261003", "resume_C_20261004")]
    source_jobs += [JOBS / f"{V2.name}_segment_{arm}.json" for arm in ARMS]
    source_seconds = 0.
    for path in source_jobs:
        job = read(path)
        if (job.get("finished_at") is None or len(job.get("gpus", [])) != 1
                or not math.isfinite(job["gpu_seconds"]) or job["gpu_seconds"] < 0
                or not math.isclose(job["gpu_seconds"], job["finished_at"]-job["started_at"], abs_tol=.001)):
            raise ValueError("Original source jobs must remain terminal and correctly accounted")
        source_seconds += job["gpu_seconds"]; checked[str(path)] = sha(path)
    if not math.isclose(source_seconds, SOURCE_SECONDS, abs_tol=.001):
        raise ValueError("The complete original and V2 source fees differ")
    manifest = read(root / "assembly_manifest.json")
    if (manifest.get("schema") != "same_state_final_assembly_v3" or set(manifest["arms"]) != set(ARMS)
            or manifest.get("source_v1") != str(V1) or manifest.get("source_v2") != str(V2)):
        raise ValueError("All fixed original sources and four arms are required")
    state_path = descriptor(manifest["source_states"], checked)
    cohort_path = descriptor(manifest["source_cohort"], checked)
    if state_path != V1 / "cohort.states.jsonl" or cohort_path != V1 / "cohort.json":
        raise ValueError("The original fixed cohort must remain intact")
    states, cohort = rows(state_path), read(cohort_path)
    if (len(states) != 714 or cohort["eligible_pairs"] != 357 or cohort["source_questions"] != 2400
            or [s["id"] for s in states[::2]] != cohort["eligible_ids"]):
        raise ValueError("Complete original question/state coverage is required")
    predictions = {}
    for arm in ARMS:
        item = manifest["arms"][arm]
        observed = [(Path(f["path"]), f["rows"], f["state_start"], f["take"]) for f in item["fragments"]]
        if observed != expected_fragments(root, arm): raise ValueError("The fixed source ranges were changed")
        predictions[arm] = literal_assembly(arm, item, states, checked)
    binding = read(root / "execution_binding.json")
    if (binding.get("schema") != "same_state_execution_binding_v1" or binding.get("ready") is not True
            or binding.get("derived_from_fragments") is not True or binding.get("states_sha256") != sha(state_path)
            or binding.get("protocol_sha256") != sha(root / "plan.json")):
        raise ValueError("Explicit derived complete execution binding required")
    complete = read(root / "tails.complete.json")
    expected_outputs = {str(p) for i in range(3) for p in
        (root / "tails" / f"A_20261004.slice_{i}.jsonl", root / "tails" / f"A_20261004.slice_{i}.runtime.json",
         JOBS / f"{root.name}_A2_slice_{i}.json")}
    if set(complete["outputs_sha256"]) != expected_outputs: raise ValueError("Exactly nine actual tail output bindings are required")
    for path, expected in complete["outputs_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    additional = 0.
    for i, interval in enumerate(SLICES):
        path = root / "tails" / f"A_20261004.slice_{i}.jsonl"
        runtime = read(path.with_suffix(".runtime.json"))
        job = read(JOBS / f"{root.name}_A2_slice_{i}.json")
        if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason")
                or len(job.get("gpus", [])) != 1 or not math.isfinite(job["gpu_seconds"]) or job["gpu_seconds"] < 0
                or not math.isclose(job["gpu_seconds"], job["finished_at"]-job["started_at"], abs_tol=.001)
                or runtime.get("schema") != "same_state_final_tail_runtime_v3" or runtime.get("status") != "completed"
                or runtime.get("arm") != "A_20261004" or runtime.get("slice_index") != i
                or runtime.get("slice_range") != list(interval) or runtime.get("states") != interval[1]-interval[0]
                or runtime.get("predictions_sha256") != sha(path) or runtime.get("plan_sha256") != sha(root / "plan.json")
                or runtime.get("versions") != binding["versions"]):
            raise ValueError("Actual fixed-range tail job/runtime differs")
        additional += job["gpu_seconds"]
    if additional > 5400 + 1e-6: raise ValueError("Additional completion exceeded its registered allowance")
    for arm in ARMS:
        runtime = read(root / (arm + ".runtime.json"))
        if (runtime.get("schema") != "same_state_final_assembled_runtime_v3" or runtime.get("status") != "completed"
                or runtime.get("derived_from_fragments") is not True or runtime.get("fragment_sources") != manifest["arms"][arm]
                or runtime.get("arm") != arm or runtime.get("states") != 714 or runtime.get("versions") != binding["versions"]
                or runtime.get("binding_sha256") != sha(root / "execution_binding.json")
                or runtime.get("predictions_sha256") != sha(root / (arm + ".jsonl"))):
            raise ValueError("Final runtime must accurately identify all source fragments")
    analysis = read(root / "analysis.complete.json")
    if (analysis.get("evidence_kind") != "real_model" or analysis.get("plan_sha256") != sha(root / "plan.json")
            or set(analysis["outputs_sha256"]) != {str(root / "analysis/summary.json"), str(root / "analysis/question_results.private.jsonl")}
            or not math.isclose(analysis["source_same_state_gpu_seconds"], SOURCE_SECONDS, abs_tol=.001)
            or not math.isclose(analysis["additional_gpu_seconds"], additional, abs_tol=.001)
            or not math.isclose(analysis["same_state_gpu_seconds"], SOURCE_SECONDS+additional, abs_tol=.001)):
        raise ValueError("Complete analysis or combined allocation accounting differs")
    for path, expected in analysis["outputs_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    project = analysis["budget"]["project_gpu_hours"]
    if type(project) not in (int, float) or not math.isfinite(project) or project + 8 > 72 + 1e-9:
        raise ValueError("Keep the project ceiling and domain allowance")
    summary, scored = read(root / "analysis/summary.json"), rows(root / "analysis/question_results.private.jsonl")
    if summary.get("continuation_replay_passed") is not True: raise ValueError("Original execution replay must pass")
    contrasts, means = recount(summary, scored, states, predictions)
    return {"schema": "same_state_final_result_review_v3", "date": "2026-12-04", "status": "passed", "evidence_kind": "real_model",
            "reviewer": "AI /root independent literal assembly and statistical recount", "independent_recompute": True,
            "questions": 357, "assembled_rows": 2856, "retained_prior_unique_rows": 2637, "new_unique_rows": 219,
            "additional_overlap_rows": 1, "contrasts": contrasts, "mean_accuracy_percent": means,
            "source_same_state_gpu_seconds": SOURCE_SECONDS, "additional_gpu_seconds": additional,
            "same_state_gpu_seconds": SOURCE_SECONDS+additional, "project_gpu_hours_from_shared_ledger": project,
            "plan_sha256": sha(root / "plan.json"), "summary_sha256": sha(root / "analysis/summary.json"),
            "question_results_sha256": sha(root / "analysis/question_results.private.jsonl"),
            "analysis_complete_sha256": sha(root / "analysis.complete.json"), "verifier_sha256": sha(__file__),
            "assembly_helper_sha256": sha("scripts/same_state_completion_20261201/verify_results.py"),
            "statistic_helper_sha256": sha("scripts/same_state_recheck_20261201/verify_results.py"),
            "verified_inputs_sha256": checked, "reference_answers_parsed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT); args = parser.parse_args()
    path = args.root / "parent_result_review.json"
    if path.exists(): raise FileExistsError("Keep the completed independent review")
    report = verify(args.root)
    with path.open("x") as stream: json.dump(report, stream, indent=2); stream.write("\n")
    print(json.dumps({k: report[k] for k in ("status", "questions", "contrasts", "same_state_gpu_seconds")}))


if __name__ == "__main__": main()
