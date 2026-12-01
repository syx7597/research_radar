"""Independently reconstruct all four state outputs and recount final statistics.

The completed original prefixes always take precedence. An overlapping row
generated to restore an even pair is diagnostic only. No reference answer is
parsed by this verifier; the original Linux analyzer supplies scored rows.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.same_state_recheck_20261201.verify_results import ARMS, CONDITIONS, recompute, quantile

OLD = Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1")
DEFAULT = OLD.parent / "same_state_completion_20261201_v2"
JOBS = Path("results/agent_feedback/jobs")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def descriptor(entry, checked):
    path = Path(entry["path"])
    if path.is_absolute() or ".." in path.parts or sha(path) != entry["sha256"]:
        raise ValueError("Changed or invalid source descriptor")
    checked[str(path)] = entry["sha256"]
    return path


def assemble_arm(arm, item, states, old_root, checked):
    prefix, segment, output = item["prefix"], item["segment"], item["assembled"]
    n = prefix["rows"]
    if type(n) is not int or not 0 <= n <= len(states): raise ValueError("Invalid preserved prefix length")
    expected_old = old_root / (arm + ".jsonl")
    if prefix["path"] is None:
        if n or prefix["sha256"] is not None or expected_old.exists(): raise ValueError("Unexpected missing-prefix declaration")
        original = []
    else:
        if Path(prefix["path"]) != expected_old: raise ValueError("Use the actual original arm prefix")
        original = rows(descriptor(prefix, checked))
    if len(original) != n: raise ValueError("Every complete original row must be retained")
    pair_start = n // 2 * 2
    skip = n - pair_start
    if (item["pair_start"] != pair_start or item["skip_overlap"] != skip
            or item["selected_suffix_count"] != len(states) - n):
        raise ValueError("Prefix length alone must determine the remaining states")
    continuation = rows(descriptor(segment, checked))
    actual = rows(descriptor(output, checked))
    keys = [(s["id"], s["condition"]) for s in states]
    if ([(r["id"], r["condition"]) for r in original] != keys[:n]
            or [(r["id"], r["condition"]) for r in continuation] != keys[pair_start:]
            or segment["rows"] != len(continuation) or output["rows"] != len(states)
            or any(r.get("arm") != arm for r in original + continuation)):
        raise ValueError("Original/segment ordered coverage differs")
    expected = original + continuation[skip:]
    if actual != expected: raise ValueError("Assembly must preserve all original rows and append only missing states")
    overlap = {"rows": skip, "identical": original[pair_start] == continuation[0] if skip else None,
               "selection": "original row retained independently of prediction"}
    if "overlap_equal" in item and item["overlap_equal"] != overlap["identical"]:
        raise ValueError("Overlap diagnostic differs from the literal source rows")
    return actual, overlap


def recount(summary, question_rows, states, predictions):
    ids = [s["id"] for s in states[::2]]
    if ([r["id"] for r in question_rows] != ids or summary["questions"] != len(ids)
            or len(ids) != len(set(ids)) or len(states) != 2 * len(ids)):
        raise ValueError("Scored inventory must cover the full fixed cohort")
    calculated = recompute(question_rows)
    for name, value in calculated.items():
        if any(value[k] != summary["contrasts"][name][k] for k in value):
            raise ValueError("Independent joint bootstrap differs")
    means = {c: {} for c in CONDITIONS}
    for arm in ARMS:
        for condition in CONDITIONS:
            data = [r for r in predictions[arm] if r["condition"] == condition]
            expected = summary["arms"][arm][condition]
            if (expected["questions"] != len(ids)
                    or sum(r["correct"][arm][condition] for r in question_rows) != expected["correct"]
                    or sum(r["prediction"] is not None for r in data) != expected["finished"]
                    or dict(Counter(r["stop_reason"] for r in data)) != expected["stop_reasons"]):
                raise ValueError("Per-arm result recount differs")
            for key, metrics in expected["costs"].items():
                values = [r[key] for r in data]
                actual = {"total": sum(values), "mean": sum(values)/len(ids), "p95": quantile(values, .95)}
                if metrics != actual: raise ValueError("Per-state cost recount differs")
    for seed in (20261003, 20261004):
        for condition in CONDITIONS:
            counts = Counter((r["correct"][f"A_{seed}"][condition], r["correct"][f"C_{seed}"][condition]) for r in question_rows)
            actual = {"both_correct": counts[1, 1], "both_wrong": counts[0, 0], "corrected": counts[0, 1],
                      "regressed": counts[1, 0], "delta_pp": 100 * (counts[0, 1]-counts[1, 0])/len(ids)}
            if actual != summary["per_seed_paired_outcomes"][str(seed)][condition]:
                raise ValueError("Per-seed paired outcome recount differs")
    for condition in CONDITIONS:
        for group in ("A", "C"):
            means[condition][group] = 100 * sum(summary["arms"][f"{group}_{s}"][condition]["correct"]
                                               for s in (20261003, 20261004)) / (2 * len(ids))
    return calculated, means


def verify(root):
    mirror, sequence = read(root / "local_mirror_status.json"), read(root / "sequence_status.json")
    if (mirror.get("status") != "completed" or mirror.get("all_result_hashes_match") is not True
            or sequence.get("status") != "completed" or sequence.get("phase") != "analysis_completed"):
        raise ValueError("Wait for complete four-arm analysis and its verified mirror")
    checked = {}
    for path, expected in mirror["final_result_hashes"].items():
        descriptor({"path": str(root / path), "sha256": expected}, checked)
    plan = read(root / "plan.json")
    if plan.get("schema") != "same_state_completion_plan_v2":
        raise ValueError("Explicit versioned completion plan required")
    for path, expected in plan["inputs_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    audit_path = descriptor(plan["source_audit"], checked)
    audit = read(audit_path)
    if audit.get("schema") != "same_state_completion_source_audit_v1" or audit.get("all_server_local_hashes_match") is not True:
        raise ValueError("The original terminal source audit is required")
    for path, expected in audit["source_files_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    manifest = read(root / "assembly_manifest.json")
    if manifest.get("schema") != "same_state_assembly_v2" or set(manifest.get("arms", {})) != set(ARMS):
        raise ValueError("Explicit complete four-arm assembly manifest required")
    state_path = descriptor(manifest["source_states"], checked)
    cohort_path = descriptor(manifest["source_cohort"], checked)
    if state_path != OLD / "cohort.states.jsonl" or cohort_path != OLD / "cohort.json":
        raise ValueError("The original fixed cohort must be retained")
    states, cohort = rows(state_path), read(cohort_path)
    if (cohort["source_questions"] != 2400 or cohort["eligible_pairs"] != 357 or len(states) != 714
            or [s["id"] for s in states[::2]] != cohort["eligible_ids"]):
        raise ValueError("Full original cohort differs")
    predictions, overlaps = {}, {}
    for arm in ARMS:
        if manifest["arms"][arm]["prefix"]["rows"] != audit["arms"][arm]["prefix_rows"]:
            raise ValueError("Original source-audit prefix count changed")
        predictions[arm], overlaps[arm] = assemble_arm(arm, manifest["arms"][arm], states, OLD, checked)
    binding = read(root / "execution_binding.json")
    if (binding.get("schema") != "same_state_execution_binding_v1" or binding.get("ready") is not True
            or binding.get("derived_from_fragments") is not True or binding.get("states_sha256") != sha(state_path)
            or binding.get("protocol_sha256") != sha(root / "plan.json")):
        raise ValueError("Explicit fragment-derived execution binding required")
    complete = read(root / "segments.complete.json")
    expected_segment_files = {str(root / "segments" / (a + extension)) for a in ARMS for extension in (".jsonl", ".runtime.json")}
    all_segment_files = set(complete["outputs_sha256"])
    job_files = all_segment_files - expected_segment_files
    if not expected_segment_files <= all_segment_files or len(all_segment_files) != 12 or len(job_files) != 4:
        raise ValueError("Exactly four segment predictions, runtimes and jobs are required")
    new_seconds = 0.
    for path, expected in complete["outputs_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    for path in job_files:
        if Path(path).parent != JOBS or not Path(path).name.startswith(root.name + "_"):
            raise ValueError("Unexpected completion job path")
        job = read(path)
        if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason")
                or len(job.get("gpus", [])) != 1 or not math.isfinite(job["gpu_seconds"])
                or job["gpu_seconds"] < 0 or not math.isclose(job["gpu_seconds"], job["finished_at"]-job["started_at"], abs_tol=.001)):
            raise ValueError("Segment job is incomplete or incorrectly accounted")
        new_seconds += job["gpu_seconds"]
    original_seconds = 0.
    source_jobs = ["probe_A_20261003", "collect_0", "collect_1", "resume_A_20261003", "resume_C_20261003", "resume_C_20261004"]
    for suffix in source_jobs:
        path = JOBS / (OLD.name + "_" + suffix + ".json")
        job = read(path)
        if job.get("finished_at") is None or len(job["gpus"]) != 1:
            raise ValueError("Original job ledger is not terminal")
        original_seconds += job["gpu_seconds"]
        checked[str(path)] = sha(path)
    if not math.isclose(original_seconds, 22820.72070837021, abs_tol=.001) or original_seconds + new_seconds > 32700 + 1e-6:
        raise ValueError("The original and new work must fit the same 32700-second allowance")
    for arm in ARMS:
        segment = read(root / "segments" / (arm + ".runtime.json"))
        runtime = read(root / (arm + ".runtime.json"))
        if (segment.get("schema") != "same_state_segment_runtime_v2" or segment.get("status") != "completed"
                or segment.get("arm") != arm or segment.get("states") != manifest["arms"][arm]["segment"]["rows"]
                or segment.get("predictions_sha256") != sha(root / "segments" / (arm + ".jsonl"))
                or segment.get("plan_sha256") != sha(root / "plan.json")
                or segment.get("versions") != binding["versions"]
                or runtime.get("schema") != "same_state_assembled_runtime_v2" or runtime.get("derived_from_fragments") is not True
                or runtime.get("status") != "completed" or runtime.get("arm") != arm or runtime.get("states") != len(states)
                or runtime.get("binding_sha256") != sha(root / "execution_binding.json")
                or runtime.get("predictions_sha256") != sha(root / (arm + ".jsonl")) or runtime.get("versions") != binding["versions"]):
            raise ValueError("Actual segment and derived assembly runtimes must be separately identified")
    analysis = read(root / "analysis.complete.json")
    if (analysis.get("plan_sha256") != sha(root / "plan.json") or analysis.get("evidence_kind") != "real_model"
            or set(analysis["outputs_sha256"]) != {str(root / "analysis/summary.json"), str(root / "analysis/question_results.private.jsonl")}):
        raise ValueError("Bound complete original-analysis outputs required")
    if not math.isclose(analysis["same_state_gpu_seconds"], original_seconds + new_seconds, abs_tol=.001):
        raise ValueError("Independent combined allocation recount differs")
    project_hours = analysis["budget"]["project_gpu_hours"]
    if (type(project_hours) not in (int, float) or not math.isfinite(project_hours)
            or project_hours < 0 or project_hours + 8 > 72 + 1e-9):
        raise ValueError("Project accounting must retain the domain's eight-hour allowance")
    for path, expected in analysis["outputs_sha256"].items():
        descriptor({"path": path, "sha256": expected}, checked)
    summary, scored = read(root / "analysis/summary.json"), rows(root / "analysis/question_results.private.jsonl")
    if summary.get("continuation_replay_passed") is not True: raise ValueError("All four completed outputs must replay")
    calculated, means = recount(summary, scored, states, predictions)
    return {"schema": "same_state_completion_result_review_v2", "date": "2026-12-01", "status": "passed",
            "evidence_kind": "real_model", "reviewer": "AI /root standalone assembly and statistical recount",
            "independent_recompute": True, "questions": len(scored), "assembled_rows": 4*len(states),
            "retained_original_rows": sum(x["prefix"]["rows"] for x in manifest["arms"].values()),
            "selected_new_rows": sum(x["selected_suffix_count"] for x in manifest["arms"].values()),
            "overlap_diagnostics": overlaps, "contrasts": calculated, "mean_accuracy_percent": means,
            "same_state_gpu_seconds": original_seconds + new_seconds, "new_segment_gpu_seconds": new_seconds,
            "project_gpu_hours_from_shared_ledger": project_hours, "reserved_domain_gpu_hours": 8,
            "plan_sha256": sha(root / "plan.json"), "summary_sha256": sha(root / "analysis/summary.json"),
            "question_results_sha256": sha(root / "analysis/question_results.private.jsonl"),
            "analysis_complete_sha256": sha(root / "analysis.complete.json"),
            "verifier_sha256": sha(__file__), "statistic_helper_sha256": sha("scripts/same_state_recheck_20261201/verify_results.py"),
            "verified_inputs_sha256": checked, "reference_answers_parsed": False,
            "scope": "Independent literal reassembly, final-count/cost recount and question-paired bootstrap; original Linux analysis verifies execution and reference answers."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    path = args.root / "parent_result_review.json"
    if path.exists(): raise FileExistsError("Keep the completed independent review")
    result = verify(args.root)
    with path.open("x") as stream:
        json.dump(result, stream, indent=2); stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "questions", "contrasts", "same_state_gpu_seconds")}))


if __name__ == "__main__": main()
