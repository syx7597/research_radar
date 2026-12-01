"""Independently recount completed same-state results and their joint bootstrap.

This read-only verifier requires a complete, hash-verified local mirror. It
does not score partial results or import the production analysis implementation.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

ARMS = ("A_20261003", "C_20261003", "A_20261004", "C_20261004")
CONDITIONS = ("clean", "divergent")
NAMES = ("divergent_C_minus_A", "clean_C_minus_A", "difference_of_differences")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def quantile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (position - lo) * (values[hi] - values[lo])


def recompute(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("A complete nonempty unique question inventory is required")
    vectors = []
    for row in rows:
        correct = row["correct"]
        if set(correct) != set(ARMS) or any(set(correct[a]) != set(CONDITIONS) for a in ARMS):
            raise ValueError("Each question must retain all seeds and both conditions")
        if any(type(correct[a][c]) is not int or correct[a][c] not in (0, 1) for a in ARMS for c in CONDITIONS):
            raise ValueError("Binary integer correctness is required")
        d = sum(correct[f"C_{s}"]["divergent"] - correct[f"A_{s}"]["divergent"] for s in (20261003, 20261004)) / 2
        n = sum(correct[f"C_{s}"]["clean"] - correct[f"A_{s}"]["clean"] for s in (20261003, 20261004)) / 2
        vectors.append((d, n, d - n))
    frequencies = Counter(vectors)
    values = sorted(frequencies)
    rng = random.Random(20261018)
    samples = [[], [], []]
    for _ in range(5000):
        draw = rng.choices(values, weights=[frequencies[v] for v in values], k=len(rows))
        for axis in range(3):
            samples[axis].append(100 * sum(v[axis] for v in draw) / len(rows))
    return {name: {"delta_pp": 100 * sum(v[j] for v in vectors) / len(rows),
                   "ci95_pp": [quantile(samples[j], .025), quantile(samples[j], .975)]}
            for j, name in enumerate(NAMES)}


def verify_repair(root):
    admission = read(root / "repair_admission.json")
    status = read(root / "repair_sequence_status.json")
    original = read(root / "sequence_status.json")
    failed = read(root / "resume.failed.json")
    completion = read(root / "resume.complete.json")
    repair = completion.get("operational_repair", {})
    missing = "A_20261004"
    script = Path("scripts/same_state_recheck_20261201/complete_unstarted_arm.py")
    if (original.get("status") != "failed" or original.get("phase") != "resume"
            or len(failed.get("errors", [])) != 1 or failed["errors"][0].get("key") != missing
            or admission.get("schema") != "same_state_unstarted_arm_admission_v1"
            or admission.get("status") != "admitted" or admission.get("missing_arm") != missing
            or admission.get("original_arm_never_started") is not True or admission.get("gpu") != 2
            or admission.get("model_state_or_inference_configuration_changed") is not False
            or admission.get("existing_arms_rerun") is not False
            or admission.get("original_plan_sha256") != sha(root / "plan.json")
            or admission.get("repair_script_sha256") != sha(script)
            or status.get("original_three_arms_and_failed_records_unchanged") is not True
            or status.get("admission_sha256") != sha(root / "repair_admission.json")
            or status.get("analysis_complete_sha256") != sha(root / "analysis.complete.json")
            or repair.get("admission_path") != str(root / "repair_admission.json")
            or repair.get("admission_sha256") != sha(root / "repair_admission.json")
            or repair.get("script") != str(script) or repair.get("script_sha256") != sha(script)
            or repair.get("only_original_unstarted_arm_completed") != missing):
        raise ValueError("Complete explicit unstarted-arm repair provenance required")
    jobs = Path("results/agent_feedback/jobs")
    prefix = root.name + "_resume_"
    before = admission["preserved_before_sha256"]
    required = {str(root / n) for n in ("plan.json", "freeze_record.json", "execution_binding.json", "cohort.json",
                "cohort.states.jsonl", "cohort.ledger.jsonl", "resume.started.json", "resume.failed.json", "sequence_status.json")}
    required.add(str(jobs / (prefix + missing + ".supervisor.log")))
    for arm in ARMS:
        if arm != missing:
            required.update(map(str, (root / (arm + ".jsonl"), root / (arm + ".runtime.json"), jobs / (prefix + arm + ".json"))))
    if set(before) != required: raise ValueError("All preserved three-arm and failure evidence is required")
    for path, expected in before.items():
        if sha(path) != expected: raise ValueError("Pre-repair evidence changed: " + path)
    absent = {str(root / (missing + ".jsonl")), str(root / (missing + ".runtime.json")),
              str(jobs / (prefix + missing + ".json")), str(jobs / (prefix + missing + ".log"))}
    if set(admission.get("absent_before_start", [])) != absent:
        raise ValueError("Original A2 absence inventory differs")
    expected_outputs = {str(p) for arm in ARMS for p in
                        (root / (arm + ".jsonl"), root / (arm + ".runtime.json"), jobs / (prefix + arm + ".json"))}
    if set(completion["outputs_sha256"]) != expected_outputs:
        raise ValueError("Exactly twelve complete four-arm output bindings required")
    for path, expected in completion["outputs_sha256"].items():
        if sha(path) != expected: raise ValueError("Repaired completion output changed: " + path)
    job = read(jobs / (prefix + missing + ".json"))
    if (job.get("status") != "completed" or job.get("returncode") != 0 or job.get("stop_reason")
            or job.get("gpus") != [2] or job.get("started_at", 0) < admission["admitted_at"]
            or job.get("supervisor_pid") != status.get("supervisor_pid")
            or job.get("plan_sha256") != sha(root / "plan.json")):
        raise ValueError("The original missing arm did not complete under the registered repair")
    return {"missing_arm": missing, "preserved_files": len(before),
            "admission_sha256": sha(root / "repair_admission.json"),
            "completion_sha256": sha(root / "resume.complete.json"), "original_failed_records_preserved": True}


def verify(root, *, repair=False):
    mirror = read(root / ("local_repair_mirror_status.json" if repair else "local_mirror_status.json"))
    sequence = read(root / ("repair_sequence_status.json" if repair else "sequence_status.json"))
    if (mirror.get("status") != "completed" or mirror.get("all_result_hashes_match") is not True
            or sequence.get("status") != "completed" or sequence.get("phase") != "analysis_completed"):
        raise ValueError("Wait for complete analysis and its verified local mirror")
    required = {"plan.json", "analysis.complete.json", "execution_binding.json", "cohort.json",
                "cohort.states.jsonl", "analysis/summary.json", "analysis/question_results.private.jsonl"}
    required.update(a + ".jsonl" for a in ARMS)
    hashes = mirror["final_result_hashes"]
    if not required <= set(hashes):
        raise ValueError("The completed mirror must include the entire cohort and all arms")
    for name, expected in hashes.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or sha(root / path) != expected:
            raise ValueError("Mirror identity mismatch: " + name)
    repair_evidence = verify_repair(root) if repair else None
    complete = read(root / "analysis.complete.json")
    if complete.get("evidence_kind") != "real_model" or complete["plan_sha256"] != sha(root / "plan.json"):
        raise ValueError("Completed production analysis binding required")
    if set(complete["outputs_sha256"]) != {str(root / "analysis/summary.json"), str(root / "analysis/question_results.private.jsonl")}:
        raise ValueError("Analysis output inventory differs")
    for path, expected in complete["outputs_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Analysis output binding differs: " + path)
    cohort, summary = read(root / "cohort.json"), read(root / "analysis/summary.json")
    rows = read_rows(root / "analysis/question_results.private.jsonl")
    states = read_rows(root / "cohort.states.jsonl")
    ids = [r["id"] for r in rows]
    if (cohort["source_questions"] != 2400 or cohort["eligible_pairs"] != len(rows)
            or cohort["eligible_ids"] != ids or summary["questions"] != len(rows)
            or [s["id"] for s in states[::2]] != ids or len(states) != 2 * len(rows)
            or summary.get("continuation_replay_passed") is not True):
        raise ValueError("Full fixed cohort/replay coverage differs")
    computed = recompute(rows)
    for name, metrics in computed.items():
        if any(metrics[k] != summary["contrasts"][name][k] for k in metrics):
            raise ValueError("Joint contrast differs: " + name)
    means = {}
    state_keys = [(s["id"], s["condition"]) for s in states]
    for arm in ARMS:
        predictions = read_rows(root / (arm + ".jsonl"))
        if [(r["id"], r["condition"]) for r in predictions] != state_keys:
            raise ValueError("Incomplete or reordered arm: " + arm)
        for condition in CONDITIONS:
            data = [r for r in predictions if r["condition"] == condition]
            expected = summary["arms"][arm][condition]
            if (sum(r["correct"][arm][condition] for r in rows) != expected["correct"]
                    or sum(r["prediction"] is not None for r in data) != expected["finished"]
                    or dict(Counter(r["stop_reason"] for r in data)) != expected["stop_reasons"]):
                raise ValueError("Correct/finished/stop recount differs")
            for cost, value in expected["costs"].items():
                counts = [r[cost] for r in data]
                actual = {"total": sum(counts), "mean": sum(counts)/len(rows), "p95": quantile(counts, .95)}
                if actual != value: raise ValueError("Cost recount differs")
    for seed in (20261003, 20261004):
        for condition in CONDITIONS:
            counts = Counter((r["correct"][f"A_{seed}"][condition], r["correct"][f"C_{seed}"][condition]) for r in rows)
            actual = {"both_correct": counts[1, 1], "both_wrong": counts[0, 0],
                      "corrected": counts[0, 1], "regressed": counts[1, 0],
                      "delta_pp": 100 * (counts[0, 1]-counts[1, 0])/len(rows)}
            if actual != summary["per_seed_paired_outcomes"][str(seed)][condition]:
                raise ValueError("Per-seed paired recount differs")
    for condition in CONDITIONS:
        means[condition] = {group: 100 * sum(summary["arms"][f"{group}_{seed}"][condition]["correct"]
                              for seed in (20261003, 20261004)) / (2*len(rows)) for group in ("A", "C")}
    return {"schema": "same_state_independent_result_review_v1", "status": "passed", "date": "2026-12-01",
            "reviewer": "AI /root independent stdlib script", "evidence_kind": "real_model",
            "source_files_verified": len(hashes), "source_questions": 2400, "questions": len(rows),
            "continuation_rows": 8 * len(rows), "contrasts": computed, "mean_accuracy_percent": means,
            "plan_sha256": sha(root / "plan.json"), "analysis_sha256": sha(root / "analysis/summary.json"),
            "summary_sha256": sha(root / "analysis/summary.json"),
            "analysis_complete_sha256": sha(root / "analysis.complete.json"), "independent_recompute": True,
            "operational_repair": repair_evidence,
            "question_results_sha256": sha(root / "analysis/question_results.private.jsonl"),
            "verifier_sha256": sha(__file__), "original_analysis_functions_imported": False,
            "scope": "Recounts complete scored rows, costs and paired statistics; production Linux replay supplies execution verification."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1"))
    parser.add_argument("--repair", action="store_true", help="Verify the explicit unstarted-arm repair as well as the original failed launch")
    args = parser.parse_args()
    destination = args.root / "parent_result_review.json"
    if destination.exists(): raise FileExistsError("Keep the completed result review")
    report = verify(args.root, repair=args.repair)
    with destination.open("x") as stream:
        json.dump(report, stream, indent=2); stream.write("\n")
    print(json.dumps({"status": report["status"], "questions": report["questions"], "contrasts": report["contrasts"]}))


if __name__ == "__main__":
    main()
