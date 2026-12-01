"""Independently recount the completed reconstruction replication locally."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path("results/agent_feedback/rebuild_20261130_v2/public_recheck_20261201_v1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values, support):
    counts = Counter(values)
    rng = random.Random(20261003)
    n = len(values)
    draws = sorted(100 * sum(rng.choices(support, weights=[counts[x] for x in support], k=n)) / n
                   for _ in range(5000))
    def quantile(p):
        pos = p * (len(draws) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return draws[lo] + (pos - lo) * (draws[hi] - draws[lo])
    return [quantile(.025), quantile(.975)]


def main():
    mirror = json.loads((ROOT / "local_mirror_status.json").read_text())
    assert mirror["status"] == "completed"
    for path, expected in mirror["final_result_hashes"].items():
        assert sha(ROOT / path) == expected, path
    summary = json.loads((ROOT / "analysis/summary.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "analysis/question_results.private.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 2000
    recount = {}
    for arm, expected in summary["arms"].items():
        preds = [json.loads(line) for line in (ROOT / "predictions" / (arm + ".jsonl")).read_text().splitlines()]
        assert [p["id"] for p in preds] == [r["id"] for r in rows]
        correct = sum(r["correct"][arm] for r in rows)
        assert correct == expected["correct"]
        totals = {key: sum(p[key] for p in preds) for key in expected["totals"]}
        assert totals == expected["totals"]
        stops = dict(Counter(p["stop_reason"] for p in preds))
        assert stops == expected["stop_reasons"]
        recount[arm] = {"correct": correct, "totals": totals, "stop_reasons": stops}
    per_seed = []
    pairs = {}
    for seed in (20261003, 20261004):
        a, c = f"A_{seed}", f"C_{seed}"
        diffs = [int(r["correct"][c]) - int(r["correct"][a]) for r in rows]
        per_seed.append(diffs)
        ci = interval(diffs, [-1, 0, 1])
        expected = summary["paired_comparisons"][f"C_vs_A_{seed}"]
        assert ci == expected["statistical_evidence"]["accuracy_delta_pp_ci"]
        counts = Counter((bool(r["correct"][a]), bool(r["correct"][c])) for r in rows)
        outcomes = dict(corrected=counts[False, True], regressed=counts[True, False],
                        both_correct=counts[True, True], both_wrong=counts[False, False], net_corrected=sum(diffs))
        assert outcomes == expected["paired_outcomes"]
        pairs[str(seed)] = {"outcomes": outcomes, "ci": ci}
    averaged = [(x + y) / 2 for x, y in zip(*per_seed)]
    primary = {"delta_pp": 100 * sum(averaged) / len(rows), "ci": interval(averaged, [-1, -.5, 0, .5, 1])}
    assert primary["delta_pp"] == summary["primary"]["accuracy_delta_pp"]
    assert primary["ci"] == summary["primary"]["accuracy_delta_pp_ci"]
    report = {"date": "2026-12-01", "reviewer": "AI /root", "status": "passed",
              "implementation": "Standalone stdlib recount; production statistics functions not imported",
              "source_hashes_verified": len(mirror["final_result_hashes"]), "questions": len(rows),
              "prediction_rows": 8000, "recount": recount, "pairs": pairs, "primary": primary,
              "summary_sha256": sha(ROOT / "analysis/summary.json"),
              "reviewer_script_sha256": sha(Path(__file__)),
              "scope": "Verifies scoring aggregates, cost counters and paired statistics; execution replay is separately recorded by the Linux executor."}
    (ROOT / "parent_result_review.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "source_hashes_verified", "prediction_rows", "primary")}))


if __name__ == "__main__":
    main()
