"""Pure CPU aggregate fixtures for final report formulas and text rendering."""
from contextlib import ExitStack
from copy import deepcopy
import csv
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.same_state_final_20261202 import export_report as report


class SameStateFinalExportMetricsTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for target in ("builtins.open", "io.open"):
            self.stack.enter_context(patch(target, side_effect=AssertionError("Pure export fixture attempted file I/O")))
        self.stack.enter_context(patch.object(Path, "open", side_effect=AssertionError("Pure export fixture attempted file I/O")))
        # D seed effects cancel; N seed effects have opposite signs and do not cancel.
        counts = {"A_20261003": {"clean": (100, 130), "divergent": (110, 140)},
                  "C_20261003": {"clean": (120, 160), "divergent": (100, 150)},
                  "A_20261004": {"clean": (200, 220), "divergent": (180, 200)},
                  "C_20261004": {"clean": (190, 210), "divergent": (190, 220)}}
        arms = {}
        for arm_index, arm in enumerate(report.ARMS):
            arms[arm] = {}
            for condition_index, condition in enumerate(("clean", "divergent")):
                index = 2 * arm_index + condition_index
                correct, finished = counts[arm][condition]
                totals = {"continuation_calls": 1071 + index, "invalid_calls": 178 + index,
                          "input_tokens": 10000 + 100 * index, "generated_tokens": 2000 + index}
                totals["total_tokens"] = totals["input_tokens"] + totals["generated_tokens"]
                arms[arm][condition] = {"questions": 357, "correct": correct, "finished": finished,
                    "stop_reasons": {"finished": finished, "context_budget": 357 - finished},
                    "costs": {name: {"total": total, "mean": total / 357, "p95": total / 357 + 1}
                              for name, total in totals.items()}}
        self.bundle = {"evidence_kind": "cpu_fixture",
            "summary": {"schema": "same_state_analysis_v1", "evidence_kind": "cpu_fixture",
                "questions": 357, "continuation_replay_passed": True, "arms": arms,
                "bootstrap": {"replicates": 5000, "seed": 20261018, "unit": "question", "confidence_level": .95}},
            "cohort": {"schema": "same_state_cohort_v1", "evidence_kind": "cpu_fixture",
                "source_questions": 2400, "eligible_pairs": 357, "replay_accepted_pairs": 400,
                "counts": {"accepted": 357, "reference_token_budget": 43,
                           "free_run_answer_correct": 1700, "no_shared_successful_prefix": 300},
                "all_source_questions_accounted_for": True, "all_source_rollouts_replayed": True,
                "AC_predictions_used": False},
            "complete": {"evidence_kind": "cpu_fixture", "source_same_state_gpu_seconds": 7200.5,
                         "additional_gpu_seconds": 1800.25, "same_state_gpu_seconds": 9000.75},
            "review": {"evidence_kind": "cpu_fixture", "source_same_state_gpu_seconds": 7200.5,
                       "additional_gpu_seconds": 1800.25, "same_state_gpu_seconds": 9000.75}}
        self.set_contrasts(self.bundle, ([-2.75, 3.125], [-1.8, 5.6], [-4.3, 1.1]))

    @staticmethod
    def set_contrasts(bundle, intervals):
        arms = bundle["summary"]["arms"]
        difference = {condition: 100 * sum(arms[f"C_{seed}"][condition]["correct"] - arms[f"A_{seed}"][condition]["correct"]
                                         for seed in (20261003, 20261004)) / 714
                      for condition in ("clean", "divergent")}
        estimates = (difference["divergent"], difference["clean"], difference["divergent"] - difference["clean"])
        contrasts = {name: {"delta_pp": value, "ci95_pp": list(interval), "questions": 357}
                     for name, value, interval in zip(report.CONTRASTS, estimates, intervals)}
        bundle["summary"]["contrasts"] = contrasts
        bundle["review"]["contrasts"] = deepcopy(contrasts)

    def test_each_arm_condition_uses_357_for_accuracy_and_completion(self):
        data = report.metrics(self.bundle)
        self.assertEqual(len(data["results"]), 8)
        for row in data["results"]:
            condition = "clean" if row["condition"] == "N" else "divergent"
            source = self.bundle["summary"]["arms"][row["arm"]][condition]
            self.assertEqual(row["questions"], 357)
            self.assertEqual(row["accuracy_percent"], 100 * source["correct"] / 357)
            self.assertEqual(row["completion_percent"], 100 * source["finished"] / 357)
        first = data["results"][0]
        self.assertEqual((first["correct"], first["finished"]), (100, 130))
        self.assertNotEqual(first["accuracy_percent"], 100 * 100 / 714)
        self.assertNotEqual(first["accuracy_percent"], first["completion_percent"])

    def test_both_seed_effects_are_averaged_and_all_original_intervals_retained(self):
        contrasts = report.metrics(self.bundle)["contrasts"]
        self.assertEqual(contrasts[0]["estimate_pp"], 0)
        self.assertAlmostEqual(contrasts[1]["estimate_pp"], 500 / 357)
        self.assertAlmostEqual(contrasts[2]["estimate_pp"], -500 / 357)
        for row, interval in zip(contrasts, ([-2.75, 3.125], [-1.8, 5.6], [-4.3, 1.1])):
            self.assertEqual([row["ci95_lower_pp"], row["ci95_upper_pp"]], interval)
            self.assertEqual((row["questions"], row["bootstrap_replicates"], row["bootstrap_seed"]), (357, 5000, 20261018))
        self.assertNotEqual(contrasts[2]["ci95_lower_pp"], contrasts[0]["ci95_lower_pp"] - contrasts[1]["ci95_upper_pp"])

    def test_difference_of_differences_accepts_positive_and_negative_200pp(self):
        for direction in (1, -1):
            bundle = deepcopy(self.bundle)
            for arm in report.ARMS:
                is_a = arm.startswith("A")
                for condition in ("clean", "divergent"):
                    correct = (is_a == (condition == "clean")) if direction == 1 else (is_a != (condition == "clean"))
                    bundle["summary"]["arms"][arm][condition].update(correct=357 if correct else 0, finished=357)
            values = (100 * direction, -100 * direction, 200 * direction)
            self.set_contrasts(bundle, [[value, value] for value in values])
            with self.subTest(direction=direction):
                contrasts = report.metrics(bundle)["contrasts"]
                self.assertEqual([row["estimate_pp"] for row in contrasts], list(values))
                self.assertEqual(contrasts[2]["ci95_lower_pp"], 200 * direction)
                self.assertEqual(contrasts[2]["ci95_upper_pp"], 200 * direction)

    def test_wrong_effect_sign_unit_or_changed_review_interval_is_rejected(self):
        for mutation in ("sign", "percent_twice", "review_interval", "too_wide_D", "too_wide_difference"):
            bundle = deepcopy(self.bundle)
            contrasts = bundle["summary"]["contrasts"]
            if mutation == "sign": contrasts["difference_of_differences"]["delta_pp"] *= -1
            elif mutation == "percent_twice": contrasts["clean_C_minus_A"]["delta_pp"] *= 100
            elif mutation == "review_interval": bundle["review"]["contrasts"]["divergent_C_minus_A"]["ci95_pp"] = [-3, 4]
            else:
                key, interval = ("divergent_C_minus_A", [-101, 100]) if mutation == "too_wide_D" else ("difference_of_differences", [-201, 200])
                contrasts[key]["ci95_pp"] = interval
                bundle["review"]["contrasts"][key]["ci95_pp"] = list(interval)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.metrics(bundle)

    def test_cost_means_use_all_357_questions_and_keep_input_generation_sum(self):
        costs = report.metrics(self.bundle)["costs"]
        self.assertEqual(len(costs), 40)
        for row in costs:
            self.assertEqual(row["questions"], 357)
            self.assertEqual(row["mean"], row["total"] / 357)
        indexed = {(r["arm"], r["condition"], r["metric"]): r for r in costs}
        for arm in report.ARMS:
            for condition in ("N", "D"):
                self.assertEqual(indexed[arm, condition, "total_tokens"]["total"],
                                 indexed[arm, condition, "input_tokens"]["total"] + indexed[arm, condition, "generated_tokens"]["total"])
        wrong = deepcopy(self.bundle)
        wrong["summary"]["arms"][report.ARMS[0]]["clean"]["costs"]["continuation_calls"]["mean"] /= 2
        with self.assertRaises(ValueError): report.metrics(wrong)
        wrong = deepcopy(self.bundle)
        total = wrong["summary"]["arms"][report.ARMS[0]]["clean"]["costs"]["total_tokens"]
        total.update(total=100, mean=100 / 357)
        with self.assertRaisesRegex(ValueError, "Total tokens"):
            report.metrics(wrong)

    def test_invalid_denominators_counts_and_nonfinite_costs_are_rejected(self):
        for mutation in ("summary_n", "arm_n", "correct_over_finished", "boolean_count", "nonfinite_mean", "wrong_bootstrap_unit"):
            bundle = deepcopy(self.bundle)
            row = bundle["summary"]["arms"][report.ARMS[0]]["clean"]
            if mutation == "summary_n": bundle["summary"]["questions"] = 714
            elif mutation == "arm_n": row["questions"] = 714
            elif mutation == "correct_over_finished": row["correct"] = row["finished"] + 1
            elif mutation == "boolean_count": row["correct"] = True
            elif mutation == "nonfinite_mean": row["costs"]["input_tokens"]["mean"] = float("nan")
            else: bundle["summary"]["bootstrap"]["unit"] = "state"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.metrics(bundle)

    def test_gpu_seconds_are_actual_and_convert_to_hours_without_double_counting(self):
        fees = report.metrics(self.bundle)["gpu_costs"]
        self.assertEqual([row["phase"] for row in fees], ["historical_V1_V2", "additional_V3", "combined"])
        self.assertEqual([row["gpu_seconds"] for row in fees], [7200.5, 1800.25, 9000.75])
        for row in fees: self.assertEqual(row["gpu_hours"], row["gpu_seconds"] / 3600)
        self.assertAlmostEqual(fees[2]["gpu_hours"], fees[0]["gpu_hours"] + fees[1]["gpu_hours"])
        self.assertNotEqual(fees[1]["gpu_seconds"], 5400)

    def test_fee_review_mismatch_bad_sum_and_extension_over_cap_are_rejected(self):
        for mutation in ("review", "sum", "cap", "negative", "nonfinite"):
            bundle = deepcopy(self.bundle)
            if mutation == "review": bundle["review"]["additional_gpu_seconds"] += 1
            elif mutation == "sum":
                for key in ("complete", "review"): bundle[key]["same_state_gpu_seconds"] += 1
            elif mutation == "cap":
                for key in ("complete", "review"):
                    bundle[key]["additional_gpu_seconds"] = 5401
                    bundle[key]["same_state_gpu_seconds"] = bundle[key]["source_same_state_gpu_seconds"] + 5401
            else:
                for key in ("complete", "review"):
                    bundle[key]["additional_gpu_seconds"] = -1 if mutation == "negative" else float("inf")
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.metrics(bundle)

    def test_cohort_flow_keeps_correct_I_exclusions_distinct_from_failure_reasons(self):
        data = report.metrics(self.bundle)
        flow = {row["stage"]: row for row in data["cohort_flow"]}
        self.assertEqual(flow["fixed_pool"]["count"], 2400)
        self.assertEqual(flow["free_run_answer_correct"]["count"], 1700)
        self.assertEqual(flow["replay_accepted_pairs"]["count"], 400)
        self.assertEqual(flow["eligible_pairs"]["count"], 357)
        self.assertEqual(flow["states_per_arm"]["count"], 714)
        self.assertEqual(flow["retained_four_arm_rows"]["count"], 2856)
        rendered = report.render(data)["REPORT.md"]
        self.assertIn("I自由回答匹配参考答案", rendered)
        self.assertIn("未入选原因分别列示", rendered)
        self.assertIn("统计单位为357个问题", rendered)

    def test_inconsistent_or_result_selected_cohort_is_rejected(self):
        for field, value in (("schema", "other"), ("source_questions", 2401), ("eligible_pairs", 356),
                             ("all_source_questions_accounted_for", False), ("all_source_rollouts_replayed", False),
                             ("AC_predictions_used", True)):
            bundle = deepcopy(self.bundle); bundle["cohort"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): report.metrics(bundle)
        bundle = deepcopy(self.bundle); bundle["cohort"]["counts"]["accepted"] -= 1
        with self.assertRaises(ValueError): report.metrics(bundle)

    def test_csv_preserves_unrounded_numbers_while_markdown_and_tex_only_display_round(self):
        before = deepcopy(self.bundle)
        data = report.metrics(self.bundle)
        content = report.render(data)
        self.assertEqual(set(content), {name + ".csv" for name in data} | {
            "table_results.tex", "table_costs.tex", "table_contrasts.tex", "table_cohort.tex", "table_gpu.tex", "REPORT.md"})
        csv_rows = list(csv.DictReader(io.StringIO(content["results.csv"])))
        self.assertEqual(len(csv_rows), 8)
        self.assertEqual(float(csv_rows[0]["accuracy_percent"]), 100 * 100 / 357)
        self.assertEqual(int(csv_rows[0]["questions"]), 357)
        csv_contrasts = list(csv.DictReader(io.StringIO(content["contrasts.csv"])))
        self.assertEqual(float(csv_contrasts[2]["ci95_lower_pp"]), -4.3)
        self.assertIn(f"{100 * 100 / 357:.2f}", content["REPORT.md"])
        self.assertIn("5,400", content["REPORT.md"])
        self.assertIn("1800.250", content["REPORT.md"])
        self.assertEqual(self.bundle, before)

    def test_latex_rows_end_with_two_backslashes_and_reserved_characters_are_escaped(self):
        escaped = report.tex_escape("\\&%$#_{}~^")
        self.assertEqual(escaped, r"\textbackslash{}\&\%\$\#\_\{\}\textasciitilde{}\textasciicircum{}")
        table = report.tex_table("CPU & percent % cost_1", "tab:cpu_fixture", ["A&B", "Rate (%)"], [["q_1", "{x} # $ ~ ^ \\"]])
        self.assertIn(r"\caption{CPU \& percent \% cost\_1}", table)
        self.assertIn(r"A\&B", table)
        self.assertIn(r"Rate (\%)", table)
        self.assertIn(r"q\_1", table)
        tables = [table] + [value for name, value in report.render(report.metrics(self.bundle)).items() if name.endswith(".tex")]
        for text in tables:
            rows = [line for line in text.splitlines() if " & " in line]
            self.assertTrue(rows)
            self.assertTrue(all(line.endswith(r"\\") for line in rows))
            self.assertNotIn(r"\\n", text)
            self.assertIn("\\toprule\n", text)
            self.assertIn("\\bottomrule\n", text)


if __name__ == "__main__":
    unittest.main()
