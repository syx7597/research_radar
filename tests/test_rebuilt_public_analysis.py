"""CPU-only, in-memory fixtures for the rebuilt four-arm statistics and replay.

All answers, questions and trajectories below are synthetic. Fixture reports are
marked cpu_fixture in memory and are never written as evaluation evidence.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback import rebuilt_public_runs as runs
from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages


FIXTURE_KIND = "cpu_fixture"


def fixture_report(function, *args, **kwargs):
    """Run a pure entry with file access forbidden and label its test output."""
    with patch("builtins.open", side_effect=AssertionError("CPU fixture attempted file access")), \
            patch.object(Path, "open", side_effect=AssertionError("CPU fixture attempted file access")):
        result = function(*args, **kwargs)
    report = result[0] if isinstance(result, tuple) else result
    report["evidence_kind"] = FIXTURE_KIND
    return result


class RebuiltPublicAnalysisTest(unittest.TestCase):
    def setUp(self):
        # Keep correctness entirely synthetic; do not load the official scorer.
        equals = lambda answer, prediction: prediction is not None and str(answer) == prediction
        for target in ("experiments.agent_feedback.compare.compare_answers",
                       "experiments.agent_feedback.rebuilt_public_runs.compare_answers"):
            mocked = patch(target, side_effect=equals)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.gold = [{"id": f"fixture_q{i}", "answer": "yes", "program": [{"function": "Find"}],
                      "evidence_kind": FIXTURE_KIND} for i in range(4)]

    def rows(self, answers):
        return [{"id": f"fixture_q{i}", "prediction": answer,
                 "stop_reason": "finished" if answer is not None else "call_budget",
                 "calls": 3 if answer is not None else 24,
                 "invalid_calls": 0 if answer is not None else 2,
                 "input_tokens": 80, "generated_tokens": 20, "total_tokens": 100,
                 "evidence_kind": FIXTURE_KIND} for i, answer in enumerate(answers)]

    def predictions(self):
        return {"A_20261003": self.rows(["no", "no", "yes", None]),
                "C_20261003": self.rows(["yes", "yes", "yes", None]),
                "A_20261004": self.rows(["yes", "yes", "yes", None]),
                "C_20261004": self.rows(["no", "yes", "yes", None])}

    def analyze(self, predictions=None, gold=None):
        return fixture_report(runs.analyze_four,
                              self.predictions() if predictions is None else predictions,
                              self.gold if gold is None else gold, replicates=1000)

    def test_opposite_seed_effects_are_reported_without_selecting_a_seed(self):
        report, scored = self.analyze()
        self.assertEqual(report["evidence_kind"], FIXTURE_KIND)
        self.assertEqual(set(report["arms"]), set(runs.LABELS))
        self.assertEqual(report["paired_comparisons"]["C_vs_A_20261003"]["accuracy_delta_pp"], 50)
        self.assertEqual(report["paired_comparisons"]["C_vs_A_20261004"]["accuracy_delta_pp"], -25)
        self.assertEqual(report["primary"]["accuracy_delta_pp"], 12.5)
        self.assertEqual(report["primary"]["A_mean_accuracy"], .5)
        self.assertEqual(report["primary"]["C_mean_accuracy"], .625)
        self.assertEqual(len(scored), 4)
        self.assertFalse(report["model_selection"])
        self.assertFalse(report["automatic_next_round"])
        for comparison in report["paired_comparisons"].values():
            self.assertNotIn("pilot_investment_decision", comparison)

    def test_failed_episodes_remain_in_the_accuracy_and_cost_denominators(self):
        report, scored = self.analyze()
        for summary in report["arms"].values():
            self.assertEqual(summary["questions"], 4)
            self.assertEqual(summary["finished"], 3)
            self.assertEqual(summary["failed_to_finish"], 1)
            self.assertEqual(summary["finish_rate"], .75)
            self.assertEqual(summary["totals"]["input_tokens"], 320)
            self.assertEqual(summary["totals"]["generated_tokens"], 80)
            self.assertEqual(summary["totals"]["total_tokens"], 400)
            self.assertEqual(summary["means"]["total_tokens"], 100)
            self.assertEqual(summary["stop_reasons"]["call_budget"], 1)
        self.assertEqual(report["arms"]["A_20261003"]["accuracy"], .25)
        self.assertEqual(report["arms"]["C_20261003"]["accuracy"], .75)
        self.assertEqual(scored[-1]["correct"], {label: 0 for label in runs.LABELS})
        pair = report["paired_comparisons"]["C_vs_A_20261003"]["paired_outcomes"]
        self.assertEqual((pair["corrected"], pair["regressed"], pair["both_correct"], pair["both_wrong"]),
                         (2, 0, 1, 1))

    def test_bootstrap_receives_one_two_seed_average_per_question(self):
        with patch.object(runs, "seed_average_bootstrap", wraps=runs.seed_average_bootstrap) as bootstrap:
            report, _ = self.analyze()
        bootstrap.assert_called_once_with([0, .5, 0, 0], replicates=1000, seed=20261003)
        self.assertEqual(report["primary"]["questions"], 4)
        self.assertEqual(report["primary"]["continuation_seeds"], [20261003, 20261004])
        self.assertEqual(report["primary"]["replicates"], 1000)
        self.assertEqual(report["primary"]["bootstrap_seed"], 20261003)

    def test_statistics_are_invariant_to_independent_row_and_gold_order(self):
        expected, expected_scored = self.analyze()
        predictions = self.predictions()
        for index, label in enumerate(runs.LABELS):
            rows = predictions[label]
            predictions[label] = rows[index:] + rows[:index]
        actual, scored = self.analyze(predictions, self.gold[::-1])
        self.assertEqual(actual, expected)
        self.assertEqual(sorted(scored, key=lambda row: row["id"]),
                         sorted(expected_scored, key=lambda row: row["id"]))

    def test_missing_arm_extra_p_and_p_substitution_are_rejected(self):
        for mutation in ("missing", "extra_p", "p_substitution"):
            predictions = self.predictions()
            if mutation != "extra_p":
                predictions.pop("C_20261004")
            if mutation != "missing":
                predictions["P"] = self.rows(["yes"] * 4)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.analyze(predictions)

    def test_missing_extra_and_duplicate_prediction_ids_are_rejected(self):
        for mutation in ("missing", "extra", "duplicate"):
            predictions = self.predictions()
            rows = predictions["A_20261003"]
            if mutation == "missing":
                rows.pop()
            else:
                extra = deepcopy(rows[0])
                if mutation == "extra":
                    extra["id"] = "fixture_extra"
                rows.append(extra)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.analyze(predictions)
        with self.assertRaises(ValueError):
            self.analyze(gold=self.gold + [deepcopy(self.gold[0])])

    def test_overlapping_and_empty_subgroups_remain_explicit(self):
        gold = deepcopy(self.gold)
        gold[0]["program"] = [{"function": name} for name in
                              ("Find", "QFilterNum", "And", "Count", "What", "Find")]
        report, _ = self.analyze(gold=gold)
        groups = report["descriptive_overlapping_groups"]
        self.assertEqual(groups["reference_steps_le_5"]["questions"], 3)
        for name in ("reference_steps_gt_5", "qualifier", "set_operation", "comparison_numeric_or_count"):
            self.assertEqual(groups[name]["questions"], 1)
            self.assertEqual(groups[name]["accuracy"]["A_20261003"], 0)
            self.assertEqual(groups[name]["accuracy"]["C_20261003"], 1)
        empty_report, _ = self.analyze()
        for name in ("reference_steps_gt_5", "qualifier", "set_operation", "comparison_numeric_or_count"):
            empty = empty_report["descriptive_overlapping_groups"][name]
            self.assertEqual(empty["questions"], 0)
            self.assertEqual(empty["accuracy"], {label: None for label in runs.LABELS})


class MiniEngine:
    """A synthetic empty knowledge base sufficient for real Episode execution."""
    entities = {}
    concepts = {}

    def FindAll(self, dependencies, inputs):
        return [], None

    def Count(self, dependencies, inputs):
        return len(dependencies[0][0])


class RebuiltPublicReplayTest(unittest.TestCase):
    def setUp(self):
        self.executor = SimpleNamespace(engine=MiniEngine())
        # Deliberately has neither an answer nor a reference program.
        self.questions = [{"id": "fixture_replay", "question": "How many synthetic entities?"}]

    def trajectory(self, *, finished=True, empty=False):
        episode = Episode(self.executor)
        messages = prompt_messages(self.questions[0]["question"])
        actions = [] if empty else [
            ("step", {"function": "FindAll", "inputs": [], "dependencies": []}),
            ("step", {"function": "Count", "inputs": [], "dependencies": [0]}),
        ]
        if finished:
            actions.append(("finish", {"answer_handle": 1}))
        for name, arguments in actions:
            assistant = call_message(name, arguments)
            observation = runs.inference.execute_response(episode, assistant["content"])
            messages.extend([assistant, {"role": "tool", "content": compact(observation)}])
        return {"id": self.questions[0]["id"], "messages": messages,
                "events": deepcopy(episode.events), "prediction": episode.prediction,
                "calls": episode.calls, "selected_handle": episode.selected,
                "invalid_calls": sum(not event["observation"]["ok"] for event in episode.events),
                "stop_reason": "finished" if finished else "context_budget",
                "input_tokens": 0, "generated_tokens": 0, "total_tokens": 0,
                "evidence_kind": FIXTURE_KIND}

    def predictions(self, row=None):
        row = self.trajectory() if row is None else row
        return {label: [deepcopy(row)] for label in runs.LABELS}

    def replay(self, predictions=None, questions=None):
        return fixture_report(runs.replay_four,
                              self.predictions() if predictions is None else predictions,
                              self.questions if questions is None else questions, self.executor)

    def test_real_episode_question_only_trajectories_replay_for_all_four_arms(self):
        report = self.replay()
        self.assertEqual(report["evidence_kind"], FIXTURE_KIND)
        self.assertTrue(report["audit_passed"])
        self.assertEqual(report["mismatch_count"], 0)
        self.assertFalse(report["gold_opened"])
        self.assertEqual(report["questions"], 1)
        self.assertEqual(report["models"], {label: {"trajectories": 1, "mismatches": 0}
                                           for label in runs.LABELS})
        self.assertEqual(set(self.questions[0]), {"id", "question"})

    def test_action_observation_event_and_final_state_tampering_is_detected(self):
        for mutation in ("action", "observation", "event", "prediction", "selected_handle",
                         "stop_reason", "calls", "invalid_calls"):
            predictions = self.predictions()
            row = predictions["A_20261003"][0]
            if mutation == "action":
                row["messages"][2] = call_message("step", {"function": "Count", "inputs": [], "dependencies": []})
            elif mutation == "observation":
                row["messages"][3]["content"] = "{}"
            elif mutation == "event":
                row["events"][0]["observation"]["count"] = 123
            else:
                row[mutation] = {"prediction": "99", "selected_handle": 0,
                                 "stop_reason": "call_budget", "calls": 4, "invalid_calls": 1}[mutation]
            with self.subTest(mutation=mutation):
                report = self.replay(predictions)
                self.assertFalse(report["audit_passed"])
                self.assertEqual(report["mismatch_count"], 1)
                self.assertEqual(report["mismatches"][0]["arm"], "A_20261003")
                self.assertFalse(report["gold_opened"])

    def test_actions_appended_after_termination_are_rejected(self):
        predictions = self.predictions()
        row = predictions["A_20261003"][0]
        row["messages"].extend(deepcopy(row["messages"][2:4]))
        row["events"].append(deepcopy(row["events"][0]))
        row["calls"] += 1
        report = self.replay(predictions)
        self.assertEqual(report["mismatch_count"], 1)
        self.assertEqual(report["mismatches"][0]["reason"], "rollout_continued_after_termination")

    def test_unfinished_context_budget_with_partial_or_empty_history_is_valid(self):
        for empty in (False, True):
            row = self.trajectory(finished=False, empty=empty)
            with self.subTest(empty_history=empty):
                self.assertIsNone(row["prediction"])
                self.assertIsNone(row["selected_handle"])
                report = self.replay(self.predictions(row))
                self.assertTrue(report["audit_passed"])
                self.assertEqual(report["mismatch_count"], 0)
                self.assertFalse(report["gold_opened"])

    def test_missing_arm_extra_p_duplicate_ids_and_coverage_mismatch_fail(self):
        for mutation in ("missing_arm", "extra_p", "duplicate_row", "wrong_id", "duplicate_question"):
            predictions = self.predictions()
            questions = deepcopy(self.questions)
            if mutation == "missing_arm":
                predictions.pop("C_20261004")
            elif mutation == "extra_p":
                predictions["P"] = [self.trajectory()]
            elif mutation == "duplicate_row":
                predictions["A_20261003"].append(self.trajectory())
            elif mutation == "wrong_id":
                predictions["A_20261003"][0]["id"] = "fixture_other"
            else:
                questions.append(deepcopy(questions[0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.replay(predictions, questions)


if __name__ == "__main__":
    unittest.main()
