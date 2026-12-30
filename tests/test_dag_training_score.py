"""Synthetic handoffs and prediction audits, requiring no GPU or model files."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback.environment import Episode, compact, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.dag_training import score
from tests.test_agent_feedback_recovery import Engine, finish, step


ALPHA, BETA = step("Find", ["Alpha"]), step("Find", ["Beta"])


def merge(a, b):
    return step("Or", dependencies=[a, b])


def count(h):
    return step("Count", dependencies=[h])


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.ex = SimpleNamespace(engine=Engine())
        checker = patch.object(score, "compare_answers", side_effect=lambda a, b: str(a) == b)
        checker.start()
        self.addCleanup(checker.stop)
        self.gold = dict(id="reverse:42", question="secret question", group="reverse", answer="2",
                         program=[{"function": "Find", "inputs": ["Alpha"], "dependencies": []},
                                  {"function": "Find", "inputs": ["Beta"], "dependencies": []},
                                  {"function": "Or", "inputs": [], "dependencies": [0, 1]},
                                  {"function": "Count", "inputs": [], "dependencies": [2]}],
                         dag_calls=3, lcs_calls=4)
        self.prefix = [BETA, "bad", ALPHA]
        self.good = [merge(1, 0), count(2), finish(3)]
        self.extra = [BETA, merge(1, 2), count(3), finish(4)]

    def fixture(self, suffix, prefix=None, gold=None):
        g = gold or self.gold
        history = self.prefix if prefix is None else prefix
        ep = Episode(self.ex)
        messages = prompt_messages(g["question"])
        for text in history + suffix:
            obs = execute_response(ep, text)
            messages.extend([dict(role="assistant", content=text), dict(role="tool", content=compact(obs))])
        p = len(history)
        state = dict(id=g["id"], messages=deepcopy(messages[:2 + 2*p]), events=deepcopy(ep.events[:p]))
        pred = dict(id=g["id"], messages=messages, events=ep.events, selected_handle=ep.selected,
                    calls=ep.calls, prediction=ep.prediction, prefix_calls=p, continuation_calls=len(suffix),
                    invalid_calls=sum(not e["observation"]["ok"] for e in ep.events[p:]))
        return state, g, pred

    def metrics(self, *args, **kwargs):
        return score.score_one(self.ex, *self.fixture(*args, **kwargs))

    def test_primary_requires_exact_expression_and_call_bound_including_finish(self):
        good = self.metrics(self.good)
        self.assertTrue(good["primary"] and good["reused_history"] and good["finished"])
        self.assertEqual((good["invalid_calls"], good["continuation_calls"]), (0, 3))
        swapped = self.metrics([merge(0, 1), count(2), finish(3)])
        self.assertTrue(swapped["correct"])
        self.assertFalse(swapped["correct_expression"] or swapped["primary"])
        for extra in (self.extra, ["invalid"] + self.good):
            result = self.metrics(extra)
            self.assertTrue(result["correct_expression"])
            self.assertFalse(result["primary"])
            self.assertEqual(result["invalid_calls"], int(extra[0] == "invalid"))

    def test_reuse_traces_only_submitted_result_and_counts_old_handle_submission(self):
        # An operation uses both old results but the submitted path starts afresh.
        unused = self.metrics([merge(1, 0), ALPHA, BETA, merge(3, 4), count(5), finish(6)])
        self.assertTrue(unused["correct_expression"])
        self.assertFalse(unused["reused_history"])
        direct = self.metrics([finish(3)], [ALPHA, BETA, merge(0, 1), count(2)],
                              dict(self.gold, dag_calls=1, lcs_calls=1))
        self.assertTrue(direct["correct_reuse"] and direct["primary"])
        # The prefix has three calls, only two handles. Handle 2 is new.
        new = self.metrics([ALPHA, count(2), finish(3)])
        self.assertTrue(new["finished"])
        self.assertFalse(new["correct"] or new["reused_history"])

    def test_empty_prefix_and_repeated_expressions(self):
        gold = dict(self.gold, dag_calls=5, lcs_calls=5)
        fresh = self.metrics([ALPHA, BETA, merge(0, 1), count(2), finish(3)], [], gold)
        self.assertTrue(fresh["primary"])
        self.assertFalse(fresh["reused_history"])
        repeated = deepcopy(gold)
        repeated["program"][1]["inputs"] = ["Alpha"]
        repeated.update(dag_calls=4, answer="1")
        self.assertTrue(self.metrics([ALPHA, merge(0, 0), count(1), finish(2)], [], repeated)["primary"])

    def test_no_submission_counts_as_failure_even_if_a_result_was_computed(self):
        for suffix in ([], self.good[:-1], ["bad"] * 21):
            result = self.metrics(suffix)
            self.assertFalse(any(result[k] for k in ("primary", "correct", "finished", "reused_history")))
        self.assertEqual(self.metrics(["bad"] * 21)["invalid_calls"], 21)
        for suffix in (self.good + ["bad"], ["bad"] * 22):
            with self.assertRaises(ValueError):
                self.metrics(suffix)

    def test_declared_values_and_replayed_events_are_checked(self):
        state, gold, row = self.fixture(self.good)
        for change in (dict(selected_handle=0), dict(prediction="1"), dict(calls=1), dict(prefix_calls=2),
                       dict(continuation_calls=2), dict(invalid_calls=1), dict(invalid_calls=False),
                       dict(remaining_calls=22), dict(stop_reason="call_budget"),
                       dict(input_tokens=10, generated_tokens=4, total_tokens=13)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score.score_one(self.ex, state, gold, dict(row, **change))
        for change in (dict(dag_calls=4), dict(lcs_calls=3), dict(question="changed")):
            with self.assertRaises(ValueError):
                score.score_one(self.ex, state, dict(gold, **change), row)
        for part in ("prefix", "event", "action", "tool"):
            bad = deepcopy(row)
            if part == "prefix":
                bad["events"][0]["observation"]["handle"] = False
            elif part == "event":
                bad["events"][-1]["observation"]["ok"] = 1
            elif part == "action":
                bad["messages"][-2]["content"] = finish(0)
            else:
                bad["messages"][-1]["content"] = "{}"
            with self.subTest(part=part), self.assertRaises(ValueError):
                score.score_one(self.ex, state, gold, bad)

    def test_only_documented_python_wording_changes_in_prefix_allowed(self):
        old = "local variable 'v' referenced before assignment"
        new = "cannot access local variable 'v' where it is not associated with a value"
        with patch.object(self.ex.engine, "FindAll", side_effect=UnboundLocalError(new)):
            state, gold, row = self.fixture(self.good, [BETA, step("FindAll"), ALPHA])
            for obj in (state, row):
                obs = obj["events"][1]["observation"]
                obs["detail"] = old
                obj["messages"][5]["content"] = compact(obs)
            with self.assertRaises(ValueError):
                score.score_one(self.ex, state, gold, row)
            row["replay_differences"] = [dict(call=2, error="UnboundLocalError", saved_detail=old,
                                              replayed_detail=new)]
            self.assertEqual(score.score_one(self.ex, state, gold, row)["prefix_wording_differences"], 1)
            state, gold, row = self.fixture([step("FindAll")] + self.good)
            obs = row["events"][3]["observation"]
            obs["detail"] = old
            row["messages"][9]["content"] = compact(obs)
            with self.assertRaisesRegex(ValueError, "Replay mismatch"):
                score.score_one(self.ex, state, gold, row)

    def test_seed_and_condition_pairs_stay_with_question_during_bootstrap(self):
        s1, g1, win = self.fixture(self.good)
        lose = self.fixture(self.extra)[2]
        g2 = dict(self.gold, id="ordered:42", group="ordered", lcs_calls=3)
        s2, _, win2 = self.fixture([merge(0, 1), count(2), finish(3)], [ALPHA, BETA], g2)
        lose2 = self.fixture(["bad", merge(0, 1), count(2), finish(3)], [ALPHA, BETA], g2)[2]
        a = dict(G=[win, lose2], L=[lose, win2])
        b = dict(G=[lose, win2], L=[lose, win2])
        report = score.evaluate(self.ex, [s1, s2], [g1, g2], {"s1": a, "s2": b})
        overall = report["all"]
        self.assertEqual((overall["questions"], overall["states"], report["replayed_rows"]), (1, 2, 8))
        self.assertEqual(overall["G_minus_L"]["primary"]["ci95_pp"], [0, 0])
        for grp, value in (("reverse", 50), ("ordered", -50)):
            self.assertEqual(report["groups"][grp]["G_minus_L"]["primary"]["ci95_pp"], [value, value])
        self.assertEqual(report["groups"]["reverse"]["by_seed"]["s1"]["G_minus_L"]["primary"]["wins"], 1)
        self.assertEqual(score.paired([1, -1], True), dict(delta_pp=0, ci95_pp=[-100, 100]))
        self.assertNotIn(g1["question"], json.dumps(report))

    def test_missing_duplicate_reordered_and_mixed_token_records_rejected(self):
        state, gold, row = self.fixture(self.good)
        second, other, alt = self.fixture(self.good, gold=dict(gold, id=2, question="other"))
        for bad in ([row], [row, row], [alt, row], [row, dict(alt, input_tokens=1, generated_tokens=1)]):
            with self.assertRaises(ValueError):
                score.evaluate(self.ex, [state, second], [gold, other], {"s": dict(G=[row, alt], L=bad)})
        with self.assertRaises(ValueError):
            score.evaluate(self.ex, [state, state], [gold, gold], {"s": dict(G=[row]*2, L=[row]*2)})
        for args in (["tag=a,b", "tag=c,d"], ["tag=a,a"], ["tag=a"]):
            with self.assertRaises(ValueError):
                score.parse_pairs(args)

    def test_cli_single_seed_anonymous_summary_and_no_overwrite(self):
        state, gold, row = self.fixture(self.good)
        losing = self.fixture(self.extra)[2]
        with TemporaryDirectory() as d, patch.object(score, "KoPLExecutor", return_value=self.ex):
            root = Path(d)
            for name, obj in zip(("states", "gold", "G", "L"), (state, gold, row, losing)):
                (root / name).write_text(json.dumps(obj) + "\n")
            argv = ["--states", str(root/"states"), "--gold", str(root/"gold"), "--pairs",
                    f"seed={root}/G,{root}/L", "--out", str(root/"out")]
            score.main(argv)
            text = (root/"out/summary.json").read_text()
            self.assertNotIn(gold["question"], text)
            self.assertNotIn(gold["id"], text)
            report = json.loads(text)
            self.assertEqual(report["all"]["G_minus_L"]["primary"]["delta_pp"], 100)
            self.assertEqual(report["all"]["arms"]["L"]["totals"]["correct"], 1)
            self.assertEqual(report["bootstrap"]["resamples"], 5000)
            with self.assertRaises(FileExistsError):
                score.main(argv)


if __name__ == "__main__":
    unittest.main()
