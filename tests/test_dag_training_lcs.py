"""CPU-only LCS suffix checks with synthetic execution histories."""
from copy import deepcopy
from itertools import combinations, product
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback.environment import Episode
from experiments.agent_feedback.inference import execute_response
from experiments.dag_training import lcs
from experiments.recovery_ace import repair_dag as base
from tests.test_agent_feedback_recovery import Engine, step


def find(name):
    return step("Find", [name])


class LcsTest(unittest.TestCase):
    def setUp(self):
        checker = patch.object(base, "compare_answers", side_effect=lambda a, b: str(a) == b)
        checker.start()
        self.addCleanup(checker.stop)
        self.executor = SimpleNamespace(engine=Engine())
        self.actions = [find("Alpha"), find("Beta"), step("Or", dependencies=[0, 1]),
                        step("Count", dependencies=[2])]
        self.ref = self.reference(self.actions)

    def history(self, actions, limit=24):
        ep = Episode(self.executor, max_calls=limit)
        for text in actions:
            execute_response(ep, text)
        return ep

    def reference(self, actions):
        ep = self.history(actions)
        self.assertTrue(ep.finish(len(ep.handles) - 1)["ok"])
        return ep

    def test_gaps_on_both_sides_remap_dependencies_and_replay_exact_sft_text(self):
        history = [find("Gamma"), "bad action", find("Beta"), find("Beta")]
        state = self.history(history)
        before = deepcopy((state.events, state.handles, self.ref.events, self.ref.handles))
        out = lcs.repair(state, self.ref, 0, "2")
        self.assertEqual(out["pairs"], [[1, 1]])  # Earliest of the two Beta handles.
        self.assertEqual(out["events"][1]["arguments"]["dependencies"], [3, 1])
        self.assertEqual(out["witness"], [[0, 3, "new"], [1, 1, "late"], [2, 4, "new"], [3, 5, "new"]])
        self.assertEqual(out["calls"], 4)
        self.assertEqual(base.repair(state, self.ref, 0, "2", "ordered")["calls"], 5)
        self.assertEqual(out["suffix_sha256"], base.key(out["events"]))
        self.assertEqual(out["supervise"], [True, False] * 4 + [True])
        self.assertEqual(out["messages"][-1], {"role": "assistant", "content": "Done."})
        replay = self.history(history)
        for i in range(0, len(out["messages"]) - 1, 2):
            assistant, tool = out["messages"][i:i + 2]
            self.assertEqual((assistant["role"], tool["role"]), ("assistant", "tool"))
            self.assertEqual(execute_response(replay, assistant["content"]), json.loads(tool["content"]))
        self.assertEqual(replay.events, state.events + out["events"])
        self.assertTrue(replay.done)
        self.assertEqual(replay.prediction, out["prediction"])
        self.assertEqual(before, (state.events, state.handles, self.ref.events, self.ref.handles))
        self.assertEqual((state.calls, state.done, self.ref.calls, self.ref.selected), (4, False, 5, 3))

    def test_reversed_branches_keep_earliest_reference_on_tie(self):
        state = self.history([find("Beta"), find("Gamma"), find("Alpha")])
        out = lcs.repair(state, self.ref, 0, "2")
        self.assertEqual(out["pairs"], [[0, 2]])
        self.assertEqual(out["calls"], 4)
        self.assertEqual(base.repair(state, self.ref, 0, "2", "dag")["calls"], 3)

    def test_one_to_one_and_no_new_expression_cache(self):
        ref = self.reference([find("Alpha"), find("Alpha"), *self.actions[2:]])
        for prefix in (0, 1):
            with self.subTest(prefix=prefix):
                state = self.history(self.actions[:prefix])
                out = lcs.repair(state, ref, prefix, "1")
                self.assertEqual((out["calls"], out["cached"], out["late"]), (5 - prefix, 0, 0))
                self.assertEqual(out["events"][1 - prefix]["arguments"]["inputs"], ["Alpha"])
                self.assertEqual(out["events"][2 - prefix]["arguments"]["dependencies"], [0, 1])
                self.assertEqual(base.repair(state, ref, prefix, "1", "dag")["calls"], 4 - prefix)

    def test_ordered_dependencies_and_full_typed_values_required(self):
        state = self.history([*self.actions[:2], step("Or", dependencies=[1, 0]), self.actions[-1]])
        with patch.object(base, "key", return_value="collision"):
            out = lcs.repair(state, self.ref, 2, "2")
        self.assertEqual(out["pairs"], [[0, 0], [1, 1]])
        self.assertEqual(out["calls"], 3)
        actions = [find("Alpha"), step("Count", dependencies=[0])]
        state = self.history(actions)
        state.handles[1].value = True  # True == 1 under ordinary Python equality.
        self.assertEqual(lcs.repair(state, self.reference(actions), 1, "1")["pairs"], [[0, 0]])

    def test_budget_counts_rejections_and_finish_without_emitting_partial_suffix(self):
        for limit in (7, 24, 30):
            with self.subTest(limit=limit):
                state = self.history(self.actions + ["bad action"] * (min(24, limit) - 5), limit)
                out = lcs.repair(state, self.ref, 4, "2")
                self.assertTrue(out["fits"])
                self.assertEqual((out["calls"], out["events"][0]["tool"]), (1, "finish"))
                short = self.history(self.actions[:3] + ["bad action"] * (min(24, limit) - 4), limit)
                with patch.object(self.executor.engine, "Count", side_effect=AssertionError):
                    out = lcs.repair(short, self.ref, 3, "2")
                self.assertEqual((out["calls"], out["fits"]), (2, False))
                for key in ("messages", "supervise", "events", "suffix_sha256"):
                    self.assertNotIn(key, out)

    def test_terminal_wrong_answer_and_reexecution_disagreement_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "terminal"):
            lcs.repair(self.ref, self.ref, 4, "2")
        state = self.history(self.actions[:2])
        with self.assertRaisesRegex(ValueError, "answer mismatch"):
            lcs.repair(state, self.ref, 2, "9")
        with patch.object(self.executor.engine, "Count", return_value=9):
            with self.assertRaisesRegex(ValueError, "typed value mismatch"):
                lcs.repair(state, self.ref, 2, "2")

    def test_lcs_matches_exhaustive_optimum_and_tie_break(self):
        # Enumerate every increasing pairing and every 3x3 compatibility matrix.
        chains = [tuple(zip(rows, cols)) for size in range(4)
                  for rows in combinations(range(3), size) for cols in combinations(range(3), size)]
        for bits in product((False, True), repeat=9):
            matches = [list(bits[i:i + 3]) for i in range(0, 9, 3)]
            legal = (chain for chain in chains if all(matches[i][j] for i, j in chain))
            expected = min(legal, key=lambda chain: (-len(chain), chain))
            self.assertEqual(lcs._lcs(matches), expected)


if __name__ == "__main__":
    unittest.main()
