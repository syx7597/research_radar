"""In-memory CPU fixtures for the fixed V1/V2/V3 four-arm final assembly."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback import same_state_final_runs as final
from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import restore, state_sha


ARMS = ("A_20261003", "C_20261003", "A_20261004", "C_20261004")
A2, C2 = ARMS[2:]
BOUNDS = ((494, 568), (568, 642), (642, 714))


class MiniEngine:
    entities = {}
    concepts = {}

    def FindAll(self, dependencies, inputs):
        return [], None

    def Count(self, dependencies, inputs):
        return len(dependencies[0][0])


class SameStateFinalAssemblyTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for target in ("builtins.open", "io.open"):
            self.stack.enter_context(patch(target, side_effect=AssertionError("Pure final assembly attempted file I/O")))
        self.stack.enter_context(patch.object(Path, "open", side_effect=AssertionError("Pure final assembly attempted file I/O")))
        self.executor = SimpleNamespace(engine=MiniEngine())
        templates = []
        action = call_message("step", {"function": "FindAll", "inputs": [], "dependencies": []})["content"]
        for condition, actions in (("clean", [action]), ("divergent", [action, "CPU fixture rejected prefix action"])):
            episode = Episode(self.executor, max_calls=len(actions) + 22)
            messages = prompt_messages("Count entities in a CPU fixture empty inventory")
            for text in actions:
                observation = execute_response(episode, text)
                messages.extend([{"role": "assistant", "content": text},
                                 {"role": "tool", "content": compact(observation)}])
            templates.append({"id": "cpu_fixture:template", "condition": condition, "messages": messages,
                              "events": deepcopy(episode.events), "prefix_calls": len(actions),
                              "remaining_calls": 22, "remaining_generated_tokens": 2048,
                              "state_sha256": state_sha(episode)})
        self.states = []
        for index in range(357):
            for template in templates:
                state = deepcopy(template)
                state["id"] = f"cpu_fixture:q{index:03d}"
                self.states.append(state)
        self.row_templates = {(condition, finished): self.make_row(templates[i], "fixture_arm", finished)
                              for i, condition in enumerate(("clean", "divergent")) for finished in (False, True)}
        self.full = {arm: [self.row(index, arm, index % 13 != 0) for index in range(714)] for arm in ARMS}
        self.prefixes = {arm: deepcopy(self.full[arm][:count]) for arm, count in zip(ARMS, (686, 570, 0, 567))}
        self.segments = {ARMS[0]: deepcopy(self.full[ARMS[0]][686:]),
                         ARMS[1]: deepcopy(self.full[ARMS[1]][570:]),
                         A2: deepcopy(self.full[A2][:495]),
                         C2: deepcopy(self.full[C2][566:])}
        self.tails = [deepcopy(self.full[A2][start:end]) for start, end in BOUNDS]

    def make_row(self, state, arm, finished):
        episode = restore(self.executor, state)
        messages = deepcopy(state["messages"])
        actions = [call_message("step", {"function": "Count", "inputs": [], "dependencies": [0]})["content"]]
        if finished:
            actions.append(call_message("finish", {"answer_handle": 1})["content"])
        for text in actions:
            observation = execute_response(episode, text)
            messages.extend([{"role": "assistant", "content": text},
                             {"role": "tool", "content": compact(observation)}])
        return {"id": state["id"], "condition": state["condition"], "arm": arm,
                "initial_state_sha256": state["state_sha256"], "prefix_calls": state["prefix_calls"],
                "remaining_calls": 22, "calls": episode.calls, "continuation_calls": len(actions),
                "prediction": episode.prediction, "stop_reason": "finished" if finished else "context_budget",
                "messages": messages, "events": deepcopy(episode.events), "invalid_calls": 0,
                "input_tokens": len(actions) * 10, "generated_tokens": len(actions) * 2,
                "total_tokens": len(actions) * 12, "evidence_kind": "cpu_fixture"}

    def row(self, index, arm, finished):
        state = self.states[index]
        result = deepcopy(self.row_templates[state["condition"], finished])
        result.update(id=state["id"], arm=arm)
        return result

    def compose(self, *, states=None, prefixes=None, segments=None, tails=None):
        return final.compose_final(self.states if states is None else states,
                                   self.prefixes if prefixes is None else prefixes,
                                   self.segments if segments is None else segments,
                                   self.tails if tails is None else tails)

    def test_complete_four_arms_keep_exact_714_state_order_and_diagnostics(self):
        predictions, diagnostics = self.compose()
        self.assertEqual(set(predictions), set(ARMS))
        self.assertEqual(set(diagnostics), set(ARMS))
        expected = ((686, 686, 0, 28, None), (570, 570, 0, 144, None),
                    (495, 494, 1, 219, True), (567, 566, 1, 147, True))
        keys = [(state["id"], state["condition"]) for state in self.states]
        for arm, values in zip(ARMS, expected):
            self.assertEqual(predictions[arm], self.full[arm])
            self.assertEqual([(row["id"], row["condition"]) for row in predictions[arm]], keys)
            self.assertTrue(all(row["arm"] == arm and row["evidence_kind"] == "cpu_fixture" for row in predictions[arm]))
            self.assertEqual(diagnostics[arm], dict(zip(
                ("prefix_rows", "pair_start", "skip_overlap", "selected_suffix_count", "overlap_equal"), values)))
        self.assertEqual(sum(map(len, predictions.values())), 2856)

    def test_both_different_overlaps_keep_old_failed_row_over_new_finished_row(self):
        self.segments[A2][-1] = self.row(494, A2, False)
        self.tails[0][0] = self.row(494, A2, True)
        self.prefixes[C2][-1] = self.row(566, C2, False)
        self.segments[C2][0] = self.row(566, C2, True)
        predictions, diagnostics = self.compose()
        for arm, index, retained in ((A2, 494, self.segments[A2][-1]), (C2, 566, self.prefixes[C2][-1])):
            self.assertIsNone(predictions[arm][index]["prediction"])
            self.assertEqual(predictions[arm][index], retained)
            self.assertFalse(diagnostics[arm]["overlap_equal"])
            self.assertEqual(len(predictions[arm]), 714)

    def test_both_overlaps_keep_old_finished_row_when_new_row_is_unfinished(self):
        self.segments[A2][-1] = self.row(494, A2, True)
        self.tails[0][0] = self.row(494, A2, False)
        self.prefixes[C2][-1] = self.row(566, C2, True)
        self.segments[C2][0] = self.row(566, C2, False)
        predictions, diagnostics = self.compose()
        self.assertEqual(predictions[A2][494], self.segments[A2][-1])
        self.assertEqual(predictions[C2][566], self.prefixes[C2][-1])
        self.assertFalse(diagnostics[A2]["overlap_equal"])
        self.assertFalse(diagnostics[C2]["overlap_equal"])

    def test_source_and_new_failed_predictions_remain_in_the_full_denominator(self):
        self.prefixes[ARMS[0]][100] = self.row(100, ARMS[0], False)
        self.segments[A2][130] = self.row(130, A2, False)
        self.tails[1][600 - 568] = self.row(600, A2, False)
        predictions, _ = self.compose()
        for arm, index in ((ARMS[0], 100), (A2, 130), (A2, 600)):
            self.assertIsNone(predictions[arm][index]["prediction"])
            self.assertEqual(predictions[arm][index]["stop_reason"], "context_budget")
        self.assertTrue(all(len(rows) == 714 for rows in predictions.values()))

    def test_missing_extra_or_substituted_arm_is_rejected(self):
        for container in ("prefixes", "segments"):
            for mutation in ("missing", "extra", "substitute"):
                changed = deepcopy(getattr(self, container))
                if mutation != "extra": changed.pop(A2)
                if mutation != "missing": changed["P"] = []
                with self.subTest(container=container, mutation=mutation), self.assertRaises(ValueError):
                    self.compose(**{container: changed})

    def test_wrong_number_wrong_boundary_reordered_and_missing_tail_rows_fail(self):
        changed_cases = [self.tails[:2], self.tails + [self.tails[-1]],
                         [self.tails[1], self.tails[0], self.tails[2]],
                         [self.full[A2][493:567], self.tails[1], self.tails[2]],
                         [self.tails[0][:-1], self.tails[1], self.tails[2]],
                         [self.tails[0], self.tails[1][::-1], self.tails[2]],
                         [self.tails[0], self.tails[1], self.tails[2] + [self.tails[2][-1]]]]
        for tails in changed_cases:
            with self.subTest(lengths=list(map(len, tails))), self.assertRaises(ValueError):
                self.compose(tails=tails)
        for field, value in (("id", "cpu_fixture:unknown"), ("condition", "divergent"), ("arm", ARMS[0])):
            tails = deepcopy(self.tails); tails[0][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compose(tails=tails)

    def test_registered_source_counts_cannot_be_changed_even_for_valid_alternative_partition(self):
        prefixes, segments = deepcopy(self.prefixes), deepcopy(self.segments)
        prefixes[ARMS[0]] = deepcopy(self.full[ARMS[0]][:684])
        segments[ARMS[0]] = deepcopy(self.full[ARMS[0]][684:])
        with self.assertRaises(ValueError):
            self.compose(prefixes=prefixes, segments=segments)
        prefixes = deepcopy(self.prefixes); prefixes[A2] = [deepcopy(self.full[A2][0])]
        with self.assertRaises(ValueError):
            self.compose(prefixes=prefixes)
        segments = deepcopy(self.segments); segments[A2].pop()
        with self.assertRaises(ValueError):
            self.compose(segments=segments)

    def test_wrong_source_order_arm_or_complete_state_inventory_is_rejected(self):
        for container, arm in (("prefixes", ARMS[0]), ("segments", ARMS[1]), ("segments", A2)):
            changed = deepcopy(getattr(self, container)); changed[arm].reverse()
            with self.subTest(container=container, arm=arm), self.assertRaises(ValueError):
                self.compose(**{container: changed})
        prefixes = deepcopy(self.prefixes); prefixes[C2][-1]["arm"] = A2
        with self.assertRaises(ValueError):
            self.compose(prefixes=prefixes)
        for states in (self.states[:-2], self.states[::-1], self.states + self.states[:2]):
            with self.subTest(states=len(states)), self.assertRaises(ValueError):
                self.compose(states=states)

    def test_assembly_does_not_mutate_or_alias_any_source(self):
        before = deepcopy((self.states, self.prefixes, self.segments, self.tails))
        predictions, _ = self.compose()
        self.assertEqual((self.states, self.prefixes, self.segments, self.tails), before)
        predictions[A2][494]["messages"][1]["content"] = "mutated returned CPU fixture"
        predictions[C2][566]["events"][0]["observation"]["count"] = 999
        self.assertEqual((self.states, self.prefixes, self.segments, self.tails), before)


if __name__ == "__main__":
    unittest.main()
