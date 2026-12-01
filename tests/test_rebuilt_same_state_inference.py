"""Synthetic CPU fixtures for rebuilt same-state continuation; no model or data I/O."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.agent_feedback import rebuilt_same_state_inference as inference
from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import FIELDS, object_sha, state_sha
from experiments.agent_feedback.same_state_analysis import validate_resumes


ARM = "A_20261003"
COUNT = call_message("step", {"function": "Count", "inputs": [], "dependencies": [0]})["content"]
FINISH = call_message("finish", {"answer_handle": 1})["content"]
INVALID = "fixture continuation rejected"


class MiniEngine:
    entities = {}
    concepts = {}

    def FindAll(self, dependencies, inputs):
        return [], None

    def Count(self, dependencies, inputs):
        return len(dependencies[0][0])


class FakeTokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def __init__(self, length=None):
        self.length = length or (lambda messages: 10 + len(messages))
        self.prompts, self.decoded = [], []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tools": inference.tool_schemas(), "tokenize": True,
                          "return_dict": False, "add_generation_prompt": True}
        self.prompts.append(deepcopy(messages))
        return [7] * self.length(messages)

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens is False
        self.decoded.append(list(tokens))
        return {101: COUNT, 102: FINISH, 103: INVALID}.get(tokens[0] if tokens else None, "empty fixture response")


class RebuiltSameStateInferenceTest(unittest.TestCase):
    def setUp(self):
        self.executor = SimpleNamespace(engine=MiniEngine())
        self.states = []
        shared = call_message("step", {"function": "FindAll", "inputs": [], "dependencies": []})["content"]
        for condition, prefix in (("clean", [shared]), ("divergent", [shared, "fixture prefix rejected"])):
            episode = Episode(self.executor, max_calls=len(prefix) + 22)
            messages = prompt_messages("How many synthetic entities?")
            for action in prefix:
                observation = execute_response(episode, action)
                messages.extend([{"role": "assistant", "content": action},
                                 {"role": "tool", "content": compact(observation)}])
            self.states.append({"id": "cpu_fixture:q", "condition": condition, "messages": messages,
                                "events": deepcopy(episode.events), "prefix_calls": episode.calls,
                                "remaining_calls": 22, "remaining_generated_tokens": 2048,
                                "state_sha256": state_sha(episode)})

    def run_rows(self, callback, tokenizer=None, states=None, arm=ARM):
        tokenizer = tokenizer or FakeTokenizer()
        with patch("builtins.open", side_effect=AssertionError("Pure continuation attempted file I/O")), \
                patch.object(Path, "open", side_effect=AssertionError("Pure continuation attempted file I/O")):
            return list(inference.resume_rows(self.executor, tokenizer, callback,
                                             self.states if states is None else states, arm))

    def assert_replay_compatible(self, rows):
        predictions = {}
        for arm in inference.ARMS:
            predictions[arm] = [dict(deepcopy(row), arm=arm) for row in rows]
        validate_resumes(self.executor, self.states, predictions)

    def test_finish_preserves_order_history_and_full_prefill_eos_accounting(self):
        before = deepcopy(self.states)
        tokenizer = FakeTokenizer()
        actions = iter([101, 102, 101, 102])
        allowances = []
        def callback(ids, allowance):
            allowances.append(allowance)
            return ids + [next(actions), 99, 0, 0]
        rows = self.run_rows(callback, tokenizer)
        self.assertEqual([r["condition"] for r in rows], ["clean", "divergent"])
        self.assertEqual([r["prediction"] for r in rows], ["0", "0"])
        self.assertEqual([r["input_tokens"] for r in rows], [30, 34])
        self.assertEqual([r["generated_tokens"] for r in rows], [4, 4])
        self.assertEqual([r["total_tokens"] for r in rows], [34, 38])
        self.assertEqual(allowances, [192] * 4)
        self.assertEqual(tokenizer.decoded, [[101], [102], [101], [102]])
        for state, row in zip(self.states, rows):
            self.assertEqual(row["evidence_kind"], "cpu_fixture")
            self.assertEqual(row["stop_reason"], "finished")
            self.assertEqual(row["continuation_calls"], 2)
            self.assertEqual(row["invalid_calls"], 0)
            self.assertEqual(row["messages"][:len(state["messages"])], state["messages"])
            self.assertEqual(row["initial_state_sha256"], state["state_sha256"])
        self.assertEqual(self.states, before)
        self.assert_replay_compatible(rows)

    def test_both_conditions_get_equal_remaining_calls_and_count_only_new_invalid_calls(self):
        rows = self.run_rows(lambda ids, allowance: ids + [103, 99])
        self.assertEqual([r["remaining_calls"] for r in rows], [22, 22])
        self.assertEqual([r["continuation_calls"] for r in rows], [22, 22])
        self.assertEqual([r["calls"] for r in rows], [23, 24])
        self.assertEqual([r["invalid_calls"] for r in rows], [22, 22])
        self.assertEqual([r["generated_tokens"] for r in rows], [44, 44])
        self.assertTrue(all(r["prediction"] is None and r["stop_reason"] == "call_budget" for r in rows))
        self.assert_replay_compatible(rows)

    def test_successful_finish_on_last_allowed_call_is_retained(self):
        actions = iter(([103] * 20 + [101, 102]) * 2)
        rows = self.run_rows(lambda ids, allowance: ids + [next(actions), 99])
        self.assertEqual([r["calls"] for r in rows], [23, 24])
        self.assertEqual([r["invalid_calls"] for r in rows], [20, 20])
        self.assertTrue(all(r["prediction"] == "0" and r["stop_reason"] == "finished" for r in rows))
        self.assert_replay_compatible(rows)

    def test_fresh_generation_budget_is_2048_for_each_condition(self):
        allowances = []
        def callback(ids, allowance):
            allowances.append(allowance)
            return ids + [103] * allowance
        rows = self.run_rows(callback)
        self.assertEqual(allowances, ([192] * 10 + [128]) * 2)
        self.assertEqual([r["generated_tokens"] for r in rows], [2048, 2048])
        self.assertEqual([r["continuation_calls"] for r in rows], [11, 11])
        self.assertTrue(all(r["prediction"] is None and r["stop_reason"] == "generation_budget" for r in rows))
        self.assert_replay_compatible(rows)

    def test_context_budget_counts_actual_history_and_never_calls_generator_when_full(self):
        def length(messages):
            return 8192 if any(m["content"] == INVALID for m in messages) else 10 + len(messages)
        callback = Mock(side_effect=lambda ids, allowance: ids + [103, 99])
        rows = self.run_rows(callback, FakeTokenizer(length))
        self.assertEqual(callback.call_count, 2)
        self.assertEqual([r["input_tokens"] for r in rows], [14, 16])
        self.assertEqual([r["continuation_calls"] for r in rows], [1, 1])
        self.assertTrue(all(r["stop_reason"] == "context_budget" for r in rows))
        self.assert_replay_compatible(rows)
        never = Mock(side_effect=AssertionError("A full context must not generate"))
        rows = self.run_rows(never, FakeTokenizer(lambda messages: 8192))
        self.assertTrue(all(r["continuation_calls"] == 0 and r["input_tokens"] == 0 for r in rows))
        never.assert_not_called()

    def test_generation_allowance_is_limited_by_remaining_context(self):
        def length(messages):
            return 8192 if any(m["content"] == INVALID for m in messages) else 8191
        callback = Mock(side_effect=lambda ids, allowance: ids + [103])
        rows = self.run_rows(callback, FakeTokenizer(length))
        self.assertEqual([call.args[1] for call in callback.call_args_list], [1, 1])
        self.assertEqual([r["generated_tokens"] for r in rows], [1, 1])
        self.assertEqual([r["input_tokens"] for r in rows], [8191, 8191])
        self.assert_replay_compatible(rows)

    def test_padding_without_eos_is_not_counted_as_generation(self):
        rows = self.run_rows(lambda ids, allowance: ids + [103, 0, 0])
        self.assertEqual([r["generated_tokens"] for r in rows], [22, 22])
        self.assert_replay_compatible(rows)

    def test_exact_prompt_and_state_preflight_rejects_tampering_and_target_fields(self):
        tokenizer = FakeTokenizer()
        hashes = {"cpu_fixture:q": {row["condition"]: object_sha(inference.prompt_ids(tokenizer, row["messages"]))
                                   for row in self.states}}
        inference.validate_initial_states(self.executor, tokenizer, self.states, hashes)
        for mutation in ("prompt_hash", "missing_condition", "extra_id", "state_hash", "answer_field"):
            states, changed = deepcopy(self.states), deepcopy(hashes)
            if mutation == "prompt_hash":
                changed["cpu_fixture:q"]["divergent"] = "0" * 64
            elif mutation == "missing_condition":
                changed["cpu_fixture:q"].pop("clean")
            elif mutation == "extra_id":
                changed["extra"] = deepcopy(changed["cpu_fixture:q"])
            elif mutation == "state_hash":
                states[1]["state_sha256"] = "0" * 64
            else:
                states[0]["answer"] = "forbidden fixture target"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                inference.validate_initial_states(self.executor, tokenizer, states, changed)
        too_long = FakeTokenizer(lambda messages: 8192)
        matching = {"cpu_fixture:q": {condition: object_sha([7] * 8192) for condition in ("clean", "divergent")}}
        with self.assertRaisesRegex(ValueError, "context budget"):
            inference.validate_initial_states(self.executor, too_long, self.states, matching)
        self.assertTrue(all(set(row) == FIELDS for row in self.states))

    def test_corrupt_start_state_is_rejected_before_any_callback(self):
        states = deepcopy(self.states)
        states[0]["state_sha256"] = "0" * 64
        callback = Mock(side_effect=AssertionError("Bad inventory must not generate"))
        with self.assertRaises(ValueError):
            self.run_rows(callback, states=states)
        callback.assert_not_called()

    def test_missing_reordered_duplicate_mismatched_budget_and_unknown_arm_rejected(self):
        mismatched = deepcopy(self.states)
        mismatched[1]["remaining_calls"] -= 1
        for states in (self.states[:1], self.states[::-1], self.states * 2, mismatched):
            with self.subTest(states=len(states)), self.assertRaises(ValueError):
                self.run_rows(lambda ids, allowance: ids + [103], states=states)
        with self.assertRaises(ValueError):
            self.run_rows(lambda ids, allowance: ids + [103], arm="P")

    def test_callback_cannot_change_prompt_or_exceed_allowance(self):
        for callback in (lambda ids, allowance: [9] + ids[1:] + [103],
                         lambda ids, allowance: ids + [103] * (allowance + 1),
                         lambda ids, allowance: ids + [True]):
            with self.subTest(callback=callback), self.assertRaisesRegex(ValueError, "bounded token sequence"):
                self.run_rows(callback)

    def test_production_entry_rejects_fixture_before_loading_states_or_packages(self):
        control = SimpleNamespace(validate_resume_invocation=Mock(return_value={"evidence_kind": "cpu_fixture"}),
                                  load_states=Mock())
        with patch.object(inference.importlib, "import_module", return_value=control), \
                self.assertRaisesRegex(ValueError, "CPU fixture bindings"):
            inference.generate("binding.json", "states.jsonl", ARM, "output.jsonl")
        control.load_states.assert_not_called()

    def test_production_entry_preserves_existing_prediction_and_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".jsonl", ".runtime.json"):
                output = Path(directory) / ("fixture" + suffix.replace(".runtime.json", ".jsonl"))
                existing = output if suffix == ".jsonl" else output.with_suffix(".runtime.json")
                existing.write_text("cpu_fixture preserve me")
                control = SimpleNamespace(validate_resume_invocation=Mock(return_value={"evidence_kind": "real_model"}),
                                          load_states=Mock())
                with patch.object(inference.importlib, "import_module", return_value=control), self.assertRaises(FileExistsError):
                    inference.generate("binding.json", "states.jsonl", ARM, output)
                self.assertEqual(existing.read_text(), "cpu_fixture preserve me")
                control.load_states.assert_not_called()
                existing.unlink()


if __name__ == "__main__":
    unittest.main()
