"""In-memory CPU fixtures for prefix validation and fixed same-state assembly."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback import same_state_fragments as fragments
from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import restore, state_sha


ARM = "C_20261004"
COUNT = call_message("step", {"function": "Count", "inputs": [], "dependencies": [0]})["content"]
FINISH = call_message("finish", {"answer_handle": 1})["content"]


class MiniEngine:
    entities = {}
    concepts = {}

    def FindAll(self, dependencies, inputs):
        return [], None

    def Count(self, dependencies, inputs):
        return len(dependencies[0][0])


class SameStateFragmentsTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for target in ("builtins.open", "io.open"):
            self.stack.enter_context(patch(target, side_effect=AssertionError("CPU fragment fixture attempted file I/O")))
        self.stack.enter_context(patch.object(Path, "open", side_effect=AssertionError("CPU fragment fixture attempted file I/O")))
        self.executor = SimpleNamespace(engine=MiniEngine())
        self.states = []
        for ident in ("cpu_fixture:q0", "cpu_fixture:q1", "cpu_fixture:q2"):
            self.states.extend(self.pair(ident))
        self.rows = [self.continuation(state) for state in self.states]

    def pair(self, ident):
        shared = call_message("step", {"function": "FindAll", "inputs": [], "dependencies": []})["content"]
        result = []
        for condition, actions in (("clean", [shared]), ("divergent", [shared, "cpu fixture rejected prefix action"])):
            episode = Episode(self.executor, max_calls=len(actions) + 22)
            messages = prompt_messages("Count entities in the synthetic empty inventory")
            for action in actions:
                observed = execute_response(episode, action)
                messages.extend([{"role": "assistant", "content": action},
                                 {"role": "tool", "content": compact(observed)}])
            result.append({"id": ident, "condition": condition, "messages": messages,
                           "events": deepcopy(episode.events), "prefix_calls": episode.calls,
                           "remaining_calls": 22, "remaining_generated_tokens": 2048,
                           "state_sha256": state_sha(episode)})
        return result

    def continuation(self, state, kind="finished"):
        episode = restore(self.executor, state)
        messages = deepcopy(state["messages"])
        actions = {"finished": [COUNT, FINISH], "context_budget": [COUNT], "empty_context": [],
                   "call_budget": ["cpu fixture rejected continuation"] * 22,
                   "generation_budget": ["cpu fixture rejected continuation"] * 11}[kind]
        for action in actions:
            observed = execute_response(episode, action)
            messages.extend([{"role": "assistant", "content": action},
                             {"role": "tool", "content": compact(observed)}])
        generated = 2048 if kind == "generation_budget" else 2 * len(actions)
        return {"id": state["id"], "condition": state["condition"], "arm": ARM,
                "initial_state_sha256": state["state_sha256"], "prefix_calls": state["prefix_calls"],
                "remaining_calls": state["remaining_calls"], "calls": episode.calls,
                "continuation_calls": len(actions), "prediction": episode.prediction,
                "stop_reason": "context_budget" if kind == "empty_context" else kind,
                "messages": messages, "events": deepcopy(episode.events),
                "invalid_calls": sum(not e["observation"]["ok"] for e in episode.events[state["prefix_calls"]:]),
                "input_tokens": 10 * len(actions), "generated_tokens": generated,
                "total_tokens": 10 * len(actions) + generated, "evidence_kind": "cpu_fixture"}

    def validate(self, states, rows):
        return fragments.validate_fragment(self.executor, states, rows, ARM)

    def test_single_clean_or_divergent_row_and_empty_prefix_are_valid(self):
        self.assertIsNone(self.validate([], []))
        for index in (0, 1):
            with self.subTest(condition=self.states[index]["condition"]):
                self.assertIsNone(self.validate(self.states[index:index + 1], self.rows[index:index + 1]))
        self.assertIsNone(self.validate(self.states, self.rows))

    def test_valid_unfinished_rows_are_retained_without_correctness_filtering(self):
        for kind in ("context_budget", "empty_context", "call_budget", "generation_budget"):
            row = self.continuation(self.states[1], kind)
            with self.subTest(kind=kind):
                self.assertIsNone(row["prediction"])
                self.assertIsNone(self.validate(self.states[1:2], [row]))
                self.assertEqual(row["evidence_kind"], "cpu_fixture")

    def test_missing_extra_duplicate_reordered_and_wrong_arm_rows_fail(self):
        invalid = [self.rows[:-1], self.rows + [self.rows[0]], self.rows[::-1]]
        duplicate = deepcopy(self.rows); duplicate[1] = deepcopy(duplicate[0]); invalid.append(duplicate)
        wrong_arm = deepcopy(self.rows); wrong_arm[0]["arm"] = "A_20261003"; invalid.append(wrong_arm)
        for rows in invalid:
            with self.subTest(keys=[(r["id"], r["condition"]) for r in rows]), self.assertRaises(ValueError):
                self.validate(self.states, rows)
        with self.assertRaises(ValueError):
            self.validate(self.states[:1] * 2, self.rows[:1] * 2)

    def test_start_identity_and_recorded_accounting_tampering_fail(self):
        mutations = {"initial_state_sha256": "0" * 64, "prefix_calls": True, "remaining_calls": 21,
                     "continuation_calls": 1, "calls": 4, "invalid_calls": 1,
                     "generated_tokens": 2049, "input_tokens": -1, "total_tokens": 999,
                     "prediction": "invented fixture result", "stop_reason": "program_completed"}
        for field, value in mutations.items():
            row = dict(deepcopy(self.rows[0]), **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(self.states[:1], [row])
        row = deepcopy(self.rows[0]); del row["total_tokens"]
        with self.assertRaises(ValueError):
            self.validate(self.states[:1], [row])

    def test_prompt_action_observation_events_and_state_digest_tampering_fail(self):
        for kind in ("prefix", "action", "observation", "events", "state_digest", "target_leak"):
            state, row = deepcopy(self.states[0]), deepcopy(self.rows[0])
            prefix_length = len(state["messages"])
            if kind == "prefix": row["messages"][1]["content"] = "changed fixture prompt"
            elif kind == "action": row["messages"][prefix_length]["content"] = "changed fixture action"
            elif kind == "observation": row["messages"][prefix_length + 1]["content"] = "{}"
            elif kind == "events": row["events"][-1]["observation"]["answer"] = "changed fixture result"
            elif kind == "state_digest":
                state["state_sha256"] = row["initial_state_sha256"] = "0" * 64
            else: state["answer"] = "forbidden fixture target"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.validate([state], [row])

    def test_action_after_finish_and_premature_budget_stops_fail(self):
        state, row = self.states[0], deepcopy(self.rows[0])
        start = len(state["messages"])
        row["messages"].extend(deepcopy(row["messages"][start:start + 2]))
        row["events"].append(deepcopy(row["events"][state["prefix_calls"]]))
        row["calls"] += 1; row["continuation_calls"] += 1
        with self.assertRaisesRegex(ValueError, "after termination"):
            self.validate([state], [row])
        for kind, replacement in (("context_budget", "call_budget"), ("context_budget", "generation_budget"),
                                  ("call_budget", "context_budget")):
            row = self.continuation(state, kind); row["stop_reason"] = replacement
            with self.subTest(kind=kind, replacement=replacement), self.assertRaises(ValueError):
                self.validate([state], [row])

    def test_invalid_cost_counts_only_continuation_not_divergent_prefix(self):
        row = self.continuation(self.states[1], "context_budget")
        self.assertEqual(row["invalid_calls"], 0)
        self.assertEqual(sum(not e["observation"]["ok"] for e in row["events"]), 1)
        self.validate(self.states[1:2], [row])
        row["invalid_calls"] = 1
        with self.assertRaisesRegex(ValueError, "continuation actions only"):
            self.validate(self.states[1:2], [row])

    def test_zero_call_rows_cannot_claim_generation_or_prefill_cost(self):
        for field in ("input_tokens", "generated_tokens"):
            row = self.continuation(self.states[0], "empty_context")
            row[field] = 1; row["total_tokens"] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(self.states[:1], [row])

    def test_empty_even_odd_and_complete_prefixes_assemble_full_inventory(self):
        for prefix_count in (0, 2, 3, 6):
            start = prefix_count - prefix_count % 2
            assembled, report = fragments.assemble_rows(self.states, self.rows[:prefix_count], self.rows[start:], ARM)
            with self.subTest(prefix_count=prefix_count):
                self.assertEqual(assembled, self.rows)
                self.assertEqual(report, {"prefix_rows": prefix_count, "pair_start": start,
                    "skip_overlap": prefix_count % 2, "selected_suffix_count": 6 - prefix_count,
                    "overlap_equal": True if prefix_count % 2 else None})
                self.validate(self.states, assembled)

    def test_different_overlap_always_retains_original_even_when_it_is_unfinished(self):
        prefix = deepcopy(self.rows[:3])
        prefix[-1] = self.continuation(self.states[2], "context_budget")
        segment = deepcopy(self.rows[2:])
        self.validate(self.states[:3], prefix)
        self.validate(self.states[2:], segment)
        before_prefix, before_segment = deepcopy(prefix), deepcopy(segment)
        assembled, report = fragments.assemble_rows(self.states, prefix, segment, ARM)
        self.assertFalse(report["overlap_equal"])
        self.assertIsNone(assembled[2]["prediction"])
        self.assertEqual(assembled[:3], before_prefix)
        self.assertEqual(assembled[3:], before_segment[1:])
        self.assertEqual(report["selected_suffix_count"], 3)
        self.assertEqual((prefix, segment), (before_prefix, before_segment))
        self.validate(self.states, assembled)
        assembled[0]["messages"][1]["content"] = "mutated returned copy"
        self.assertEqual(prefix, before_prefix)

    def test_overlap_comparison_includes_costs_without_changing_precedence(self):
        prefix, segment = deepcopy(self.rows[:3]), deepcopy(self.rows[2:])
        segment[0]["input_tokens"] += 1; segment[0]["total_tokens"] += 1
        self.validate(self.states[2:], segment)
        assembled, report = fragments.assemble_rows(self.states, prefix, segment, ARM)
        self.assertFalse(report["overlap_equal"])
        self.assertEqual(assembled[2], prefix[2])

    def test_assembly_rejects_incomplete_extra_or_wrong_segment_boundaries(self):
        prefix = self.rows[:3]
        for segment in (self.rows[3:], self.rows[2:-1], self.rows[1:], self.rows[2:][::-1],
                        self.rows[2:] + [self.rows[-1]]):
            with self.subTest(segment_length=len(segment)), self.assertRaises(ValueError):
                fragments.assemble_rows(self.states, prefix, segment, ARM)
        for bad_prefix in (self.rows[:3][::-1], self.rows[:2] + [self.rows[1]], self.rows + [self.rows[0]]):
            with self.subTest(prefix_length=len(bad_prefix)), self.assertRaises(ValueError):
                fragments.assemble_rows(self.states, bad_prefix, self.rows[2:], ARM)
        wrong = deepcopy(self.rows[2:]); wrong[0]["arm"] = "A_20261004"
        with self.assertRaises(ValueError):
            fragments.assemble_rows(self.states, prefix, wrong, ARM)
        with self.assertRaises(ValueError):
            fragments.assemble_rows(self.states[:-1], [], self.rows, ARM)


if __name__ == "__main__":
    unittest.main()
