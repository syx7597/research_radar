"""Pure synthetic CPU checks; never open any real model prediction file."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages
from experiments.agent_feedback.environment import Handle
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import state_sha
from experiments.radar_domain.mechanism_runs_20261209 import captured_resume_rows
from experiments.radar_domain import mechanism_evaluation_20261209 as evaluation


class FixtureEngine:
    concepts = {}
    entities = {name: {"name": name, "attributes": [], "relations": []} for name in ("reading:r1", "reading:r2")}
    def FindAll(self, dependencies, inputs): return ["reading:r1", "reading:r2"], None
    def FilterStr(self, dependencies, inputs):
        selected = "reading:r1" if inputs[1] == "target" else "reading:r2"
        return [i for i in dependencies[0][0] if i == selected], []
    def QueryAttr(self, dependencies, inputs): return "1"  # Both distinct readings deliberately share a literal.
    def Count(self, dependencies, inputs): return len(dependencies[0][0])


class FixtureTokenizer:
    eos_token_id, pad_token_id = 0, 1
    def apply_chat_template(self, messages, **kwargs): return [ord(c) for c in compact(messages)]
    def decode(self, ids, *, skip_special_tokens): return "".join(chr(x) for x in ids)


def action(function, inputs, dependencies):
    return call_message("step", {"function": function, "inputs": inputs, "dependencies": dependencies})["content"]


class MechanismEvaluationTests(unittest.TestCase):
    def fixture(self, function="QueryAttr", dependency=1):
        executor, tokenizer = SimpleNamespace(engine=FixtureEngine()), FixtureTokenizer()
        ref = {"id": "fixture:q", "parent_question_id": "fixture:parent", "question": "Return the target reading value.",
               "family_id": "fixture:family", "primary_type": "simple_attribute", "answer": "1",
               "value_field": "value_text", "target_record_ids": ["r1"]}
        states, texts = [], []
        for condition in ("clean", "divergent"):
            prefix = [action("FindAll", [], []), action("FilterStr", ["kind", "target"], [0])]
            if condition == "divergent": prefix.append(action("FilterStr", ["kind", "other"], [0]))
            episode = Episode(executor, max_calls=len(prefix)+21); messages = prompt_messages(ref["question"])
            for text in prefix:
                obs = execute_response(episode, text)
                messages.extend([{"role": "assistant", "content": text}, {"role": "tool", "content": compact(obs)}])
            states.append({"id": ref["id"], "condition": condition, "messages": messages, "events": deepcopy(episode.events),
                "prefix_calls": len(prefix), "remaining_calls": 21, "remaining_generated_tokens": 2048,
                "state_sha256": state_sha(episode)})
            texts.extend([action(function, ["value_text"] if function == "QueryAttr" else [], [dependency]),
                call_message("finish", {"answer_handle": len(prefix)})["content"]])
        responses = iter(texts)
        def generate(ids, allowance):
            result = [ord(c) for c in next(responses)] + [tokenizer.eos_token_id]
            assert len(result) <= allowance
            return ids + result
        predicted = list(captured_resume_rows(executor, tokenizer, generate, states, "A_20261003"))
        return executor, tokenizer, states, predicted, ref

    def score(self, fixture, index=0):
        executor, tokenizer, states, predicted, ref = fixture
        return evaluation.score_row(executor, tokenizer, states[index], predicted[index], ref,
                                    "A_20261003", evidence_kind="cpu_fixture")

    def test_valid_replay_and_actual_token_accounting_support_single_reading(self):
        fixture = self.fixture()
        for index in (0, 1):
            row = self.score(fixture, index)
            self.assertTrue(row["scalar_correct"] and row["supported_correct"])
            self.assertEqual(row["continuation_calls"], 2)
            self.assertEqual(row["selected_reading_ids"], ["reading:r1"])

    def test_count_coincidence_and_silent_multi_entity_first_are_not_supported(self):
        row = self.score(self.fixture(function="Count"))
        self.assertTrue(row["scalar_correct"]); self.assertFalse(row["supported_correct"])
        self.assertEqual(row["support_reason"], "unsupported_terminal")
        row = self.score(self.fixture(dependency=0))
        self.assertTrue(row["scalar_correct"]); self.assertFalse(row["supported_correct"])
        self.assertEqual(row["support_reason"], "nonunique_or_wrong_source_reading")

    def test_wrong_unique_source_with_same_value_is_not_supported(self):
        fixture = self.fixture()
        episode = evaluation.restore(fixture[0], fixture[2][1])
        episode.step("QueryAttr", ["value_text"], [2]); episode.finish(3)
        result = evaluation.supported_answer(episode, fixture[4])
        self.assertTrue(result["scalar_correct"]); self.assertFalse(result["supported_correct"])
        self.assertEqual(result["selected_reading_ids"], ["reading:r2"])

    def test_wrong_field_and_qualifier_same_scalar_remain_secondary(self):
        fixture = self.fixture()
        for function, inputs in (("QueryAttr", ["other_metadata"]), ("QueryAttr", ["scalar_value"]),
                                 ("QueryAttrQualifier", ["value_text", "1", "qualifier"])):
            episode = evaluation.restore(fixture[0], fixture[2][0])
            episode.handles.append(Handle(function=function, value="1", inputs=inputs, dependencies=[1]))
            episode.finish(2)
            result = evaluation.supported_answer(episode, fixture[4])
            self.assertTrue(result["scalar_correct"])
            self.assertFalse(result["supported_correct"])
            self.assertIn(result["support_reason"], {"wrong_value_field", "unsupported_terminal"})

    def test_wrong_tokens_prompt_count_or_termination_is_rejected(self):
        for change in ("input", "token", "stop", "event"):
            fixture = self.fixture(); row = fixture[3][0]
            if change == "input": row["turn_tokens"][0]["input_tokens"] += 1
            elif change == "token": row["turn_tokens"][0]["generated_token_ids"][0] += 1
            elif change == "stop": row["stop_reason"] = "call_budget"
            else: row["events"][-1]["observation"]["answer"] = "changed"
            with self.subTest(change=change), self.assertRaises(ValueError): self.score(fixture)

    def test_question_pairing_retains_seeds_conditions_and_distinguishes_secondary(self):
        scored = []
        correct = {("A_20261003", "clean"): True, ("C_20261003", "clean"): True,
            ("A_20261003", "divergent"): False, ("C_20261003", "divergent"): True,
            ("A_20261004", "clean"): False, ("C_20261004", "clean"): True,
            ("A_20261004", "divergent"): True, ("C_20261004", "divergent"): False}
        for arm in evaluation.ARMS:
            for condition in evaluation.CONDITIONS:
                scored.append({"id": "fixture:q", "arm": arm, "condition": condition,
                               "supported_correct": correct[(arm, condition)], "scalar_correct": True})
        result = evaluation.paired_statistics(scored, ["fixture:q"])
        means = result["mean_across_two_continuation_seeds"]["supported_correct"]
        self.assertEqual(means["clean"]["delta_percentage_points"], 50)
        self.assertEqual(means["divergent"]["delta_percentage_points"], 0)
        self.assertEqual(means["difference_of_differences_pp"], -50)
        self.assertEqual(result["by_seed"]["supported_correct"]["20261004"]["divergent"]["regressed"], 1)
        self.assertEqual(result["mean_across_two_continuation_seeds"]["scalar_correct"]["difference_of_differences_pp"], 0)
        self.assertEqual(result["question_units"], 1)
        with self.assertRaises(ValueError): evaluation.paired_statistics(scored[:-1], ["fixture:q"])
        with self.assertRaises(ValueError): evaluation.paired_statistics(scored+[scored[0]], ["fixture:q"])

    def test_missing_arm_or_reordered_states_are_rejected(self):
        _, _, states, predicted, _ = self.fixture()
        full = {arm: deepcopy(predicted) for arm in evaluation.ARMS}
        evaluation.validate_inventory_rows(states, full)
        full.pop(evaluation.ARMS[-1])
        with self.assertRaises(ValueError): evaluation.validate_inventory_rows(states, full)
        full = {arm: deepcopy(predicted) for arm in evaluation.ARMS}; full[evaluation.ARMS[0]].reverse()
        with self.assertRaises(ValueError): evaluation.validate_inventory_rows(states, full)

    def test_incomplete_arm_refuses_before_any_prediction_read(self):
        with tempfile.TemporaryDirectory(prefix="mechanism_scoring_fixture_") as folder:
            root = Path(folder); arms = {}
            for arm in evaluation.ARMS:
                output, runtime, job = [root/(arm+suffix) for suffix in (".jsonl", ".runtime.json", ".job.json")]
                output.write_text("NEVER PARSE AN INCOMPLETE MODEL OUTPUT\n")
                runtime.write_text(json.dumps({"schema": "radar_kopl_mechanism_runtime_v1", "status": "completed",
                    "arm": arm, "states": 42, "predictions": {"rows": 42}}))
                job.write_text(json.dumps({"status": "completed", "finished_at": 2, "returncode": 0}))
                arms[arm] = {"output_path": str(output), "runtime_path": str(runtime), "outer_job": str(job)}
            plan = {"schema": "radar_kopl_mechanism_execution_v1", "ready": True, "evidence_kind": "real_model", "arms": arms}
            (root/"plan.json").write_text(json.dumps(plan))
            complete = {"status": "completed", "plan_sha256": hashlib.sha256((root/"plan.json").read_bytes()).hexdigest(),
                        "outputs_sha256": {path: "fixture" for spec in arms.values() for path in spec.values()}}
            (root/"generation.complete.json").write_text(json.dumps(complete))
            last = Path(arms[evaluation.ARMS[-1]]["runtime_path"])
            changed = json.loads(last.read_text()); changed["status"] = "running"; last.write_text(json.dumps(changed))
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "rows", side_effect=AssertionError("Partial output read")), \
                    self.assertRaisesRegex(ValueError, "Partial or failed"):
                evaluation.completed_markers(root/"plan.json")

    def native_fixture(self):
        _, _, pair, _, _ = self.fixture()
        original, native, mappings, portable = [], [], [], []
        for i in range(21):
            for state in pair:
                old = deepcopy(state); old["id"] = f"fixture:q{i}"
                current = deepcopy(old)
                current["state_sha256"] = hashlib.sha256((old["id"]+old["condition"]+"native").encode()).hexdigest()
                logical = hashlib.sha256((old["id"]+old["condition"]+"logical").encode()).hexdigest()
                original.append(old); native.append(current)
                mappings.append({"id": old["id"], "condition": old["condition"],
                    "source_ordered_state_sha256": old["state_sha256"],
                    "native_ordered_state_sha256": current["state_sha256"],
                    "logical_state_sha256": logical, "ordered_hash_changed": True})
                portable.append({"id": old["id"], "condition": old["condition"],
                    "source_ordered_state_sha256": old["state_sha256"], "logical_state_sha256": logical})
        return original, native, {"state_mappings": mappings, "changed_ordered_hashes": 42}, {"states": portable}

    def test_native_state_binding_accepts_only_the_declared_fingerprint_changes(self):
        values = self.native_fixture()
        evaluation.validate_native_state_rows(*values)
        for key in ("source_ordered_state_sha256", "native_ordered_state_sha256", "logical_state_sha256"):
            changed = deepcopy(values); changed[2]["state_mappings"][0][key] = "unbound"
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluation.validate_native_state_rows(*changed)

    def test_messages_events_budget_or_types_cannot_be_hidden_as_a_hash_update(self):
        for kind in ("message", "event", "budget", "type"):
            values = self.native_fixture()
            for row in values[1][:2]:
                if kind == "message": row["messages"][0]["content"] += " correct handle hint"
                elif kind == "event": row["events"][0]["observation"]["count"] += 1
                elif kind == "budget": row["remaining_calls"] -= 1
                else: row["remaining_calls"] = float(row["remaining_calls"])
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "non-hash field"):
                evaluation.validate_native_state_rows(*values)


if __name__ == "__main__": unittest.main()
