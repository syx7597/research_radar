"""Synthetic CPU-only checks for the ACE GPU worker, including legacy parity."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments.agent_feedback import rebuilt_same_state_inference as original
from experiments.agent_feedback.environment import Episode, compact, prompt_messages
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.same_state import object_sha, state_sha
from experiments.recovery_ace import infer
from tests.test_agent_feedback_recovery import Engine, finish, step


E = "E_20261003"
A = "A_20261003"
QUESTIONS = [{"id": f"train:{k}", "question": f"Count the entries in group {k}"} for k in range(10)]
ACTIONS = {1: step("FindAll"), 2: step("Count", dependencies=[0]), 3: finish(1),
           4: "malformed", 5: finish(2), 6: step("Find", ["Gamma"])}


class Tokenizer:
    eos_token_id, pad_token_id = 99, 0

    def __init__(self, length=None):
        self.length = length or (lambda messages: len(messages) + 6)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tools": original.tool_schemas(), "add_generation_prompt": True,
                          "tokenize": True, "return_dict": False}
        return [8] * self.length(messages)

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens is False
        return ACTIONS.get(tokens[0] if tokens else -1, "invalid")


def actions(*ids):
    stream = iter(ids)
    return lambda prompts, limit: [[next(stream), 99, 0, 0] for _ in prompts]


def pair(executor, rejected=False):
    records = []
    for condition, plan in (("clean", [1]), ("divergent", [1, 4 if rejected else 6])):
        episode = Episode(executor, max_calls=len(plan)+22)
        messages = prompt_messages("How many entries?")
        for action in plan:
            text = ACTIONS[action]
            obs = execute_response(episode, text)
            messages.extend([{"role": "assistant", "content": text},
                             {"role": "tool", "content": compact(obs)}])
        records.append({"id": "train:123", "condition": condition, "events": episode.events,
                        "messages": messages, "remaining_generated_tokens": 2048,
                        "prefix_calls": len(plan), "remaining_calls": 22,
                        "state_sha256": state_sha(episode)})
    return records


class ACEInferenceTests(unittest.TestCase):
    def setUp(self):
        self.executor = SimpleNamespace(engine=Engine())
        self.states = pair(self.executor)

    def run_rows(self, callback, *, mode="resume", arm=E, rows=None, tokenizer=None, **kwargs):
        if rows is None:
            rows = self.states if mode == "resume" else QUESTIONS
        with patch("builtins.open", side_effect=AssertionError("Unexpected file read")), \
             patch.object(Path, "open", side_effect=AssertionError("Unexpected path read")):
            return list(infer.infer_rows(self.executor, tokenizer or Tokenizer(), callback,
                                         rows, mode=mode, arm=arm, **kwargs))

    def test_resume_identical_to_rebuilt_worker_for_frozen_arms(self):
        for rejected in (False, True):
            states = pair(self.executor, rejected)
            plan = [2, 3, 2, 3 if rejected else 5]
            for arm in original.ARMS:
                old = actions(*plan)
                baseline = list(original.resume_rows(self.executor, Tokenizer(),
                    lambda ids, n: ids + old([ids], n)[0], states, arm))
                self.assertEqual(baseline, self.run_rows(actions(*plan), rows=states, arm=arm))

    def test_resume_e_keeps_identities_and_replays_changed_handles_across_slice(self):
        before = deepcopy(self.states)
        full = self.run_rows(actions(2, 3, 2, 5))
        self.assertEqual(self.states, before)
        self.assertEqual(full, self.run_rows(actions(2, 3), stop=1) + self.run_rows(actions(2, 5), start=1))
        self.assertEqual([r["calls"] for r in full], [3, 4])
        for r in full:
            self.assertEqual((r["arm"], r["evidence_kind"]), (E, "cpu_fixture"))
            self.assertEqual((r["continuation_calls"], r["invalid_calls"]), (2, 0))
            self.assertEqual((r["prediction"], r["stop_reason"]), ("3", "finished"))
            self.assertEqual(r["generated_tokens"], 4)
            self.assertEqual(r["total_tokens"], r["input_tokens"]+4)

    def test_collect_i_and_full_qa_share_batch_eight_behavior(self):
        for arm in ("I", *infer.ARMS):
            seen = []
            def generate(prompts, limit):
                seen.append((len(prompts), limit))
                return [[(len(ids)-8)//2+1, 99, 0] for ids in prompts]
            rows = self.run_rows(generate, mode="collect", arm=arm, start=1)
            self.assertEqual(seen, [(8, 192)]*3+[(1, 192)]*3)
            self.assertEqual([r["id"] for r in rows], [q["id"] for q in QUESTIONS[1:]])
            for row in rows:
                self.assertEqual((row["calls"], row["input_tokens"], row["generated_tokens"]), (3, 30, 6))
                self.assertEqual((row["selected_handle"], row["prediction"], row["arm"]), (1, "3", arm))
                self.assertNotIn("condition", row)
                self.assertEqual(len(row["messages"]), 8)

    def test_collect_near_context_limit_never_truncates_another_item(self):
        def length(messages):
            if messages[1]["content"] == QUESTIONS[0]["question"]:
                return 8191 if len(messages) == 2 else 8192
            return len(messages) + 6
        limits = []
        def generate(prompts, limit):
            limits.append(limit)
            return [[4]] if limit == 1 else [[(len(ids)-8)//2+1, 99] for ids in prompts]
        rows = self.run_rows(generate, mode="collect", arm="I", stop=2, tokenizer=Tokenizer(length))
        self.assertEqual(limits, [1, 192, 192, 192])
        self.assertEqual([r["stop_reason"] for r in rows], ["context_budget", "finished"])

    def test_invalid_continuations_count_new_calls_only_and_respect_last_finish(self):
        states = pair(self.executor, True)
        for mode, budget in (("resume", 22), ("collect", 24)):
            rows = self.run_rows(lambda prompts, n: [[4, 99]] * len(prompts),
                mode=mode, rows=states if mode == "resume" else QUESTIONS[:2])
            for row in rows:
                self.assertEqual((row["invalid_calls"], row["stop_reason"]), (budget, "call_budget"))
                self.assertIsNone(row["prediction"])
        rows = self.run_rows(actions(*(([4]*20+[2, 3])*2)), rows=states)
        self.assertEqual([r["prediction"] for r in rows], ["3", "3"])
        self.assertEqual([r["invalid_calls"] for r in rows], [20, 20])

    def test_generation_limit_is_fresh_on_resume(self):
        limits = []
        def generate(prompts, n):
            limits.append(n)
            return [[4]*n]
        rows = self.run_rows(generate)
        self.assertEqual(limits, ([192]*10+[128])*2)
        self.assertTrue(all(r["generated_tokens"] == 2048 and r["stop_reason"] == "generation_budget"
                            for r in rows))

    def test_corrupt_tokens_and_missing_batch_rejected(self):
        for tail in ([], [[]], [[True]], [[-1]], [[4]*193], [[1], [2]]):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                self.run_rows(lambda prompts, n: tail)

    def test_inventory_validation_including_unsampled_rows(self):
        never = Mock(side_effect=AssertionError("No generation expected"))
        for case in (dict(rows=self.states[::-1]), dict(rows=self.states[:1]), dict(rows=self.states*2),
                     dict(arm="I"), dict(arm="E"), dict(mode="other"),
                     dict(start=-1), dict(stop=0), dict(start=2), dict(stop=3)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.run_rows(never, **case)
        for key in ("answer", "reference", "gold", "program", "suffix"):
            states = deepcopy(self.states)
            states[1][key] = "fixture"
            questions = deepcopy(QUESTIONS)
            questions[-1][key] = "fixture"
            with self.assertRaises(ValueError):
                self.run_rows(never, rows=states, stop=1)
            with self.assertRaises(ValueError):
                self.run_rows(never, rows=questions, stop=1, mode="collect")
        bad = deepcopy(self.states)
        bad[0]["messages"][2]["reference"] = "fixture"
        bad[1]["messages"][2]["reference"] = "fixture"
        with self.assertRaises(ValueError):
            self.run_rows(never, rows=bad)
        for row in self.states:
            row["remaining_calls"] = 21
        with self.assertRaises(ValueError):
            self.run_rows(never)
        never.assert_not_called()

    def test_role_binding_prevents_ac_adapter_reuse_as_e(self):
        for name, sha in infer.REBUILT.items():
            infer._check_arm(name, sha, sha)
            with self.assertRaises(ValueError):
                infer._check_arm(E, sha, sha)
            with self.assertRaises(ValueError):
                infer._check_arm(name, "f"*64)
        with self.assertRaises(ValueError):
            infer._check_arm(E, "a"*64, "b"*64)
        infer._check_arm(E, "a"*64, "a"*64)

    def test_e_training_sentinel_binds_seed_and_model(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            f = folder / "complete.json"
            data = {"status": "completed", "arm": "E", "seed": 20261003,
                    "files_sha256": {"model/adapter_model.safetensors": "a"*64,
                                     "model/adapter_config.json": infer.CONFIG_SHA}}
            f.write_text(json.dumps(data))
            self.assertIn(str(f), infer._check_e_training(folder/"model", E, "a"*64))
            for name, sha in ((E, "b"*64), ("E_20261004", "a"*64)):
                with self.assertRaises(ValueError):
                    infer._check_e_training(folder/"model", name, sha)
            f.write_text(json.dumps(dict(data, arm="C")))
            with self.assertRaises(ValueError):
                infer._check_e_training(folder/"model", E, "a"*64)

    def test_initial_state_preflight_checks_all_hashes(self):
        args = SimpleNamespace(mode="resume", cohort=None)
        tokenizer = Tokenizer()
        info = infer._preflight(args, self.states, self.executor, tokenizer)
        with tempfile.TemporaryDirectory() as temp:
            args.cohort = Path(temp).resolve() / "cohort.json"
            expected = {s["id"]: {} for s in self.states}
            for s in self.states:
                expected[s["id"]][s["condition"]] = object_sha(original.prompt_ids(tokenizer, s["messages"]))
            args.cohort.write_text(json.dumps({"initial_prompt_ids_sha256": expected}))
            self.assertEqual(infer._preflight(args, self.states, self.executor, tokenizer)
                             ["initial_prompt_inventory_sha256"], info["initial_prompt_inventory_sha256"])
            self.states[1]["state_sha256"] = "0"*64
            with self.assertRaises(ValueError):
                infer._preflight(args, self.states, self.executor, tokenizer)

    def test_cli_rejects_gold_paths_aliases_and_changed_inputs_before_model_load(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            path = folder / "new.questions.jsonl"
            path.write_text(json.dumps(QUESTIONS[0])+"\n")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            args = infer.parse_args(["--input", str(path), "--output", str(folder/"out.jsonl"),
                "--mode", "collect", "--arm", "I", "--model", "base", "--adapter", "I",
                "--kb", "kb.json", "--input-sha256", digest])
            self.assertEqual(infer.load_input(args), (QUESTIONS[:1], digest))
            path.write_text(json.dumps(QUESTIONS[1])+"\n")
            with self.assertRaises(ValueError):
                infer.load_input(args)
            gold = folder / "pool.gold.jsonl"
            gold.write_text('{"answer":"excluded"}\n')
            alias = folder / "alias.questions.jsonl"
            alias.symlink_to(gold)
            hard = folder / "hard.questions.jsonl"
            os.link(gold, hard)
            with patch.object(Path, "read_bytes", side_effect=AssertionError("No answer bytes may be read")):
                for args.input in (gold, alias, hard):
                    with self.assertRaises(ValueError):
                        infer.run(args)

    def test_partial_outputs_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            for ext in (".runtime.json", ".jsonl"):
                out = Path(temp).resolve() / "new.jsonl"
                existing = out.with_suffix(ext)
                existing.write_text("original")
                with self.assertRaises(FileExistsError):
                    infer.run(SimpleNamespace(output=out))
                self.assertEqual(existing.read_text(), "original")
                existing.unlink()


if __name__ == "__main__":
    unittest.main()
