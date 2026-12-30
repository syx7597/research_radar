"""CPU fixtures for batched handoffs. No model or external datasets required."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from experiments.agent_feedback.environment import Episode, call_message, compact, prompt_messages, tool_schemas
from experiments.agent_feedback.inference import execute_response
from experiments.dag_training import generate


FIND = call_message("step", {"function": "FindAll", "inputs": [], "dependencies": []})["content"]
COUNT = call_message("step", {"function": "Count", "inputs": [], "dependencies": [0]})["content"]
FINISH = call_message("finish", {"answer_handle": 1})["content"]
BAD = "invalid action"
OLD = "local variable 'v' referenced before assignment"
NEW = "cannot access local variable 'v' where it is not associated with a value"


class Engine:
    def FindAll(self, dependencies, inputs):
        return [], None

    def Count(self, dependencies, inputs):
        return len(dependencies[0][0])

    def What(self, dependencies, inputs):
        raise UnboundLocalError(NEW)


class Tokenizer:
    pad_token_id, eos_token_id = 0, 99

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tools=tool_schemas(), tokenize=True, return_dict=False, add_generation_prompt=True)
        self.prompts.append(deepcopy(messages))
        return [7] * (int(messages[1]["content"]) + len(messages))

    def decode(self, tokens, *, skip_special_tokens):
        assert not skip_special_tokens and 99 not in tokens and 0 not in tokens
        return {1: FIND, 2: COUNT, 3: FINISH}.get(tokens[0], BAD)


class TestDagGeneration(unittest.TestCase):
    def setUp(self):
        self.ex = SimpleNamespace(engine=Engine())
        self.tok = Tokenizer()

    def state(self, actions=(), ident="one", length=10):
        ep, messages = Episode(self.ex), prompt_messages(str(length))
        for text in actions:
            obs = execute_response(ep, text)
            messages.extend([{"role": "assistant", "content": text}, {"role": "tool", "content": compact(obs)}])
        return dict(id=ident, messages=messages, events=ep.events)

    def infer(self, rows, callback, batch_size=8):
        return list(generate.infer_rows(self.ex, self.tok, callback, rows, batch_size))

    def test_batch_order_replay_and_new_tokens_only(self):
        inputs = [self.state(), self.state([FIND, BAD], "two"), self.state([FIND, COUNT], 3)]
        before = deepcopy(inputs)
        callback = Mock(side_effect=[[[1, 99, 0], [2, 99, 0]], [[2, 99], [3, 99]], [[3, 99]], [[3, 99]]])
        rows = self.infer(inputs, callback, batch_size=2)
        self.assertEqual(inputs, before)
        self.assertEqual([(len(c.args[0]), c.args[1]) for c in callback.call_args_list],
                         [(2, 192), (2, 192), (1, 192), (1, 192)])
        self.assertEqual([r["id"] for r in rows], ["one", "two", 3])
        self.assertEqual([r["input_tokens"] for r in rows], [42, 34, 16])
        self.assertEqual([r["generated_tokens"] for r in rows], [6, 4, 2])
        for source, row in zip(inputs, rows):
            self.assertEqual(row["messages"][:len(source["messages"])], source["messages"])
            self.assertEqual(row["prefix_calls"], len(source["events"]))
            self.assertEqual(row["invalid_calls"], 0)
            self.assertEqual(row["prediction"], "0")
            self.assertEqual(row["stop_reason"], "finished")
            self.assertEqual(row["selected_handle"], 1)
            self.assertEqual(row["calls"], row["prefix_calls"] + row["continuation_calls"])
            replayed = self.state([m["content"] for m in row["messages"][2::2]])
            self.assertEqual(row["events"], replayed["events"])
            self.assertEqual(row["messages"], replayed["messages"])

    def test_independent_limits_for_remaining_window_and_generation(self):
        rows = [self.state(length=8190), self.state(ident="short", length=8189), self.state(ident="long")]
        callback = Mock(side_effect=lambda prompts, limit: [[4] * limit for _ in prompts])
        outputs = self.infer(rows, callback)
        self.assertEqual([c.args[1] for c in callback.call_args_list], [1] + [192] * 10 + [128])
        self.assertEqual([r["generated_tokens"] for r in outputs], [0, 1, 2048])
        self.assertEqual([r["stop_reason"] for r in outputs], ["context_budget"] * 2 + ["generation_budget"])
        self.assertEqual([r["invalid_calls"] for r in outputs], [0, 1, 11])

    def test_success_and_exhaustion_on_call_24(self):
        rows = [self.state([BAD] * 21 + [FIND, COUNT]), self.state([BAD] * 23, "two")]
        done, exhausted = self.infer(rows, lambda prompts, limit: [[3, 99], [4, 0]])
        for row in (done, exhausted):
            self.assertEqual((row["calls"], row["remaining_calls"], row["continuation_calls"]), (24, 1, 1))
        self.assertEqual((done["prediction"], done["stop_reason"]), ("0", "finished"))
        self.assertEqual((exhausted["prediction"], exhausted["stop_reason"]), (None, "call_budget"))
        self.assertEqual(exhausted["generated_tokens"], 1)

    def test_known_python_wording_is_logged_and_original_is_visible(self):
        what = call_message("step", {"function": "What", "inputs": [], "dependencies": [0]})["content"]
        row = self.state([FIND, what])
        obs = row["events"][-1]["observation"]
        obs["detail"] = OLD
        row["messages"][-1]["content"] = compact(obs)
        snapshot = deepcopy(row)
        result, = self.infer([row], Mock(side_effect=[[[2, 99]], [[3, 99]]]))
        self.assertEqual(self.tok.prompts[0], snapshot["messages"])
        self.assertEqual(result["events"][:2], snapshot["events"])
        self.assertEqual(result["replay_differences"], [dict(call=2, error="UnboundLocalError",
                                                             saved_detail=OLD, replayed_detail=NEW)])
        self.assertEqual(result["prediction"], "0")
        for detail in (OLD.replace("'v'", "'v1'"), "different failure"):
            obs["detail"] = detail
            row["messages"][-1]["content"] = compact(obs)
            with self.assertRaisesRegex(ValueError, "Replay mismatch"):
                self.infer([row], Mock())

    def test_tampering_terminal_states_and_extra_targets_are_rejected(self):
        cases = [[dict(self.state(), answer="forbidden")], [self.state(), self.state()],
                 [self.state([FIND, COUNT, FINISH])], [self.state([BAD] * 24)]]
        for mutation in ("extra", "tool", "action", "prompt", "role", "typed"):
            row = self.state([FIND])
            messages = row["messages"]
            if mutation == "extra":
                messages[-1]["target"] = "forbidden"
            if mutation == "tool":
                messages[-1]["content"] = "{}"
            if mutation == "action":
                messages[-2]["content"] = COUNT
            if mutation == "prompt":
                messages[0]["content"] += "changed"
            if mutation == "role":
                messages[-1]["role"] = "user"
            if mutation == "typed":
                obs = row["events"][0]["observation"]
                obs["handle"] = False
                messages[-1]["content"] = compact(obs)
            cases.append([row])
        callback = Mock()
        for index, rows in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.infer(rows, callback)
        callback.assert_not_called()

    def test_bad_batch_outputs_rejected(self):
        for tails in ([], [[]], [[True]], [[1] * 193]):
            with self.assertRaises(ValueError):
                self.infer([self.state()], Mock(return_value=tails))

    def test_cuda_adapter_uses_greedy_generation_and_removes_full_padded_width(self):
        libs = {name: MagicMock(__name__=name, __version__="fixture") for name in ("torch", "transformers", "peft")}
        hf, peft = libs["transformers"], libs["peft"]
        hf.AutoTokenizer.from_pretrained.return_value = self.tok
        inputs = {"input_ids": SimpleNamespace(shape=(2, 3)), "attention_mask": object()}
        self.tok.pad = Mock()
        self.tok.pad.return_value.to.return_value = inputs
        model = peft.PeftModel.from_pretrained.return_value.eval.return_value
        result = model.generate.return_value
        result.__getitem__.return_value.tolist.return_value = [[1, 99], [2, 99]]
        with patch.dict(sys.modules, libs):
            _, decode, _ = generate._cuda_model("adapter")
            self.assertEqual(decode([[7], [7, 7, 7]], 16), [[1, 99], [2, 99]])
        hf.AutoTokenizer.from_pretrained.assert_called_once_with(
            generate.BASE, local_files_only=True, padding_side="left")
        peft.PeftModel.from_pretrained.assert_called_once_with(
            hf.AutoModelForCausalLM.from_pretrained.return_value.cuda.return_value, "adapter", local_files_only=True)
        model.generate.assert_called_once_with(**inputs, max_new_tokens=16, do_sample=False, num_beams=1,
                                               use_cache=True, pad_token_id=0, eos_token_id=99)
        result.__getitem__.assert_called_with((slice(None), slice(3, None)))

    def test_late_bad_state_fails_before_model_loading_or_output(self):
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(states=Path(folder) / "input.jsonl", output=Path(folder) / "out.jsonl",
                                   adapter=Path(folder), batch_size=1)
            bad = self.state([FIND], "bad")
            bad["events"][0]["tool"] = "invalid"
            args.states.write_text("".join(json.dumps(r) + "\n" for r in (self.state(), bad)))
            with patch.dict(generate.os.environ, PYTHONHASHSEED="20261003"), \
                    patch.object(generate, "KoPLExecutor", return_value=self.ex), \
                    patch.object(generate, "_cuda_model") as load, self.assertRaisesRegex(ValueError, "Replay mismatch"):
                generate.run(args)
            load.assert_not_called()
            self.assertFalse(args.output.exists())
            for path in (args.output, args.output.with_suffix(".runtime.json")):
                path.write_text("preserve")
                with self.assertRaises(FileExistsError):
                    generate.run(args)
                self.assertEqual(path.read_text(), "preserve")
                path.unlink()


if __name__ == "__main__":
    unittest.main()
