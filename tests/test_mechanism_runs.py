"""CPU fixtures for bounded KoPL continuation and four-arm resource accounting."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from experiments.radar_domain import mechanism_runs_20261209 as run
from tests import test_rebuilt_same_state_inference as fixture


class MechanismTokenTests(unittest.TestCase):
    def setUp(self):
        source = fixture.RebuiltSameStateInferenceTest("test_finish_preserves_order_history_and_full_prefill_eos_accounting")
        source.setUp(); self.executor, self.states = source.executor, source.states

    def test_callback_tokens_preserve_the_original_trajectory_and_counts(self):
        actions = iter([101, 102, 101, 102])
        with patch.object(Path, "open", side_effect=AssertionError("Pure continuation cannot read gold/files")):
            result = list(run.captured_resume_rows(self.executor, fixture.FakeTokenizer(),
                lambda ids, allowance: ids+[next(actions), 99, 0, 0], self.states, fixture.ARM))
        self.assertEqual([r["prediction"] for r in result], ["0", "0"])
        self.assertEqual([r["input_tokens"] for r in result], [30, 34])
        self.assertEqual([r["generated_tokens"] for r in result], [4, 4])
        for row in result:
            self.assertEqual(row["evidence_kind"], "cpu_fixture")
            self.assertEqual(len(row["turn_tokens"]), 2)
            self.assertEqual(row["turn_tokens"][0]["generated_token_ids"], [101, 99, 0, 0])
            self.assertEqual(row["turn_tokens"][0]["generated_tokens"], 2)
            self.assertTrue(all(t["granted_tokens"] == 192 for t in row["turn_tokens"]))

    def test_reference_fields_and_changed_states_are_rejected_before_generation(self):
        for mutation in ("reference_answer", "state_sha256"):
            states = deepcopy(self.states); states[0][mutation] = "forbidden/change"
            callback = Mock(side_effect=AssertionError("Invalid input must not generate"))
            with self.assertRaises(ValueError):
                list(run.captured_resume_rows(self.executor, fixture.FakeTokenizer(), callback, states, fixture.ARM))
            callback.assert_not_called()

    def test_model_callback_cannot_exceed_or_rewrite_the_prompt(self):
        for callback in (lambda ids, n: ids+[103]*(n+1), lambda ids, n: [8]+ids[1:]+[103]):
            with self.assertRaises(ValueError):
                list(run.captured_resume_rows(self.executor, fixture.FakeTokenizer(), callback, self.states, fixture.ARM))


class MechanismNativeBindingTests(unittest.TestCase):
    def fixture(self):
        ids = [f"fixture:{i}" for i in range(21)]
        source = [{"id": identity, "condition": condition, "messages": [{"role": "user", "content": "unchanged CPU history"}],
                   "events": [], "prefix_calls": 1, "remaining_calls": 22, "remaining_generated_tokens": 2048,
                   "state_sha256": "a"*64} for identity in ids for condition in ("clean", "divergent")]
        native = [{**deepcopy(row), "state_sha256": "b"*64} for row in source]
        prep = {"question_ids": ids, "states": {"path": str(run.DATA/"states.jsonl"), "sha256": "source", "rows": 42},
                "kb": {"path": str(run.DATA/"kb.json"), "sha256": "kb"}}
        prep["generation_inputs_sha256"] = {prep["states"]["path"]: "source", prep["kb"]["path"]: "kb"}
        cpu = {"runtime_states": {"path": str(run.DATA/"states.linux.jsonl"), "sha256": "native", "rows": 42},
               "native_state_review": {"path": str(run.NATIVE_REVIEW), "sha256": "proof"}}
        proof = {"schema": "radar_kopl_native_state_binding_v1", "status": "passed", "source_states": prep["states"],
                 "runtime_states": cpu["runtime_states"], "kb": prep["kb"], "all_non_hash_fields_identical": True,
                 "all_visible_histories_replayed": True, "logical_states_match": True,
                 "all_42_oracle_observations_and_answers_match": True, "executor_modified": False, "model_runs": 0, "gpu_used": False,
                 "state_mappings": [{"id": s["id"], "condition": s["condition"], "source_ordered_state_sha256": s["state_sha256"],
                                     "native_ordered_state_sha256": n["state_sha256"]} for s, n in zip(source, native)],
                 "inputs_sha256": {"private_oracle_reference.jsonl": "never_expand"}}
        return prep, cpu, proof, source, native

    def test_generation_binding_replaces_source_without_expanding_oracle_inputs(self):
        prep, cpu, proof, _, _ = self.fixture()
        result = run.native_generation_inputs(prep, cpu)
        self.assertNotIn(prep["states"]["path"], result)
        self.assertEqual(result[cpu["runtime_states"]["path"]], "native")
        self.assertEqual(result[str(run.NATIVE_REVIEW)], "proof")
        self.assertNotIn("private_oracle_reference.jsonl", result)
        with patch.object(run, "read", return_value=proof), patch.object(run, "check") as check:
            self.assertEqual(run.native_metadata(prep, cpu), proof)
            check.assert_called_once_with({str(run.NATIVE_REVIEW): "proof"})

    def test_only_ordered_fingerprint_can_change(self):
        prep, cpu, proof, source, native = self.fixture()
        with patch.object(run, "rows", side_effect=[source, native]):
            run.verify_native_pairs(prep, cpu, proof)
        native[0]["messages"][0]["content"] = "changed model input"
        with patch.object(run, "rows", side_effect=[source, native]), self.assertRaisesRegex(ValueError, "only the ordered"):
            run.verify_native_pairs(prep, cpu, proof)

    def test_missing_native_oracle_confirmation_rejected(self):
        prep, cpu, proof, _, _ = self.fixture()
        proof["all_42_oracle_observations_and_answers_match"] = False
        with patch.object(run, "read", return_value=proof), patch.object(run, "check"), self.assertRaises(ValueError):
            run.native_metadata(prep, cpu)


class MechanismBudgetTests(unittest.TestCase):
    def setUp(self):
        old_paths = run.old_jobs()
        self.tmp = tempfile.TemporaryDirectory(); cwd = Path.cwd()
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, cwd); os.chdir(self.tmp.name)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(run.public, "PROJECT", Path.cwd()))
        costs = (916.9792482852936, 925.8569147586823, 1595.956300497055, 1395.374383687973,
                 1319.4118390083313, 1219.2078478336334, 2668.996520757675, 782.4353673458099, 925.8355498313904)
        self.assertEqual(len(old_paths), len(costs))
        for path, cost in zip(old_paths, costs):
            self.write(path, {"started_at": 1000, "finished_at": 1000+cost, "gpus": [0], "cpu_fixture": True})
        self.write(run.public.JOBS/"fixture_prior.json", {"started_at": 1000,
            "finished_at": 1000+run.shared.ANCHOR_SECONDS-run.PRIOR, "gpus": [0], "cpu_fixture": True})
        self.value = {"arms": run.arm_specs(), "old_outer_sha256": run.hashes(old_paths)}

    def write(self, path, value):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def test_all_four_1800_second_reservations_count_old_fees_once(self):
        result = run.budget(self.value, {arm: 1800 for arm in run.ARMS})
        self.assertAlmostEqual(result["prior_domain_gpu_seconds"], run.PRIOR)
        self.assertEqual(result["additional_gpu_seconds"], 0)
        self.assertEqual(set(result["arms_gpu_seconds"]), set(run.ARMS))
        self.assertEqual([s["gpu_index"] for s in self.value["arms"].values()], [0, 1, 2, 3])

    def test_actual_usage_and_remaining_reservations_share_exact_7200_limit(self):
        reserves = {}
        for arm, elapsed in zip(run.ARMS, (900, 800, 700, 600)):
            spec = self.value["arms"][arm]
            self.write(spec["outer_job"], {"started_at": 1000, "finished_at": 1000+elapsed,
                "gpus": [spec["gpu_index"]], "cpu_fixture": True})
            reserves[arm] = 1800-elapsed
        result = run.budget(self.value, reserves)
        self.assertEqual(result["additional_gpu_seconds"], 3000)
        self.assertAlmostEqual(result["domain_gpu_seconds"], run.PRIOR+3000)
        reserves[run.ARMS[0]] += 1
        with self.assertRaises(RuntimeError): run.budget(self.value, reserves)

    def test_other_active_job_and_invalid_allocations_are_rejected(self):
        for value in ({"unexpected": 1}, {run.ARMS[0]: -1}, {run.ARMS[0]: True}, {run.ARMS[0]: float("nan")}):
            with self.assertRaises(ValueError): run.budget(self.value, value)
        self.write(run.public.JOBS/"fixture_foreign.json", {"started_at": 1, "finished_at": None, "gpus": [0], "cpu_fixture": True})
        with self.assertRaisesRegex(RuntimeError, "Another project job"): run.budget(self.value)

    def test_four_complete_owned_workers_gate_the_cpu_evaluator(self):
        self.value.update(runtime={"python_executable": "cpu_fixture_python"}, question_ids=[f"fixture:{i}" for i in range(21)],
                          evaluation_implementation_sha256={})
        self.write(run.ROOT/"plan.json", self.value)
        def spawn(command, **kwargs):
            arm = command[-1]; spec = self.value["arms"][arm]
            data = [{"id": i, "condition": c, "arm": arm, "evidence_kind": "real_model", "cpu_fixture": True}
                    for i in self.value["question_ids"] for c in ("clean", "divergent")]
            Path(spec["output_path"]).write_text("".join(json.dumps(r)+"\n" for r in data))
            self.write(spec["runtime_path"], {"status": "completed", "states": 42, "cpu_fixture": True,
                "predictions": {"sha256": run.sha(spec["output_path"])}})
            return Mock(pid=90000+spec["gpu_index"], poll=Mock(return_value=0), wait=Mock(return_value=0))
        with patch.object(run, "plan", return_value=self.value), patch.object(run.public, "require_runtime"), \
             patch.object(run.public, "idle_gpu") as idle, patch.object(run, "signal"), \
             patch.object(run.shared, "live_group", return_value=False), \
             patch.object(run.subprocess, "Popen", side_effect=spawn) as launched, patch.object(run.subprocess, "run") as scored:
            run.run()
        self.assertEqual(launched.call_count, 4)
        self.assertEqual([call.args[0] for call in idle.call_args_list], [0, 1, 2, 3])
        proof = run.read(run.ROOT/"generation.complete.json")
        self.assertEqual(proof["status"], "completed")
        self.assertEqual(len(proof["outputs_sha256"]), 12)
        self.assertIs(proof["gold_opened"], False)
        scored.assert_called_once()


if __name__ == "__main__": unittest.main()
