from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.radar_domain import discovery_inference_20261206 as adapter, table_inference as inference
from experiments.radar_domain.catalog_visibility_20261205 import visible_catalog


class DiscoveryInferenceTests(unittest.TestCase):
    def call(self, **overrides):
        args = {"role": "I_domain", "adapter_dir": str(adapter.MODEL_ROOT/"model"),
                "parent_manifest": str(inference.SPLIT), "base_model_dir": adapter.training.BASE}
        args.update(overrides)
        return adapter.collector_identity(adapter.MODEL_ROOT/"run_result.json", **args)

    def test_only_explicit_success_adapter_admitted(self):
        for change in ({"role": "C_domain"}, {"adapter_dir": "old/I/model"}, {"base_model_dir": "other/base"}):
            with self.assertRaisesRegex(ValueError, "explicit shared-success"):
                self.call(**change)

    def test_wrong_training_stage_steps_and_tokens_rejected(self):
        result = {"schema": adapter.training.RESULT_SCHEMA, "status": "completed", "stage": adapter.training.STAGE,
                  "arm": adapter.training.ARM, "global_steps": 72, "actual_supervised_tokens": 161923,
                  "actual_input_tokens": 3191539}
        for key, value in (("stage", "initial"), ("arm", "I"), ("global_steps", 0),
                           ("actual_supervised_tokens", 161922), ("status", "running")):
            with patch.object(adapter.inference, "read", return_value={**result, key: value}), self.assertRaisesRegex(ValueError, "identity or counts"):
                self.call()

    def test_missing_completed_backup_rejected_before_model_loading(self):
        result = {"schema": adapter.training.RESULT_SCHEMA, "status": "completed", "stage": adapter.training.STAGE,
                  "arm": adapter.training.ARM, "global_steps": 72, "actual_supervised_tokens": 161923,
                  "actual_input_tokens": 3191539}
        with patch.object(adapter.inference, "read", side_effect=[result, {"status": "completed"}, {"status": "pending"}]), self.assertRaisesRegex(ValueError, "verified local checkpoint backup"):
            self.call()

    def test_same_prompt_executor_and_budgets_with_context_restoration(self):
        catalog = {"records": [{"family_id": "fixture", "source": {"source_id": "fixture_source"}}]}
        identity, implementation = inference.collector_training_identity, inference.implementation_files
        episode, limits = inference.TableEpisode, deepcopy(inference.BUDGET)
        with visible_catalog(catalog): old_prompt = inference.prompt_messages("question")
        with self.assertRaisesRegex(RuntimeError, "fixture exit"):
            with adapter.admitted_discovery(catalog):
                self.assertEqual(inference.prompt_messages("question"), old_prompt)
                self.assertIs(inference.TableEpisode, episode)
                self.assertEqual(inference.BUDGET, limits)
                self.assertIs(inference.collector_training_identity, adapter.collector_identity)
                self.assertIn(adapter.SELF, inference.implementation_files())
                raise RuntimeError("fixture exit")
        self.assertIs(inference.collector_training_identity, identity)
        self.assertIs(inference.implementation_files, implementation)


if __name__ == "__main__": unittest.main()
