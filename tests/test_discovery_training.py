"""CPU fixtures for shared-success training admission; no model or GPU calls."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.radar_domain import discovery_training_20261206 as adapter


class DiscoveryTrainingTests(unittest.TestCase):
    def material(self):
        originals, variants, trajectories, examples = [], [], [], []
        ids = [f"CPU-TRAIN-{i:04d}" for i in range(576)]
        for source_id in ids:
            original = {"id": source_id, "question": "CPU fixture", "answer": {"cpu_fixture": True}, "actions": [
                {"name": "step", "arguments": {"function": "Scan", "inputs": ['{"family_id":"cpu_family"}'], "dependencies": []}},
                {"name": "finish", "arguments": {"answer_handle": 0}}]}
            variant, _ = adapter.curriculum.with_discovery(original)
            originals.append(original); variants.append(variant)
            trajectories.append({"id": variant["id"], "source_id": source_id, "source": adapter.ORIGIN,
                                 "training_eligible": True, "model_failure": False, "answer": original["answer"]})
            examples.append({"id": variant["id"], "source_id": source_id, "kind": "ordinary", "origin": adapter.ORIGIN,
                             "input_ids": [1, 2, 3], "labels": [-100, 2, 3], "supervised_tokens": 2, "training_eligible": True})
        candidate = {"source_ids": ids, "statistics": adapter.core.validate_examples(examples)}
        return candidate, examples, trajectories, variants, originals, ids

    def test_complete_training_source_flags_counts_and_dependency_mapping(self):
        values = self.material()
        self.assertEqual(adapter.validate_candidate_rows(*values)["records"], 576)
        for index, field, value in [(1, "source_id", "DEV-001"), (1, "training_eligible", False),
                                    (2, "model_failure", True), (3, "answer", {"changed": True})]:
            changed = deepcopy(values)
            changed[index][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                adapter.validate_candidate_rows(*changed)

    def test_changed_packed_labels_or_missing_source_are_rejected(self):
        values = self.material(); values[1][0]["labels"][1] = 99
        with self.assertRaises(ValueError): adapter.validate_candidate_rows(*values)
        values = self.material(); values[1].pop()
        with self.assertRaises(ValueError): adapter.validate_candidate_rows(*values)

    def test_evaluation_or_unregistered_preparation_path_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "registered discovery candidate"):
            adapter.verify_preparation("data/final_holdout/preparation.json")
        with patch.object(adapter.core, "read", return_value={"schema": "radar_schema_discovery_candidate_v1", "source_split": "dev"}):
            with self.assertRaisesRegex(ValueError, "train-only CPU candidate"):
                adapter.verify_preparation(adapter.PREPARATION)

    def test_recipe_rejects_other_stage_arm_start_or_hyperparameters(self):
        config = adapter.default_config(); prepared = {"stage": adapter.STAGE}
        for field, value in [("stage", "initial"), ("adapter_dir", "other/model"), ("runtime_user", "ubuntu"),
                             ("epochs", 2), ("learning_rate", 1e-4), ("max_gpu_hours", 2)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                adapter.validate_config({**config, field: value}, prepared, adapter.ARM)
        with self.assertRaises(ValueError): adapter.validate_config(config, prepared, "I")
        with self.assertRaisesRegex(ValueError, "original completed I"):
            adapter.starting_identity({**config, "adapter_dir": "other/model"})

    def test_valid_recipe_keeps_original_configuration_checks(self):
        config = adapter.default_config(); prepared = {"stage": adapter.STAGE}
        with patch.object(adapter, "_base_validate_config") as original, patch.object(adapter, "starting_identity") as identity:
            adapter.validate_config(config, prepared, adapter.ARM)
            original.assert_called_once_with({**config, "schema": "radar_table_train_config_v1"}, prepared, adapter.ARM)
            identity.assert_called_once_with(config)

    def test_context_preserves_runtime_admission_and_training_worker(self):
        functions = (adapter.core.verify_preparation, adapter.core.validate_config, adapter.core.runtime_bindings)
        verifier, runtime, worker = adapter.core.verify_training_run, adapter.runtime.validate_runtime_evidence, adapter.core.train_worker
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with adapter.admitted_curriculum():
                self.assertIs(adapter.core.verify_preparation, adapter.verify_preparation)
                self.assertIs(adapter.core.verify_training_run, verifier)
                self.assertIs(adapter.runtime.validate_runtime_evidence, runtime)
                self.assertIs(adapter.core.train_worker, worker)
                raise RuntimeError("fixture")
        self.assertEqual(functions, (adapter.core.verify_preparation, adapter.core.validate_config, adapter.core.runtime_bindings))


if __name__ == "__main__": unittest.main()
