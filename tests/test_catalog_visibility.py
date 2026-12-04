from copy import deepcopy
import unittest

from experiments.radar_domain import table_inference as inference, table_recovery_data as recovery
from experiments.radar_domain.catalog_visibility_20261205 import (
    SELF, catalog_directory, directory_prompt, visible_catalog)
from experiments.radar_domain.table_program import prompt_messages


class CatalogVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.catalog = {"records": [
            {"family_id": "fixture:b", "source": {"source_id": "source_b"}, "typed_value": 4321},
            {"family_id": "fixture:a", "source": {"source_id": "source_a"}, "typed_value": 1234},
            {"family_id": "fixture:a", "source": {"source_id": "source_a"}, "typed_value": 5678}]}

    def test_only_identity_fields_and_no_record_order_or_value_dependence(self):
        directory = catalog_directory(self.catalog)
        self.assertEqual(len(directory["entries"]), 2)
        changed = deepcopy(self.catalog)
        changed["records"].reverse()
        for row in changed["records"]:
            row["typed_value"] = "secret fact"
            row["answer"] = "secret answer"
        self.assertEqual(directory, catalog_directory(changed))
        self.assertEqual(set(directory["entries"][0]), {"source_id", "family_id"})

    def test_all_questions_receive_identical_complete_directory_and_original_question(self):
        directory = catalog_directory(self.catalog)
        a, b = directory_prompt("question A", directory), directory_prompt("question B", directory)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], prompt_messages("question A")[1])
        self.assertIn("fixture:a", a[0]["content"])
        self.assertIn("fixture:b", a[0]["content"])

    def test_generation_replay_and_implementation_bound_then_restored_on_exception(self):
        old_i, old_r, old_code = inference.prompt_messages, recovery.prompt_messages, inference.implementation_files
        with self.assertRaisesRegex(RuntimeError, "fixture exit"):
            with visible_catalog(self.catalog):
                self.assertEqual(inference.prompt_messages("q"), recovery.prompt_messages("q"))
                self.assertNotEqual(inference.prompt_messages("q"), prompt_messages("q"))
                self.assertIn(SELF, inference.implementation_files())
                raise RuntimeError("fixture exit")
        self.assertIs(inference.prompt_messages, old_i)
        self.assertIs(recovery.prompt_messages, old_r)
        self.assertIs(inference.implementation_files, old_code)

    def test_missing_source_identity_is_rejected_not_inferred_from_gold(self):
        for invalid in ({"records": []}, {"records": [{"family_id": "fixture:a"}]}):
            with self.assertRaises(ValueError):
                catalog_directory(invalid)


if __name__ == "__main__":
    unittest.main()
