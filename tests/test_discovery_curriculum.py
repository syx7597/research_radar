from copy import deepcopy
import unittest
from experiments.radar_domain.discovery_curriculum_20261206 import with_discovery
from experiments.radar_domain.table_program import execute_actions, TableExecutor
from tests.test_table_inference import reference_fixture


class DiscoveryCurriculumTests(unittest.TestCase):
    def test_dependency_shift_and_complete_answer_identity(self):
        catalog, ref, _ = reference_fixture()
        ref["actions"][0]["arguments"]["inputs"] = ['{"family_id":"fixture"}']
        ref["answer"] = execute_actions(TableExecutor(catalog), ref["question"], ref["actions"]).answer
        before = deepcopy(ref)
        result, n = with_discovery(ref)
        self.assertEqual(n, 1)
        actual = execute_actions(TableExecutor(catalog), result["question"], result["actions"])
        self.assertEqual(actual.answer, ref["answer"])
        self.assertEqual(actual.calls, len(ref["actions"]) + 1)
        self.assertEqual(ref, before)
        self.assertEqual(result["question"], ref["question"])
        self.assertEqual(result["actions"][2]["arguments"]["dependencies"], [1])

    def test_implicit_source_and_budget_overflow_rejected(self):
        _, ref, _ = reference_fixture()
        with self.assertRaises(ValueError):with_discovery(ref)
        ref["actions"][0]["arguments"]["inputs"] = ['{"family_id":"fixture"}']
        ref["actions"] = [deepcopy(ref["actions"][0]) for _ in range(24)] + ref["actions"][-1:]
        with self.assertRaisesRegex(ValueError, "call budget"):with_discovery(ref)


if __name__ == "__main__":
    unittest.main()
