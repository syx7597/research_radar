from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.radar_domain import discovery_tail_20261208 as tail, table_inference as science


class TailSelectionTests(unittest.TestCase):
    def fixture(self):
        questions = [{"id": f"fixture:{i}", "question": f"question {i}"} for i in range(108)]
        segments = {}
        for name, (start, stop) in tail.RANGES.items():
            segments[name] = {"start": start, "stop": stop, "question_ids": [r["id"] for r in questions[start:stop]],
                "config_path": str(tail.ROOT/name/"config.json"), "config": {"split_manifest": str(science.SPLIT), "split": "dev"}}
        return questions, {"schema": "radar_discovery_tail_completion_v1", "question_ids": [q["id"] for q in questions], "segments": segments}

    def test_fixed_ranges_cover_remaining_once_with_one_diagnostic_overlap(self):
        q, plan = self.fixture()
        a, b = tail.selection(plan, "part0", q), tail.selection(plan, "part1", q)
        self.assertEqual((len(a), len(b)), (20, 18))
        self.assertEqual(q[:71] + a[1:] + b, q)
        a[0]["question"] = "changed copy"
        self.assertEqual(q[70]["question"], "question 70")

    def test_reordered_population_or_altered_slice_rejected(self):
        q, plan = self.fixture()
        with self.assertRaises(ValueError): tail.selection(plan, "part0", list(reversed(q)))
        changed = deepcopy(plan); changed["segments"]["part0"]["stop"] = 89
        with self.assertRaises(ValueError): tail.selection(changed, "part0", q)
        with self.assertRaises(ValueError): tail.selection(plan, "other", q)

    def test_context_preserves_full_source_descriptors_and_restores_original_functions(self):
        q, plan = self.fixture()
        data = {"questions": q, "descriptor": {"ids": plan["question_ids"]},
                "catalog": {"records": [{"family_id": "fixture", "source": {"source_id": "fixture_source"}}]}}
        def fake_config(path):
            return plan["segments"]["part0"]["config"], science.load_partition(str(science.SPLIT), "dev"), {}
        original_episode, original_budget = science.TableEpisode, deepcopy(science.BUDGET)
        with patch.object(tail, "read_plan", return_value=plan), patch.object(tail, "sha", return_value="fixture_hash"), \
             patch.object(science, "load_partition", side_effect=lambda *a, **k: deepcopy(data)) as partition, \
             patch.object(science, "load_config", side_effect=fake_config) as config:
            with self.assertRaisesRegex(RuntimeError, "fixture exit"):
                with tail.selected_segment(tail.ROOT/"plan.json", "part0"):
                    _, selected, inputs = science.load_config(plan["segments"]["part0"]["config_path"])
                    self.assertEqual(selected["questions"], q[70:90])
                    self.assertEqual(selected["descriptor"], data["descriptor"])
                    self.assertIn(str(tail.ROOT/"plan.json"), inputs)
                    self.assertIn(tail.SELF, science.implementation_files())
                    self.assertIs(science.TableEpisode, original_episode)
                    self.assertEqual(science.BUDGET, original_budget)
                    raise RuntimeError("fixture exit")
            self.assertIs(science.load_partition, partition)
            self.assertIs(science.load_config, config)


if __name__ == "__main__": unittest.main()
