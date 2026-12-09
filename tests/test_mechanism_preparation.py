from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.condition_consistency.executor import KoPLExecutor
from experiments.agent_feedback.same_state import FIELDS, restore
from experiments.radar_domain.kopl_record_bridge import build_graph
from experiments.radar_domain.mechanism_preparation_20261209 import build_pair, choose_fault, schema_guide


def fixtures():
    rows = []
    for ident, family, attribute, value in (("r1", "f1", "wanted", "fixture answer"),
            ("r2", "f1", "distractor", "other value"), ("r3", "f2", "other", "unrelated")):
        rows.append({"record_id": ident, "family_id": family, "subjects": ["device"+family],
            "component": "receiver", "attribute": attribute, "value": {"form": "text", "text": value, "unit_raw": ""},
            "conditions_all": [], "citation": {"chunk_id": "fixture", "spans": [], "text_sha256": "fixture"}})
    actions = [("FindAll", []), ("FilterConcept", ["Specification reading"]), ("FilterStr", ["family_id", "f1"]),
        ("FilterStr", ["component", "receiver"]), ("FilterStr", ["attribute", "wanted"]), ("QueryAttr", ["value_text"])]
    case = {"parent_question_id": "fixture-q", "mechanism_id": "fixture-mechanism", "family_id": "f1",
        "source_attribute": "wanted", "question_zh": "查询所需参数的来源值", "target_record_ids": ["r1"],
        "answer_literal": "fixture answer", "reference_program": [
            {"function": f, "inputs": v, "dependencies": [] if i == 0 else [i-1]} for i, (f, v) in enumerate(actions)]}
    return rows, case


class MechanismPreparationTests(unittest.TestCase):
    def test_same_prefix_budgets_no_target_in_input_and_oracle_remapping(self):
        rows, case = fixtures(); graph, _, _ = build_graph(rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"kb.json"; path.write_text(json.dumps(graph))
            executor = KoPLExecutor(path)
            states, oracle, audit = build_pair(executor, case, rows, schema_guide(rows))
            self.assertEqual(states[0]["messages"], states[1]["messages"][:-2])
            self.assertEqual([s["remaining_calls"] for s in states], [20, 20])
            self.assertTrue(all(set(s) == FIELDS for s in states))
            self.assertNotIn(case["answer_literal"], json.dumps(states, ensure_ascii=False))
            self.assertEqual([t["prediction"] for t in oracle], [case["answer_literal"]]*2)
            self.assertEqual([len(restore(executor,s).handles) for s in states], [3,4])
            self.assertFalse(audit["natural_model_failure"])
            self.assertGreaterEqual(min(audit["narrowing_steps_in_each_oracle_suffix"]), 1)
            self.assertIn("reading:r3", executor.engine.entities)

    def test_fault_is_metadata_determined_and_never_target_attribute(self):
        rows, case = fixtures()
        expected = choose_fault(case, rows)
        self.assertEqual(expected, choose_fault(case, list(reversed(rows))))
        self.assertEqual(expected["inputs"], ["attribute", "distractor"])
        with self.assertRaises(ValueError): choose_fault(case, rows[:1])

    def test_ambiguous_target_or_wrong_source_answer_is_rejected(self):
        rows, case = fixtures(); graph, _, _ = build_graph(rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"kb.json"; path.write_text(json.dumps(graph)); executor = KoPLExecutor(path)
            for changed in ({"target_record_ids": ["r1", "r2"]}, {"answer_literal": "fabricated"}):
                with self.assertRaises(ValueError): build_pair(executor, {**deepcopy(case), **changed}, rows, schema_guide(rows))


if __name__ == "__main__": unittest.main()
