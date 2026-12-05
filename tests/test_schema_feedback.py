from copy import deepcopy
import unittest

from experiments.radar_domain import table_inference as inference, table_recovery_data as recovery
from experiments.radar_domain.catalog_visibility_20261205 import visible_catalog
from experiments.radar_domain.schema_feedback_20261205 import (
    SchemaFeedbackEpisode, schema_directory, visible_schema_feedback)
from experiments.radar_domain.table_program import TableEpisode, compact, action, make_reference
from experiments.radar_domain.table_runtime_executor import TableRuntimeExecutor
from tests.test_table_inference import reference_fixture, FixtureTokenizer, FixtureGenerator


class SchemaFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.catalog, ref, _ = reference_fixture()
        self.catalog["records"][0]["source"] = {"source_id": "fixture_source"}
        self.executor = TableRuntimeExecutor(self.catalog)
        self.reference = make_reference(self.executor, ref["id"], ref["question"], ref["actions"])

    def test_valid_empty_scan_adds_complete_names_without_changing_table_or_handle(self):
        old, new = TableEpisode(self.executor), SchemaFeedbackEpisode(self.executor)
        config = compact({"family_id": "fixture", "subject": "unknown"})
        a, b = old.step("Scan", [config], []), new.step("Scan", [config], [])
        names = b.pop("available_source_schema")
        self.assertEqual(a, b)
        self.assertEqual(old.handles, new.handles)
        self.assertEqual(old.calls, new.calls)
        self.assertEqual(names["families"], [{"family_id": "fixture", "subjects": ["device"],
                                              "components": ["scanner"], "attributes": ["power"]}])

    def test_nonempty_unknown_family_and_invalid_queries_keep_original_observation(self):
        for config in ({"family_id": "fixture"}, {"family_id": "missing"},
                       {"family_id": "fixture", "unit": "W"}, {"subject": "unknown"}):
            old, new = TableEpisode(self.executor), SchemaFeedbackEpisode(self.executor)
            self.assertEqual(old.step("Scan", [compact(config)], []), new.step("Scan", [compact(config)], []))
        self.assertNotIn("available_source_schema", SchemaFeedbackEpisode(self.executor).step("Scan", ["broken JSON"], []))

    def test_only_explicit_families_and_no_value_or_question_dependence(self):
        alternate = deepcopy(self.catalog["records"][0])
        alternate.update(family_id="other", subjects=["other device"], attribute="other property")
        directory = schema_directory({"records": self.catalog["records"] + [alternate]})
        changed = deepcopy(self.catalog)
        changed["records"][0].update(typed_value="hidden fact", answer="hidden answer", conditions_all=["hidden condition"])
        self.assertEqual(schema_directory(self.catalog), schema_directory(changed))
        self.assertEqual(set(directory["fixture"]), {"subjects", "components", "attributes"})

    def test_initial_prompt_identical_and_modules_restore(self):
        old_i, old_r = inference.TableEpisode, recovery.TableEpisode
        with visible_catalog(self.catalog):
            previous = inference.prompt_messages("question")
        with self.assertRaises(RuntimeError):
            with visible_schema_feedback(self.catalog):
                self.assertEqual(inference.prompt_messages("question"), previous)
                self.assertIs(inference.TableEpisode, SchemaFeedbackEpisode)
                raise RuntimeError("fixture exit")
        self.assertIs(inference.TableEpisode, old_i)
        self.assertIs(recovery.TableEpisode, old_r)

    def test_empty_query_then_recovery_replays_and_retains_original_answer(self):
        ref = self.reference
        actions = [action("Scan", {"family_id": "fixture", "subject": "unknown"})]
        for original in ref["actions"]:
            item = deepcopy(original)
            args = item["arguments"]
            if item["name"] == "step":
                args["dependencies"] = [h + 1 for h in args["dependencies"]]
            else:
                args["answer_handle"] += 1
            actions.append(item)
        tokenizer = FixtureTokenizer()
        with visible_schema_feedback(self.catalog):
            row = inference.run_episode({"id": ref["id"], "question": ref["question"]}, self.executor, tokenizer,
                FixtureGenerator(tokenizer, [recovery.action_text(a) for a in actions]),
                budgets={**inference.BUDGET, "per_turn_generated_tokens": 512})
            self.assertEqual(recovery.replay(self.executor, ref, row, 24).answer, ref["answer"])
        self.assertEqual(row["calls"], 5)
        self.assertIn("available_source_schema", row["events"][0]["observation"])


if __name__ == "__main__":
    unittest.main()
