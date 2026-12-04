from copy import deepcopy
import unittest
from experiments.radar_domain import table_scoring as base
from experiments.radar_domain.predicate_scoring_guard import reject_nonobject_predicates


class PredicateGuardTests(unittest.TestCase):
    def setUp(self):
        self.index = base.CatalogIndex({"records":[{"record_id":"cpu_fixture:r1","raw_record":{"record_id":"cpu_fixture:r1"}}]})
        self.answer = {"schema":"radar_table_answer_v1","scope":{"kind":"source_catalog","catalog_sha256":self.index.sha256},
            "source_records":{},"outputs":{"rows":{"kind":"table","columns":["within_range"],"rows":[],
                "selection_context":[{"operator":"Scan","config":{},"candidate_record_ids":[]}],
                "derived_conditions":[{"within_range":{"column":"typed_value","op":"<=","value":1,"unit":"m"}}]}}}

    def test_string_derivation_is_incorrect_instead_of_crashing(self):
        bad = deepcopy(self.answer);bad["outputs"]["rows"]["derived_conditions"]=[{"within_range":"variant.contains"}]
        with self.assertRaises(AttributeError):base.score_answer(bad,self.answer,self.index)
        with reject_nonobject_predicates() as rejected:
            result=base.score_answer(bad,self.answer,self.index)
        self.assertEqual(result,{"correct":False,"well_formed":False,"reason":"predicate_must_be_object"})
        self.assertEqual(rejected,{"str":1})

    def test_invalid_reference_still_raises(self):
        bad=deepcopy(self.answer);bad["outputs"]["rows"]["derived_conditions"]=[{"within_range":"bad"}]
        with reject_nonobject_predicates(),self.assertRaisesRegex(ValueError,"predicate_must_be_object"):
            base.score_answer(self.answer,bad,self.index)

    def test_valid_semantics_unit_equivalence_and_module_restoration(self):
        original=base.canonical_predicate
        equivalent=deepcopy(self.answer);equivalent["outputs"]["rows"]["derived_conditions"][0]["within_range"].update(value=1000,unit="mm")
        before=base.score_answer(equivalent,self.answer,self.index)
        self.assertTrue(before["correct"])
        with reject_nonobject_predicates():self.assertEqual(base.score_answer(equivalent,self.answer,self.index),before)
        self.assertIs(base.canonical_predicate,original)


if __name__=="__main__":unittest.main()
