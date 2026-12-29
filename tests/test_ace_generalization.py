"""Synthetic CPU checks for archived structure coverage. No actual holdout reads."""
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.recovery_ace import generalization as g


def find(name):
    return {"function":"Find","inputs":[name],"dependencies":[]}


class GeneralizationTests(unittest.TestCase):
    def test_skeleton_keeps_dependency_order_and_ignores_literals(self):
        def p(a,b,deps):
            return [find(a), find(b), {"function":"Or","inputs":[],"dependencies":deps}]
        self.assertEqual(g.shape(p("A","B",[0,1])),g.shape(p("B","C",[0,1])))
        self.assertNotEqual(g.shape(p("A","B",[0,1])),g.shape(p("A","B",[1,0])))
        self.assertNotEqual(g.shape([find("A")]),g.shape([{"function":"FindAll","inputs":[],"dependencies":[]}]))
        for bad in ([0,2],[0,-1],[True]):
            with self.assertRaises(ValueError):
                g.shape(p("A","B",bad))

    def test_exact_find_literal_definition(self):
        rows = [find("A"), find("A"), find("a"), {"function":"FindAll","inputs":[],"dependencies":[]}]
        self.assertEqual(g.names(rows),{"A","a"})
        vocab = {"A","B"}
        for values, expected in [(set(),"none"),({"A"},"all_seen"),({"a","B"},"mixed"),({"a","b"},"all_unseen")]:
            self.assertEqual(g.find_class(values,vocab),expected)

    def test_distinguishes_initial_and_pair_coverage(self):
        init = {"t1":{"program":[find("X")]}, "t2":{"program":[find("Y"),find("Z")]}}
        held = {"q1":{"program":[find("Q")]}, "q2":{"program":[find("Y"),find("V")]}}
        bins, shapes, summary = g.coverage(init,set(init),{"t1"},held)
        self.assertEqual(bins["paired_shape"],{"seen":["q1"],"unseen":["q2"]})
        self.assertEqual(bins["initial_shape"]["unseen"],[])
        self.assertEqual(bins["find"]["mixed"],["q2"])
        self.assertEqual(summary["training_find_literals"],3)
        outcomes = {"q1":(1,0,1,1), "q2":(0,1,0,0)}
        r = g.analyze_stage(bins,shapes,outcomes,reps=20)
        self.assertEqual(r["overall"]["delta_pp"],0)
        self.assertFalse(r["increment_contrasts"]["initial_shape"]["estimable"])
        self.assertEqual(r["increment_contrasts"]["paired_shape"]["delta_pp"],100)
        self.assertTrue(r["strata"]["paired_shape"]["seen"]["small_n"])
        self.assertEqual(r["strata"]["paired_shape"]["seen"]["net_by_seed"],[-1,0])
        bins["find"]["all_seen"] = ["q1"]
        with self.assertRaises(ValueError):
            g.analyze_stage(bins,shapes,outcomes,reps=20)

    def test_disallows_id_overlap_and_nonmembers(self):
        with self.assertRaises(ValueError):
            g.index([{"id":"same"}]*2,2)
        train = {"a":{"program":[find("X")]}}
        for success,pairs,held in [({"a"},{"a"},train), ({"a"},{"b"},{}), ({"b"},{"b"},{})]:
            with self.assertRaises(ValueError):
                g.coverage(train,success,pairs,held)

    def test_resamples_questions_together_with_both_seeds(self):
        outcomes = {"q1":(1,0,0,1),"q2":(0,1,1,0)}
        row,draws = g.summarize(list(outcomes),{"q1":"a","q2":"b"},outcomes,random.Random(g.SEED),40)
        self.assertEqual(draws,[0.]*40)
        self.assertTrue(row["constant_delta"])
        self.assertEqual(row["ci95_pp"],[0.,0.])
        self.assertEqual(row["a_pct"],50.)
        self.assertEqual(g.interval([0,10]),[.25,9.75])

    def test_unregistered_file_rejected_before_access(self):
        with patch.object(Path,"read_bytes",side_effect=AssertionError("Unexpected bytes read")):
            with self.assertRaises(ValueError):
                g.frozen(Path("."),"other/new.questions.jsonl",2000)


if __name__=="__main__":
    unittest.main()
