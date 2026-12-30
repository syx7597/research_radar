"""Check branch interventions, paired label masks, and full suffix alignment."""
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from experiments.dag_training import corpus as c
from experiments.dag_training import score
from tests.test_agent_feedback_recovery import Engine


def step(function, deps=(), inputs=()):
    return dict(function=function, inputs=list(inputs), dependencies=list(deps))


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.ex = SimpleNamespace(engine=Engine())
        self.gold = dict(id="train:1",question="What is the size of the union?",answer="2",
                         program=[step("Find",inputs=["Alpha"]),step("Find",inputs=["Beta"]),
                                  step("Or",[0,1]),step("Count",[2])])
        for target in (c.dag,score):
            mock = patch.object(target,"compare_answers",side_effect=lambda a,b:str(a)==b)
            mock.start()
            self.addCleanup(mock.stop)
        self.ref, err = c.dag.reference(self.ex,self.gold)
        self.assertIsNone(err)

    def test_normal_and_reordered(self):
        for rev, role in ((False,"normal"),(True,"reverse")):
            state, prompt = c.controlled(self.ex,self.gold,rev)
            self.assertEqual([h.inputs[0] for h in state.handles],
                             ["Beta","Alpha"] if rev else ["Alpha","Beta"])
            items, stats = [], {role:Counter()}
            self.assertTrue(c.paired(items,stats,role,self.gold,state,prompt,self.ref))
            self.assertEqual(stats[role]["different"],int(rev))
            self.assertEqual(stats[role]["shorter"],int(rev))
            for arm, row in items[0].items():
                self.assertEqual(row["messages"][:len(prompt)],prompt)
                self.assertEqual(row["supervise"][:len(prompt)],[False]*len(prompt))
                calls = 3 + int(arm=="L" and rev)
                self.assertEqual(row["supervise"][len(prompt):],[True,False]*calls+[True])
                self.assertEqual(row["messages"][-1]["content"],"Done.")
                ep = c.Episode(self.ex)
                for message in row["messages"][2:-1:2]:
                    c.dag.execute_response(ep,message["content"])
                example = dict(id=self.gold["id"], messages=prompt,events=state.events)
                prediction = dict(id=example["id"], events=ep.events, messages=row["messages"][:-1],
                                  prefix_calls=2,continuation_calls=calls,calls=calls+2,
                                  invalid_calls=0,selected_handle=ep.selected,prediction=ep.prediction)
                result = score.score_one(self.ex,example,dict(self.gold,dag_calls=3,
                                         lcs_calls=3+int(rev)),prediction)
                self.assertTrue(result["correct_expression"])
                self.assertEqual(result["primary"],arm=="G" or not rev)
                self.assertTrue(result["correct_reuse"])
            self.assertEqual(len(state.handles),2)
            self.assertFalse(state.done)

    def test_shared_or_duplicate_inputs_excluded_from_controlled_pairs(self):
        program = self.gold["program"]
        self.assertIsNone(c.branches([program[0],program[0],*program[2:]]))
        self.assertIsNone(c.branches([program[0],step("Or",[0,0]),step("Count",[1])]))
        self.assertIsNone(c.branches([program[0],step("Count",[0])]))

    def test_rejected_step_changes_budget_but_not_indices(self):
        s, prompt = c.controlled(self.ex,self.gold,True)
        c.append_action(prompt,[False]*len(prompt),s,"invalid",False)
        result = c.targets(s,self.ref,self.gold)
        self.assertEqual([r["calls"] for r in result.values()],[3,4])
        self.assertEqual(result["G"]["witness"][0][1],1)
        self.assertEqual(result["G"]["witness"][1][1],0)

    def test_both_must_fit_no_partial_pair(self):
        s, prompt = c.controlled(self.ex,self.gold,True)
        for _ in range(19):
            c.append_action(prompt,[False]*len(prompt),s,"invalid",False)
        items = []
        self.assertFalse(c.paired(items,{},"reverse",self.gold,s,prompt,self.ref))
        self.assertEqual(items,[])


if __name__=="__main__":
    unittest.main()
