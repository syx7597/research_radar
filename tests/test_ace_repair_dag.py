"""Synthetic DAGs, no credentials, models, external checker, or source data."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.agent_feedback.environment import Episode
from experiments.recovery_ace import repair_dag as d
from tests.test_agent_feedback_recovery import Engine


def find(name):
    return "Find", [name], []


class RepairTest(unittest.TestCase):
    def setUp(self):
        checker = patch.object(d, "compare_answers", side_effect=lambda x,y:y is not None and str(x)==str(y))
        checker.start()
        self.addCleanup(checker.stop)
        self.ex = SimpleNamespace(engine=Engine())
        self.ref = self.history([find("Alpha"), find("Beta"), ("Or",[],[0,1]), ("Count",[],[2])])
        self.assertTrue(self.ref.finish(3)["ok"])

    def history(self, actions):
        ep=Episode(self.ex)
        for fn, inp, deps in actions:
            self.assertTrue(ep.step(fn, inp, deps)["ok"])
        return ep

    def compare(self, state, k=0):
        return [d.repair(state,self.ref,k,"2",s) for s in d.STRATEGIES]

    def test_reordered_branches_extra_over_sequence(self):
        ep=self.history([find("Beta"),find("Gamma"),find("Alpha")])
        before=deepcopy(ep.events)
        outcomes=self.compare(ep)
        self.assertEqual([r["calls"] for r in outcomes],[5,5,4,3])
        self.assertEqual(outcomes[-1]["witness"][:2],[[0,2,"late"],[1,0,"late"]])
        self.assertEqual(ep.events,before)
        self.assertEqual(ep.calls,3)

    def test_ordered_rejoin_can_equal_dag(self):
        ep=self.history([find("Alpha"),find("Gamma"),find("Beta"),("Or",[],[0,2])])
        self.assertEqual([r["calls"] for r in self.compare(ep,1)],[5,4,2,2])

    def test_wrong_dependency_order_cannot_match_just_by_value(self):
        ep=self.history([find("Beta"),find("Alpha"),("Or",[],[0,1]),("Count",[],[2])])
        self.assertEqual(self.compare(ep)[-1]["calls"],3)

    def test_digest_collision_cannot_substitute_the_wrong_literal(self):
        ep=self.history([find("Gamma"),find("Gamma")])
        with patch.object(d,"key",return_value="collision"):
            self.assertEqual(self.compare(ep)[-1]["calls"],5)

    def test_full_dependency_output_compared_not_only_display(self):
        ep=self.history([find("Alpha"),find("Beta")])
        ep.handles[0].value=(["z"],None)
        self.assertEqual(self.compare(ep)[-1]["calls"],4)
        self.assertFalse(d.equal((["a","b"],None),(["b","a"],None)))
        self.assertFalse(d.equal([True],[1]))

    def test_invalid_calls_use_up_budget_and_finish_is_charged(self):
        ep=self.history([find("Beta"),find("Gamma"),find("Alpha")])
        for _ in range(18):
            self.assertFalse(ep.step("Count",[],[99])["ok"])
        self.assertEqual([r["fits"] for r in self.compare(ep)],[False,False,False,True])
        ep.step("Count",[],[99])
        self.assertFalse(self.compare(ep)[-1]["fits"])

    def test_reuse_answer_costs_one_call(self):
        ep=self.history([find("Beta"),find("Alpha"),("Or",[],[1,0]), ("Count",[],[2])])
        self.assertEqual(self.compare(ep)[-1]["calls"],1)

    def test_reference_internal_duplicate_logged_separately(self):
        self.ref=self.history([find("Alpha"),find("Alpha"),("Or",[],[0,1]),("Count",[],[2])])
        self.ref.finish(3)
        ep=self.history([find("Gamma")])
        r=d.repair(ep,self.ref,0,"1","dag")
        self.assertEqual((r["calls"],r["cached"],r["late"]),(4,1,0))

    def test_remaining_history_excluded_after_finish(self):
        s=self.history([find("Gamma"),("Count",[],[0])])
        s.finish(1)
        self.assertEqual(d.handoff(s,0,2)[1],"terminal")
        self.assertEqual(d.handoff(s,0,4)[1],"missing_position")
        h,_=d.handoff(s,0,0)
        self.assertEqual((h.calls,len(h.handles),h.done),(1,1,False))

    def test_rejected_detail_is_separate_and_strictly_scoped(self):
        a={"tool":"step","arguments":{},"observation":{"ok":False,"error":"KeyError","detail":"a"}}
        b=deepcopy(a)
        b["observation"]["detail"]="b"
        self.assertEqual(d.match_event(a,b),"detail")
        b["observation"]["error"]="ValueError"
        self.assertEqual(d.match_event(a,b),"different")


if __name__=="__main__":
    unittest.main()
