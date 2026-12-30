"""Post-scoring guardrails, using only fabricated signal and dummy inputs."""
from pathlib import Path
import importlib.util
import unittest
from experiments.dag_training import score

SCRIPT=Path(__file__).resolve().parents[1]/"results/agent_feedback/dag_training_20261230/accept.py"
spec=importlib.util.spec_from_file_location("accept_dag",SCRIPT)
accept=importlib.util.module_from_spec(spec)
spec.loader.exec_module(accept)


def outcome(correct):
    d={metric:bool(correct) for metric in score.RATES}
    d.update(continuation_calls=3,invalid_calls=0,total_tokens=1000)
    return d


def fake():
    gold=[dict(question="q"+str(i)) for i in range(3)]
    scored={seed:{"G":[outcome(1)]*3,"L":[outcome(0)]*3} for seed in accept.SEEDS}
    group=score.summarize(scored,gold,[0,1,2])
    return dict(groups={"reverse":group},replayed_rows=12)


class ReportingTest(unittest.TestCase):
    def test_anchor_labels(self):
        row=accept.translate(fake(),"L","C",{"reverse":3})
        self.assertEqual(row["groups"]["reverse"]["metrics"]["primary"]["rates"],{"L":1.0,"C":0.0})

    def test_two_seeds_and_interval(self):
        report=accept.translate(fake(),"G","L",{"reverse":3})
        self.assertTrue(accept.decision(report))
        main=report["groups"]["reverse"]["metrics"]["primary"]
        main["by_seed"][accept.SEEDS[0]]["delta_pp"]=0.
        self.assertFalse(accept.decision(report))
        main["by_seed"][accept.SEEDS[0]]["delta_pp"]=1.
        main["first_minus_second"]["ci95_pp"][0]=0.
        self.assertFalse(accept.decision(report))

    def test_incomplete_input(self):
        wrong=fake()
        wrong["replayed_rows"]-=1
        with self.assertRaises(ValueError):
            accept.translate(wrong,"G","L",{"reverse":3})


if __name__=="__main__":
    unittest.main()
