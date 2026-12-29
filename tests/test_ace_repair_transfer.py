"""Transfer denominators must refer to common questions at each fixed handoff."""
import unittest

from experiments.recovery_ace import repair_transfer as study


def item(q,t,status="eligible",replay="exact"):
    results={s:dict(calls=c,fits=True,late=0,cached=0)
             for s,c in zip(study.d.STRATEGIES,(5,4,4,3))}
    return {"qid":q,"t":t,"status":status,"replay":replay,"results":results}


class TransferTests(unittest.TestCase):
    def setup_groups(self):
        return {name:[item(q,t) for t in study.d.OFFSETS for q in ("a","b",name)] for name in study.ARMS}

    def test_common_is_question_intersection_not_pooled_rows(self):
        data=self.setup_groups()
        summary=study.compare(data)
        self.assertEqual(summary["all_four_failed"],2)
        self.assertEqual(summary["failed_union"],6)
        for o in summary["offsets"].values():
            self.assertEqual(o["eligible_all"],2)
            self.assertTrue(all(v["arms"]["dag"]["total"]==6 for v in o["arms"].values()))

    def test_single_model_detail_or_exclusion_prevents_strict_intersection(self):
        data=self.setup_groups()
        for row in data[study.ARMS[1]]:
            if row["qid"]=="a" and row["t"]==2:
                row["replay"]="detail"
            if row["t"]==8:
                row["status"]="terminal"
        summary=study.compare(data)
        self.assertEqual([v["eligible_all"] for v in summary["offsets"].values()],[2,1,2,0])
        self.assertEqual(summary["all_four_failed"],2)
        self.assertEqual(summary["failed_union"],6)


if __name__=="__main__":
    unittest.main()
