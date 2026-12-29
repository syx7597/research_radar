"""Synthetic gate tests. No project inputs, GPU, or production E files."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import supplement as s


class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.d=TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.review=Path(self.d.name)/"summary.json"
        self.snapshot=SimpleNamespace(pins={"protocol.json":s.RUN_PROTOCOL,"complete.json":"fixed"})
        self.reader=SimpleNamespace(PINS={"foo":"bar"}, Tree=Mock(return_value=self.snapshot),
            verify_terminal=Mock(return_value={"correct":dict.fromkeys(s.E,1)}))
        self.obj={"questions":2000,"status":"verified","study":"E_on_previously_evaluated_project_holdout",
             "script_sha256":s.ANALYZER_PIN,"independent_scoring":True,"producer_reported_replay_rows":4000,
             "verified_run_sha256":dict(self.snapshot.pins),"verified_old_sha256":{"foo":"bar"},
             "contrasts":{"C-A":{"delta_pp":4.725,"ci95_pp":[3.474375,5.975]}},
             "arms":{a:dict(questions=2000,correct=1) for a in s.E}}

    def gate(self):
        self.review.write_text(json.dumps(self.obj))
        return s.gate(self.review,Path("synthetic_only"),self.reader)

    def test_protocol_integrity(self):
        self.assertEqual(s.sha(s.HERE/"PROTOCOL.md"),s.PROTOCOL_PIN)
        self.assertTrue(all(len(v)==64 for v in s.PINS.values()))

    def test_missing_review_does_not_read_any_snapshot(self):
        with self.assertRaises(ValueError):
            s.gate(self.review,Path("synthetic_only"),self.reader)
        self.reader.Tree.assert_not_called()

    def test_partial_or_wrong_history_is_not_permitted(self):
        for k,v in (("questions",1999),("status","partial"),("study","different"),("producer_reported_replay_rows",3999),
                    ("independent_scoring",False),("script_sha256","changed")):
            old=self.obj[k]
            self.obj[k]=v
            with self.assertRaises(ValueError):
                self.gate()
            self.obj[k]=old
        self.reader.Tree.assert_not_called()

    def test_changed_protocol_or_anchor_rejected(self):
        self.obj["verified_run_sha256"]["protocol.json"]="changed"
        with self.assertRaises(ValueError):
            self.gate()
        self.obj["verified_run_sha256"]["protocol.json"]=s.RUN_PROTOCOL
        self.obj["contrasts"]["C-A"]["delta_pp"]=4.75
        with self.assertRaises(ValueError):
            self.gate()
        self.reader.Tree.assert_not_called()

    def test_changed_snapshot_rejected(self):
        self.snapshot.pins["complete.json"]="other"
        with self.assertRaises(ValueError):
            self.gate()

    def test_full_gate_and_disagreement(self):
        obj,snap=self.gate()
        self.assertEqual(obj,self.obj)
        self.assertIs(snap,self.snapshot)
        self.obj["arms"][s.E[1]]["correct"]=2
        with self.assertRaises(ValueError):
            self.gate()

    def test_stats_check_includes_all_four_offsets(self):
        trials=[dict(qid="example",t=t,status="terminal",replay="exact") for t in s.OFFSETS]
        blank={"eligible":0,"assigned":1,"status":{"terminal":1}}
        totals={"failed":1,"offsets":{str(t):{"strict":blank,"detail_sensitivity":blank} for t in s.OFFSETS}}
        s.check_stats(trials,totals)
        with self.assertRaises(ValueError):
            s.check_stats(trials[1:],totals)

    def test_incorrect_common_population_rejected(self):
        trial=[dict(qid="example",t=t,status="terminal",replay="exact") for t in s.OFFSETS]
        f=SimpleNamespace(compare=Mock(return_value={"all_four_failed":0}))
        with self.assertRaises(ValueError):
            s.intersection({arm:deepcopy(trial) for arm in s.E},f)


if __name__=="__main__":
    unittest.main()
