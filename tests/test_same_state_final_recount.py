"""Synthetic checks for the fixed ordered fragments, including odd boundaries."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from scripts.same_state_final_20261202.verify_results import literal_assembly, sha


class FinalRecountTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="final_assembly_fixture_"); old = Path.cwd(); os.chdir(self.tmp.name)
        self.addCleanup(self.tmp.cleanup); self.addCleanup(os.chdir, old)
        self.arm = "A_20261004"
        self.states = [{"id": f"cpu_fixture:{i}", "condition": c} for i in range(3) for c in ("clean", "divergent")]
        self.data = [dict(s, arm=self.arm, prediction="original") for s in self.states]
        prefix, first, second = self.data[:3], deepcopy(self.data[2:4]), self.data[4:]
        first[0]["prediction"] = "different_duplicate"
        self.item = {"fragments": [self.fragment("prefix.jsonl", prefix, 0, [0,3]),
                                   self.fragment("part0.jsonl", first, 2, [1,2]),
                                   self.fragment("part1.jsonl", second, 4, [0,2])],
            "overlap_checks": [{"global_index": 2, "earlier_fragment": 0, "later_fragment": 1,
                                "equal": False, "policy": "keep_earlier"}],
            "assembled": self.output(self.data)}

    @staticmethod
    def write(path, data): Path(path).write_text("".join(json.dumps(r)+"\n" for r in data))
    def fragment(self, path, data, start, take):
        self.write(path,data); return {"path":path,"sha256":sha(path),"rows":len(data),"state_start":start,"take":take}
    def output(self,data):
        self.write("assembled.jsonl",data);return {"path":"assembled.jsonl","sha256":sha("assembled.jsonl"),"rows":len(data)}

    def test_complete_selection_keeps_original_odd_boundary(self):
        self.assertEqual(literal_assembly(self.arm,self.item,self.states,{}),self.data)

    def test_cannot_replace_earlier_state_with_new_duplicate(self):
        item=deepcopy(self.item);item["fragments"][1]["take"]=[0,2]
        with self.assertRaisesRegex(ValueError,"replace an earlier"):
            literal_assembly(self.arm,item,self.states,{})

    def test_missing_tail_state_cannot_shrink_the_denominator(self):
        item=deepcopy(self.item);item["fragments"][-1]["take"]=[0,1]
        with self.assertRaisesRegex(ValueError,"Incomplete assembly"):
            literal_assembly(self.arm,item,self.states,{})

    def test_overlap_report_cannot_claim_false_equivalence(self):
        item=deepcopy(self.item);item["overlap_checks"][0]["equal"]=True
        with self.assertRaisesRegex(ValueError,"overlap diagnosis"):
            literal_assembly(self.arm,item,self.states,{})

    def test_changed_assembled_values_are_rejected_even_with_matching_hash(self):
        item=deepcopy(self.item);changed=deepcopy(self.data);changed[3]["prediction"]="changed"
        item["assembled"]=self.output(changed)
        with self.assertRaisesRegex(ValueError,"literal source selection"):
            literal_assembly(self.arm,item,self.states,{})


if __name__ == "__main__": unittest.main()
