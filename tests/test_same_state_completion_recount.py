"""CPU-only checks of literal prefix preservation and complete suffix assembly."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

from scripts.same_state_completion_20261201.verify_results import assemble_arm, sha


class CompletionRecountTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="completion_recount_fixture_")
        self.old_cwd = Path.cwd(); os.chdir(self.temp.name)
        self.addCleanup(self.temp.cleanup); self.addCleanup(os.chdir, self.old_cwd)
        self.source, self.target = Path("source"), Path("completion")
        self.source.mkdir(); self.target.mkdir()
        self.arm = "C_20261004"
        self.states = [{"id": f"cpu_fixture:{i}", "condition": c} for i in range(2) for c in ("clean", "divergent")]
        self.original = [dict(s, arm=self.arm, prediction="original") for s in self.states[:3]]
        self.segment = [dict(s, arm=self.arm, prediction="regenerated") for s in self.states[2:]]
        self.prefix_path = self.source / (self.arm + ".jsonl")
        self.segment_path = self.target / "segment.jsonl"
        self.output_path = self.target / (self.arm + ".jsonl")
        self.item = {"prefix": self.write(self.prefix_path, self.original),
                     "segment": self.write(self.segment_path, self.segment),
                     "assembled": self.write(self.output_path, self.original + self.segment[1:]),
                     "pair_start": 2, "skip_overlap": 1, "selected_suffix_count": 1}

    @staticmethod
    def write(path, rows):
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        return {"path": str(path), "sha256": sha(path), "rows": len(rows)}

    def test_overlap_uses_original_even_when_regenerated_prediction_differs(self):
        actual, diagnostic = assemble_arm(self.arm, self.item, self.states, self.source, {})
        self.assertEqual(actual[:3], self.original)
        self.assertEqual(actual[3:], self.segment[1:])
        self.assertEqual(diagnostic["rows"], 1)
        self.assertFalse(diagnostic["identical"])

    def test_cannot_discard_a_complete_original_row(self):
        bad = deepcopy(self.item); bad["prefix"]["rows"] = 2
        with self.assertRaisesRegex(ValueError, "Every complete original row"):
            assemble_arm(self.arm, bad, self.states, self.source, {})

    def test_cannot_replace_original_overlap_with_new_prediction(self):
        bad = deepcopy(self.item)
        bad["assembled"] = self.write(self.output_path, self.original[:2] + self.segment)
        with self.assertRaisesRegex(ValueError, "preserve all original"):
            assemble_arm(self.arm, bad, self.states, self.source, {})

    def test_incomplete_or_reordered_segment_rejected(self):
        for data in (self.segment[:1], self.segment[::-1]):
            bad = deepcopy(self.item); bad["segment"] = self.write(self.segment_path, data)
            with self.assertRaisesRegex(ValueError, "coverage"):
                assemble_arm(self.arm, bad, self.states, self.source, {})

    def test_no_prefix_requires_actual_absence_and_full_coverage(self):
        self.prefix_path.unlink()
        all_rows = [dict(s, arm=self.arm, prediction="cpu_fixture") for s in self.states]
        item = {"prefix": {"path": None, "sha256": None, "rows": 0},
                "segment": self.write(self.segment_path, all_rows), "assembled": self.write(self.output_path, all_rows),
                "pair_start": 0, "skip_overlap": 0, "selected_suffix_count": 4}
        actual, diagnostic = assemble_arm(self.arm, item, self.states, self.source, {})
        self.assertEqual(len(actual), 4); self.assertEqual(diagnostic["rows"], 0)
        self.write(self.prefix_path, self.original)
        with self.assertRaisesRegex(ValueError, "missing-prefix"):
            assemble_arm(self.arm, item, self.states, self.source, {})


if __name__ == "__main__": unittest.main()
