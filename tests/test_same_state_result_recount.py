from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.same_state_recheck_20261201.verify_results import ARMS, CONDITIONS, recompute, verify


def row(ident, normal, divergent):
    return {"id": ident, "correct": {a: {"clean": normal[a[0]], "divergent": divergent[a[0]]} for a in ARMS}}


class RecountTest(unittest.TestCase):
    def test_recovery_specific_and_interaction_scale(self):
        r = recompute([row("fixture:one", {"A": 1, "C": 0}, {"A": 0, "C": 1})])
        self.assertEqual(r["divergent_C_minus_A"], {"delta_pp": 100.0, "ci95_pp": [100.0, 100.0]})
        self.assertEqual(r["difference_of_differences"], {"delta_pp": 200.0, "ci95_pp": [200.0, 200.0]})

    def test_joint_resampling_preserves_covariance(self):
        rows = [row("fixture:a", {"A": 0, "C": 1}, {"A": 0, "C": 1}),
                row("fixture:b", {"A": 1, "C": 0}, {"A": 1, "C": 0})]
        result = recompute(rows)
        self.assertEqual(result["difference_of_differences"]["ci95_pp"], [0, 0])
        self.assertEqual(result, recompute(rows[::-1]))

    def test_zero_or_partial_inventory_is_not_a_zero_effect(self):
        valid = row("fixture:a", {"A": 1, "C": 1}, {"A": 1, "C": 1})
        partial = deepcopy(valid); del partial["correct"][ARMS[0]][CONDITIONS[0]]
        for rows in ([], [valid, valid], [partial]):
            with self.assertRaises(ValueError): recompute(rows)

    def test_incomplete_run_rejected_before_scored_rows_are_opened(self):
        with tempfile.TemporaryDirectory(prefix="same_state_recount_fixture_") as folder:
            root = Path(folder)
            (root / "local_mirror_status.json").write_text(json.dumps({"status": "watching"}))
            (root / "sequence_status.json").write_text(json.dumps({"status": "running", "phase": "resume"}))
            with patch("scripts.same_state_recheck_20261201.verify_results.read_rows") as reader:
                with self.assertRaisesRegex(ValueError, "complete analysis"):
                    verify(root)
                reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
