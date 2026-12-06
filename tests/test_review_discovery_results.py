"""Pure CPU fixtures; never inspect an in-progress model prediction file."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.radar_restart_20261206 import review_discovery_results as review


def rollout(identity, config=None, count=0):
    events = [] if config is None else [{"arguments": {"function": "Scan", "inputs": [json.dumps(config)]},
                                        "observation": {"ok": True, "row_count": count}}]
    return {"id": identity, "events": events}


class DiscoveryResultReviewTests(unittest.TestCase):
    def fixture(self):
        ids = ["fixture-s1", "fixture-s2", "fixture-r1", "fixture-r2"]
        old, new = [], []
        for index, identity in enumerate(ids):
            population = review.POPULATIONS[index // 2]
            old.append({"id": identity, "population": population, "correct": bool(index % 2),
                        "completed": True, "well_formed": True})
            new.append({"id": identity, "population": population, "correct": [True, False, False, True][index],
                        "completed": index != 2, "well_formed": index != 2})
        previous = [rollout(i, {"family_id": "fixture", "attribute": "fixture"}, 1) for i in ids]
        current = [rollout(ids[0], {"family_id": "fixture"}, 3),
                   rollout(ids[1], {"family_id": "fixture", "attribute": "fixture"}, 2),
                   rollout(ids[2]), rollout(ids[3], {"family_id": "fixture"}, 1)]
        return old, new, previous, current, ids

    def test_grouped_paired_counts_and_error_attribution(self):
        result = review.paired_statistics(*self.fixture())
        synthetic, real = result[review.POPULATIONS[0]], result[review.POPULATIONS[1]]
        self.assertEqual((synthetic["corrected"], synthetic["regressed"]), (1, 1))
        self.assertEqual((real["corrected"], real["regressed"]), (0, 0))
        self.assertEqual(synthetic["adapted"]["correct"], 1)
        self.assertEqual(real["adapted"]["completed"], 1)
        self.assertEqual(synthetic["adapted_scan_behavior"]["first_scan_family_only"], 1)
        self.assertEqual(synthetic["adapted_scan_behavior"]["nonempty_scan_but_incorrect_questions"], 1)
        self.assertEqual(real["adapted_scan_behavior"]["no_nonempty_scan_and_incorrect_questions"], 1)
        self.assertEqual(real["adapted_scan_behavior"]["nonempty_scan_but_incorrect_questions"], 0)

    def test_missing_duplicate_or_reordered_ids_are_rejected(self):
        for kind in ("missing", "duplicate", "reordered"):
            values = self.fixture()
            if kind == "missing": values[1].pop()
            elif kind == "duplicate": values[1][1]["id"] = values[1][0]["id"]
            else: values[1].reverse()
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "row IDs"):
                review.paired_statistics(*values)

    def test_changed_population_is_rejected(self):
        values = self.fixture(); values[1][0]["population"] = "real_development"
        with self.assertRaisesRegex(ValueError, "population assignment"):
            review.paired_statistics(*values)

    def test_invalid_scan_configuration_is_not_family_only_discovery(self):
        row = {"events": [{"arguments": {"function": "Scan", "inputs": ["invalid JSON"]},
                           "observation": {"ok": False}}]}
        result = review.scan_inventory(row)
        self.assertEqual(result["first_scan_family_only"], 0)
        self.assertEqual(result["nonempty_scan_calls"], 0)

    def test_partial_generation_or_missing_backup_is_rejected_before_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root, data = Path(folder)/"result", Path(folder)/"data"
            root.mkdir(); data.mkdir()
            def write(path, obj): path.write_text(json.dumps(obj))
            write(root/"complete.json", {"status": "completed"})
            write(root/"generation.complete.json", {"status": "completed"})
            write(root/"score.json", {"status": "complete_replay_and_score", "overall": {"questions": 108}})
            write(data/"generation.json", {"status": "running", "completed_questions": 23, "rollouts": {"rows": 23}, "split": "dev"})
            (data/"rollouts.jsonl").write_text("must never be opened")
            with patch.object(review, "rows", side_effect=AssertionError("Partial prediction access")):
                with self.assertRaisesRegex(ValueError, "verified local backup"):
                    review.complete_markers(root, data)
                write(root/"local_mirror_status.json", {"status": "completed", "all_output_hashes_match": True,
                    "complete_sha256": hashlib.sha256((root/"complete.json").read_bytes()).hexdigest()})
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    review.complete_markers(root, data)
                write(data/"generation.json", {"status": "completed", "completed_questions": 108, "rollouts": {"rows": 108}, "split": "dev"})
                _, markers = review.complete_markers(root, data)
                self.assertEqual(markers["generation"]["completed_questions"], 108)


if __name__ == "__main__": unittest.main()
