"""Synthetic CPU fixtures for complete-only, provenance-preserving tail scoring."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.radar_domain import discovery_tail_evaluation_20261208 as scoring


class TailEvaluationTests(unittest.TestCase):
    def fixture(self):
        ids = [f"CPU-Q-{i:03d}" for i in range(108)]
        generations = {"prefix": "CPU-old", "part0": "CPU-tail0", "part1": "CPU-tail1"}
        def rows(name, start, stop):
            return [{"id": ids[i], "answer": {"cpu_fixture": i}, "events": [],
                     "provenance": {"kind": "model_generated", "generation_id": generations[name]}}
                    for i in range(start, stop)]
        sources = {"prefix": rows("prefix", 0, 71), "part0": rows("part0", 70, 90), "part1": rows("part1", 90, 108)}
        plan = {"schema": "radar_discovery_tail_completion_v1", "ready": True, "question_ids": ids,
            "old_rollouts": {"rows": 71}, "per_segment_cap_seconds": 2700, "aggregate_cap_gpu_seconds": 5400,
            "prior_domain_gpu_seconds": scoring.SOURCE_DOMAIN_SECONDS, "domain_cap_hours": 8,
            "project_cap_hours": 72, "automatic_retry": False, "automatic_followup": False,
            "partial_scores_used_for_selection": False,
            "assembly": {"old_prefix_stop": 71, "overlap_indices": [70], "segments": [
                {"name": "part0", "keep_start": 71, "keep_stop": 90}, {"name": "part1", "keep_start": 90, "keep_stop": 108}]},
            "segments": {name: {"start": start, "stop": stop, "question_ids": ids[start:stop],
                "output_dir": str(scoring.DATA/name), "outer_job": f"{name}.job.json", "config": {"job_id": generations[name]}}
                for name, (start, stop) in scoring.PARTS.items()}}
        return ids, generations, sources, plan

    def test_exact_108_selection_preserves_all_original_provenance(self):
        ids, names, sources, plan = self.fixture()
        before = deepcopy(sources)
        scoring.validate_plan(plan)
        rows, overlap = scoring.assemble_rows(ids, sources, names)
        self.assertEqual([r["id"] for r in rows], ids)
        self.assertIs(rows[70], sources["prefix"][70])
        self.assertIs(rows[71], sources["part0"][1])
        self.assertIs(rows[90], sources["part1"][0])
        self.assertEqual(sources, before)
        self.assertTrue(overlap["identical_except_generation_id"])
        self.assertFalse(overlap["selection_based_on_outcome"])

    def test_changed_overlap_is_reported_but_original_always_retained(self):
        ids, names, sources, _ = self.fixture()
        sources["part0"][0]["answer"] = {"different_cpu_fixture": True}
        rows, overlap = scoring.assemble_rows(ids, sources, names)
        self.assertFalse(overlap["identical_except_generation_id"])
        self.assertEqual(overlap["status"], "different_diagnostic_only")
        self.assertEqual(overlap["differing_top_level_fields"], ["answer"])
        self.assertEqual(rows[70]["answer"], {"cpu_fixture": 70})
        self.assertEqual(overlap["kept_source"], "prefix")

    def test_missing_reordered_or_wrong_origin_rows_are_rejected(self):
        ids, names, sources, _ = self.fixture()
        for name in ("prefix", "part0", "part1"):
            bad = deepcopy(sources); bad[name].pop()
            with self.assertRaisesRegex(ValueError, "coverage or order"):
                scoring.assemble_rows(ids, bad, names)
        bad = deepcopy(sources); bad["part1"].reverse()
        with self.assertRaises(ValueError): scoring.assemble_rows(ids, bad, names)
        bad = deepcopy(sources); bad["prefix"][0]["provenance"]["generation_id"] = "fabricated"
        with self.assertRaisesRegex(ValueError, "generation identities"):
            scoring.assemble_rows(ids, bad, names)

    def test_population_selection_or_budget_cannot_change(self):
        _, _, _, plan = self.fixture()
        for key, value in (("aggregate_cap_gpu_seconds", 5401), ("partial_scores_used_for_selection", True), ("automatic_retry", True)):
            bad = deepcopy(plan); bad[key] = value
            with self.assertRaises(ValueError): scoring.validate_plan(bad)
        bad = deepcopy(plan); bad["assembly"]["old_prefix_stop"] = 70
        with self.assertRaises(ValueError): scoring.validate_plan(bad)

    def test_incomplete_tail_marker_never_opens_or_scores_prediction_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root, data = Path(folder)/"results", Path(folder)/"data"
            root.mkdir()
            with patch.object(scoring, "ROOT", root), patch.object(scoring, "DATA", data):
                _, _, _, plan = self.fixture()
                p = root/"plan.json"; p.write_text(json.dumps(plan))
                (root/"freeze_record.json").write_text(json.dumps({"plan_sha256": scoring.sha(p)}))
                for marker in (None, {"status": "running", "plan_sha256": scoring.sha(p)}):
                    if marker is not None: (root/"tails.complete.json").write_text(json.dumps(marker))
                    with patch.object(scoring, "load_lines") as load, patch.object(scoring.evaluation, "evaluate_records") as evaluate, patch.object(scoring, "write_new") as write:
                        with self.assertRaises(ValueError): scoring.run(p)
                        load.assert_not_called(); evaluate.assert_not_called(); write.assert_not_called()
                self.assertFalse(data.exists())

    def test_three_real_generation_ids_replayed_including_discarded_overlap(self):
        ids, names, sources, plan = self.fixture()
        refs = [{"id": i} for i in ids]
        data = {"descriptor": {"references": {"path": "CPU-refs"}, "metadata": {"path": "CPU-meta"}}, "catalog": {}}
        tokenizer = object(); calls = []
        def evaluate(rows, references, metadata, catalog, split, **kwargs):
            calls.append((len(rows), kwargs))
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in references])
            self.assertEqual(references, metadata)
            self.assertEqual(split, "dev")
            self.assertIs(kwargs["tokenizer"], tokenizer)
            return [{"id": r["id"]} for r in rows]
        with patch.object(scoring.inference, "rows", return_value=refs), patch.object(scoring, "admitted_discovery", return_value=nullcontext()), patch.object(scoring.evaluation, "evaluate_records", side_effect=evaluate):
            result, rejected = scoring.evaluate_sources(plan, data, sources, names, tokenizer)
        self.assertEqual([n for n, _ in calls], [71, 20, 18])
        self.assertEqual([kw["generation_id"] for _, kw in calls], [names[k] for k in ("prefix", "part0", "part1")])
        self.assertTrue(all(kw["expected_origin"] == "model_generated" for _, kw in calls))
        self.assertEqual([r["id"] for r in result], ids)
        self.assertEqual(rejected, {})

    def test_incomplete_sources_rejected_before_any_scoring_or_reference_loading(self):
        _, names, sources, plan = self.fixture(); sources["part0"].pop()
        with patch.object(scoring.inference, "rows") as load, patch.object(scoring.evaluation, "evaluate_records") as evaluate:
            with self.assertRaises(ValueError): scoring.evaluate_sources(plan, {}, sources, names, object())
            load.assert_not_called(); evaluate.assert_not_called()

    def test_genuine_forward_and_unchanged_generation_identity_required(self):
        _, names, _, plan = self.fixture(); spec = plan["segments"]["part0"]
        old = {key: {"cpu_fixture": key} for key in scoring.COMMON_FIELDS}
        old.update(budgets=scoring.inference.BUDGET, decoding="greedy", batch_size=1, implementation_sha256={"CPU-code": "hash"})
        new = {**deepcopy(old), "schema": "radar_table_rollout_manifest_v1", "status": "completed", "origin": "model_generated",
            "generation_id": names["part0"], "completed_questions": 20, "rollouts": {"rows": 20},
            "runtime_versions": {"torch": "CPU-fixture"}, "model_gpu_smoke": {"finite_logits": True,
                "model_forward_executed": True, "task_questions_used": False}}
        segment = {"schema": "radar_discovery_tail_segment_v1", "status": "completed", "segment": "part0",
            "plan_sha256": "CPU-plan", "selection": {"start": 70, "stop": 90, "question_ids": spec["question_ids"]},
            "outer_job_path": spec["outer_job"], "rollouts": new["rollouts"]}
        scoring.validate_generation(old, new, segment, spec, name="part0", plan_sha="CPU-plan")
        for change in ({"model_gpu_smoke": None}, {"status": "running"}, {"completed_questions": 19}, {"budgets": {"changed": True}}):
            with self.assertRaises(ValueError): scoring.validate_generation(old, {**new, **change}, segment, spec, name="part0", plan_sha="CPU-plan")

    def test_complete_raw_jsonl_bytes_retained(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"fixture.jsonl"
            raw = b'  {"id": "CPU", "spacing":true}\n'
            p.write_bytes(raw)
            rows, lines = scoring.load_lines(p)
            self.assertEqual(rows[0]["id"], "CPU")
            self.assertEqual(b"".join(lines), raw)
            p.write_bytes(raw.rstrip(b"\n"))
            with self.assertRaises(ValueError): scoring.load_lines(p)

    def test_terminal_gpu_cost_is_not_inner_reservation(self):
        job = {"status": "failed", "finished_at": 120., "started_at": 100., "gpus": [0], "gpu_seconds": 20.}
        self.assertEqual(scoring.actual_seconds(job, status="failed"), 20.)
        for change in ({"finished_at": None}, {"gpu_seconds": 21.}, {"status": "running"}):
            with self.assertRaises(ValueError): scoring.actual_seconds({**job, **change}, status="failed")


if __name__ == "__main__": unittest.main()
