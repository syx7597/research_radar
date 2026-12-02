"""Temporary synthetic aggregate schemas; no real scores, model, gold or GPU."""
from contextlib import ExitStack
from copy import deepcopy
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.same_state_final_20261202 import export_report as export


class FinalExportGateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();previous=Path.cwd()
        self.addCleanup(self.temp.cleanup);self.addCleanup(os.chdir,previous);os.chdir(self.temp.name)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(export,"PROJECT",Path.cwd()))
        self.root=export.ROOT
        for p in (*export.CODE.values(),str(export.SCRIPT),"experiments/agent_feedback/same_state_analysis.py"):
            path=Path(p);path.parent.mkdir(parents=True,exist_ok=True);path.write_text("# CPU fixture source\n")
        self.cohort={"schema":"same_state_cohort_v1","source_questions":2400,"replay_accepted_pairs":357,"eligible_pairs":357,
            "counts":{"free_run_answer_correct":1841,"no_shared_successful_prefix":198,"accepted":357,
                "reference_execution_failed":2,"divergence_terminated_episode":1,"reference_answer_mismatch":1},
            "all_source_questions_accounted_for":True,"all_source_rollouts_replayed":True,"AC_predictions_used":False,"cpu_fixture":True}
        self.write(export.COHORT,self.cohort)
        self.plan={"schema":"same_state_final_plan_v3","ready":True,"evidence_kind":"real_model",
            "source_cohort":{"path":str(export.COHORT),"sha256":export.sha(export.COHORT)},"cpu_fixture":True}
        self.write(self.root/"plan.json",self.plan)
        self.write(self.root/"assembly_manifest.json",{"schema":"same_state_final_assembly_v3","source_cohort":self.plan["source_cohort"],"cpu_fixture":True})
        self.summary={"schema":"same_state_analysis_v1","questions":357,"continuation_replay_passed":True,"arms":{},"contrasts":{},
            "bootstrap":{"replicates":5000,"seed":20261018,"unit":"question","confidence_level":.95},"cpu_fixture":True}
        counts={"A_20261003":(200,120),"C_20261003":(190,110),"A_20261004":(210,140),"C_20261004":(205,135)}
        for arm in export.ARMS:
            self.summary["arms"][arm]={}
            for condition,correct in zip(export.CONDITIONS,counts[arm]):
                costs={key:{"total":357*value,"mean":value,"p95":value+1} for key,value in
                       zip(export.COSTS,(3,1,100,12,112))}
                self.summary["arms"][arm][condition]={"questions":357,"correct":correct,"finished":300,"costs":costs}
        delta=100*(-15)/(2*357)
        for key,value,interval in zip(export.CONTRASTS,(delta,delta,0),([-5,1],[-4,.5],[-2,2])):
            self.summary["contrasts"][key]={"delta_pp":value,"ci95_pp":interval,"questions":357}
        self.write(self.root/"analysis/summary.json",self.summary)
        self.private=self.root/"analysis/question_results.private.jsonl"
        self.private.write_text("CPU fixture opaque scored rows: intentionally not parseable JSON\n")
        self.complete={"evidence_kind":"real_model","plan_sha256":export.sha(self.root/"plan.json"),
            "assembly_manifest_sha256":export.sha(self.root/"assembly_manifest.json"),
            "analysis_sha256":export.sha("experiments/agent_feedback/same_state_analysis.py"),
            "outputs_sha256":{str(p):export.sha(p) for p in (self.root/"analysis/summary.json",self.private)},
            "source_same_state_gpu_seconds":32667.667358398438,"additional_gpu_seconds":1800,
            "same_state_gpu_seconds":34467.66735839844,"cpu_fixture":True}
        self.write(self.root/"analysis.complete.json",self.complete)
        self.review={"schema":"same_state_final_result_review_v3","status":"passed","evidence_kind":"real_model",
            "independent_recompute":True,"questions":357,"assembled_rows":2856,
            "analysis_complete_sha256":export.sha(self.root/"analysis.complete.json"),"plan_sha256":export.sha(self.root/"plan.json"),
            "summary_sha256":export.sha(self.root/"analysis/summary.json"),"question_results_sha256":export.sha(self.private),
            "contrasts":deepcopy(self.summary["contrasts"]),"verified_inputs_sha256":{str(p):export.sha(p) for p in (
                self.root/"plan.json",self.root/"analysis/summary.json",self.private,export.COHORT,self.root/"assembly_manifest.json")},
            **{k:self.complete[k] for k in ("source_same_state_gpu_seconds","additional_gpu_seconds","same_state_gpu_seconds")},
            **{key:export.sha(path) for key,path in export.CODE.items()},"cpu_fixture":True}
        self.write(self.root/"parent_result_review.json",self.review)

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

    def test_missing_or_unpassed_results_only_return_pending(self):
        complete=self.root/"analysis.complete.json";raw=complete.read_bytes();complete.unlink()
        self.assertEqual(export.export()["status"],"pending")
        complete.write_bytes(raw);self.review["status"]="running";self.write(self.root/"parent_result_review.json",self.review)
        self.assertEqual(export.export()["status"],"pending")
        self.assertFalse((self.root/"report_exports").exists())
        self.assertFalse((self.root/"report_exports.lock").exists())

    def test_wrong_schema_or_modified_summary_is_invalid(self):
        self.review["schema"]="other";self.write(self.root/"parent_result_review.json",self.review)
        with self.assertRaises(ValueError):export.export()
        self.review["schema"]="same_state_final_result_review_v3";self.write(self.root/"parent_result_review.json",self.review)
        self.write(self.root/"analysis/summary.json",{**self.summary,"questions":1})
        with self.assertRaisesRegex(ValueError,"SHA"):export.export()
        self.assertFalse((self.root/"report_exports").exists())

    def test_changed_cohort_or_verifier_prevents_publication(self):
        for path in (export.COHORT,Path(export.CODE["verifier_sha256"])):
            content=path.read_bytes();path.write_bytes(content+b"\n")
            with self.assertRaisesRegex(ValueError,"SHA"):export.export()
            path.write_bytes(content)
        self.assertFalse((self.root/"report_exports").exists())

    def test_opaque_private_rows_are_hashed_without_parsing(self):
        bundle,pending=export.load_verified()
        self.assertIsNone(pending)
        self.assertEqual(bundle["summary"]["questions"],357)
        self.assertEqual(bundle["inputs_sha256"][str(self.private)],export.sha(self.private))

    def test_export_manifest_binds_all_artifacts_and_old_sources_unchanged(self):
        before={str(p):export.sha(p) for p in (self.root/"plan.json",self.root/"analysis.complete.json",self.root/"analysis/summary.json",self.root/"parent_result_review.json",export.COHORT)}
        result=export.export();self.assertEqual((result["status"],result["artifacts"]),("exported",12))
        folder=self.root/"report_exports";manifest=export.read(folder/"export_manifest.json")
        self.assertEqual(len(manifest["outputs_sha256"]),11)
        for path,value in manifest["outputs_sha256"].items():self.assertEqual(export.sha(path),value)
        for path,value in before.items():self.assertEqual(export.sha(path),value)
        self.assertFalse(manifest["reference_answers_opened"])
        self.assertFalse(manifest["private_correctness_rows_parsed"])
        self.assertEqual(len(list(csv.DictReader(io.StringIO((folder/"results.csv").read_text())))),8)
        self.assertEqual(len(list(csv.DictReader(io.StringIO((folder/"costs.csv").read_text())))),40)
        self.assertIn("-2.101",(folder/"REPORT.md").read_text())
        original=export.sha(folder/"REPORT.md")
        with self.assertRaises(FileExistsError):export.export()
        self.assertEqual(export.sha(folder/"REPORT.md"),original)

    def test_partial_existing_directory_is_not_overwritten(self):
        folder=self.root/"report_exports";folder.mkdir();(folder/"REPORT.md").write_text("existing")
        with self.assertRaises(FileExistsError):export.export()
        self.assertEqual((folder/"REPORT.md").read_text(),"existing")


if __name__=="__main__":unittest.main()
