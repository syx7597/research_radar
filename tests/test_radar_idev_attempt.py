"""Small CPU-only temporary ledger/config/coverage checks; no real model or GPU."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.radar_domain import idev_attempt_20261205 as attempt


class IDevAttemptTests(unittest.TestCase):
    def setUp(self):
        original=json.loads(attempt.OLD_CONFIG.read_text())
        self.tmp=tempfile.TemporaryDirectory();previous=Path.cwd()
        self.addCleanup(self.tmp.cleanup);self.addCleanup(os.chdir,previous);os.chdir(self.tmp.name)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(attempt.public,"PROJECT",Path.cwd()))
        self.write(attempt.OLD_CONFIG,original)
        self.old_seconds=1842.8361630439758
        for p,seconds in zip(attempt.OLD_JOBS,(916.9792482852936,925.8569147586823)):
            self.write(p,{"started_at":1000,"finished_at":1000+seconds,"gpus":[0],"gpu_seconds":seconds,"cpu_fixture":True})
        self.prior=attempt.public.JOBS/"cpu_fixture_prior.json"
        self.write(self.prior,{"started_at":1000,"finished_at":1000+attempt.shared.ANCHOR_SECONDS-self.old_seconds,"gpus":[0]})
        self.inner={"schema":"radar_domain_gpu_budget_v1","round_cap_gpu_hours":8,"project_cap_gpu_hours":72,
            "prior_project_gpu_hours":24.192471,"jobs":[{"job_id":"cpu_fixture_old_completed","status":"completed","gpu_hours":.22},
                {"job_id":"cpu_fixture_old_interrupted","status":"running","reserved_gpu_hours":.25}]}
        self.write(attempt.ROUND_LEDGER_PATH,self.inner)
        self.value={"old_outer_sha256":attempt.hashes(attempt.OLD_JOBS),
            "legacy_inner_entries":{r["job_id"]:attempt.shared.object_sha(r) for r in self.inner["jobs"]},
            "config":attempt.configuration(),"question_ids":[f"cpu_fixture:{i}" for i in range(108)]}

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

    def rows(self,path,rows):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_only_runtime_limit_and_unique_id_change(self):
        old=attempt.read(attempt.OLD_CONFIG);new=attempt.configuration()
        self.assertEqual({k for k in old if old[k]!=new[k]},{"job_id","max_gpu_hours"})
        self.assertEqual(new["max_gpu_hours"],.75);self.assertEqual(new["job_id"],attempt.PREFIX+"_generate")
        self.assertEqual(new["adapter_dir"],old["adapter_dir"])

    def test_old_actual_fees_count_once_and_inner_reservation_is_retained(self):
        before=attempt.sha(attempt.ROUND_LEDGER_PATH)
        resource=attempt.budget(self.value,attempt.CAP)
        self.assertAlmostEqual(resource["domain_gpu_seconds"],self.old_seconds)
        self.assertAlmostEqual(resource["project_gpu_hours"],attempt.shared.ANCHOR_HOURS+attempt.shared.OUTSIDE_HOURS)
        self.assertEqual(attempt.legacy_entries(self.value)["cpu_fixture_old_interrupted"]["status"],"running")
        self.assertEqual(attempt.sha(attempt.ROUND_LEDGER_PATH),before)
        self.write(attempt.JOB,{"started_at":10000,"finished_at":10900,"gpus":[0]})
        resource=attempt.budget(self.value,1800)
        self.assertAlmostEqual(resource["domain_gpu_seconds"],self.old_seconds+900)
        with self.assertRaises(RuntimeError):attempt.budget(self.value,1800.01)

    def test_bad_reservation_project_cap_and_active_other_job_are_rejected(self):
        for value in (True,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):attempt.budget(self.value,value)
        row=attempt.read(self.prior);row["finished_at"]+=(72-attempt.shared.ANCHOR_HOURS)*3600;self.write(self.prior,row)
        with self.assertRaises(RuntimeError):attempt.budget(self.value,0)
        row["finished_at"]=None;self.write(self.prior,row)
        with self.assertRaises(RuntimeError):attempt.budget(self.value,0)

    def test_old_inner_entry_cannot_be_relabelled_completed(self):
        data=attempt.read(attempt.ROUND_LEDGER_PATH);data["jobs"][1]["status"]="completed";self.write(attempt.ROUND_LEDGER_PATH,data)
        with self.assertRaises(ValueError):attempt.legacy_entries(self.value)

    def test_existing_partial_prevents_any_new_worker(self):
        attempt.OUTPUT.mkdir(parents=True)
        with patch.object(attempt,"plan",return_value=self.value),patch.object(attempt.public,"require_runtime"),\
             patch.object(attempt,"signal"),patch.object(attempt.subprocess,"Popen") as spawn,self.assertRaises(FileExistsError):
            attempt.run()
        spawn.assert_not_called();self.assertFalse(attempt.JOB.exists())

    def make_generation(self,count):
        rows=[{"id":i,"answer":"CPU fixture","provenance":{"kind":"model_generated","generation_id":self.value["config"]["job_id"]}}
              for i in self.value["question_ids"][:count]]
        self.rows(attempt.OUTPUT/"rollouts.jsonl",rows)
        self.write(attempt.OUTPUT/"generation.json",{"status":"completed","origin":"model_generated",
            "generation_id":self.value["config"]["job_id"],"completed_questions":count,
            "rollouts":{"path":str(attempt.OUTPUT/"rollouts.jsonl"),"sha256":attempt.sha(attempt.OUTPUT/"rollouts.jsonl"),"rows":count},
            "budgets":attempt.science.BUDGET,"batch_size":1,"decoding":"greedy","cpu_fixture":True})
        old=[{**r,"provenance":{"kind":"model_generated","generation_id":"old_cpu_fixture"}} for r in rows[:65]]
        self.rows(attempt.OLD_OUTPUT/"rollouts.jsonl",old)
        self.write(attempt.ROOT/"runtime.json",{"cpu_fixture":True});self.write(attempt.JOB,{"cpu_fixture":True})
        inner=attempt.read(attempt.ROUND_LEDGER_PATH)
        inner["jobs"].extend({"job_id":self.value["config"]["job_id"]+suffix,"status":"completed","gpu_hours":.01}
                             for suffix in ("_cuda_preflight",""))
        self.write(attempt.ROUND_LEDGER_PATH,inner)

    def test_only_complete_new_108_is_admitted_and_old65_never_selected(self):
        self.make_generation(107)
        with self.assertRaises(ValueError):attempt.complete_generation(self.value)
        self.assertFalse((attempt.ROOT/"prefix_consistency.json").exists())
        self.write(attempt.ROUND_LEDGER_PATH,self.inner);self.make_generation(108)
        original=attempt.sha(attempt.OLD_OUTPUT/"rollouts.jsonl")
        output=attempt.complete_generation(self.value)
        diag=attempt.read(attempt.ROOT/"prefix_consistency.json")
        self.assertEqual((diag["identical_rows"],diag["new_rows_selected"],diag["old_rows_selected"]),(65,108,0))
        self.assertEqual(len(output),4);self.assertEqual(attempt.sha(attempt.OLD_OUTPUT/"rollouts.jsonl"),original)


if __name__=="__main__":unittest.main()
