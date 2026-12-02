"""Temporary CPU fixtures for the separately charged fixed A2 final tail."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from experiments.agent_feedback import same_state_final_runs as runs
from tests import test_same_state_final_assembly as support


class FinalBudgetTest(unittest.TestCase):
    NOW=1_000_000.
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.cwd=Path.cwd()
        self.addCleanup(self.tmp.cleanup);self.addCleanup(os.chdir,self.cwd);os.chdir(self.tmp.name)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runs.public,"PROJECT",Path.cwd()))
        self.stack.enter_context(patch.object(runs.time,"time",return_value=self.NOW))
        runs.public.JOBS.mkdir(parents=True)
        history={}
        for i in range(10):
            name=(runs.v2.SOURCE.name if i<6 else runs.v2.ROOT.name)+f"_cpu_fixture_{i}"
            p=runs.public.JOBS/(name+".json")
            self.write(p,{"name":name,"started_at":100,"finished_at":100+runs.SOURCE_SECONDS/10,"gpus":[0],"evidence_kind":"cpu_fixture"})
            history[str(p)]=runs.sha(p)
        self.prior=runs.public.JOBS/"cpu_fixture_other_project.json"
        self.write(self.prior,{"started_at":100,"finished_at":100+runs.v2.ANCHOR_SECONDS-runs.SOURCE_SECONDS,"gpus":[0]})
        self.plan={"evidence_kind":"cpu_fixture","budget":{"historical_jobs_sha256":history}}
        self.write(runs.ROOT/"plan.json",self.plan)
        self.write(runs.ROOT/"tails.started.json",{"controller_pid":1001,"started_at":self.NOW})

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

    def jobs(self,elapsed,status="reserved"):
        for i in range(3):
            self.write(runs.job_path(i),{"name":runs.job_name(i),"status":status,"started_at":self.NOW-elapsed,
                "finished_at":None if status=="reserved" else self.NOW,"gpus":[i],"shared_pool":True,
                "cap_gpu_seconds":5400,"plan_sha256":runs.sha(runs.ROOT/"plan.json"),
                "stage_started_sha256":runs.sha(runs.ROOT/"tails.started.json"),"controller_pid":1001})

    def test_historical_fees_retained_and_three_reservations_share_5400(self):
        self.jobs(100);value=runs.budget(self.plan,stopping=True)
        self.assertAlmostEqual(value["source_same_state_gpu_seconds"],runs.SOURCE_SECONDS,places=6)
        self.assertEqual(value["additional_gpu_seconds"],300)
        self.assertAlmostEqual(value["same_state_gpu_seconds"],runs.SOURCE_SECONDS+300,places=6)
        self.assertEqual((value["active_slices"],value["shutdown_margin_seconds"]),(3,105))

    def test_active_margin_and_actual_5400_edge(self):
        self.jobs((5400-105)/3);runs.budget(self.plan,stopping=True)
        self.jobs((5400-105)/3+.001)
        with self.assertRaises(RuntimeError):runs.budget(self.plan,stopping=True)
        self.jobs(1800,status="completed");runs.budget(self.plan)
        self.jobs(1800.001,status="completed")
        with self.assertRaises(RuntimeError):runs.budget(self.plan)

    def test_unused_v2_seconds_cannot_expand_new_allocation(self):
        with self.assertRaises(RuntimeError):runs.budget(self.plan,reserve=5400.01)
        for value in (True,-1,float("inf"),float("nan")):
            with self.assertRaises(ValueError):runs.budget(self.plan,reserve=value)

    def test_every_admitted_slice_required_in_stopping_snapshot(self):
        self.jobs(0);runs.job_path(2).unlink()
        with self.assertRaises(ValueError):runs.budget(self.plan,stopping=True)

    def test_historical_file_change_is_rejected(self):
        p=Path(next(iter(self.plan["budget"]["historical_jobs_sha256"])))
        row=runs.read(p);row["finished_at"]+=1;self.write(p,row)
        with self.assertRaises(ValueError):runs.budget(self.plan)

    def test_unrelated_active_job_prevents_start(self):
        self.write(runs.public.JOBS/"cpu_fixture_active.json",{"started_at":self.NOW,"finished_at":None,"gpus":[3]})
        with self.assertRaises(RuntimeError):runs.budget(self.plan)

    def test_project_cap_keeps_eight_hours_for_domain(self):
        row=runs.read(self.prior);row["finished_at"]+=(64-runs.v2.ANCHOR_HOURS-runs.v2.OUTSIDE_HOURS)*3600
        self.write(self.prior,row);runs.budget(self.plan)
        with self.assertRaises(RuntimeError):runs.budget(self.plan,reserve=1)


class FinalLifecycleTest(unittest.TestCase):
    def setUp(self):
        helper=support.SameStateFinalAssemblyTest();helper.setUp();helper.stack.close()
        self.data=helper;self.tmp=tempfile.TemporaryDirectory();self.cwd=Path.cwd()
        self.addCleanup(self.tmp.cleanup);self.addCleanup(os.chdir,self.cwd);os.chdir(self.tmp.name)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runs.public,"PROJECT",Path.cwd()))
        self.stack.enter_context(patch.object(runs.public,"require_runtime"))
        self.stack.enter_context(patch.object(runs.public,"idle_gpu"))
        self.source={"runtime":{"user":"yxsong","uid":1001,"python_executable":"/cpu_fixture/python"},
            "versions":{"torch":"cpu_fixture"},"pool":{"manifest_sha256":"f"*64},
            "source_states":{"path":str(runs.v2.SOURCE/"cohort.states.jsonl"),"sha256":None},
            "source_cohort":{"path":str(runs.v2.SOURCE/"cohort.json"),"sha256":None},
            "arms":{a:{"model":{"adapter":"cpu_fixture/"+a}} for a in runs.v2.ARMS},"initial_prompt_ids_sha256":{}}
        self.jsonl(runs.v2.SOURCE/"cohort.states.jsonl",helper.states)
        self.write(runs.v2.SOURCE/"cohort.json",{"cpu_fixture":True})
        self.source["source_states"]["sha256"]=runs.sha(self.source["source_states"]["path"])
        self.source["source_cohort"]["sha256"]=runs.sha(self.source["source_cohort"]["path"])
        self.write(runs.v2.ROOT/"plan.json",{"cpu_fixture":True});self.write(runs.AUDIT,{"cpu_fixture":True})
        for arm in runs.v2.ARMS:
            if helper.prefixes[arm]:self.jsonl(runs.v2.SOURCE/(arm+".jsonl"),helper.prefixes[arm])
            self.jsonl(runs.v2.segment_path(arm),helper.segments[arm])
        originals=[]
        for i,arm in enumerate(runs.v2.ARMS):
            p=runs.v2.job_path(arm);originals.append(p)
            self.write(p,{"started_at":100,"finished_at":100+runs.SOURCE_SECONDS/10,"gpu_seconds":runs.SOURCE_SECONDS/10,"gpus":[i]})
        for i in range(6):
            p=runs.public.JOBS/(runs.v2.SOURCE.name+f"_cpu_fixture_{i}.json");originals.append(p)
            self.write(p,{"started_at":100,"finished_at":100+runs.SOURCE_SECONDS/10,"gpu_seconds":runs.SOURCE_SECONDS/10,"gpus":[0]})
        self.write(runs.public.JOBS/"cpu_fixture_prior.json",{"started_at":100,"finished_at":100+runs.v2.ANCHOR_SECONDS,"gpus":[0]})
        code=Path("experiments/agent_feedback/rebuilt_same_state_inference.py");code.parent.mkdir(parents=True);code.write_text("# cpu_fixture\n")
        self.inputs=runs.hashes([*originals,runs.AUDIT,code,*[p for p in runs.v2.SOURCE.rglob("*") if p.is_file()],
                                *[p for p in runs.v2.ROOT.rglob("*") if p.is_file()]])
        self.stack.enter_context(patch.object(runs,"source_inventory",side_effect=lambda **kw:(
            deepcopy(self.source),deepcopy(helper.states),deepcopy(helper.prefixes),deepcopy(helper.segments),dict(self.inputs))))

    def write(self,p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
    def jsonl(self,p,rows):p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(r)+"\n" for r in rows))
    def freeze(self):return runs.freeze(fixture=True,executor_factory=lambda _:self.data.executor)

    def launch(self,plan,i,marker):
        self.assertTrue(all(runs.job_path(j).exists() for j in range(3)))
        with (runs.public.JOBS/"budget.lock").open("a") as other:
            with self.assertRaises(BlockingIOError):fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p,runtime,job=runs.paths(i);self.jsonl(p,self.data.tails[i]);lo,hi=runs.SLICES[i]
        self.write(runtime,{"schema":"same_state_final_tail_runtime_v3","status":"completed","arm":runs.A2,"slice_index":i,
            "slice_range":[lo,hi],"states":hi-lo,"predictions_sha256":runs.sha(p),"plan_sha256":runs.sha(runs.ROOT/"plan.json"),
            "versions":plan["versions"],"evidence_kind":"cpu_fixture"})
        row=runs.read(job);row.update(status="completed",returncode=0,finished_at=row["started_at"]+.01,gpu_seconds=.01);self.write(job,row)

    def test_complete_fixed_tail_then_assembly_preserves_every_old_row(self):
        plan=self.freeze();runs.run(fixture=True,launcher=self.launch)
        self.assertEqual(len(runs.read(runs.ROOT/"tails.complete.json")["outputs_sha256"]),9)
        runs.assemble(fixture=True,executor_factory=lambda _:self.data.executor)
        result=runs.verify_assembly(plan,fixture=True,executor_factory=lambda _:self.data.executor)
        self.assertEqual(sum(map(len,result.values())),2856)
        self.assertEqual(result[runs.A2][:495],self.data.segments[runs.A2])
        manifest=runs.read(runs.ROOT/"assembly_manifest.json")
        self.assertEqual([f["take"] for f in manifest["arms"][runs.A2]["fragments"]],[[0,495],[1,74],[0,74],[0,72]])
        self.assertAlmostEqual(runs.budget(plan)["same_state_gpu_seconds"],runs.SOURCE_SECONDS+.03,places=5)
        self.assertTrue(runs.read(runs.ROOT/"execution_binding.json")["derived_from_fragments"])
        with self.assertRaises(FileExistsError):runs.assemble(fixture=True,executor_factory=lambda _:self.data.executor)

    def test_missing_tail_does_not_allow_assembly(self):
        self.freeze();runs.run(fixture=True,launcher=self.launch);runs.tail_path(2).unlink()
        with self.assertRaises(FileNotFoundError):runs.assemble(fixture=True,executor_factory=lambda _:self.data.executor)
        self.assertFalse((runs.ROOT/"assembly_manifest.json").exists())

    def test_partial_attempt_has_no_automatic_retry_and_no_analysis(self):
        self.freeze()
        def fail(plan,i,marker):
            if i==1:raise RuntimeError("cpu_fixture failed tail")
            self.launch(plan,i,marker)
        with self.assertRaises(RuntimeError):runs.run(fixture=True,launcher=fail)
        with self.assertRaises(ValueError):runs.run(fixture=True,launcher=self.launch)
        self.assertFalse((runs.ROOT/"tails.complete.json").exists())

    def test_production_rejects_fixture_and_modified_source(self):
        self.freeze()
        with self.assertRaises(ValueError):runs.read_plan()
        p=runs.v2.segment_path(runs.A2);p.write_text(p.read_text()+"\n")
        with self.assertRaises(ValueError):runs.read_plan(fixture=True)


if __name__=="__main__":unittest.main()
