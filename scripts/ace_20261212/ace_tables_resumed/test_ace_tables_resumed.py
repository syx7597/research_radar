"""Synthetic aggregate manifests, never any real source file or actual result.
Only the local test process patches manifest hashes. Production pins stay fixed.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import ace_tables_resumed as a

def raw(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False).encode()

def fake(name):
    return a.digest(("FIXTURE-"+name).encode())

def fixture(folder,n=280,direction="C",accepted=None,zero=False):
    if accepted is None:
        accepted=n
    root=folder/"mirror"
    pins={}
    def store(key,content,sealed=False):
        p=root/key
        p.parent.mkdir(parents=True,exist_ok=True)
        x=raw(content)
        p.write_bytes(x)
        pins[key]=a.digest(x)
        if sealed:
            a.PINS[key]=pins[key]
    for key in (a.GOLD,a.QUESTIONS,a.PROBE,a.E_DATA):
        a.PINS[key]=pins[key]=fake(key)
    store(a.TRAIN,dict(schema="ace_duplicate_prefix_control_v1",status="ready",arm="E",seeds=list(a.SEEDS),
                        input_tokens_C=9520876,distinct_pairs=418,changed_pairs=413,unchanged_pairs=5,
                        supervised_token_sequences_identical=True,input_tokens_matched=False,
                        E=dict(records=5772,input_tokens=9674986,supervised_tokens=788534,sha256=pins[a.E_DATA]),
                        counts=dict(insertions=414,rejections_unmodified=4,repeat_equals_real_action=1)),True)
    store(a.PROTOCOL,dict(version=a.VERSION,arms=list(a.ARMS),shared_initial="rebuild_20261130_v2/I",
                          source="KQA Pro train only",candidate_size=2000,seed=20261212,E_sha256=pins[a.E_DATA],
                          bootstrap=dict(seed=20261212,replicates=5000,unit="question with both seeds and conditions"),
                          accounting=dict(project_hours=72,round_hours=18,training_seeds=list(a.SEEDS)),
                          inference=dict(resume_batch=1,total_turns=24,new_tokens=2048,per_turn=192,context=8192,greedy=True)),True)
    store(a.POOL,dict(version=a.VERSION,protocol_sha256=pins[a.PROTOCOL],sample_size=2000,exclude_count=12900,
                      historical_overlap=0,subset_scoring_permitted=False,questions_sha256=pins[a.QUESTIONS],gold_sha256=pins[a.GOLD]),True)
    source={k:pins[k] for k in (a.PROTOCOL,a.POOL,a.TRAIN)}
    source["experiments/recovery_ace/training.py"]=fake("trainer")
    source["experiments/recovery_ace/infer.py"]=fake("worker")
    store(a.BUNDLE,dict(version=a.VERSION,prior_jobs=[fake(str(i)) for i in range(104)],inputs_sha256=source),True)
    tags=a.plan(n)
    jobs={tag:15. for tag in tags}
    jobs.update({f"E_{s}":1800. for s in a.SEEDS})
    required=a.source_files(jobs)
    for x in required:pins[x]=fake(x)
    hashes=dict(a.STATIC)
    for s in a.SEEDS:
        arm=f"E_{s}"
        hashes[arm]=fake(arm)
        pins[f"{a.DATA}/{arm}/model/adapter_model.safetensors"]=hashes[arm]
        store(a.evidence(arm),dict(arm="E",status="completed",seed=s,manifest_sha256=pins[a.TRAIN],
              entry_sha256=source["experiments/recovery_ace/training.py"],files_sha256={"model/adapter_model.safetensors":hashes[arm]}))
    for tag,(arm,start,end) in tags.items():
        path=f"{a.DATA}/outputs/{tag}.jsonl"
        pins[path]=fake(path)
        resume=arm!="I"
        key=a.DATA+"/accepted.states.jsonl" if resume else (a.PROBE if tag=="probe" else a.QUESTIONS)
        size=end-start
        doc=dict(schema="ace_inference_v1",status="completed",evidence_kind="real_model",arm=arm,
              mode="resume" if resume else "collect",start=start,stop=end,selected_rows=size,
              source_rows=2*n if resume else (8 if tag=="probe" else 2000),
              input_sha256=pins[key],adapter_sha256=hashes[arm],predictions_sha256=pins[path],
              worker_sha256=source["experiments/recovery_ace/infer.py"],do_sample=False,training=False,gold_opened=False,
              totals=dict(rows=size,continuation_calls=3*size,input_tokens=10*size,generated_tokens=5*size,
                          total_tokens=15*size,invalid_calls=size))
        if resume:doc["cohort_sha256"]=pins[a.DATA+"/selected_prompts.json"]
        store(a.evidence(tag),doc)
    clocks={}
    for owner,labels,x in ((a.FIRST_PID,a.ORIGINAL_TAGS,100.),(a.SECOND_PID,a.REMAINING_TAGS,4300.)):
        for tag in labels:
            if tag in jobs:
                clocks[tag]=(owner,x,x+jobs[tag])
                x+=jobs[tag]
    for tag,duration in jobs.items():
        owner,start,stop=clocks[tag]
        card=a.REMAINING_TAGS.index(tag)%4 if tag in a.REMAINING_TAGS else 0
        store(f"results/agent_feedback/jobs/{a.RUN}_{tag}.json",
              dict(name=a.RUN+"_"+tag,status="completed",returncode=0,binding=pins[a.DATA+"/runtime.json"],
                   output_sha256=pins[a.evidence(tag)],gpu_seconds=duration,finished_at=stop,started_at=start,supervisor_pid=owner,gpus=[card]))
    arms={}
    for arm in a.ARMS:
        arms[arm]={}
        for state in (a.N,a.D):
            yes=state==a.D and (arm[0]==direction or (direction=="split" and arm[0]=="C" and arm.endswith("3")))
            v=dict(rows=n,correct=n if yes else 0,finished=n,continuation_calls=n*3,invalid_calls=n,
                   input_tokens=n*10,generated_tokens=n*5,total_tokens=n*15)
            if state==a.D and not zero:
                v.update(executable_D=n,correct_reuse=v["correct"])
            arms[arm][state]=v
    cs={}
    for key in a.PAIRS:
        left,right=key.split("-")
        pair={}
        for state in (a.D,a.N):
            seeds={}
            for seed in a.SEEDS:
                x=arms[f"{left}_{seed}"][state]["correct"]-arms[f"{right}_{seed}"][state]["correct"]
                seeds[str(seed)]={"wins":max(0,x),"losses":max(0,-x),"ties":n-abs(x),"delta_pp":100*x/n}
            avg=sum(x["delta_pp"] for x in seeds.values())/2
            pair[state]={"seeds":seeds,"delta_pp":avg,"ci95_pp":[avg,avg]}
        gap=pair[a.D]["delta_pp"]-pair[a.N]["delta_pp"]
        pair[a.INTER]={"delta_pp":gap,"ci95_pp":[gap,gap]}
        cs[key]=pair
    seconds=sum(jobs.values())
    budget=dict(round_hours=seconds/3600,project_hours=a.HISTORY_HOURS+seconds/3600,active_workers=0,remaining_seconds=64800-seconds)
    frozen={"C":"C_over_E_on_D","E":"E_over_C_on_D"}.get(direction,"inconclusive_not_equivalence")
    final=dict(status="complete",primary="C-E.divergent",unit="question",resamples=5000,seed=20261212,all_six_replayed=True,
          conditional_on="these checkpoints and eligible I failures",questions=n,continuations=12*n,excluded_by_ordered_cap=accepted-n,
          decision=frozen,arms=arms,contrasts=cs,budget=budget,counts={"free_run_answer_correct":2000-accepted,"accepted":accepted},
          source_hashes={k:pins[k] for k in required})
    store(a.FINAL,final)
    pins[a.RESUME_SCRIPT]=fake("synthetic-script")
    pins[a.ORIGINAL_LOG]=fake("synthetic-log")
    store(a.ORIGINAL_LAUNCH,dict(pid=a.FIRST_PID,start_ticks=a.TICKS[0],launched_at=1.,runtime_sha256=pins[a.DATA+"/runtime.json"]))
    keys=a.source_files(a.ORIGINAL_TAGS)-{a.DATA+"/outcomes.private.jsonl"}
    keys.update({a.ORIGINAL_LAUNCH,a.ORIGINAL_LOG,a.BUNDLE,a.RESUME_SCRIPT})
    keys.update(a.DATA+"/outputs/"+t+".jsonl" for t in a.ORIGINAL_TAGS if t not in ("E_20261003","E_20261004"))
    old_seconds=sum(jobs[t] for t in a.ORIGINAL_TAGS)
    store(a.RESUME_PRIOR,dict(schema="ace_idle_transition_review_v1",old_pid=a.FIRST_PID,
          old_launch_sha256=pins[a.ORIGINAL_LAUNCH],old_tags=list(a.ORIGINAL_TAGS),new_tags=list(a.REMAINING_TAGS),
          prior_resume_rows_replayed=a.PREVIOUS_ROWS,prior_scores_inspected=False,created_at=4100.,
          budget=dict(active_workers=0,round_hours=old_seconds/3600,project_hours=a.HISTORY_HOURS+old_seconds/3600,
                      remaining_seconds=64800-old_seconds),prior_files_sha256={k:pins[k] for k in keys}))
    store(a.RESUME_LAUNCH,dict(pid=a.SECOND_PID,original_pid=a.FIRST_PID,start_ticks=a.TICKS[1],launched_at=4200.,
          binding=pins[a.DATA+"/runtime.json"],prior_sha256=pins[a.RESUME_PRIOR],script_sha256=pins[a.RESUME_SCRIPT],
          original_launch_sha256=pins[a.ORIGINAL_LAUNCH],remaining_tags=list(a.REMAINING_TAGS)))
    store(a.RESUME_DONE,dict(status="completed",supervisor_pid=a.SECOND_PID,new_tags=list(a.REMAINING_TAGS),
          launch_sha256=pins[a.RESUME_LAUNCH],prior_sha256=pins[a.RESUME_PRIOR],final_sha256=pins[a.FINAL],at=4600.))
    a.RESUME_PINS.update({k:pins[k] for k in (a.ORIGINAL_LAUNCH,a.RESUME_SCRIPT,a.RESUME_LAUNCH,a.RESUME_PRIOR)})
    chain=dict(original_pid=a.FIRST_PID,resumed_pid=a.SECOND_PID,old_tags=list(a.ORIGINAL_TAGS),new_tags=list(a.REMAINING_TAGS),
               prechecked_files=34,original_launch=1.,registration=4100.,resume_launch=4200.,completed_at=4600.,
               original_first_start=100.,original_last_finish=100.+old_seconds,resumed_first_start=4300.,
               resumed_last_finish=4300.+(seconds-old_seconds),old_gpu_seconds=old_seconds,resumed_gpu_seconds=seconds-old_seconds)
    review=dict(schema="ace_independent_recount_resume_01_v1",supervision_chain=chain,status="verified",version=a.VERSION,
              question_pool=2000,primary="C-E.divergent",bootstrap_seed=20261212,bootstrap_draws=5000,
              reviewer_script_sha256=a.REVIEWER,controller_replay_attestation=True,
              independent_executor_replay=False,retokenized=False,model_calls=0,uses_historical_budget_anchor=True,
              independent_score_rule="KQA Pro whether_equal reimplementation, null submission always wrong",
              eligible_pairs=accepted,selected_pairs=n,retained_continuations=12*n,decision=frozen,
              arm_totals=arms,contrasts=cs,budget=budget,verified_sha256=pins,jobs=len(jobs),
              gpu_seconds=seconds,costs_by_job_seconds=jobs)
    (folder/"review.json").write_bytes(raw(review))
    return root,folder/"review.json",folder/"export"

class Synthetic(unittest.TestCase):
    def setUp(self):
        holder=tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder=Path(holder.name)
        pin=patch.dict(a.PINS)
        pin.start()
        self.addCleanup(pin.stop)
        for patcher in [patch.dict(a.RESUME_PINS),patch.object(a,"FIXED_TIMES",(1.,4100.,4200.)),
                        patch.object(a,"FIXED_OLD_HOURS",3705./3600),patch.object(a,"REVIEWER",fake("test-auditor"))]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def start(self,**kwargs):
        self.root,self.review,self.out=fixture(self.folder,**kwargs)
        self.f=self.root/a.FINAL
        self.r=json.loads(self.review.read_bytes())
        self.d=json.loads(self.f.read_bytes())

    def run_build(self):
        a.publish(self.root,self.review,self.out)

    def corrupt(self):
        # Simulate *both* the verification summary and the final table carrying an impossible claim.
        self.f.write_bytes(raw(self.d))
        done=json.loads((self.root/a.RESUME_DONE).read_bytes())
        done.update(final_sha256=self.r["verified_sha256"][a.FINAL])
        (self.root/a.RESUME_DONE).write_bytes(raw(done))
        self.r["verified_sha256"][a.RESUME_DONE]=a.digest(raw(done))
        self.r.update(decision=self.d["decision"],arm_totals=self.d["arms"],contrasts=self.d["contrasts"],
                      budget=self.d["budget"])
        self.r["verified_sha256"][a.FINAL]=a.digest(raw(self.d))
        self.review.write_bytes(raw(self.r))
        with self.assertRaises((ValueError,KeyError)): self.run_build()
        self.assertFalse(self.out.exists())

    def test_export_without_any_row_level_file(self):
        self.start()
        self.run_build()
        self.assertEqual({p.name for p in self.out.iterdir()},{"chapter4_ace.tex","preview.tex","REPORT.md","summary.json"})
        s=json.loads((self.out/"summary.json").read_bytes())
        self.assertEqual(s["decision"],"C_over_E_on_D")
        self.assertNotIn("verified_sha256",s)
        self.assertNotIn("source_hashes",s)
        tex=(self.out/"chapter4_ace.tex").read_text()
        self.assertEqual(tex.count(r"\begin{table}"),6)
        self.assertIn("支持真实分歧组",tex)
        self.assertIn("1,120",tex)
        self.assertEqual(s["schema"],"ace_chapter_tables_resume_01_v1")
        self.assertNotIn(str(a.SECOND_PID),tex)
        self.assertEqual(s["gpu_allocation_seconds"]["supervision"]["after_restart"]["jobs"],8)
        with self.assertRaises(ValueError): self.run_build()

    def test_e_wins(self):
        self.start(direction="E")
        self.run_build()
        self.assertIn("支持重复动作组",(self.out/"REPORT.md").read_text())

    def test_nonpositive_or_disagreeing_seeds(self):
        self.start(direction="split")
        self.run_build()
        self.assertIn("不能据此判定两组等效",(self.out/"REPORT.md").read_text())

    def test_no_accepted_divergence(self):
        self.start(direction="tie",zero=True)
        self.run_build()
        self.assertIn("该指标无法估计",(self.out/"REPORT.md").read_text())

    def test_one_fragment_per_arm_not_the_frozen_queue(self):
        self.start(n=1)
        with self.assertRaises(ValueError): self.run_build()

    def test_cap_and_odd_partitions(self):
        self.start(n=300,accepted=321)
        with self.assertRaises(ValueError): self.run_build()
        self.assertEqual(a.plan(7)["E_20261003_part1"][1:],(6,14))

    def test_partial_despite_eligibility(self):
        self.start(n=7,accepted=8)
        self.corrupt()

    def test_not_independently_verified(self):
        self.start()
        for k,v in {"status":"pending","reviewer_script_sha256":fake("not-approved"),"bootstrap_draws":200,
                    "primary":"E-A.clean","eligible_pairs":7,"question_pool":1999,"retained_continuations":1}.items():
            self.review.write_bytes(raw({**self.r,k:v}))
            with self.assertRaises(ValueError): self.run_build()

    def test_digest_detects_mutated_final(self):
        self.start()
        self.f.write_bytes(self.f.read_bytes()+b" ")
        with self.assertRaises(ValueError): self.run_build()

    def test_duplicate_json_keys_and_nonfinite(self):
        for s in [b'{"x":0,"x":1}',b'{"x":NaN}',b'{"x":Infinity}',b'{"x":1e999}']:
            with self.assertRaises(ValueError):a.decode(s)

    def test_nonestimable(self):
        self.start()
        self.d["status"]="nonestimable"
        self.corrupt()

    def test_unknown_directories_refused(self):
        self.start()
        with self.assertRaises(ValueError): a.publish(self.root,self.review,self.root/"export")
        with self.assertRaises(ValueError): a.Inputs(self.root,self.review).meta(a.GOLD)

    def test_changed_seal(self):
        self.start()
        p=self.root/a.PROTOCOL
        p.write_bytes(p.read_bytes()+b" ")
        with self.assertRaises(ValueError): self.run_build()

    def test_alias(self):
        self.start()
        p=self.root/a.TRAIN
        target=self.folder/"renamed"
        p.rename(target)
        p.symlink_to(target)
        with self.assertRaises(ValueError): self.run_build()

    def test_crosscheck_wrong_correct_count(self):
        self.start()
        self.d["arms"][a.ARMS[0]][a.D]["correct"]=3
        self.corrupt()

    def test_boolean_count(self):
        self.start()
        self.d["arms"][a.ARMS[3]][a.D]["rows"]=True
        self.corrupt()

    def test_wrong_completion(self):
        self.start()
        self.d["arms"][a.ARMS[2]][a.D]["finished"]=1
        self.corrupt()

    def test_wrong_executable_denominator(self):
        self.start()
        self.d["arms"][a.ARMS[0]][a.D]["executable_D"]-=1
        self.corrupt()

    def test_wrong_state_totals(self):
        self.start()
        self.d["arms"][a.ARMS[1]][a.N]["input_tokens"]+=1
        self.d["arms"][a.ARMS[1]][a.N]["total_tokens"]+=1
        self.corrupt()

    def test_wrong_delta(self):
        self.start()
        self.d["contrasts"]["C-E"][a.INTER]["delta_pp"]+=1.
        self.corrupt()

    def test_wrong_ci(self):
        self.start()
        self.d["contrasts"]["C-E"][a.D]["ci95_pp"]=[1.,-2.]
        self.corrupt()

    def test_count_input(self):
        self.start()
        self.d["counts"]["accepted"]-=1
        self.corrupt()

    def test_wrong_outcome(self):
        self.start()
        self.d["decision"]="E_over_C_on_D"
        self.corrupt()

    def test_wins_wrong(self):
        self.start()
        self.d["contrasts"]["C-A"][a.D]["seeds"]["20261004"]["wins"]+=1
        self.corrupt()

    def test_missing_ref(self):
        self.start()
        self.d["source_hashes"].popitem()
        self.corrupt()

    def test_missing_job(self):
        self.start()
        self.r["costs_by_job_seconds"].popitem()
        self.corrupt()

    def test_wrong_budget(self):
        self.start()
        self.d["budget"]["project_hours"]+=1
        self.corrupt()

    def test_misallocated_cost_same_total(self):
        self.start()
        self.r["costs_by_job_seconds"]["probe"]+=10
        self.r["costs_by_job_seconds"]["E_20261003"]-=10
        self.corrupt()

    def test_missing_aggregate_proof(self):
        self.start()
        (self.root/a.evidence("A_20261003_part0")).unlink()
        with self.assertRaises(OSError): self.run_build()
        self.assertFalse(self.out.exists())

    def test_original_review_rejected(self):
        self.start()
        self.r["schema"]="ace_independent_recount_v1"
        self.review.write_bytes(raw(self.r))
        with self.assertRaises(ValueError): self.run_build()

    def test_wrong_controller_and_chronology(self):
        self.start()
        pristine=copy.deepcopy(self.r)
        for key,invalid in {"original_pid":a.SECOND_PID,"resumed_pid":a.FIRST_PID,"registration":111.,
                            "prechecked_files":33,"original_first_start":90.,"resumed_first_start":90.,
                            "old_gpu_seconds":3704.,"resumed_gpu_seconds":121.,"old_tags":list(a.REMAINING_TAGS),
                            "new_tags":list(a.ORIGINAL_TAGS),"completed_at":0}.items():
            self.r=copy.deepcopy(pristine)
            self.r["supervision_chain"][key]=invalid
            self.review.write_bytes(raw(self.r))
            with self.assertRaises(ValueError): self.run_build()

    def test_resealed_manifests_cannot_rewrite_first_jobs(self):
        self.start()
        name="results/agent_feedback/jobs/"+a.RUN+"_probe.json"
        job=json.loads((self.root/name).read_bytes())
        job["extra"]="different first job"
        (self.root/name).write_bytes(raw(job))
        self.d["source_hashes"][name]=self.r["verified_sha256"][name]=a.digest(raw(job))
        self.corrupt()

    def test_resumed_job_with_wrong_pid(self):
        self.start()
        name="results/agent_feedback/jobs/"+a.RUN+"_E_20261003_part0.json"
        job=json.loads((self.root/name).read_bytes())
        job["supervisor_pid"]=a.FIRST_PID
        (self.root/name).write_bytes(raw(job))
        self.d["source_hashes"][name]=self.r["verified_sha256"][name]=a.digest(raw(job))
        self.corrupt()

    def test_incorrect_final_binding(self):
        self.start()
        proof=json.loads((self.root/a.RESUME_DONE).read_bytes())
        proof["final_sha256"]=fake("old final")
        (self.root/a.RESUME_DONE).write_bytes(raw(proof))
        self.r["verified_sha256"][a.RESUME_DONE]=a.digest(raw(proof))
        self.review.write_bytes(raw(self.r))
        with self.assertRaises(ValueError): self.run_build()

    def test_stale_log_or_script_hash(self):
        self.start()
        for key in (a.ORIGINAL_LOG,a.RESUME_SCRIPT):
            pins=dict(self.r["verified_sha256"])
            pins[key]=fake("altered "+key)
            self.review.write_bytes(raw({**self.r,"verified_sha256":pins}))
            with self.assertRaises(ValueError): self.run_build()

    def test_chain_does_not_open_logs_or_script(self):
        self.start()
        source=a.Inputs(self.root,self.review)
        for path in (a.ORIGINAL_LOG,a.RESUME_SCRIPT,a.QUESTIONS,a.GOLD):
            with self.assertRaises(ValueError): source.meta(path)

    def test_second_wave_assignment(self):
        self.start()
        name="results/agent_feedback/jobs/"+a.RUN+"_E_20261004_part1.json"
        job=json.loads((self.root/name).read_bytes())
        job["gpus"]=[1]
        (self.root/name).write_bytes(raw(job))
        self.d["source_hashes"][name]=self.r["verified_sha256"][name]=a.digest(raw(job))
        self.corrupt()

    def test_wrong_odd_count_same_first_phase_volume(self):
        self.start(n=281)
        with self.assertRaises(ValueError): self.run_build()

    def test_wrong_registration_order(self):
        self.start()
        self.r["supervision_chain"]["old_tags"].reverse()
        self.review.write_bytes(raw(self.r))
        with self.assertRaises(ValueError): self.run_build()

    def test_original_reviewer_sha_fails(self):
        self.start()
        self.r["reviewer_script_sha256"]="5e02dae21620477333dd53de65e7af7f5be53782ddad97cd4e58e36bda2490cb"
        self.review.write_bytes(raw(self.r))
        with self.assertRaises(ValueError): self.run_build()

    def test_real_constants_reject_fixture(self):
        orig=copy.deepcopy(a.PINS)
        self.start()
        with patch.dict(a.PINS,orig):
            with self.assertRaises(ValueError): self.run_build()

if __name__=="__main__":
    unittest.main()
