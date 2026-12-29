"""Purely synthetic positive + rejection fixtures. No real repository access.

Temporary trees are isolated under this directory. Only tests patch source
pins in memory. Their contents cannot be verified by the production CLI.
"""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import postflight_resumed as pf

HERE=Path(__file__).resolve().parent
SYSTEM="Fixture instructions only"
FAKE="synthetic-data-not-a-model"


def trace(q,arm,pred,state=None):
    prompt=[dict(role="system",content=SYSTEM),dict(role="user",content=q["question"])]
    events=[]
    def emit(tool,args,obs):
        events.append({"tool":tool,"arguments":args,"observation":obs})
        prompt.extend([dict(role="assistant",content="<tool_call>"+json.dumps(
            {"name":tool,"arguments":args})+"</tool_call>"),
            dict(role="tool",content=json.dumps(obs,separators=(",",":")))])
    def step(fn,words,deps):
        emit("step",dict(function=fn,inputs=words,dependencies=deps),dict(ok=True,handle=len(events)))
    step("Find",["item"],[])
    if state is None or state["condition"]==pf.DIRTY:
        step("Find",["other"],[])
    result=len(events)
    step("Count",[],[0])
    emit("finish",{"answer_handle":result},dict(ok=True,done=True,answer=pred))
    n=len(events)
    row=dict(id=q["id"],arm=arm,evidence_kind="real_model",calls=n,messages=prompt,events=events,
             prediction=pred,stop_reason="finished",invalid_calls=0,input_tokens=200,
             generated_tokens=10,total_tokens=210)
    if state is None:
        row["selected_handle"]=result
    else:
        row.update(continuation_calls=n-state["prefix_calls"],prefix_calls=state["prefix_calls"],
                   remaining_calls=state["remaining_calls"],condition=state["condition"],
                   initial_state_sha256=state["state_sha256"])
    return row


def fixture(root):
    digest={}
    def put(rel,x,lines=False):
        path=root/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        raw=("".join(json.dumps(row)+"\n" for row in x) if lines else json.dumps(x)).encode()
        path.write_bytes(raw)
        digest[rel]=pf.h(raw)
        return digest[rel]
    def pin(rel,x,lines=False):
        pf.PINS[rel]=put(rel,x,lines)
    def gpu_for(tag):
        return pf.REMAINING_TAGS.index(tag)%4 if tag in pf.REMAINING_TAGS else 0
    n=pf.N
    probe=[dict(id=f"train:{i+100}",question=f"fixture {i+100}") for i in range(8)]
    qs=[dict(id=f"train:{i}",question=f"fixture {i}") for i in range(n)]
    ids=[x["id"] for x in qs]
    program=[dict(function="Find",inputs=["item"],dependencies=[]),
             dict(function="Count",inputs=[],dependencies=[0])]
    pin(pf.QUESTIONS,qs,True)
    pin(pf.PROBE,probe,True)
    pin(pf.GOLD,[dict(**q,program=program,answer="1") for q in qs],True)
    pin(pf.E_DATA,FAKE)
    pin(pf.PROTOCOL,dict(version=pf.VERSION,arms=list(pf.ARMS),candidate_size=n,seed=pf.RNG,
                         E_sha256=digest[pf.E_DATA]))
    pin(pf.POOL,dict(version=pf.VERSION,protocol_sha256=digest[pf.PROTOCOL],sample_size=n,
                     questions_sha256=digest[pf.QUESTIONS],gold_sha256=digest[pf.GOLD],historical_overlap=0,
                     subset_scoring_permitted=False,id_sequence_sha256=pf.h(json.dumps(list(range(n))).encode())))
    base={pf.BASE+"/fixture"+str(i):pf.h(bytes([i])) for i in range(9)}
    pin(pf.TRAIN,dict(arm="E",status="ready",seeds=list(pf.SEEDS),tokenizer={"files_sha256":{}},
                      E=dict(sha256=digest[pf.E_DATA],records=5772,input_tokens=9674986,supervised_tokens=788534),
                      training_model_pins_sha256=base))
    sources={k:digest[k] for k in (pf.TRAIN,pf.PROTOCOL,pf.POOL)}
    sources["external/kqa_pro_baselines/evaluate.py"]=pf.OFFICIAL
    for k in (pf.KB,"experiments/agent_feedback/train_sft.py","experiments/recovery_ace/infer.py",
              "experiments/recovery_ace/training.py"):
        sources[k]=pf.h(k.encode())
    base[pf.KB]=sources[pf.KB]
    anchor=dict(project_hours=pf.PREVIOUS,round_hours=0.,active_workers=0,remaining_seconds=64800)
    pin(pf.BUNDLE,dict(version=pf.VERSION,inputs_sha256=sources,prior_jobs={i:0 for i in range(104)},
                       local_budget_snapshot=anchor))
    put(pf.BIND,dict(at=1.,runtime=dict(python_executable=pf.PYTHON,user="yxsong",python_hash_seed="20261003",
                                      versions=pf.VERSIONS),dev_sha256=digest[pf.PROBE],ledger=anchor,bundle=digest[pf.BUNDLE]))
    put(pf.DATA+"/launch.json",dict(pid=pf.FIRST_PID,launched_at=2.,start_ticks=pf.TICKS[0],command=[*pf.PREFIX,pf.MODULE+"controller","run"],
                                     runtime_sha256=digest[pf.BIND]))
    irows=[trace(q,"I","0") for q in qs]
    ledger,states,prompts=[],[],{}
    for q,s in zip(qs,irows):
        ident=q["id"]
        prompts[ident]={}
        checks=[]
        for k,cond in enumerate(pf.CONDITIONS,1):
            key=pf.h((ident+cond).encode())
            states.append(dict(id=ident,condition=cond,prefix_calls=k,remaining_calls=22,remaining_generated_tokens=2048,
                               state_sha256=key,events=s["events"][:k],messages=s["messages"][:2+2*k]))
            prompts[ident][cond]=key
            checks.append(dict(condition=cond,within_budgets=True,id=ident,initial_prompt_ids_sha256=key,
                            initial_prompt_tokens=100,max_reference_prompt_tokens=150,
                            max_reference_turn_tokens=10,reference_generated_tokens=20))
        ledger.append(dict(id=ident,eligible=True,reason="accepted",token_checks=checks,
                      construction=dict(id=ident,status="accepted",free_run_failed=True,shared_prefix_calls=1,
                        divergence_call_index=1,divergence_executable=True,divergence_tool="step",source_rollout_calls=4,
                        clean_calls=3,recovery_calls=4,supervised_reference_calls=2)))
    put(pf.STATES,states,True)
    put(pf.LEDGER,ledger,True)
    put(pf.BLIND,dict(initial_prompt_ids_sha256=prompts))
    counts={"accepted":n}
    put(pf.COHORT,dict(schema="same_state_cohort_v1",source_questions=n,eligible_ids=ids,eligible_pairs=n,
             replay_accepted_pairs=n,selected_ids=ids,selected_pairs=n,selection_cap=pf.MAX_N,
             excess_pairs=0,counts=counts,AC_predictions_used=False,all_source_questions_accounted_for=True,
             state_replay_passed=True,token_budget_passed=True,evaluation_possible=True,initial_prompt_ids_sha256=prompts))
    tags=[f"E_{s}" for s in pf.SEEDS]
    weights=dict(pf.STATIC)
    for tag in tags:
        directory=pf.DATA+"/"+tag
        seed=int(tag[2:])
        sub=directory+"/model/"
        files={}
        files["model/adapter_model.safetensors"]=weights[tag]=put(sub+"adapter_model.safetensors",FAKE+tag)
        files["model/adapter_config.json"]=put(sub+"adapter_config.json",FAKE)
        files["input_manifest.json"]=put(directory+"/input_manifest.json",dict(examples=5772,input_tokens=9674986,
            supervised_tokens=788534,max_length=3456,token_cache_sha256=digest[pf.E_DATA],config=dict(
                adapter=pf.model_dir("I"),data=pf.E_DATA,model=pf.BASE,output=directory,seed=seed,epochs=1.,
                pretokenized=True,batch_size=2,accumulation=8,learning_rate=.0001,program=False,
                continuation_manifest=pf.TRAIN,max_length=8192,max_steps=-1,limit=0,tokenize_only=False),
            continuation=dict(arm="E",manifest_sha256=digest[pf.TRAIN],artifact_sha256=digest[pf.E_DATA],
                expected_supervised_tokens=788534,adapter_weights_sha256=weights['I'],adapter_config_sha256=pf.CONFIG,
                tokenizer_files_sha256={}),versions={k:pf.VERSIONS[k] for k in ("torch","transformers","peft","accelerate","trl")}))
        files["run_result.json"]=put(directory+"/run_result.json",dict(status="completed",gpu_count=1,seed=seed,
             data_sha256=digest[pf.E_DATA],cuda_visible_devices="0",microbatches=2886,actual_supervised_tokens=788534,
             actual_input_tokens=9674986,script_sha256=sources["experiments/agent_feedback/train_sft.py"],
             metrics=dict(epoch=1,train_loss=.1),seconds=1.))
        put(pf.evidence(tag),dict(arm="E",seed=seed,status="completed",manifest_sha256=digest[pf.TRAIN],
                               entry_sha256=sources["experiments/recovery_ace/training.py"],files_sha256=files))
    plan=pf.layout(n)
    private=[{"id":q["id"],"correct":{a:{} for a in pf.ARMS}} for q in qs]
    values={}
    for tag,(arm,source,a,b) in plan.items():
        resume=source==pf.STATES
        md={}
        if resume:
            md=dict(cohort_sha256=digest[pf.BLIND],initial_prompt_inventory_sha256=pf.h(
                json.dumps(prompts,sort_keys=True,separators=(",",":")).encode()))
            records=[]
            for i in range(a,b):
                state=states[i]
                right=int((i+pf.ARMS.index(arm))%3==1)
                row=trace(qs[i//2],arm,str(right),state)
                records.append(row)
                state_id=(state["id"],arm,state["condition"])
                values[state_id]=(str(right),{k:row[k] for k in pf.COSTS},True if i%2 else None)
                private[i//2]["correct"][arm][state["condition"]]=right
        else:
            records=[trace(q,"I","0") for q in probe] if source==pf.PROBE else irows[a:b]
        put(pf.prediction(tag),records,True)
        folder=pf.model_dir(arm)
        assets={**base,folder+"/adapter_config.json":pf.CONFIG,folder+"/adapter_model.safetensors":weights[arm]}
        if arm.startswith("E_"):
            assets[pf.evidence(arm)]=digest[pf.evidence(arm)]
        keys=("calls",*pf.COSTS) if resume else ("calls",*pf.COSTS[1:])
        totals={k:sum(r[k] for r in records) for k in keys}
        put(pf.evidence(tag),dict(arm=arm,start=a,stop=b,schema="ace_inference_v1",status="completed",
          selected_rows=b-a,source_rows=2*n if resume else 8 if source==pf.PROBE else n,
          mode="resume" if resume else "collect",evidence_kind="real_model",versions=pf.VERSIONS,
          input_sha256=digest[source],adapter_sha256=weights[arm],gpu=gpu_for(tag),batch_size=1 if resume else 8,
          max_context=8192,max_generated=2048,max_calls=24,per_turn=192,seed=20261003,do_sample=False,
          training=False,gold_opened=False,worker_sha256=sources["experiments/recovery_ace/infer.py"],
          assets_sha256=assets,seconds=1.,predictions_sha256=digest[pf.prediction(tag)],
          totals=dict(rows=b-a,**totals),**md))
    put(pf.PRIVATE,private,True)
    ordered=["probe",*tags,*list(plan)[1:]]
    refs={k:digest[k] for k in [pf.BIND,pf.LEDGER,pf.COHORT,pf.BLIND,pf.STATES,pf.PRIVATE]}
    m=pf.Mirror(root)
    m.pins=digest
    for i,tag in enumerate(ordered):
        ticks=float(4*i+4)
        refs[pf.evidence(tag)]=digest[pf.evidence(tag)]
        refs[pf.job_file(tag)]=put(pf.job_file(tag),dict(name=pf.RUN+"_"+tag,gpus=[gpu_for(tag)],user="yxsong",
             status="completed",returncode=0,child_pid=100+i,supervisor_pid=pf.FIRST_PID if tag in pf.ORIGINAL_TAGS else pf.SECOND_PID,started_at=ticks,heartbeat_at=ticks+2,
             finished_at=ticks+2,gpu_seconds=2.,command=pf.command(tag,plan.get(tag),m,weights),
             output_sha256=digest[pf.evidence(tag)],binding=digest[pf.BIND]))
    totals,contrasts,status=pf.recount(dict.fromkeys(ids,"1"),ids,values,private)
    seconds=2.*len(ordered)
    put(pf.ORIGINAL_LOG,"synthetic retained log")
    put(pf.RESUME_SCRIPT,"synthetic registration only")
    frozen={pf.ORIGINAL_LAUNCH,pf.BIND,pf.ORIGINAL_LOG,pf.BUNDLE,pf.COHORT,pf.BLIND,pf.STATES,pf.LEDGER,pf.RESUME_SCRIPT}
    for tag in pf.ORIGINAL_TAGS:
        frozen.update((pf.job_file(tag),pf.evidence(tag)))
        if tag not in tags:
            frozen.add(pf.prediction(tag))
    assert len(frozen)==34
    put(pf.RESUME_PRIOR,dict(schema="ace_idle_transition_review_v1",created_at=39.,old_pid=pf.FIRST_PID,
                              old_launch_sha256=digest[pf.ORIGINAL_LAUNCH],
                              prior_files_sha256={path:digest[path] for path in sorted(frozen)},
                              old_tags=list(pf.ORIGINAL_TAGS),new_tags=list(pf.REMAINING_TAGS),
                              prior_resume_rows_replayed=4*n,prior_scores_inspected=False,
                              budget=dict(project_hours=pf.PREVIOUS+18/3600,round_hours=18/3600,
                                          remaining_seconds=64800-18,active_workers=0)))
    put(pf.RESUME_LAUNCH,dict(pid=pf.SECOND_PID,start_ticks=pf.TICKS[1],
                             command=[pf.PYTHON,"-B","-u",pf.RESUME_SCRIPT,"run"],
                             launched_at=39.5,prior_sha256=digest[pf.RESUME_PRIOR],
                             script_sha256=digest[pf.RESUME_SCRIPT],binding=digest[pf.BIND],
                             original_pid=pf.FIRST_PID,original_launch_sha256=digest[pf.ORIGINAL_LAUNCH],
                             remaining_tags=list(pf.REMAINING_TAGS)))
    pf.RESUME_DIGESTS.update({k:digest[k] for k in [pf.ORIGINAL_LAUNCH,pf.RESUME_SCRIPT,pf.RESUME_PRIOR,pf.RESUME_LAUNCH]})
    put(pf.FINAL,dict(status="complete",all_six_replayed=True,primary="C-E.divergent",resamples=pf.SAMPLES,seed=pf.RNG,
                      unit="question",questions=n,continuations=n*12,source_hashes=refs,counts=counts,
                      budget=dict(project_hours=pf.PREVIOUS+seconds/3600,round_hours=seconds/3600,
                                  active_workers=0,remaining_seconds=64800-seconds),
                      arms=totals,contrasts=contrasts,decision=status,excluded_by_ordered_cap=0))


    put(pf.RESUME_COMPLETE,dict(status="completed",supervisor_pid=pf.SECOND_PID,
                     launch_sha256=digest[pf.RESUME_LAUNCH],prior_sha256=digest[pf.RESUME_PRIOR],
                     final_sha256=digest[pf.FINAL],at=71.,new_tags=list(pf.REMAINING_TAGS)))


class MirrorTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        for change in (patch.dict(pf.PINS,{}),patch.object(pf,"N",4),
                       patch.object(pf,"RESUME_DIGESTS",{}),patch.object(pf,"SECOND_PID",1777),
                       patch.object(pf,"FIRST_PID",42),patch.object(pf,"FIXED_PAIRS",4),
                       patch.object(pf,"FIXED_TIMES",(2.,39.,39.5)),patch.object(pf,"TICKS",("101","202")),
                       patch.object(pf,"FIXED_OLD_HOURS",18/3600),patch.object(pf,"SAMPLES",50),
                       patch.object(pf,"SYSTEM",pf.h(SYSTEM.encode())),
                       patch.object(pf,"CONFIG",pf.h(json.dumps(FAKE).encode()))):
            change.start()
            self.addCleanup(change.stop)
        fixture(self.root)

    def mutate(self,key,fn,lines=False):
        path=self.root/key
        if lines:
            data=list(map(json.loads,path.read_text().splitlines()))
            fn(data)
            path.write_text("".join(json.dumps(x)+"\n" for x in data))
        else:
            data=json.loads(path.read_text())
            fn(data)
            path.write_text(json.dumps(data))
        digest=pf.h(path.read_bytes())
        if key==pf.FINAL:
            # Reseal the final completion pointer in adversarial tests so a
            # changed inner value must be detected by its own independent check.
            self.mutate(pf.RESUME_COMPLETE,lambda x:x.update(final_sha256=digest))
        return digest

    def reject_before_refs(self):
        real=pf.Mirror.read
        def guarded(self,key,*args,**kwargs):
            if key==pf.GOLD:
                raise AssertionError("early answer read")
            return real(self,key,*args,**kwargs)
        with patch.object(pf.Mirror,"read",guarded),self.assertRaises((pf.Invalid,FileNotFoundError)):
            pf.verify(self.root)

    def replace_bound(self,key,fn,lines=False):
        digest=self.mutate(key,fn,lines)
        self.mutate(pf.FINAL,lambda r:r["source_hashes"].update({key:digest}))

    def reseal_output(self,tag,fn):
        d=self.mutate(pf.prediction(tag),fn,True)
        a=self.mutate(pf.evidence(tag),lambda r:r.update(predictions_sha256=d))
        b=self.mutate(pf.job_file(tag),lambda r:r.update(output_sha256=a))
        self.mutate(pf.FINAL,lambda r:r["source_hashes"].update({pf.evidence(tag):a,pf.job_file(tag):b}))

    def test_synthetic_full_snapshot(self):
        result=pf.verify(self.root)
        self.assertEqual(result["status"],"verified")
        self.assertEqual(result["supervision_chain"]["old_gpu_seconds"],18.)
        self.assertEqual(result["supervision_chain"]["resumed_gpu_seconds"],16.)
        self.assertEqual(result["gpu_seconds"],34.)

    def test_forbid_unknown_controller_even_when_resealed(self):
        self.replace_bound(pf.job_file("E_20261003_part1"),lambda j:j.update(supervisor_pid=999))
        self.reject_before_refs()

    def test_forbid_reassigning_resumed_job_to_first_controller(self):
        self.replace_bound(pf.job_file("E_20261004_part0"),lambda j:j.update(supervisor_pid=pf.FIRST_PID))
        self.reject_before_refs()

    def test_forbid_reassigning_completed_job_to_second_controller(self):
        self.replace_bound(pf.job_file("C_20261003_part0"),lambda j:j.update(supervisor_pid=pf.SECOND_PID))
        self.reject_before_refs()

    def test_forbid_resealing_old_job_under_correct_pid(self):
        self.replace_bound(pf.job_file("collector_1"),lambda j:j.update(child_pid=1877))
        self.reject_before_refs()

    def test_reject_missing_prior_record(self):
        (self.root/pf.RESUME_PRIOR).unlink()
        self.reject_before_refs()

    def test_corrupt_resume_script(self):
        (self.root/pf.RESUME_SCRIPT).write_text("altered")
        self.reject_before_refs()

    def test_corrupt_resume_launch(self):
        self.mutate(pf.RESUME_LAUNCH,lambda j:j.update(pid=42))
        self.reject_before_refs()

    def test_reject_early_resumed_work(self):
        self.replace_bound(pf.job_file("E_20261003_part0"),
                           lambda j:j.update(started_at=38.1,finished_at=40.1,heartbeat_at=40.1))
        self.reject_before_refs()

    def test_must_preserve_original_launch(self):
        self.mutate(pf.ORIGINAL_LAUNCH,lambda j:j.update(launched_at=1.9))
        self.reject_before_refs()


    def test_cannot_ignore_completion_record(self):
        (self.root/pf.RESUME_COMPLETE).unlink()
        self.reject_before_refs()

    def test_missing_old_log(self):
        (self.root/pf.ORIGINAL_LOG).unlink()
        self.reject_before_refs()

    def test_modified_old_log(self):
        (self.root/pf.ORIGINAL_LOG).write_bytes(b"changed")
        self.reject_before_refs()

    def test_complete_crossbinds_launch_prior_and_final(self):
        for k in ("launch_sha256","prior_sha256","final_sha256"):
            with self.subTest(field=k):
                p=self.root/pf.RESUME_COMPLETE
                data=p.read_bytes()
                self.mutate(pf.RESUME_COMPLETE,lambda r:r.update({k:"a"*64}))
                self.reject_before_refs()
                p.write_bytes(data)

    def test_completion_pid_and_end_order(self):
        for edit in (dict(supervisor_pid=pf.FIRST_PID),dict(status="failed"),dict(at=69.),
                     dict(new_tags=list(reversed(pf.REMAINING_TAGS)))):
            with self.subTest(field=list(edit)):
                p=self.root/pf.RESUME_COMPLETE
                data=p.read_bytes()
                self.mutate(pf.RESUME_COMPLETE,lambda r:r.update(edit))
                self.reject_before_refs()
                p.write_bytes(data)

    def test_resume_wave_order_enforced_without_overlap(self):
        self.replace_bound(pf.job_file("A_20261003_part1"),
                           lambda j:j.update(started_at=51.,finished_at=53.,heartbeat_at=53.))
        self.replace_bound(pf.job_file("E_20261004_part0"),
                           lambda j:j.update(started_at=54.,finished_at=56.,heartbeat_at=56.))
        self.reject_before_refs()

    def test_resume_wave_must_finish_before_next(self):
        self.replace_bound(pf.job_file("C_20261003_part1"),
                           lambda j:j.update(started_at=53.,finished_at=55.,heartbeat_at=55.))
        self.reject_before_refs()

    def test_resume_identity_not_replaceable_even_with_resealed_final(self):
        self.mutate(pf.RESUME_LAUNCH,lambda j:j.update(start_ticks="203"))
        self.reject_before_refs()

    def test_original_cost_cannot_be_reassigned(self):
        with patch.object(pf,"FIXED_OLD_HOURS",17/3600):
            self.reject_before_refs()

    def test_check_earlier_evidence_alias(self):
        earlier=self.root/pf.ORIGINAL_LOG
        clone=earlier.with_suffix(".copy")
        earlier.rename(clone)
        earlier.symlink_to(clone)
        self.reject_before_refs()

    def test_partial_missing_sentinel(self):
        (self.root/pf.FINAL).unlink()
        self.reject_before_refs()

    def test_no_scores_for_incomplete_status(self):
        for status in ("running","failed","nonestimable"):
            with self.subTest(status=status):
                self.mutate(pf.FINAL,lambda r:r.update(status=status))
                self.reject_before_refs()

    def test_incomplete_final_summary(self):
        self.mutate(pf.FINAL,lambda r:r["arms"].pop("E_20261004"))
        self.reject_before_refs()

    def test_resealed_job_wrong_gpu_time(self):
        self.replace_bound(pf.job_file("E_20261003"),lambda j:j.update(gpu_seconds=1.))
        self.reject_before_refs()

    def test_unexpected_retry_not_folded_in(self):
        (self.root/pf.job_file("retry")).write_bytes(b"{}")
        self.reject_before_refs()

    def test_no_hidden_partial_outcome_arm(self):
        self.replace_bound(pf.PRIVATE,lambda items:items[0]["correct"].pop("E_20261004"),True)
        self.reject_before_refs()

    def test_resealed_failed_job(self):
        self.replace_bound(pf.job_file("E_20261004"),lambda j:j.update(status="failed"))
        self.reject_before_refs()

    def test_no_partial_arm(self):
        (self.root/pf.prediction("E_20261004_part1")).unlink()
        self.reject_before_refs()

    def test_changed_E_model(self):
        (self.root/pf.model_dir("E_20261003")/"adapter_model.safetensors").write_bytes(b"changed")
        self.reject_before_refs()

    def test_wrong_state_digest_despite_resealed_file(self):
        self.reseal_output("C_20261004_part0",lambda rows:rows[0].update(initial_state_sha256="a"*64))
        self.reject_before_refs()

    def test_reordered_predictions_even_resealed(self):
        self.reseal_output("A_20261004_part0",lambda rows:rows.reverse())
        self.reject_before_refs()

    def test_extra_explicit_reference_field(self):
        self.reseal_output("E_20261003_part1",lambda rows:rows[0].update(gold="fixture"))
        self.reject_before_refs()

    def test_resealed_inconsistent_cost(self):
        self.reseal_output("E_20261003_part0",lambda rows:rows[0].update(generated_tokens=8,total_tokens=208))
        self.reject_before_refs()

    def test_resealed_cut_cohort(self):
        self.replace_bound(pf.LEDGER,lambda rows:rows.pop(),True)
        self.reject_before_refs()

    def test_alias_instead_of_evidence(self):
        p=self.root/pf.prediction("E_20261003_part0")
        p.unlink()
        p.symlink_to(self.root/pf.prediction("A_20261003_part0"))
        self.reject_before_refs()

    def test_modified_budget(self):
        self.mutate(pf.FINAL,lambda r:r["budget"].update(round_hours=0))
        self.reject_before_refs()

    def test_flip_private_flag(self):
        def flip(rows):
            rows[0]["correct"]["E_20261003"]["divergent"]^=1
        self.replace_bound(pf.PRIVATE,flip,True)
        with self.assertRaises(pf.Invalid):
            pf.verify(self.root)

    def test_tamper_point_interval_or_decision(self):
        original=(self.root/pf.FINAL).read_bytes()
        for edit in (lambda r:r.update(decision="E_over_C_on_D" if r["decision"]!="E_over_C_on_D" else "C_over_E_on_D"),
                     lambda r:r["contrasts"]["C-E"][pf.DIRTY].update(delta_pp=999.),
                     lambda r:r["contrasts"]["C-A"]["D_minus_N"].update(ci95_pp=[0.,0.]),
                     lambda r:r["arms"]["A_20261004"][pf.DIRTY].update(correct=999)):
            (self.root/pf.FINAL).write_bytes(original)
            self.mutate(pf.FINAL,edit)
            with self.assertRaises(pf.Invalid):
                pf.verify(self.root)


class UnitTest(unittest.TestCase):
    def test_comparator_edge_cases(self):
        for a,b,v in [("1.0 metre","1 metre",1),("2007-03-11","2007",1),("2007","2007-03-11",1),
                      ("2007-03-10","2007-03-11",0),("2007-13-11","2007",0),("None",None,0),
                      ("None","None",1),("-1.9","-1",1),("1.1 m","1.1 km",0),("A","a",0)]:
            self.assertEqual(pf.score(a,b),v)

    def test_conditions_and_seeds_bootstrapped_together(self):
        outcomes=[]
        for i in (0,1,1,0,1):
            outcomes.append({a:{pf.CLEAN:1-i if a.startswith("C") else 0,
                                pf.DIRTY:i if a.startswith("C") else 0} for a in pf.ARMS})
        result=pf.comparison(outcomes,"C-E")
        rng=random.Random(pf.RNG)
        draws=[rng.choices([0,1,1,0,1],k=5) for _ in range(5000)]
        reference=[100*sum(x)/5 for x in draws]
        self.assertEqual(result[pf.DIRTY]["ci95_pp"],pf.interval(reference))
        self.assertEqual(result["D_minus_N"]["ci95_pp"],pf.interval([2*x-100 for x in reference]))
        self.assertEqual(result[pf.DIRTY]["delta_pp"],60.)
        self.assertEqual(result["D_minus_N"]["delta_pp"],20.)

    def test_decision_requires_seed_agreement(self):
        def decide(lo,hi,seed1,seed2):
            return pf.decision(dict(ci95_pp=[lo,hi],seeds={"1":{"delta_pp":seed1},"2":{"delta_pp":seed2}}))
        self.assertEqual(decide(1,3,1,3),"C_over_E_on_D")
        self.assertEqual(decide(-3,-1,-1,-3),"E_over_C_on_D")
        self.assertEqual(decide(0,3,1,3),"inconclusive_not_equivalence")
        self.assertEqual(decide(1,3,0,3),"inconclusive_not_equivalence")

    def test_json_strictness(self):
        for data in ('{"x":1,"x":2}','NaN','1e999'):
            with self.assertRaises(pf.Invalid):
                pf.decode(data)


if __name__=="__main__":
    unittest.main()
