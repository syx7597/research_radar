"""Synthetic controller and paired analysis tests. No student or reference data."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.recovery_ace import controller as ctl, evaluate as ev, protocol as p, infer
from tests.test_ace_infer import Engine, Tokenizer, actions, pair, QUESTIONS


class PipelineTests(TestCase):
    def setUp(self):
        self.ex=SimpleNamespace(engine=Engine())
        self.states=pair(self.ex)
        self.pred={arm:list(infer.infer_rows(self.ex,Tokenizer(),actions(2,3,2,5),
                   self.states,mode='resume',arm=arm)) for arm in p.ARMS}

    def audit(self):
        ev.replay(self.ex,self.states,self.pred,kind='cpu_fixture')

    def test_all_six_and_score(self):
        self.audit()
        rep,rows=ev.summarize(self.states,self.pred,[dict(id='train:123',answer='3')],lambda a,b:a==b)
        self.assertEqual(rep['continuations'],12)
        self.assertEqual(rep['arms']['E_20261003']['divergent']['correct_reuse'],1)
        self.assertEqual(rep['decision'],'inconclusive_not_equivalence')
        self.assertEqual(len(rows),1)

    def test_reject_cpu_fixture_in_production(self):
        with self.assertRaises(ValueError):
            ev.replay(self.ex,self.states,self.pred)

    def test_missing_seed(self):
        del self.pred['C_20261004']
        with self.assertRaises(ValueError): self.audit()

    def test_corrupt_resume_must_fail(self):
        for key,val in [('prediction','99'),('total_tokens',19),('id','extra'),('arm','I'),
                        ('remaining_calls',2),('invalid_calls',5),('stop_reason','context_budget')]:
            with self.subTest(key=key):
                tmp=deepcopy(self.pred)
                tmp['A_20261004'][0][key]=val
                with self.assertRaises(ValueError):
                    ev.replay(self.ex,self.states,tmp,kind='cpu_fixture')
        self.pred['C_20261003'][0]['messages'][-1]['content']='altered'
        with self.assertRaises(ValueError): self.audit()

    def test_reject_reordered(self):
        self.pred['E_20261003'].reverse()
        with self.assertRaises(ValueError): self.audit()

    def test_idle_trajectory_failure_retained(self):
        arm='E_20261003'
        self.pred[arm]=list(infer.infer_rows(self.ex,Tokenizer(),lambda prompts,limit:[[4,99]],
                                            self.states,mode='resume',arm=arm))
        self.audit()
        r,_=ev.summarize(self.states,self.pred,[dict(id='train:123',answer='3')],lambda a,b:a==b)
        self.assertEqual(r['arms'][arm]['divergent']['correct'],0)
        self.assertEqual(r['contrasts']['C-E']['divergent']['delta_pp'],50)
        self.assertEqual(r['decision'],'inconclusive_not_equivalence')

    def test_collection(self):
        rows=list(infer.infer_rows(self.ex,Tokenizer(),actions(1,2,3),QUESTIONS[:1],mode='collect',arm='I'))
        ev.replay_collection(self.ex,QUESTIONS[:1],rows,kind='cpu_fixture')
        rows[0]['messages'][-1]['content']='{}'
        with self.assertRaises(Exception): ev.replay_collection(self.ex,QUESTIONS[:1],rows,kind='cpu_fixture')

    def test_selection_no_reorder_and_zero(self):
        data={'source_questions':1,'AC_predictions_used':False,'eligible_ids':[],
              'eligible_pairs':0,'initial_prompt_ids_sha256':{}}
        selected,report=ev.select([], [{'id':'abc','eligible':False}],data)
        self.assertEqual(report['selected_pairs'],0)
        with self.assertRaises(ValueError): ev.select(self.states,[{'id':'abc','eligible':False}],data)

    def test_ordered_cut(self):
        ids=['p','q','r']
        states=[dict(s,id=i) for i in ids for s in self.states]
        data={'source_questions':3,'AC_predictions_used':False,'eligible_ids':ids,
              'eligible_pairs':3,'initial_prompt_ids_sha256':{k:{} for k in ids}}
        with patch.object(ev,'CAP',2):
            selected,report=ev.select(states,[dict(id=i,eligible=True) for i in ids],data)
        self.assertEqual(report['selected_ids'],['p','q'])
        self.assertEqual(report['excess_pairs'],1)
        self.assertEqual(len(selected),4)
        self.assertEqual(set(report['initial_prompt_ids_sha256']),{'p','q'})

    def test_disjoint(self):
        self.assertEqual(p.choose([1,2,3,4],{2,3},2),p.choose([3,2,4,1],{3,2},2))
        self.assertEqual(set(p.choose([1,2,3,4],{2,3},2)),{1,4})
        for inputs in [([1,2],{0},1),([1,2,2],{1},1),([1,2],{1},2)]:
            with self.assertRaises(ValueError):p.choose(*inputs)

    def test_seed_joint(self):
        for value,decision in [(True,'C_over_E_on_D'),(False,'E_over_C_on_D')]:
            rows=[dict(id=i,correct={a:{ev.D:int(a.startswith('C')==value),ev.N:1} for a in p.ARMS}) for i in range(5)]
            result=ev.paired(rows,'C','E')
            self.assertEqual(result['D_minus_N']['delta_pp'],100 if value else -100)
            self.assertEqual(ev.decision(result[ev.D]),decision)

    def test_ledger(self):
        n=str(ctl.jobpath('sample'))
        snap={'rows':{n:dict(name=Path(n).stem,gpus=[0])},'charges':{n:31},'total_seconds':50*3600,'active':[n]}
        with self.assertRaises(ValueError): ctl.accounting(snap)
        self.assertEqual(ctl.accounting(snap,['sample'],reserve=40)['remaining_seconds'],18*3600-71)
        snap['total_seconds']=72*3600
        self.assertLess(ctl.accounting(snap,['sample'])['remaining_seconds'],0)

    def test_cmds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.questions.jsonl'
            path.write_text(json.dumps(QUESTIONS[0])+'\n')
            tag,cmd,_=ctl.inference_task('probe','I','collect',path,0,1)
            args=infer.parse_args(cmd[5:])
            self.assertEqual(args.input,path)
            self.assertEqual(args.arm,'I')
            self.assertEqual(ctl.adapter_for('C_20261004').parent.name,'C2')
            self.assertEqual(ctl.adapter_for('E_20261003').parent.name,'E_20261003')
            self.assertIn('20261004',ctl.train_task(20261004)[1])

    def test_production_binding_passes_full_envelope_before_probe(self):
        from contextlib import ExitStack
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp)
            dev_path=root/'dev.questions.jsonl'
            dev_path.write_text('unused')
            for name,value in dict(ROOT=root,BINDING=root/'runtime.json',DEV=root/'probe.questions.jsonl',
                                   RESULTS=root,PROOF=root/'bundle.json').items():
                ctx.enter_context(patch.object(ctl,name,value))
            ctl.PROOF.write_text('{}')
            identity={'versions':{'tokenizers':'test'},'user':'fake'}
            ctx.enter_context(patch.object(ctl.public,'runtime_identity',return_value=identity))
            ctx.enter_context(patch.object(ctl,'ledger_snapshot',return_value={}))
            ctx.enter_context(patch.object(ctl,'accounting',return_value=dict(remaining_seconds=18*3600)))
            ctx.enter_context(patch.object(ctl,'read_jsonl',return_value=QUESTIONS[:8]))
            sha=ctl.sha256
            ctx.enter_context(patch.object(ctl,'sha256',side_effect=lambda p:'dev-pin' if str(p)=='data/agent_feedback/dev.questions.jsonl' else sha(p)))
            read=ctl.load
            ctx.enter_context(patch.object(ctl,'load',side_effect=lambda p:
                dict(splits=dict(dev=dict(questions=dict(sha256='dev-pin')))) if str(p).endswith('/split_manifest.json') else read(p)))
            ctx.enter_context(patch.object(ctl,'KoPLExecutor',return_value=self.ex))
            ctx.enter_context(patch.object(ctl,'waves',side_effect=RuntimeError('mock probe barrier')))
            ctx.enter_context(patch.object(ctl.subprocess,'Popen',side_effect=AssertionError('CPU test tried to launch')))
            ctl.bind()
            with self.assertRaisesRegex(RuntimeError,'mock probe barrier'): ctl.run([0])
            identity['user']='different'
            with self.assertRaisesRegex(ValueError,'runtime'): ctl.run([0])

    def test_worker_runtime_receipt_integrity(self):
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp)
            for k,v in dict(ROOT=root,JOBS=root,BINDING=root/'runtime.json').items():
                ctx.enter_context(patch.object(ctl,k,v))
            ctl.BINDING.write_text('{}')
            source=root/'fixture.questions.jsonl'
            source.write_text(json.dumps(QUESTIONS[0])+'\n')
            task=ctl.inference_task('demo','I','collect',source,0,1)
            name,cmd,out=task
            args=infer.parse_args(cmd[5:])
            predictions=list(infer.infer_rows(self.ex,Tokenizer(),actions(1,2,3),QUESTIONS[:1],mode='collect',arm='I'))
            ctl.write_new(args.output,predictions,jsonl=True)
            ctl.write_new(out,dict(status='completed',arm='I',mode='collect',evidence_kind='real_model',
                  start=0,stop=1,selected_rows=1,input_sha256=ctl.sha256(source),worker_sha256=ctl.sha256(ctl.SCRIPTS/'infer.py'),
                  adapter_sha256=args.adapter_sha256,predictions_sha256=ctl.sha256(args.output),gpu=0,
                  gold_opened=False,versions=ctl.public.CORE_VERSIONS,do_sample=False,batch_size=8,totals={'rows':1}))
            ctl.write_new(ctl.jobpath(name),dict(name=ctl.PREFIX+name,status='completed',command=cmd,gpus=[0],returncode=0,
                          binding=ctl.sha256(ctl.BINDING),output_sha256=ctl.sha256(out)))
            self.assertEqual(ctl.verify_job(task),predictions)
            source.write_text('{}')
            with self.assertRaises(ValueError):ctl.verify_job(task)

    def test_busy_card_blocks_entire_wave(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ctl,'ROOT',Path(tmp)),patch.object(ctl,'JOBS',Path(tmp)), \
                patch.object(ctl.public,'idle_gpu',side_effect=[None, RuntimeError('busy')]), \
                patch.object(ctl.subprocess,'Popen',side_effect=AssertionError('Unexpected launch')) as start:
            with self.assertRaisesRegex(RuntimeError,'busy'):
                ctl.run_wave([ctl.train_task(s) for s in p.SEEDS],[0,1])
            start.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()),[])
