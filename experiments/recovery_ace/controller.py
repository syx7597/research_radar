"""Separate, bounded ACE controller. Only 'run' launches workers on the registered Linux host.
Commands: check, bind, run, status. No automatic retry of missing or failed output.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments.agent_feedback import rebuilt_public_runs as public
from experiments.agent_feedback.same_state_cohort import construct_cohort
from experiments.agent_feedback.same_state_completion_runs import ledger_snapshot
from experiments.agent_feedback.training_data import read_jsonl
from experiments.condition_consistency.executor import KoPLExecutor
from . import training, evaluate, infer
from .protocol import (ROOT, RESULTS, DESIGN, MANIFEST, QUESTIONS, GOLD, verify_pool,
                       ARMS, SEEDS, SIZE, CAP, check, load, write_new, sha256)
BINDING=ROOT/'runtime.json'
TRAIN=ROOT/'training'
STATES=ROOT/'accepted.states.jsonl'
COHORT=ROOT/'cohort.json'
BLIND=ROOT/'selected_prompts.json'
DEV=ROOT/'probe.questions.jsonl'
PROOF=RESULTS/'bundle.json'
PREFIX='ace_20261212_v1_'
SCRIPTS=Path('experiments/recovery_ace')
JOBS=public.JOBS
PIN_POOL='7ee1fb06301b9d49004435e6c82a5b6e2e35c44e648f92b9335c2df10ed962ac'
PIN_GOLD='526c2cea322667ee080b999b1feda0e9a2faf4519e68ecd2ff69577751f8b793'
ANCHOR=24.205480915484326+0.0010921646000002106-85223.37118554115/3600
GPU_CAP=18*3600
LIMIT=72*3600


def pins():
    explicit=[DESIGN,MANIFEST,TRAIN/'manifest.json','external/kqa_pro_baselines/evaluate.py',
              'experiments/condition_consistency/prepare_data.py',
              'experiments/condition_consistency/prepare_repair_splits.py',
              'reports/server_restore_20261130/requirements-linux.lock',
              'results/agent_feedback/continuation_data.json']
    explicit.extend(SCRIPTS/(name+'.py') for name in ['__init__','controller','protocol','evaluate','training','infer'])
    explicit.extend(Path('experiments/agent_feedback')/(name+'.py') for name in
                    ['rebuilt_public_runs','rebuilt_same_state_runs','same_state','same_state_inference',
                     'same_state_completion_runs','rebuilt_same_state_inference','same_state_cohort',
                     'recovery','same_state_fragments','compare','holdout_analysis'])
    return {**training.inputs(),**{str(path):sha256(path) for path in explicit}}


def verify():
    record=verify_pool()
    check(record['questions_sha256']==PIN_POOL and record['gold_sha256']==PIN_GOLD,'Unexpected new evaluation data')
    manifest=training.validate_data(TRAIN,training.inputs())
    check(manifest=='7f21a447cc697933c71f7e9877915bf9d5207011d57dbed7663e34fcf5698a19','Training digest')
    bundle=load(PROOF)
    check(bundle['inputs_sha256']==pins(),'Source or protocol revision required')
    training.checked(bundle['prior_jobs'])
    training.checked(training.model_hashes())
    for arm,h in infer.REBUILT.items():
        adapter=adapter_for(arm)
        check(sha256(adapter/'adapter_model.safetensors')==h and
              sha256(adapter/'adapter_config.json')==infer.CONFIG_SHA,'Rebuilt checkpoint drift')
    return bundle


def accounting(snapshot, active=(), reserve=0):
    jobs=snapshot['rows']
    check(set(snapshot['active'])=={str(jobpath(tag)) for tag in active},'Other or unresolved GPU job')
    for p,row in jobs.items():
        if Path(p).stem.startswith(PREFIX):
            check(row['name']==Path(p).stem and len(row['gpus'])==1,'Unexpected local job identity')
    used=sum(t for name,t in snapshot['charges'].items() if Path(name).stem.startswith(PREFIX))
    total=snapshot['total_seconds']+ANCHOR*3600
    check(total>=50.478747*3600-.01 and used>=0 and reserve>=0,'Ledger regression')
    return dict(project_hours=total/3600,round_hours=used/3600,
                remaining_seconds=min(GPU_CAP-used,LIMIT-total)-reserve,active_workers=len(active))


def adapter_for(arm):
    if arm.startswith('E_'):
        return ROOT/arm/'model'
    label='I' if arm=='I' else arm[0]+str(SEEDS.index(int(arm.split('_')[1]))+1)
    return public.REBUILD/label/'model'


def adapter_hash(arm):
    if arm in infer.REBUILT:
        return infer.REBUILT[arm]
    path=adapter_for(arm)
    proof=load(path.parent/'complete.json')
    check(proof['manifest_sha256']==sha256(TRAIN/'manifest.json') and
          proof['entry_sha256']==sha256(SCRIPTS/'training.py'),'E header changed')
    h=sha256(path/'adapter_model.safetensors')
    infer._check_e_training(path,arm,h)
    infer._check_arm(arm,h)
    return h


def jobpath(tag):
    return JOBS/(PREFIX+tag+'.json')


def save_job(tag,row):
    path=jobpath(tag)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,indent=2)+'\n')
    tmp.replace(path)


def inference_task(tag,arm,mode,source,start,stop):
    dest=ROOT/'outputs'/(tag+'.jsonl')
    params=['--mode',mode,'--arm',arm,'--input',source,'--input-sha256',sha256(source),
            '--output',dest,'--model',training.MODEL,'--kb',training.KB,
            '--adapter',adapter_for(arm),'--adapter-sha256',adapter_hash(arm),
            '--start',start,'--stop',stop]
    if mode=='resume':
        params+=['--cohort',BLIND]
    cmd=[sys.executable,'-B','-u','-m','experiments.recovery_ace.infer',*map(str,params)]
    return (tag,cmd,dest.with_suffix('.runtime.json'))


def train_task(s):
    tag=f'E_{s}'
    out=ROOT/tag
    return (tag,[sys.executable,'-B','-u','-m','experiments.recovery_ace.training','train',
                 '--seed',str(s),'--data-dir',str(TRAIN),'--output',str(out)],out/'complete.json')


def verify_job(task):
    tag,cmd,out=task
    row=load(jobpath(tag))
    check(row['name']==PREFIX+tag and row['command']==cmd and row.get('status')=='completed' and
          row['returncode']==0 and row['binding']==sha256(BINDING) and row['output_sha256']==sha256(out),
          'Partial, failed or changed job: '+tag)
    report=load(out)
    if tag in ('E_20261003','E_20261004'):
        adapter_hash(tag)
        for name,h in report['files_sha256'].items():
            check(not Path(name).is_absolute() and '..' not in Path(name).parts and sha256(out.parent/name)==h,'E model changed')
        return
    arg=infer.parse_args(cmd[5:])
    check(report['arm']==arg.arm and report['status']=='completed' and report['mode']==arg.mode
          and report['evidence_kind']=='real_model' and report['start']==arg.start and report['stop']==arg.stop
          and report['selected_rows']==arg.stop-arg.start and report['input_sha256']==arg.input_sha256
          and report['input_sha256']==sha256(arg.input) and report['worker_sha256']==sha256(SCRIPTS/'infer.py')
          and report['adapter_sha256']==arg.adapter_sha256 and report['predictions_sha256']==sha256(arg.output)
          and report['gpu']==row['gpus'][0] and report['gold_opened'] is False
          and report['versions']==public.CORE_VERSIONS and report['do_sample'] is False
          and report['batch_size']==(8 if arg.mode=='collect' else 1)
          and (arg.mode!='resume' or report['cohort_sha256']==sha256(BLIND)),'Runtime or output identity')
    rows=read_jsonl(arg.output)
    check(len(rows)==arg.stop-arg.start and all(sum(x[k] for x in rows)==n for k,n in report['totals'].items()
          if k!='rows'),'Incomplete prediction segment or costs')
    return rows


def finalize(tag,proc,record,out,aborted=False):
    now=time.time()
    rc=proc.returncode if proc else -1
    ok=not aborted and rc==0 and out.is_file()
    record.update(finished_at=now,heartbeat_at=now,status='completed' if ok else 'failed',returncode=rc,
                  gpu_seconds=now-record['started_at'],output_sha256=sha256(out) if ok else None)
    save_job(tag,record)
    return ok


def run_wave(tasks,devices):
    """Caller holds the shared project ledger lock. Only terminate processes created here."""
    tasks=list(tasks)
    check(len(tasks)<=len(devices) and len(set(devices))==len(devices),'GPU placement')
    pending=[]
    for (tag,cmd,out),gpu in zip(tasks,devices):
        if jobpath(tag).exists():
            verify_job((tag,cmd,out))
            continue
        check(not out.exists() and not (ROOT/(tag+'.log')).exists(),'Untracked prior output')
        public.idle_gpu(gpu)
        pending.append((tag,cmd,out,gpu))
    active={}
    try:
        for tag,cmd,out,gpu in pending:
            status=accounting(ledger_snapshot(),active,reserve=40*(1+len(active)))
            check(status['remaining_seconds']>0,'No time left for next operation')
            now=time.time()
            rec=dict(name=PREFIX+tag,binding=sha256(BINDING),command=cmd,supervisor_pid=os.getpid(),
                     user='yxsong',gpus=[gpu],started_at=now,finished_at=None,heartbeat_at=now,status='starting')
            write_new(jobpath(tag),rec)
            try:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                         TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',WANDB_DISABLED='true')
                with (ROOT/(tag+'.log')).open('x') as log:
                    proc=subprocess.Popen(cmd,env=env,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
            except BaseException:
                finalize(tag,None,rec,out,True)
                raise
            active[tag]=(proc,rec,out)
            rec.update(child_pid=proc.pid,status='running')
            save_job(tag,rec)
        failed=[]
        while active:
            for tag,(proc,rec,out) in list(active.items()):
                if proc.poll() is None:
                    rec['heartbeat_at']=time.time()
                    save_job(tag,rec)
                    continue
                if not finalize(tag,proc,rec,out):
                    failed.append(tag)
                del active[tag]
            check(accounting(ledger_snapshot(),active,reserve=40*len(active))['remaining_seconds']>=0,
                  'Budget stop. Preserve all records')
            if active:
                time.sleep(5)
        check(not failed,'Worker failures: '+', '.join(failed))
        for task in tasks:
            verify_job(task)
    finally:
        for proc,rec,out in active.values():
            if proc.poll() is None:
                try: os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError: pass
        deadline=time.monotonic()+20
        for tag,(proc,rec,out) in active.items():
            try: proc.wait(timeout=max(0,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                proc.wait(timeout=10)
            finalize(tag,proc,rec,out,True)


def waves(tasks,devices):
    for i in range(0,len(tasks),len(devices)):
        run_wave(tasks[i:i+len(devices)],devices)


def get_gold():
    check(sha256(GOLD)==PIN_GOLD,'Gold identity')
    return read_jsonl(GOLD)


def bind():
    identity=public.runtime_identity()
    budget=accounting(ledger_snapshot())
    check(budget['remaining_seconds']>=GPU_CAP,'Insufficient full predeclared budget')
    dev=Path('data/agent_feedback/dev.questions.jsonl')
    check(sha256(dev)==load('results/agent_feedback/split_manifest.json')['splits']['dev']['questions']['sha256'],
          'Historical dev set changed')
    inputs=read_jsonl(dev)[:8]
    write_new(DEV,inputs,jsonl=True)
    write_new(BINDING,dict(runtime=identity,bundle=sha256(PROOF),dev_sha256=sha256(DEV),
                           ledger=budget,at=time.time()))
    print('Runtime bound without model generation.')


def validate_binding():
    binding=load(BINDING)
    check(binding['bundle']==sha256(PROOF) and binding['dev_sha256']==sha256(DEV),'Runtime seal mismatch')
    public.require_runtime(binding)
    check(not (RESULTS/'final.json').exists(),'Final result already available')
    return binding


def run(devices):
    binding=validate_binding()
    ex=KoPLExecutor(training.KB)
    probe=inference_task('probe','I','collect',DEV,0,8)
    waves([probe],devices)
    evaluate.replay_collection(ex,read_jsonl(DEV),verify_job(probe))
    half=SIZE//2
    collectors=[inference_task(f'collector_{i}','I','collect',QUESTIONS,start,start+half)
                for i,start in enumerate((0,half))]
    waves([train_task(s) for s in SEEDS]+collectors,devices)
    rollouts=[row for task in collectors for row in verify_job(task)]
    evaluate.replay_collection(ex,read_jsonl(QUESTIONS),rollouts)
    # Collection is closed and replayed; reference programs are now used for admission only.
    from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(str(training.MODEL),local_files_only=True)
    all_states,ledger,summary=construct_cohort(ex,tk,rollouts,get_gold())
    selected,report=evaluate.select(all_states,ledger,summary)
    blind={'initial_prompt_ids_sha256':report['initial_prompt_ids_sha256']}
    for path,record,lines in [(ROOT/'eligibility.jsonl',ledger,True),(STATES,selected,True),
                              (BLIND,blind,False),(COHORT,report,False)]:
        if path.exists():
            check((read_jsonl(path) if lines else load(path))==record,'Never reselect an existing cohort')
        else:
            write_new(path,record,jsonl=lines)
    if not selected:
        write_new(RESULTS/'final.json',dict(status='nonestimable',counts=report['counts'],
                                           budget=accounting(ledger_snapshot())))
        return
    m=len(selected)//2
    cut=(m//2)*2
    slices=[(0,cut),(cut,2*m)] if cut else [(0,2*m)]
    tasks=[inference_task(f'{arm}_part{i}',arm,'resume',STATES,a,b)
           for i,(a,b) in enumerate(slices) for arm in ARMS]
    waves(tasks,devices)
    preds={a:[] for a in ARMS}
    for t in tasks:
        rows=verify_job(t)
        preds[rows[0]['arm']].extend(rows)
    evaluate.replay(ex,selected,preds)
    check(binding['bundle']==sha256(PROOF) and load(PROOF)['inputs_sha256']==pins(),'Source revision during run')
    result,private=evaluate.summarize(selected,preds,get_gold())
    write_new(ROOT/'outcomes.private.jsonl',private,jsonl=True)
    used=[probe,*collectors,*[train_task(s) for s in SEEDS],*tasks]
    artifacts=[BINDING,COHORT,STATES,BLIND,ROOT/'eligibility.jsonl',ROOT/'outcomes.private.jsonl',
               *[jobpath(t[0]) for t in used],*[t[2] for t in used]]
    result.update(status='complete',budget=accounting(ledger_snapshot()),counts=report['counts'],
                  excluded_by_ordered_cap=report['excess_pairs'],all_six_replayed=True,
                  source_hashes={str(p):sha256(p) for p in artifacts})
    write_new(RESULTS/'final.json',result)
    print('All six arms complete. Back up and independently recount before publication.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('check','bind','ready','run','status'))
    parser.add_argument('--devices',default='0,1,2,3')
    args=parser.parse_args()
    if args.stage=='status':
        snap=ledger_snapshot()
        print(json.dumps(dict(active=snap['active'],final=(RESULTS/'final.json').exists(),
            stage={Path(p).stem:r['status'] for p,r in snap['rows'].items() if Path(p).stem.startswith(PREFIX)})))
        return
    verify()
    if args.stage=='check':
        print(json.dumps(accounting(ledger_snapshot())))
        return
    check(os.getenv('PYTHONHASHSEED')=='20261003','Set PYTHONHASHSEED=20261003')
    devices=list(map(int,args.devices.split(',')))
    check(devices and len(devices)==len(set(devices)) and set(devices)<=set(range(4)),'Invalid devices')
    os.umask(0o077)
    def stop(*_):
        raise KeyboardInterrupt('Controlled shutdown')
    signal.signal(signal.SIGTERM,stop)
    with (JOBS/'budget.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='bind':
            bind()
        elif args.stage=='ready':
            validate_binding()
            check(accounting(ledger_snapshot())['remaining_seconds']>=GPU_CAP,'Round budget unavailable')
            for gpu in devices:
                public.idle_gpu(gpu)
            print('Binding, budget, and devices are ready.')
        else:
            run(devices)


if __name__=='__main__':
    main()
