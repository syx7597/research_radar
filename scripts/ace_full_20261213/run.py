"""Outcome-blind E-only supplement to the archived public A/C recheck, with original inference.generate."""
import os,sys,time,signal,subprocess,json,fcntl,math
from pathlib import Path as P
from types import SimpleNamespace
sys.path.insert(0,str(P.cwd()))
from experiments.agent_feedback import inference
from experiments.agent_feedback.compare import validate_prediction
from experiments.agent_feedback.recovery import replay_rollout
from experiments.recovery_ace import controller as c
from experiments.recovery_ace.protocol import load,write_new,check,sha256
from experiments.condition_consistency.executor import KoPLExecutor, compare_answers
R=P('data/ace_full_20261213_v1')
F=R/'protocol.json'
SCRIPT=P('scripts/ace_full_20261213/run.py')
PREFIX='efull_20261213_v1_'
OLD=c.public.REBUILD/'public_recheck_20261201_v1'
Q=P('data/agent_feedback/holdout.questions.jsonl')
G=P('data/agent_feedback/holdout.gold.jsonl')
GH='05ae200a046a9007ee7b89e151a245c050977b40df8af9d4d176c3145e71b2db'
PINS={Q:'343d6dc2315d0415cd6175b3b08634f3ca8bba1371793df6f7a2784a5d43b9b5',
      OLD/'protocol.json':'eb150bbf00f089cf86fb14eea4221b4fe24c0573323eb736aa53816f5c404d94',
      OLD/'analysis/summary.json':'ae8b4c37cf3fa23d1cb5d3eefb9613ac94539c5548c8ab361e981ea9c641e261',
      c.RESULTS/'final.json':'1c5c823b162b63e33a309d296961c19d80552ca7095aa43dfb5d471512abbf40',
      c.PROOF:'313db38d22579fac3b83b459b6fe815bc5d0ca8395011a723a8cdf50908f5168',
      c.BINDING:'ac6d59d4d500ae812ea392e8a24a5aa837b04fd19145497db143076f89ad4bf8'}
WEIGHTS={'E_20261003':'839f3f0e36351177b9967467ae3a772ae640bbeb03c33454f129964ed407a14a',
         'E_20261004':'60ca0ea4d1249a3808d7ec74d7496fdc278009257b6359bee45fa3872f4fc1ca'}
LAYOUT={arm+'_part'+str(part):(arm,part*1000) for part in (0,1) for arm in WEIGHTS}
START=62.631290224851774
ACE_H=12.152542913357417
MAX_H=5.65


def cfg(tag):
    arm,offset=LAYOUT[tag]
    return dict(command='generate',model=str(c.training.MODEL),adapter=str(c.adapter_for(arm)),
                questions=str(Q),output=str(R/'predictions'/(tag+'.jsonl')),kb=str(c.training.KB),
                **{**c.public.INFERENCE,'offset':offset},limit=1000)


def check_inputs():
    c.training.checked(PINS)
    c.public.require_runtime(load(c.BINDING))
    check(load(c.ROOT/'resume_01/complete.json')['final_sha256']==PINS[c.RESULTS/'final.json'],'Unverified preceding experiment')
    check(load(c.RESULTS/'final.json')['decision']=='C_over_E_on_D','Unexpected primary outcome')
    check(load(OLD/'protocol.json')['runtime']==load(c.BINDING)['runtime'],'Runtime drift from original comparison')
    check(c.public.INFERENCE==dict(batch_size=8,seed=20261003,program=False,offset=0,max_context=8192,max_generated=2048),'Wrong old settings')
    check(len(c.read_jsonl(Q))==2000,'Full historical pool required')
    inference.validate_questions(c.read_jsonl(Q))
    for arm,h in WEIGHTS.items():
        check(c.adapter_hash(arm)==h,'E checkpoint replaced')
    check(sha256(P('experiments/agent_feedback/inference.py'))==load(c.PROOF)['inputs_sha256']['experiments/agent_feedback/inference.py'],'Inference changed')


def job(t):
    return c.JOBS/(PREFIX+t+'.json')


def budget(active):
    snap=c.ledger_snapshot()
    check(set(snap['active'])=={str(job(t)) for t in active},'Unexpected active job')
    current=sum(x for n,x in snap['charges'].items() if P(n).stem.startswith(PREFIX))/3600
    project=snap['total_seconds']/3600+c.ANCHOR
    check(abs(project-current-START)<1e-6,'Historical budget mismatch')
    free=min(MAX_H-current,18-ACE_H-current,72-project)
    return dict(extra_hours=current,combined_hours=ACE_H+current,project_hours=project,
                seconds_left=3600*free,active=len(active))


def freeze():
    c.verify()
    check_inputs()
    check(not R.exists() and not list(c.JOBS.glob(PREFIX+'*.json')),'Not a fresh run')
    b=budget([])
    check(b['seconds_left']>=MAX_H*3600-.01,'Insufficient funds')
    for gpu in range(4):c.public.idle_gpu(gpu)
    R.mkdir(mode=0o700)
    (R/'predictions').mkdir()
    (R/'jobs').mkdir()
    write_new(F,dict(version='supplement_E_full_v1',at=time.time(),nature='post hoc after C-E on D, before E complete-QA generation',
        question='Does the real-vs-repeat difference also appear from scratch on the already scored 2000 project holdout questions?',
        runs={t:cfg(t) for t in LAYOUT},gpu_by_tag={t:i for i,t in enumerate(LAYOUT)},
        weights=WEIGHTS,answer_sha256_deferred=GH,inputs_sha256={str(p):h for p,h in PINS.items()},
        source_sha256=sha256(SCRIPT),old_AC='public_recheck_20261201_v1 unchanged, batch=8, no regeneration',
        generation='Two contiguous 1000-row shards per seed. All split points between fixed batches, no question/seed selection.',
        statistics='Question-paired two-seed C-E average exact accuracy; E-A and C-A secondary. 5000 percentile resamples seed 20261003. Both seeds and wins/losses reported. No new confirmatory claim.',
        stop='All 4000 E predictions must pass ordered full replay and identity before gold scoring. No retuning, no adaptive expansion.',
        cap_hours=MAX_H,prior_ACE_hours=ACE_H,prior_project_hours=START,budget=b))
    print('Supplement protocol',sha256(F))


def command(tag):
    return [sys.executable,'-B','-u',str(SCRIPT),'child',tag]


def manifest():
    m=load(F)
    check(m['runs']=={tag:cfg(tag) for tag in LAYOUT} and m['weights']==WEIGHTS and
          m['source_sha256']==sha256(SCRIPT) and m['cap_hours']==MAX_H and m['answer_sha256_deferred']==GH,'Protocol changed')
    return m


def child(tag):
    m=manifest()
    j=load(job(tag)); gpu=m['gpu_by_tag'][tag]
    check(j['supervisor_pid']==os.getppid()==load(R/'launch.json')['pid'] and j['command']==command(tag)
          and j['protocol_sha256']==sha256(F) and os.environ['CUDA_VISIBLE_DEVICES']==str(gpu),'Unowned worker')
    check_inputs()
    c.training.checked(c.training.model_hashes())
    c.public.idle_gpu(gpu)
    p=P(cfg(tag)['output'])
    check(not p.exists() and not p.with_suffix('.runtime.json').exists(),'Duplicate work')
    inference.generate(SimpleNamespace(**cfg(tag)))


def finish(tag,proc,j,abort=False):
    now=time.time()
    runtime=P(cfg(tag)['output']).with_suffix('.runtime.json')
    passed=not abort and proc and proc.returncode==0 and runtime.is_file()
    j.update(status='completed' if passed else 'failed',finished_at=now,gpu_seconds=now-j['started_at'],
             heartbeat_at=now,returncode=proc.returncode if proc else -1)
    if passed:
        j.update(runtime_sha256=sha256(runtime),predictions_sha256=sha256(P(cfg(tag)['output'])))
    write_new(R/'jobs'/job(tag).name,j)
    update(tag,j)
    return passed


def update(tag,j):
    dst=job(tag);tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(j,indent=2)+'\n')
    tmp.replace(dst)


def execute():
    m=manifest()
    launch=load(R/'launch.json')
    check(launch['protocol_sha256']==sha256(F) and os.getpid()==launch['pid'],'Launch mismatch')
    check_inputs()
    check(not list(c.JOBS.glob(PREFIX+'*.json')),'Never rerun')
    for g in range(4):c.public.idle_gpu(g)
    active={}
    try:
        for tag,g in m['gpu_by_tag'].items():
            check(budget(active)['seconds_left']>160,'Budget')
            now=time.time()
            row=dict(name=PREFIX+tag,protocol_sha256=sha256(F),user='yxsong',gpus=[g],
                     supervisor_pid=os.getpid(),command=command(tag),status='starting',
                     started_at=now,heartbeat_at=now,finished_at=None)
            write_new(job(tag),row)
            try:
                with (R/(tag+'.log')).open('x') as stream:
                    proc=subprocess.Popen(command(tag),stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                         start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OMP_NUM_THREADS='4',
                         TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
            except BaseException:
                finish(tag,None,row,True)
                raise
            active[tag]=(proc,row)
            row.update(child_pid=proc.pid,status='running')
            update(tag,row)
        while active:
            for tag,(proc,j) in list(active.items()):
                if proc.poll() is None:
                    j['heartbeat_at']=time.time();update(tag,j)
                else:
                    passed=finish(tag,proc,j)
                    del active[tag]
                    check(passed,'Worker did not finish: '+tag)
            check(budget(active)['seconds_left']>40*len(active),'Budget limit reached')
            if active:time.sleep(5)
    finally:
        for proc,_ in active.values():
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        end=time.monotonic()+20
        for tag,(proc,j) in active.items():
            try:proc.wait(timeout=max(0,end-time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            finish(tag,proc,j,True)
    analyze()


def analyze():
    manifest()
    check_inputs()
    ex=KoPLExecutor(c.training.KB)
    questions=c.read_jsonl(Q)
    pred={name:[] for name in WEIGHTS}
    files=[R/'launch.json']
    for tag,(arm,offset) in LAYOUT.items():
        output=P(cfg(tag)['output']);rt=output.with_suffix('.runtime.json');rec=load(rt)
        row=load(job(tag))
        check(rec['status']=='completed' and rec['config']==cfg(tag) and row['status']=='completed' and row['returncode']==0 and
              sha256(rt)==row['runtime_sha256'] and sha256(output)==row['predictions_sha256'] and
              row==load(R/'jobs'/job(tag).name) and rec['source_questions']==2000 and rec['selected_questions']==1000,'Job mismatch')
        rows=c.read_jsonl(output)
        check(len(rows)==1000 and rec['totals']==dict(questions=1000,**{k:sum(r[k] for r in rows)
           for k in ['calls','input_tokens','generated_tokens','invalid_calls','total_tokens']}),'Counters')
        for q,r in zip(questions[offset:offset+1000],rows,strict=True):
            validate_prediction(r,tag)
            _,ep=replay_rollout(ex,r,q,24)
            check(r['id']==q['id'] and r['selected_handle']==ep.selected and ep.calls==r['calls'] and
                 sum(not e['observation']['ok'] for e in ep.events)==r['invalid_calls'] and
                 r['generated_tokens']<=2048 and (r['stop_reason']==('finished' if ep.prediction is not None else 'call_budget')
                 if ep.done else r['stop_reason'] in ('context_budget','generation_budget')),'Replay mismatch')
        pred[arm].extend(rows)
        files.extend([output,rt,R/'jobs'/job(tag).name])
    check(all(len(v)==2000 for v in pred.values()),'Incomplete pair')
    audit=R/'replayed.json'
    write_new(audit,dict(rows=4000,mismatches=0,gold_opened=False,at=time.time()))
    check(sha256(G)==GH,'Reference changed')
    refs=c.read_jsonl(G)
    check([r['id'] for r in refs]==[r['id'] for r in questions],'Question reference order')
    correct={k:sum(compare_answers(q['answer'],r['prediction']) for q,r in zip(refs,rows,strict=True)) for k,rows in pred.items()}
    score=R/'score.json'
    write_new(score,dict(correct=correct,answers_opened_after_replay=True,questions_per_model=2000))
    files.extend([score,audit])
    write_new(R/'complete.json',dict(status='completed',replay_rows=4000,replay_mismatches=0,
         protocol_sha256=sha256(F),budget=budget([]),outputs_sha256={str(p.relative_to(R)):sha256(p) for p in files}))
    print('Supplement complete, independent verification required.')


def main():
    os.umask(0o077)
    action=sys.argv[1]
    if action=='child':
        child(sys.argv[2]);return
    if action=='start':
        manifest()
        check(not (R/'launch.json').exists() and not list(c.JOBS.glob(PREFIX+'*.json')),'No relaunch')
        cmd=[sys.executable,'-B','-u',str(SCRIPT),'run']
        with (R/'controller.log').open('x') as log:
            childproc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        birth=P(f'/proc/{childproc.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        write_new(R/'launch.json',dict(pid=childproc.pid,start_ticks=birth,protocol_sha256=sha256(F),
                 initiated=time.time(),command=cmd))
        print('started',childproc.pid,birth);return
    if action=='run':
        for _ in range(150):
            if (R/'launch.json').exists():break
            time.sleep(.1)
        def stop(*args):raise KeyboardInterrupt('controlled shutdown')
        signal.signal(signal.SIGTERM,stop)
    with (c.JOBS/'budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=='run':execute()
        elif action=='freeze':freeze()
        else:raise ValueError('Use freeze, start, run, or child')


if __name__=='__main__':main()
