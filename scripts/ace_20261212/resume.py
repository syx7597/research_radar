"""One bounded dispatch continuation after the first controller stopped between waves.
No changes to training, sampling, generation, replay, scoring, or GPU limits.
"""
from pathlib import Path
import os,sys,subprocess,time,signal,fcntl
sys.path.insert(0,str(Path.cwd()))
from experiments.recovery_ace import controller as c
from experiments.recovery_ace.protocol import ARMS,check,load,write_new,sha256
D=c.ROOT/'resume_01'
SELF=D/'resume.py'
OLD_PID=1029542
A='A_20261003 A_20261004 C_20261003 C_20261004'.split()
OLD=['probe','collector_0','collector_1','E_20261003','E_20261004']+[name+'_part0' for name in A]
LEFT=[f'{arm}_part{i}' for i in range(2) for arm in ARMS if f'{arm}_part{i}' not in OLD]
PINS={c.ROOT/'launch.json':'0627d1186c94a434b769c8f570aed2a86f2e371b69fbfb00ffc659119ebdc08a',
 c.BINDING:'ac6d59d4d500ae812ea392e8a24a5aa837b04fd19145497db143076f89ad4bf8',
 c.ROOT/'controller.log':'696fb28c450aee46aa90846c18b5c8699740cc1a2af7ca6ce683b766f8a01918',
 c.PROOF:'313db38d22579fac3b83b459b6fe815bc5d0ca8395011a723a8cdf50908f5168',
 c.COHORT:'7daaf2166c1bf975502ab351e692b3ee51a8e738f394da0ffefa04a2bce388db',
 c.BLIND:'26f657fe2cbe6b82bf3d8205cec9b1575965a90843132f7661b62f3164d41f87',
 c.STATES:'00f7b5d73cd73e96e383000a901238c5e7d1f2d1b75bdd5699553e1c3aaeaa1b',
 c.ROOT/'eligibility.jsonl':'1552940053d1ff044433ea23a1168d099819444502171d373fd414f99e0545dd'}
def ident(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
def verify_before():
    c.training.checked(PINS)
    check(not Path(f'/proc/{OLD_PID}').exists(),'Previous PID exists')
    check(load(c.ROOT/'launch.json')['pid']==OLD_PID,'Wrong stopping point')
    snap=c.ledger_snapshot()
    budget=c.accounting(snap)
    check(abs(budget['round_hours']-6.179068802528911)<1e-6,'Prior budget drift')
    jobs={k for k in snap['rows'] if Path(k).stem.startswith(c.PREFIX)}
    check(jobs=={str(c.jobpath(t)) for t in OLD},'Unexpected job set')
    check(not (c.ROOT/'outcomes.private.jsonl').exists() and not (c.RESULTS/'final.json').exists(),'Already evaluated')
    for t in LEFT:
        check(not any(p.exists() for p in [c.jobpath(t),c.ROOT/(t+'.log'),
            c.ROOT/'outputs'/(t+'.jsonl'),c.ROOT/'outputs'/(t+'.runtime.json')]),'Existing tail')
    paths=[*PINS,SELF]
    for t in OLD:
        j=load(c.jobpath(t))
        check(j['supervisor_pid']==OLD_PID and j['status']=='completed' and j['returncode']==0
              and j['binding']==sha256(c.BINDING) and j['finished_at'] is not None
              and not Path('/proc/'+str(j['child_pid'])).exists(),'Not terminal')
        paths.append(c.jobpath(t))
        if t in ['E_20261003','E_20261004']:
            paths.append(c.ROOT/t/'complete.json')
        else:
            paths.extend([c.ROOT/'outputs'/(t+'.jsonl'),c.ROOT/'outputs'/(t+'.runtime.json')])
    return {str(p):sha256(p) for p in paths},budget
def prepare():
    check(not (D/'prior.json').exists(),'Prior snapshot exists')
    c.verify()
    c.validate_binding()
    evidence,budget=verify_before()
    c.verify_job(c.inference_task('probe','I','collect',c.DEV,0,8))
    for s in c.SEEDS:c.verify_job(c.train_task(s))
    for i in range(2):
        c.verify_job(c.inference_task('collector_'+str(i),'I','collect',c.QUESTIONS,i*1000,(i+1)*1000))
    pred={arm:c.verify_job(c.inference_task(arm+'_part0',arm,'resume',c.STATES,0,280)) for arm in A}
    selected=c.read_jsonl(c.STATES)
    check(len(selected)==560,'Do not change sample')
    c.evaluate.replay(c.KoPLExecutor(c.training.KB),selected[:280],pred,required=A)
    check(verify_before()[0]==evidence,'Initial files changed during review')
    for gpu in range(4): c.public.idle_gpu(gpu)
    write_new(D/'prior.json',dict(schema='ace_idle_transition_review_v1',created_at=time.time(),
        old_pid=OLD_PID,old_launch_sha256=sha256(c.ROOT/'launch.json'),prior_files_sha256=evidence,
        old_tags=OLD,new_tags=LEFT,budget=budget,prior_resume_rows_replayed=1120,prior_scores_inspected=False,
        cause='GPU admission blocked before wave 2; previous supervisor absent, previous 9 jobs terminal',
        intervention='Wait until all next devices pass the same idle guard twice, then invoke original wave. No existing job retries or changes.'))
    print('Verified 9 terminal jobs and 1120 previous continuations; 8 unscheduled jobs remain.')
def validate_prior():
    prior=load(D/'prior.json')
    files,_=verify_before()
    check(prior['old_tags']==OLD and prior['new_tags']==LEFT and prior['prior_files_sha256']==files,'Prior records changed')
    return files
def launch():
    validate_prior()
    check(not (D/'launch.json').exists(),'Resume already registered')
    cmd=[sys.executable,'-B','-u',str(SELF),'run']
    with (D/'controller.log').open('x') as f:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=child.pid,start_ticks=ident(child.pid),command=cmd,launched_at=time.time(),
         prior_sha256=sha256(D/'prior.json'),script_sha256=sha256(SELF),binding=sha256(c.BINDING),
         original_pid=OLD_PID,original_launch_sha256=sha256(c.ROOT/'launch.json'),remaining_tags=LEFT)
    write_new(D/'launch.json',record)
    print(record)
def run():
    for _ in range(150):
        if (D/'launch.json').is_file():break
        time.sleep(.1)
    meta=load(D/'launch.json')
    check(meta['pid']==os.getpid() and ident(os.getpid())==meta['start_ticks'] and meta['prior_sha256']==sha256(D/'prior.json')
        and meta['script_sha256']==sha256(SELF) and meta['remaining_tags']==LEFT,'Bad launch')
    c.verify()
    c.validate_binding()
    pins=validate_prior()
    wave=c.run_wave
    done=[]
    def guarded(tasks,devices):
        tags=[t[0] for t in tasks]
        if all(t in OLD for t in tags):
            check(all(c.jobpath(t).is_file() for t in tags),'Old job missing')
            for task in tasks:c.verify_job(task)
            return
        check(tags==LEFT[len(done):len(done)+len(tags)] and len(tags)==4,'Unscheduled changes')
        c.training.checked(pins)
        check(all(not c.jobpath(t).exists() for t in tags),'No duplicate admissions')
        if done:time.sleep(15)
        deadline=time.monotonic()+900
        while True:
            try:
                for cycle in range(2):
                    if cycle:time.sleep(4)
                    for g in devices:c.public.idle_gpu(g)
                break
            except RuntimeError as e:
                if 'occupied' not in str(e) or time.monotonic()>=deadline:raise
                print('Waiting for idle admission',time.time(),flush=True)
                time.sleep(20)
        c.accounting(c.ledger_snapshot())
        print('Entering original scheduling and safety checks',tags,time.time(),flush=True)
        wave(tasks,devices)
        done.extend(tags)
    c.run_wave=guarded
    c.run([0,1,2,3])
    check(done==LEFT,'Missing tail job')
    c.training.checked(pins)
    write_new(D/'complete.json',dict(status='completed',supervisor_pid=os.getpid(),launch_sha256=sha256(D/'launch.json'),
        prior_sha256=sha256(D/'prior.json'),final_sha256=sha256(c.RESULTS/'final.json'),at=time.time(),new_tags=done))
def main():
    check(sys.platform=='linux' and Path.cwd()==Path('/home/yxsong/research_radar') and os.getenv('PYTHONHASHSEED')=='20261003'
          and Path(__file__).resolve()==SELF.resolve(),'Use the registered runtime')
    os.umask(0o077)
    stage=sys.argv[1]
    if stage=='launch':
        launch()
        return
    def stop(*_):raise KeyboardInterrupt('Controlled shutdown')
    signal.signal(signal.SIGTERM,stop)
    with (c.JOBS/'budget.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='prepare':prepare()
        elif stage=='run':run()
        else:raise ValueError('Unknown stage')
if __name__=='__main__':main()
