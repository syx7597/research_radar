"""Prepare a non-overwriting run on the recorded lab host. Does not handle passwords.
Only reads the target from the local 9 Dec mirror log and checks the stored host key.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
BASE='/home/yxsong/research_radar'
PACKAGE='experiments/recovery_ace'
DATA='data/ace_20261212_v1'
RESULTS='results/agent_feedback/ace_20261212_v1'
LEDGER='results/agent_feedback/jobs'
MODEL='experiments.recovery_ace.controller'
HOST_LOG='results/radar_domain/mechanism_20261209_v1/local_mirror_launch.json'
PIN='74161e97304a3c4a07cfacf782dbde648f7689564c66de177f6b2e1bd7ad08e6'
HOST_KEYS='cache/ssh/known_hosts'
KEYS_SHA='d2cffc6650e952039ebfd10fb549c76e8fc2f41598909750f186532257b117f7'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(524288),b''):h.update(x)
    return h.hexdigest()


def target():
    if sha(ROOT/HOST_LOG)!=PIN or sha(ROOT/HOST_KEYS)!=KEYS_SHA:
        raise ValueError('Remote identity changed. Verify the owner and host first.')
    cmd=json.loads((ROOT/HOST_LOG).read_text())['command']
    host=cmd[cmd.index('--host')+1]
    if not host.startswith('yxsong@'):raise ValueError('Unexpected remote account')
    return host


def manifest():
    files=[f'{PACKAGE}/{name}.py' for name in ('__init__','training','infer','evaluate','protocol','controller')]
    files+=[f'{RESULTS}/{n}.json' for n in ('protocol','pool_manifest','bundle')]
    files+=[f'{DATA}/{n}' for n in ('training/E.jsonl','training/manifest.json','pool/pool.questions.jsonl','pool/pool.gold.jsonl')]
    files+=[f'tests/test_ace_{n}.py' for n in ('training','infer','pipeline')]
    files.append('scripts/ace_20261212/launch.py')
    if any(not (ROOT/p).is_file() or (ROOT/p).is_symlink() for p in files):
        raise FileNotFoundError('Missing or indirect deployment input')
    return {p:sha(ROOT/p) for p in files}


def verify_snapshot(mirror):
    """Only a complete and internally consistent snapshot counts as a verified copy.
    This does not rescore answers. Use the independent postflight stage for that.
    """
    final=mirror/RESULTS/'final.json'
    if not final.is_file():
        return dict(state='partial_or_running',bound_files_verified=0)
    record=json.loads(final.read_text())
    if record.get('status')=='nonestimable':
        return dict(state='no_eligible_states',bound_files_verified=0)
    count=record.get('questions')
    if (record.get('status')!='complete' or record.get('all_six_replayed') is not True
            or type(count) is not int or not 1<=count<=300
            or record.get('continuations')!=12*count):
        raise ValueError('Missing or inconsistent final status')
    refs=record.get('source_hashes')
    tags=['probe','collector_0','collector_1','E_20261003','E_20261004']
    tags.extend(f'{arm}_{seed}_part{i}' for arm in 'ACE' for seed in (20261003,20261004)
                for i in range(1 if count==1 else 2))
    required={f'{DATA}/{name}' for name in ['runtime.json','cohort.json','accepted.states.jsonl',
              'selected_prompts.json','eligibility.jsonl','outcomes.private.jsonl']}
    for tag in tags:
        required.add(f'{LEDGER}/ace_20261212_v1_{tag}.json')
        required.add(f'{DATA}/{tag}/complete.json' if tag in ('E_20261003','E_20261004')
                     else f'{DATA}/outputs/{tag}.runtime.json')
    if type(refs) is not dict or set(refs)!=required:
        raise ValueError('Incomplete or unexpected artifact inventory')
    def bound(path,h,base):
        if (not path.resolve().is_relative_to(base.resolve()) or path.is_symlink()
                or not path.is_file() or sha(path)!=h):
            raise ValueError('Missing or altered artifact: '+path.name)
    for path,h in refs.items():
        file=mirror/path
        bound(file,h,mirror)
        if path.endswith('.runtime.json') and path.startswith(DATA+'/outputs/'):
            output=Path(str(file).removesuffix('.runtime.json')+'.jsonl')
            receipt=json.loads(file.read_text())
            if receipt.get('status')!='completed' or receipt.get('gold_opened') is not False:
                raise ValueError('Unclosed or unblinded inference')
            bound(output,receipt['predictions_sha256'],mirror)
        if path.endswith('/complete.json') and path.startswith(DATA+'/E_'):
            receipt=json.loads(file.read_text())
            files=receipt.get('files_sha256',{})
            if (receipt.get('status')!='completed' or receipt.get('arm')!='E'
                    or file.parent.name!='E_'+str(receipt.get('seed'))
                    or not {'model/adapter_config.json','model/adapter_model.safetensors',
                            'input_manifest.json','run_result.json'}<=set(files)):
                raise ValueError('Incomplete or swapped E training output')
            for item,digest in files.items():
                bound(file.parent/item,digest,file.parent)
    return dict(state='verified_copy_pending_recount',bound_files_verified=len(refs))


def main():
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument('action',choices=['inventory','inspect','deploy','launch','status','pull'])
    cli.add_argument('--socket',type=Path)
    args=cli.parse_args()
    if args.action=='inventory':
        print(json.dumps(manifest(),indent=2))
        return
    host=target()
    ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
         '-o','UserKnownHostsFile='+str(ROOT/HOST_KEYS),'-o','UpdateHostKeys=no',
         '-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','ConnectTimeout=12']
    if args.socket is not None:
        if not args.socket.is_socket():raise ValueError('Expected a local project control socket')
        ssh+=['-S',str(args.socket.resolve())]
    rs=['rsync','-rltz','--ignore-existing','-e',shlex.join(ssh)]
    def remote(cmd,timeout=240,stdin=None):
        p=subprocess.run(ssh+[host,'set -eu; test "$(id -un)" = yxsong; cd '+BASE+
            '; umask 077; export PYTHONHASHSEED=20261003 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; '+cmd],
            text=True,input=stdin,timeout=timeout,check=True,stdout=subprocess.PIPE)
        return p.stdout.strip()
    ctl='.venv/bin/python -B -m '+MODEL+' '
    print(remote('pwd; .venv/bin/python --version; df -Pk . | tail -1; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv'))
    if args.action=='inspect':return
    if args.action=='deploy':
        files=manifest()
        # Do not merge with a previously started experiment. Existing files are never overwritten.
        remote('test ! -e '+DATA+'/runtime.json; test ! -e '+DATA+'/launch.json')
        subprocess.run(rs+['--files-from=-','./',host+':'+BASE+'/'],input='\n'.join(files)+'\n',
                       cwd=ROOT,check=True,text=True,timeout=1200)
        print(remote('sha256sum -c -',stdin=''.join(f'{h}  {p}\n' for p,h in files.items())))
        print(remote(ctl+'check'))
        print(remote('.venv/bin/python -B -m unittest tests.test_ace_training tests.test_ace_infer tests.test_ace_pipeline'))
    if args.action=='launch':
        files=manifest()
        print(remote('sha256sum -c -',stdin=''.join(f'{h}  {p}\n' for p,h in files.items())))
        print(remote(ctl+'check'))
        print(remote('if [ ! -f '+DATA+'/runtime.json ]; then '+ctl+'bind; fi; '+ctl+'ready; .venv/bin/python -B scripts/ace_20261212/launch.py'))
    if args.action in ('launch','pull','status'):
        print(remote(ctl+'status'))
        print(remote('.venv/bin/python -B scripts/ace_20261212/launch.py --status'))
    if args.action=='pull':
        # A new snapshot for every pull. Never overwrite local artifacts with a partial mirror.
        mirror=ROOT/DATA/'mirrors'/str(time.time_ns())
        for path in (DATA,RESULTS,LEDGER):
            dst=mirror/path
            dst.mkdir(parents=True,mode=0o700)
            filters=['--include=ace_20261212_v1_*.json','--exclude=*'] if path==LEDGER else [
                '--exclude=checkpoint-*','--exclude=*.lock','--exclude=*.tmp','--exclude=mirrors/']
            subprocess.run(['rsync','-rtz','-e',shlex.join(ssh),*filters,host+':'+BASE+'/'+path+'/',str(dst)+'/'],
                           cwd=ROOT,check=True,timeout=1800)
        print(json.dumps(dict(snapshot=str(mirror),**verify_snapshot(mirror))))


if __name__=='__main__':
    main()
