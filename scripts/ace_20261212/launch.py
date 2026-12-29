"""Remote-only single-run launcher and live controller check for the ACE study."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import pwd
import subprocess
import sys
import time


def identity(pid):
    # Parentheses in the program name are not part of field 22 (kernel clock ticks).
    record=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return (record[0],record[19])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--status',action='store_true')
    args=p.parse_args()
    root=Path('data/ace_20261212_v1')
    launch=root/'launch.json'
    if args.status:
        if not launch.is_file():
            print('No launch record')
            return
        record=json.loads(launch.read_text())
        try:
            state,start=identity(record['pid'])
            live=start==record['start_ticks'] and state not in ('X','Z')
        except FileNotFoundError:
            live=False
        print(json.dumps(dict(pid=record['pid'],live=live)))
        return
    if (pwd.getpwuid(os.geteuid()).pw_name!='yxsong' or sys.platform!='linux' or
        Path.cwd()!=Path('/home/yxsong/research_radar') or not (root/'runtime.json').is_file()):
        raise ValueError('Requires the bound Linux research workspace')
    if launch.exists() or list(Path('results/agent_feedback/jobs').glob('ace_20261212_v1_*.json')):
        raise FileExistsError('Existing launch or jobs. Do not relaunch after an observation timeout.')
    os.umask(0o077)
    cmd=[sys.executable,'-B','-u','-m','experiments.recovery_ace.controller','run']
    with (root/'controller.log').open('x') as log:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
               start_new_session=True,env=dict(os.environ,PYTHONHASHSEED='20261003'))
    state,start=identity(child.pid)
    record=dict(pid=child.pid,start_ticks=start,launched_at=time.time(),command=cmd,
                runtime_sha256=hashlib.sha256((root/'runtime.json').read_bytes()).hexdigest())
    with launch.open('x') as handle:
        json.dump(record,handle,indent=2)
    print(json.dumps(record))


if __name__=='__main__':
    main()
