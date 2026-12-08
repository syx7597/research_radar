"""Mirror this complete 108-question attempt and verify its terminal artifacts."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path("results/radar_domain/discovery_tail_20261208_v1")
DATA=Path("data/radar_domain_recovery_v2/discovery_tail_20261208_v1")
JOBS=Path("results/agent_feedback/jobs")
JOB_NAMES=["radar_domain_discovery_tail_20261208_v1_"+name+"_outer" for name in ("part0","part1")]
LEDGER=Path("results/radar_domain/table_runtime_v1/gpu_budget.json")

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()

def save(record):
    path=ROOT/"local_mirror_status.json";tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n");tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--host",required=True);p.add_argument("--control-path",required=True);p.add_argument("--known-hosts",required=True);a=p.parse_args()
    ssh=["ssh","-S",a.control_path,"-o","BatchMode=yes","-o","ConnectTimeout=10","-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+a.known_hosts]
    base=a.host+":/home/yxsong/research_radar/"
    ROOT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    def sync(source,destination,extra=()):
        command=["rsync","-rltz","--partial","--exclude=*.lock","--exclude=*.tmp",*extra,"-e",shlex.join(ssh),base+source,destination]
        result=subprocess.run(command,capture_output=True,text=True,timeout=300)
        if result.returncode not in (0,23):raise RuntimeError(result.stderr[-400:])
    with (ROOT/"local_mirror.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);begin=time.monotonic()
        while time.monotonic()-begin<2*3600:
            try:
                sync(str(ROOT)+"/",str(ROOT)+"/");sync(str(DATA)+"/",str(DATA)+"/")
                sync(str(JOBS)+"/",str(JOBS)+"/",[*("--include="+name+".json" for name in JOB_NAMES),"--exclude=*"])
                sync(str(LEDGER),str(LEDGER))
                complete=ROOT/"complete.json"
                if complete.exists():
                    inputs={**json.loads((ROOT/"tails.complete.json").read_text())["outputs_sha256"],**json.loads(complete.read_text())["outputs_sha256"]}
                    source_bindings=json.loads((ROOT/"plan.json").read_text())["inputs_sha256"]
                    for name,expected in inputs.items():
                        path=Path(name)
                        local_output=any(path.is_relative_to(x) for x in (ROOT,DATA,JOBS))
                        bound_source=source_bindings.get(name)==expected
                        if (path.is_absolute() or ".." in path.parts or not (local_output or bound_source) or sha(path)!=expected):raise ValueError("Completed tail copy differs: "+name)
                    save({"status":"completed","observed_at":time.time(),"files_verified":len(inputs),"all_output_hashes_match":True,"complete_sha256":sha(complete)});return
                status=ROOT/"status.json"
                if (ROOT/"failed.json").exists() or status.exists() and json.loads(status.read_text()).get("status")=="failed":
                    save({"status":"failed","observed_at":time.time(),"partial_artifacts_preserved":True});return
                save({"status":"watching","observed_at":time.time()})
            except Exception as error:save({"status":"retrying","observed_at":time.time(),"error":str(error)})
            time.sleep(30)
        save({"status":"mirror_time_limit","manual_reconciliation_required":True})

if __name__=="__main__":main()
