"""Prepare and collect fresh training histories on the historical failure subset."""
import json
import os
import pwd
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from experiments.agent_feedback.download_weights import sha

DATA = Path("data/dag_training_20261230")
JOBS = Path("results/agent_feedback/jobs")
NAME = "dag_1230_v1_"
SLICES = [(0,168), (168,168), (336,168), (504,154)]
REBUILD = Path("results/agent_feedback/rebuild_20261130_v2")
I = REBUILD/"I/model"
PYTHON = sys.executable
QUESTIONS = DATA/"train_questions.jsonl"
BASE = "models/qwen2.5-3b-instruct"


def read(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def write(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare():
    root = Path("data/agent_feedback")
    golden = root/"train.gold.jsonl"
    ledger = root/"recovery.audit.jsonl"
    assert sha(golden) == "2c1d811e95c17a58000bff0aa601b5fa7e2d6337aab58685aebd86ff50f8896c"
    assert sha(ledger) == "af439cd94d15a4d60ace3d4540796367f9ae35412bec1d20da34a7988b6881bd"
    assert sha(I/"adapter_model.safetensors") == "6803d9629a6e2fcd8f8421ff63bfef3c8b9ac1eba27ebda50bf33a16e3fcc591"
    assert sha(Path("experiments/agent_feedback/inference.py")) == "c16a656cb971b38c3edd723b970662b198b5805b697fa13fd05def1319fffa28"
    rows = []
    for g, a in zip(read(golden), read(ledger), strict=True):
        assert g["id"] == a["id"]
        if a.get("free_run_failed") is True and a.get("reason") != "reference_answer_mismatch":
            rows.append(dict(id=g["id"], question=g["question"]))
    assert len(rows) == len(set(r["id"] for r in rows)) == 658
    DATA.mkdir(parents=True, exist_ok=True)
    if QUESTIONS.exists():
        assert read(QUESTIONS) == rows
    else:
        write(QUESTIONS,rows)
    print("Training only",len(rows),sha(QUESTIONS),flush=True)


def idle():
    def query(s):
        return subprocess.check_output(["nvidia-smi",s,"--format=csv,noheader,nounits"],text=True).strip()
    rows = query("--query-gpu=index,memory.used,utilization.gpu").splitlines()
    print("GPU check",rows,flush=True)
    return (len(rows)==4 and not query("--query-compute-apps=pid") and
            all(int(r.split(",")[1]) < 512 and int(r.split(",")[2]) <= 5 for r in rows))


def supervise(gpu, tag, cap, command):
    return subprocess.run([PYTHON,"-B","-u","-m","experiments.agent_feedback.run_job",
                           "--name",NAME+tag,"--gpus",str(gpu),"--max-hours",str(cap),"--",
                           PYTHON,"-B","-u",*command], check=True).returncode


def collect(i):
    offset, count = SLICES[i]
    return supervise(i,f"collect_{i}",0.48,["-m","experiments.agent_feedback.inference",
            "generate","--model",BASE,"--adapter",str(I),"--questions",str(QUESTIONS),
            "--offset",str(offset),"--limit",str(count),"--batch-size","8",
            "--output",str(DATA/f"collector_{i}.jsonl")])


if __name__ == "__main__":
    if not __debug__ or os.getuid()==0:
        raise RuntimeError("Requires checks and ordinary account")
    os.umask(0o077)
    prepare()
    if sys.argv[1:] == ["--launch"]:
        assert pwd.getpwuid(os.getuid()).pw_name == "yxsong"
        assert idle() and not any(JOBS.glob(NAME+"*.json"))
        with ThreadPoolExecutor(4) as pool:
            print(list(pool.map(collect, range(4))),flush=True)
