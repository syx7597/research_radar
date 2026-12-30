"""One bounded sequence, from completed training-only collection to paired scoring.

On the Linux project host, run with PYTHONHASHSEED=20261003 and the project venv.
GPU jobs use the project's original supervisor. Never overwrite a prior run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

from experiments.dag_training.collect import (
    BASE, DATA, JOBS, NAME, PYTHON, REBUILD, SLICES, idle, read, sha, supervise, write)

RESULTS = Path("results/agent_feedback/dag_training_20261230")
EVAL = DATA/"evaluation"
TRAIN = DATA/"training"
STATES = EVAL/"states.jsonl"
GOLD = EVAL/"gold.jsonl"
SFT = "scripts/model_rebuild_compat_20261130/train_entry.py"
# Round up the larger of the historical charge and the actual ledger.
PRIOR = 66.172127
PLAN = (("G",1),("L",1),("G",2),("L",2))
SEEDS = {1:20261003,2:20261004}
PINS = {
    STATES:"bd920e284734e5ff298d18f8aaa28a7da2e46e3611dc3eb9405f9e918a804471",
    GOLD:"7fa725090b92a159c8a50e6b6c49646476ff8c92165acdb2c1a983e9c64699ab",
    REBUILD/"C1/model/adapter_model.safetensors":"c1d349c81f4faaab7f37e2962bf7b0be20e7042c8eaf9c2d2ff5d56f19584531",
    REBUILD/"C2/model/adapter_model.safetensors":"5e58656e91e7529481f428ff101f114f957b42b2f70e8ab72f2ae4a59c04961a",
    Path(SFT):"ea8bf0b78005899908ccebad9c2609401edcef32be114d395efdfaf54ededc08",
    Path("experiments/agent_feedback/train_sft.py"):"ea8259f783825f1e7733a8fb147f980a70d698766bb501d8ee9e3a26193c008e",
    Path("experiments/agent_feedback/run_job.py"):"8e1b06613ec2bf9ac9c8f209c66bc576585d520dfdef4715b283f52e23405b66",
    Path("experiments/agent_feedback/training_data.py"):"f65cee1dc9b71cd85f472aa287affc78d5fd69b3c83f12af6471738d76a3241e",
}
SOURCES = [*Path("experiments/dag_training").glob("*.py"),RESULTS/"protocol.md",
           RESULTS/"run_plan.md",Path("experiments/recovery_ace/repair_dag.py")]


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def job(tag):
    return load(JOBS/(NAME+tag+".json"))


def budget():
    older, current = 0.,0.
    for p in JOBS.glob("*.json"):
        item = load(p)
        if item["finished_at"] is None:
            raise RuntimeError("Unfinished job: "+p.name)
        hrs = (item["finished_at"]-item["started_at"])*len(item["gpus"])/3600
        assert hrs>=0
        if p.name.startswith(NAME):
            current += hrs
        else:
            older += hrs
    return dict(previous_hours=older, prior_floor=PRIOR, round_hours=current,
                remaining=72-max(older,PRIOR)-current)


def stage(label, **args):
    entry = dict(stage=label, time=time.time(), **args)
    with (DATA/"stages.jsonl").open("a") as f:
        f.write(json.dumps(entry)+"\n")
    print(json.dumps(entry),flush=True)


def cpu(cmd):
    subprocess.run([PYTHON,"-B","-u",*cmd], check=True,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",
                            HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false"))


def verify():
    assert {k:sha(k) for k in PINS} == PINS
    hashes = {str(p):sha(p) for p in SOURCES}
    assert len(read(STATES))==len(read(GOLD))==755
    return hashes


def available():
    for _ in range(24):
        if idle():
            return True
        time.sleep(10)
    return False


def wave(tasks,hours,pins):
    assert verify() == pins
    assert hours > 0 and budget()["remaining"] > len(tasks)*hours+.02
    assert not any((JOBS/(NAME+tag+".json")).exists() for tag,_ in tasks)
    assert available(), "Another process is using a GPU"
    stage(tasks[0][0].split("_")[0], tasks=[t for t,_ in tasks], max_hours_each=hours,
          budget=budget())
    with ThreadPoolExecutor(len(tasks)) as pool:
        futures = [pool.submit(supervise,gpu,tag,hours,cmd) for gpu,(tag,cmd) in enumerate(tasks)]
        for f in futures:
            f.result()
    for tag,_ in tasks:
        assert job(tag)["status"]=="completed" and job(tag)["returncode"]==0


def training(arm,i,tokenize=False):
    out = DATA/("tokens_"+arm if tokenize else arm+str(i))
    return [SFT,"--adapter",str(REBUILD/f"C{i}/model"),"--model",BASE,
            "--data",str(TRAIN/f"{arm}.jsonl"),"--output",str(out),
            "--batch-size","2","--accumulation","8","--learning-rate","0.0001",
            "--epochs","1","--seed",str(SEEDS[i])]+(["--tokenize-only"] if tokenize else [])


def check_training():
    report = load(TRAIN/"summary.json")
    models = {}
    for arm,i in PLAN:
        name = arm+str(i)
        folder = DATA/name
        stats = load(folder/"run_result.json")
        meta = load(folder/"input_manifest.json")
        cache = load(DATA/("tokens_"+arm)/"input_manifest.json")
        assert stats["status"]=="completed" and stats["gpu_count"]==1
        assert stats["seed"]==SEEDS[i] and meta["examples"]==report["records"]
        assert stats["actual_supervised_tokens"]==meta["supervised_tokens"]
        assert stats["actual_input_tokens"]==meta["input_tokens"]
        assert meta["token_cache_sha256"]==cache["token_cache_sha256"]
        assert stats["data_sha256"]==report["input_and_corpus_hashes"][arm+".jsonl"]
        assert stats["microbatches"]==math.ceil(meta["examples"]/2)
        assert math.isfinite(stats["metrics"]["train_loss"]) and stats["metrics"]["epoch"]==1.0
        expected_steps = math.ceil(meta["examples"]/16)
        state = load(folder/f"checkpoint-{expected_steps}/trainer_state.json")
        assert state["global_step"]==expected_steps
        trained = sha(folder/"model/adapter_model.safetensors")
        assert trained not in PINS.values()
        models[name] = dict(weights=trained,global_step=expected_steps,supervision=meta["supervised_tokens"],
                            tokens=meta["input_tokens"],data_sha256=stats["data_sha256"],
                            seconds=stats["seconds"],training_loss=stats["metrics"]["train_loss"])
    assert len({r["weights"] for r in models.values()})==4
    return models


def predict(name,adapter,source):
    return ["-m","experiments.dag_training.generate","--states",str(source),
            "--adapter",str(adapter),"--batch-size","8","--output",str(DATA/(name+".jsonl"))]


def check_result(name,source,n,expected):
    runtime = load(DATA/(name+".runtime.json"))
    path = DATA/(name+".jsonl")
    assert runtime["status"]=="completed" and runtime["totals"]["rows"]==n
    assert sha(source)==runtime["states_sha256"] and runtime["adapter_sha256"]==expected
    assert runtime["predictions_sha256"]==sha(path) and runtime["batch_size"]==8
    assert [x["id"] for x in read(path)] == [x["id"] for x in read(source)]


def compare(states,gold,a,b,out):
    cpu(["-m","experiments.dag_training.score","--states",str(states),"--gold",str(gold),
         "--pairs",*[f"{SEEDS[i]}={DATA}/{a}{i}.jsonl,{DATA}/{b}{i}.jsonl" for i in SEEDS],
         "--out",str(DATA/out)])


def run():
    pins = verify()
    save(DATA/"run.json",dict(pid=os.getpid(),code=pins,started=time.time()))
    stage("waiting_for_collection")
    while True:
        jobs = [job(f"collect_{i}") for i in range(len(SLICES))]
        assert all(j["status"] in ("running","starting","completed") for j in jobs)
        if all(j["status"]=="completed" and j["returncode"]==0 for j in jobs):
            break
        assert all(j["finished_at"] or time.time()-j["heartbeat_at"]<120 for j in jobs)
        time.sleep(12)
    assert pins == verify()
    stage("build_training_corpus",budget=budget())
    cpu(["-m","experiments.dag_training.corpus"])
    stage("tokenize",corpus=load(TRAIN/"summary.json"))
    # One tokenizer process per corpus; avoid racing on a shared cache name.
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(cpu,[training(a,1,True) for a in ("G","L")]))
    wave([(f"train_{a}{i}",training(a,i)) for a,i in PLAN],0.34,pins)
    models = check_training()
    save(DATA/"models.json",models)
    stage("trained",models=models)
    cap = min(1.15,(budget()["remaining"]-.06)/4)
    wave([(f"predict_{n}",predict(n,DATA/n/"model",STATES)) for n in models],cap,pins)
    for name, model in models.items():
        check_result(name,STATES,755,model["weights"])
    stage("predicted",budget=budget())
    optional = budget()["remaining"]>=.75 and idle()
    if optional:
        for p in (STATES,GOLD):
            write(DATA/("anchor_"+p.name),read(p)[:256])
        states, gold = DATA/"anchor_states.jsonl", DATA/"anchor_gold.jsonl"
        assert {r["group"] for r in read(gold)}=={"normal","reverse"}
        wave([(f"anchor_C{i}",predict(f"C{i}",REBUILD/f"C{i}/model",states)) for i in SEEDS],.35,pins)
        for i in SEEDS:
            check_result(f"C{i}",states,256,PINS[REBUILD/f"C{i}/model/adapter_model.safetensors"])
    stage("scoring",baseline_included=optional)
    compare(STATES,GOLD,"G","L","G_vs_L")
    if optional:
        for name in models:
            write(DATA/(name+"_part.jsonl"),read(DATA/(name+".jsonl"))[:256])
        for a in ("G","L"):
            cpu(["-m","experiments.dag_training.score","--states",str(states),"--gold",str(gold),
                 "--pairs",*[f"{SEEDS[i]}={DATA}/{a}{i}_part.jsonl,{DATA}/C{i}.jsonl" for i in SEEDS],
                 "--out",str(DATA/(a+"_vs_C"))])
    stage("complete",budget=budget(),baseline_included=optional)


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--launch",action="store_true")
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="20261003":
        raise RuntimeError("Require PYTHONHASHSEED=20261003 and runtime checks")
    if arg.parse_args().launch:
        assert pwd.getpwuid(os.getuid()).pw_name=="yxsong" and os.getuid()!=0
        os.umask(0o077)
        try:
            run()
        except Exception as exc:
            stage("stopped",error=repr(exc))
            raise
    else:
        print(json.dumps(verify()))
