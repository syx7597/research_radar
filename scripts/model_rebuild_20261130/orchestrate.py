"""Recreate five registered adapters, with bounded jobs and verified local backups."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def idle_devices():
    raw = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=20)
    available = []
    for index, gpu in enumerate(ET.fromstring(raw).findall("gpu")):
        memory = gpu.findtext("fb_memory_usage/used", "N/A").split()[0]
        usage = gpu.findtext("utilization/gpu_util", "N/A").split()[0]
        computing = any("C" in p.findtext("type", "") for p in gpu.findall("processes/process_info"))
        if (gpu.findtext("gpu_recovery_action") == "None" and memory.isdigit()
                and usage.isdigit() and int(memory) <= 128 and int(usage) <= 5 and not computing):
            available.append(index)
    return available


def artifact_manifest(task, plan):
    output = Path(task["output"])
    result = read(output / "run_result.json")
    inputs = read(output / "input_manifest.json")
    expected = task["expected"]
    if result["status"] != "completed" or result["gpu_count"] != 1:
        raise ValueError("Unexpected training terminal state")
    if not math.isfinite(result["metrics"]["train_loss"]):
        raise ValueError("Non-finite training loss")
    for name in ["examples", "input_tokens", "supervised_tokens", "token_cache_sha256"]:
        if inputs[name] != expected[name]:
            raise ValueError("Training input differs: " + name)
    if result["actual_supervised_tokens"] != expected["actual_supervised_tokens"]:
        raise ValueError("Actual supervised-token count differs")
    if result["actual_input_tokens"] != expected["actual_input_tokens"]:
        raise ValueError("Actual input-token count differs")
    if result["data_sha256"] != plan["inputs_sha256"][task["data"]]:
        raise ValueError("Training data identity differs")
    if result["script_sha256"] != plan["inputs_sha256"]["experiments/agent_feedback/train_sft.py"]:
        raise ValueError("Trainer identity differs")
    required = [output / "model/adapter_model.safetensors", output / "model/adapter_config.json"]
    if not all(p.is_file() for p in required):
        raise ValueError("Completed adapter files missing")
    files = sorted(p for p in (output / "model").rglob("*") if p.is_file())
    files += [output / "input_manifest.json", output / "run_result.json"]
    records = [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in files]
    old = task["old_adapter_sha256"]
    manifest = {"schema": "recreated_adapter_artifact_v1", "model": task["name"],
                "output": str(output), "files": records,
                "old_adapter_sha256": old,
                "new_adapter_sha256": sha(required[0]),
                "adapter_bytes_match_old": sha(required[0]) == old,
                "training_result_validated": True,
                "identity_rule": "New run identity retained; historical outputs are unchanged."}
    save(output / "artifact_manifest.json", manifest)
    return sha(output / "artifact_manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == plan["account"]
    assert sys.platform == "linux" and sys.version_info[:2] == (3, 10)
    root = Path(plan["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / "controller_status.json"
    if status_path.exists():
        raise FileExistsError("Reconcile existing controller state before any restart")
    status = {"schema": "adapter_recreation_controller_v1", "status": "preflight",
              "phase": "input_identity", "plan_sha256": sha(args.plan),
              "controller_pid": os.getpid(), "started_at": time.time(), "models": {}}
    processes = {}
    tasks = {t["name"]: t for t in plan["tasks"]}
    active_gpus = {}

    def publish():
        status["heartbeat_at"] = time.time()
        save(status_path, status)

    def launch(task, gpu):
        job = Path("results/agent_feedback/jobs") / (task["job_name"] + ".json")
        if job.exists() or Path(task["output"]).exists():
            raise FileExistsError("Keep prior run artifacts: " + task["name"])
        cmd = [sys.executable, "-u", "-m", "experiments.agent_feedback.run_job",
               "--name", task["job_name"], "--gpus", str(gpu),
               "--max-hours", str(task["max_gpu_hours"]), "--", *task["command"]]
        processes[task["name"]] = subprocess.Popen(cmd)
        active_gpus[task["name"]] = gpu
        status["models"][task["name"]] = {"status": "running", "gpu": gpu,
                                             "job_path": str(job), "output": task["output"]}
        publish()

    try:
        for path, expected in plan["inputs_sha256"].items():
            if sha(path) != expected:
                raise ValueError("Changed input: " + path)
        for path, expected in plan["implementation_sha256"].items():
            if sha(path) != expected:
                raise ValueError("Changed reconstruction helper: " + path)
        token = read(plan["token_preflight"])
        for key in ["examples", "input_tokens", "supervised_tokens", "token_cache_sha256"]:
            if token[key] != tasks["I"]["expected"][key]:
                raise ValueError("Initial token preflight differs: " + key)
        if plan["documented_prior_gpu_hours"] + plan["round_cap_gpu_hours"] > 72:
            raise ValueError("Insufficient remaining project budget")
        if sum(t["max_gpu_hours"] for t in tasks.values()) > plan["round_cap_gpu_hours"] - 0.1:
            raise ValueError("Per-job ceilings exceed the round allowance")
        status.update(status="running", phase="smoke_then_initial")
        publish()
        while True:
            if time.time() - status["started_at"] > plan["wall_limit_hours"] * 3600:
                if processes:
                    status["stop_new_launches"] = "wall_limit; existing bounded jobs retain their own supervisors"
                else:
                    status.update(status="waiting_for_manual_resume", phase="wall_limit")
                    publish()
                    return
            for name, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                task = tasks[name]
                row = status["models"][name]
                row["returncode"] = code
                if code:
                    row["status"] = "failed"
                elif name == "smoke":
                    result = read(Path(task["output"]) / "run_result.json")
                    smoke_inputs = read(Path(task["output"]) / "input_manifest.json")
                    passed = (result["status"] == "completed" and result["gpu_count"] == 1
                              and smoke_inputs["examples"] == 2 and result["microbatches"] > 0
                              and result["actual_supervised_tokens"] > 0
                              and math.isfinite(result["metrics"]["train_loss"])
                              and (Path(task["output"]) / "model/adapter_model.safetensors").is_file())
                    row["status"] = "passed" if passed else "failed"
                else:
                    try:
                        row["artifact_manifest_sha256"] = artifact_manifest(task, plan)
                        row["status"] = "awaiting_local_backup"
                    except Exception as error:
                        row.update(status="failed", error=f"{type(error).__name__}: {error}")
                del processes[name]
                del active_gpus[name]
                publish()
            for name, row in status["models"].items():
                if row["status"] != "awaiting_local_backup":
                    continue
                ack = root / "backup_acks" / (name + ".json")
                if ack.exists():
                    value = read(ack)
                    if (value.get("verified") is True and value.get("artifact_manifest_sha256")
                            == row["artifact_manifest_sha256"]):
                        row.update(status="completed", local_backup_verified=True)
                        publish()
            failed = any(v["status"] == "failed" for v in status["models"].values())
            backup_pending = any(v["status"] == "awaiting_local_backup" for v in status["models"].values())
            if failed:
                status["phase"] = "failure_preserved; finish_and_archive_already_running_jobs"
                if not processes and not backup_pending:
                    status["status"] = "failed"
                    publish()
                    return
            elif all(status["models"].get(n, {}).get("status") == "completed"
                     for n in ["I", "A1", "C1", "A2", "C2"]):
                status.update(status="completed", phase="five_adapters_recreated_and_backed_up")
                status["finished_at"] = time.time()
                publish()
                return
            elif not status.get("stop_new_launches"):
                eligible = []
                if "smoke" not in status["models"]:
                    eligible = ["smoke"]
                elif status["models"]["smoke"]["status"] == "passed" and "I" not in status["models"]:
                    eligible = ["I"]
                elif status["models"].get("I", {}).get("status") == "completed":
                    status["phase"] = "paired_continuations"
                    eligible = [n for n in ["A1", "C1", "A2", "C2"] if n not in status["models"]]
                if eligible:
                    free = [g for g in idle_devices() if g not in active_gpus.values()]
                    for name, gpu in zip(eligible, free):
                        launch(tasks[name], gpu)
            publish()
            time.sleep(5)
    except BaseException as error:
        status.update(status="controller_error", error=f"{type(error).__name__}: {error}",
                      running_supervisors={n: p.pid for n, p in processes.items()})
        publish()
        raise


if __name__ == "__main__":
    main()
