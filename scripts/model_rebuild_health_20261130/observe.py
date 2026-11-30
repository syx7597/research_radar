"""Observe the frozen reconstruction controller; never schedule or acknowledge jobs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time


POLL_SECONDS = 30
STALL_SECONDS = 180

# This source executes remotely using only file reads, hashing and account checks.
# No helper is installed remotely; the existing controller and jobs are untouched.
REMOTE_READER = r'''
import hashlib,json,os,pathlib,pwd,sys
request=json.loads(sys.argv[1])
project=pathlib.Path(request['project'])
def checked(relative):
    rel=pathlib.PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError('Invalid relative path')
    value=project
    for part in rel.parts:
        value=value/part
        if value.is_symlink():
            raise ValueError('Symlink is outside this backup contract: '+str(value))
    if not value.resolve().is_relative_to(project.resolve()):
        raise ValueError('Path escaped project')
    return value
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()
plan_path=checked(request['plan'])
if sha(plan_path)!=request['plan_sha256']:
    raise ValueError('Remote plan identity differs')
plan=json.loads(plan_path.read_text())
if os.geteuid()==0 or pwd.getpwuid(os.geteuid()).pw_name!=plan['account']:
    raise ValueError('Unexpected remote account')
if str(project)!=plan['remote_project']:
    raise ValueError('Remote project differs')
tasks={x['name']:x for x in plan['tasks']}
def job_for(task):
    path=checked('results/agent_feedback/jobs/'+task['job_name']+'.json')
    return json.loads(path.read_text()) if path.is_file() else None
if request['operation']=='snapshot':
    path=checked(plan['output_root']+'/controller_status.json')
    controller=json.loads(path.read_text()) if path.is_file() else None
    if controller is not None and controller.get('plan_sha256')!=request['plan_sha256']:
        raise ValueError('Controller plan identity differs')
    result={'controller':controller,'jobs':{n:job_for(t) for n,t in tasks.items()}}
elif request['operation']=='backup_manifest':
    name=request['model']
    task=tasks[name]
    job=job_for(task)
    if not job or job.get('status')!='completed' or job.get('returncode')!=0 or job.get('finished_at') is None:
        raise ValueError('Job is not successfully terminal')
    if job.get('name')!=task['job_name'] or job.get('command')!=task['command'] or job.get('user')!=plan['account']:
        raise ValueError('Job identity differs')
    output=checked(task['output'])
    model=checked(task['output']+'/model')
    paths=[checked(task['output']+'/input_manifest.json'),checked(task['output']+'/run_result.json')]
    if not model.is_dir():
        raise ValueError('Missing model directory')
    for path in sorted(model.rglob('*')):
        checked(str(path.relative_to(project)))
        if path.is_file(): paths.append(path)
    required={model/'adapter_model.safetensors',model/'adapter_config.json'}
    if not required.issubset(set(paths)):
        raise ValueError('Missing adapter files')
    run=json.loads(paths[1].read_text())
    inputs=json.loads(paths[0].read_text())
    result={'schema':'exception_takeover_remote_files_v1','model':name,
            'output':task['output'],'plan_sha256':request['plan_sha256'],
            'job':job,'run_result':run,'input_manifest':inputs,
            'files':[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]}
else:
    raise ValueError('Unsupported read operation')
print(json.dumps(result,ensure_ascii=False,sort_keys=True))
'''


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def relative_path(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("Unsafe relative path: " + value)
    return path


def safe_local(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Local path escaped observer directory")
    current = path
    while current != root.parent:
        if current.is_symlink():
            raise ValueError("Refuse local symlink: " + str(current))
        if current == root:
            break
        current = current.parent
    return path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".incoming")
    if temporary.is_symlink() or path.is_symlink():
        raise ValueError("Refuse state symlink")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


class HeartbeatWatch:
    """Elapsed time uses one local clock; no remote wall-clock subtraction."""

    def __init__(self):
        self.key = None
        self.unchanged_since = None
        self.last_success = None

    def observe(self, controller, now):
        self.last_success = now
        if controller is None:
            key = ("missing",)
        else:
            key = (controller.get("controller_pid"), controller.get("started_at"),
                   controller.get("heartbeat_at"))
        if self.unchanged_since is None or key != self.key:
            self.key, self.unchanged_since = key, now
        elapsed = now - self.unchanged_since
        return {"heartbeat_unchanged_seconds": round(elapsed, 3),
                "stalled": elapsed >= STALL_SECONDS}


def validate_plan(plan):
    project = PurePosixPath(plan["remote_project"])
    if not project.is_absolute() or ".." in project.parts:
        raise ValueError("Remote project must be an absolute path")
    root = relative_path(plan["output_root"])
    tasks = {}
    for task in plan["tasks"]:
        name = task["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in tasks:
            raise ValueError("Invalid or repeated model name")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", task["job_name"]):
            raise ValueError("Invalid job name")
        if relative_path(task["output"]) != root / name:
            raise ValueError("Task output is not its registered child directory")
        tasks[name] = task
    return tasks


def validate_backup_manifest(manifest, task, plan, plan_hash):
    if (manifest.get("plan_sha256") != plan_hash or manifest.get("model") != task["name"]
            or manifest.get("output") != task["output"]):
        raise ValueError("Backup manifest identity differs")
    job, run, inputs = manifest["job"], manifest["run_result"], manifest["input_manifest"]
    if (job.get("name") != task["job_name"] or job.get("command") != task["command"]
            or job.get("user") != plan["account"] or job.get("status") != "completed"
            or job.get("returncode") != 0 or job.get("finished_at") is None):
        raise ValueError("Backup job identity or terminal state differs")
    if (run.get("status") != "completed" or run.get("gpu_count") != 1
            or not math.isfinite(run["metrics"]["train_loss"])):
        raise ValueError("Backup training result is not completed and finite")
    if run.get("script_sha256") != plan["inputs_sha256"]["experiments/agent_feedback/train_sft.py"]:
        raise ValueError("Backup trainer identity differs")
    if "expected" in task:
        for key in ("examples", "input_tokens", "supervised_tokens", "token_cache_sha256"):
            if inputs.get(key) != task["expected"][key]:
                raise ValueError("Backup input count/hash differs: " + key)
        for key in ("actual_supervised_tokens", "actual_input_tokens"):
            if run.get(key) != task["expected"][key]:
                raise ValueError("Backup exposure differs: " + key)
        if run.get("data_sha256") != plan["inputs_sha256"][task["data"]]:
            raise ValueError("Backup data identity differs")
    seen = set()
    for item in manifest["files"]:
        rel = relative_path(item["path"])
        if str(rel) in seen or (rel.parts[0] != "model" and str(rel) not in {"input_manifest.json", "run_result.json"}):
            raise ValueError("Unexpected or duplicate backup file")
        if type(item["bytes"]) is not int or item["bytes"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("Invalid backup file hash/size")
        seen.add(str(rel))
    if not {"input_manifest.json", "run_result.json", "model/adapter_model.safetensors",
            "model/adapter_config.json"}.issubset(seen):
        raise ValueError("Backup inventory omits required files")


def verify_local_files(directory, manifest):
    for item in manifest["files"]:
        path = safe_local(directory / relative_path(item["path"]), directory)
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Local exception backup differs: " + str(path))


class Remote:
    def __init__(self, args, plan_hash, plan):
        self.args, self.plan_hash, self.plan = args, plan_hash, plan
        self.deadline = None
        self.ssh = ["ssh", "-S", args.control_path, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                    "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + args.known_hosts]

    def timeout(self, maximum):
        remaining = self.deadline - time.monotonic() if self.deadline is not None else maximum
        if remaining <= 0:
            raise TimeoutError("Observer time allowance exhausted")
        return min(maximum, remaining)

    def read(self, operation, **extra):
        request = {"operation": operation, "project": self.plan["remote_project"],
                   "plan": str(self.args.plan), "plan_sha256": self.plan_hash, **extra}
        command = "/usr/bin/python3 -c " + shlex.quote(REMOTE_READER) + " " + shlex.quote(json.dumps(request))
        text = subprocess.check_output([*self.ssh, self.args.host, command], text=True,
                                       timeout=self.timeout(300 if operation == "backup_manifest" else 30))
        return json.loads(text)

    def copy(self, task, destination):
        source = self.args.host + ":" + self.plan["remote_project"] + "/" + task["output"] + "/"
        subprocess.run(["rsync", "-rlt", "--checksum", "--partial", "--include=model/",
                        "--include=model/***", "--include=input_manifest.json", "--include=run_result.json",
                        "--exclude=*", "-e", shlex.join(self.ssh), source, str(destination) + "/"],
                       check=True, timeout=self.timeout(1200))


def exception_backup(remote, task, plan, plan_hash, backup_root, reason):
    before = remote.read("backup_manifest", model=task["name"])
    validate_backup_manifest(before, task, plan, plan_hash)
    fingerprint = identity(before)
    parent = safe_local(backup_root / task["name"], backup_root)
    parent.mkdir(parents=True, exist_ok=True)
    final = safe_local(parent / fingerprint, backup_root)
    if final.exists():
        saved = json.loads((final / "exception_backup_verification.json").read_text())
        if saved.get("remote_manifest_sha256") != fingerprint or saved.get("normal_controller_ack_sent") is not False:
            raise ValueError("Existing exception-backup identity differs")
        verify_local_files(final, before)
        return {"path": str(final), "remote_manifest_sha256": fingerprint, "verified_files": len(before["files"])}
    staging = safe_local(parent / (".incoming-" + fingerprint), backup_root)
    staging.mkdir(parents=True, exist_ok=True)
    # Reject links left by a damaged/interrupted previous local copy before rsync.
    if any(p.is_symlink() for p in staging.rglob("*")):
        raise ValueError("Symlink in local backup staging directory")
    remote.copy(task, staging)
    verify_local_files(staging, before)
    after = remote.read("backup_manifest", model=task["name"])
    if identity(after) != fingerprint:
        raise ValueError("Remote completed files changed during exception backup")
    save(staging / "remote_file_manifest.json", before)
    save(staging / "exception_backup_verification.json", {
        "schema": "exception_takeover_backup_v1", "model": task["name"], "verified": True,
        "plan_sha256": plan_hash, "remote_manifest_sha256": fingerprint,
        "verified_files": len(before["files"]), "verified_at": time.time(), "reason": reason,
        "classification": "exception_takeover_copy; manual reconciliation required",
        "normal_controller_ack_sent": False, "training_completion_claim": False})
    staging.rename(final)
    return {"path": str(final), "remote_manifest_sha256": fingerprint, "verified_files": len(before["files"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Project-relative frozen plan")
    parser.add_argument("--host", required=True)
    parser.add_argument("--control-path", required=True)
    parser.add_argument("--known-hosts", required=True)
    parser.add_argument("--max-hours", type=float, default=8, help="Observer wall-time cap, no training effect")
    args = parser.parse_args()
    relative_path(str(args.plan))
    if args.host.startswith("-") or not re.fullmatch(r"[A-Za-z0-9_.@-]+", args.host):
        parser.error("Use the registered SSH host alias or user@host")
    if not math.isfinite(args.max_hours) or args.max_hours <= 0:
        parser.error("--max-hours must be finite and positive")
    plan_hash = sha(args.plan)
    plan = json.loads(args.plan.read_text())
    tasks = validate_plan(plan)
    root = Path(plan["output_root"]) / "health_observer"
    safe_local(root, Path.cwd())
    root.mkdir(parents=True, exist_ok=True)
    lock_path = safe_local(root / "observer.lock", root)
    lock = lock_path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    backup_root = safe_local(root / "recovery_backups", root)
    backup_root.mkdir(exist_ok=True)
    remote = Remote(args, plan_hash, plan)
    watch = HeartbeatWatch()
    started = time.monotonic()
    remote.deadline = started + args.max_hours * 3600
    backup_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exception_backup")
    pending = {}
    first_attention = None
    recovered = {}
    state_path = root / "status.json"
    events = safe_local(root / "events.jsonl", root)
    last_status = None

    def publish(status, **fields):
        nonlocal last_status
        record = {"schema": "reconstruction_health_observer_v1", "status": status,
                  "observed_at": time.time(), "elapsed_seconds": round(time.monotonic() - started, 3),
                  "plan_sha256": plan_hash, "first_attention": first_attention,
                  "recovery_backups": recovered, "remote_mutations": 0, "normal_acks_sent": 0, **fields}
        save(state_path, record)
        if status != last_status:
            with events.open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        last_status = status
        print(json.dumps(record, ensure_ascii=False), flush=True)

    while time.monotonic() - started < args.max_hours * 3600:
        tick = time.monotonic()
        try:
            if sha(args.plan) != plan_hash:
                raise ValueError("Local frozen plan changed; manual reconciliation required")
            snapshot = remote.read("snapshot")
            controller, jobs = snapshot["controller"], snapshot["jobs"]
            observed = watch.observe(controller, time.monotonic())
            save(root / "last_remote_snapshot.json", snapshot)
            controller_status = controller.get("status") if controller else "missing"
            errors = {}
            for name, future in list(pending.items()):
                if future.done():
                    try:
                        recovered[name] = future.result()
                    except Exception as error:
                        errors[name] = f"{type(error).__name__}: {error}"
                    del pending[name]
            if controller_status == "completed":
                if not all(controller.get("models", {}).get(n, {}).get("status") == "completed"
                           for n in ("I", "A1", "C1", "A2", "C2")):
                    raise ValueError("Controller completed status has incomplete model rows")
                if not pending:
                    publish("completed", controller_status=controller_status, **observed)
                    backup_worker.shutdown(wait=True)
                    return 0
                publish("controller_completed_finishing_exception_copy", controller_status=controller_status,
                        active_exception_backups=sorted(pending), backup_errors=errors, **observed)
                time.sleep(min(POLL_SECONDS, max(0, remote.deadline - time.monotonic())))
                continue
            reason = ("controller_" + controller_status
                      if controller_status in {"controller_error", "failed", "waiting_for_manual_resume"}
                      else "controller_heartbeat_stalled" if observed["stalled"] else None)
            if reason and first_attention is None:
                first_attention = {"reason": reason, "observed_at": time.time()}
            if first_attention is not None:
                for name, job in jobs.items():
                    if (name in tasks and name not in recovered and name not in pending and job
                            and job.get("status") == "completed" and job.get("returncode") == 0
                            and job.get("finished_at") is not None):
                        pending[name] = backup_worker.submit(exception_backup, remote, tasks[name], plan,
                                                             plan_hash, backup_root, first_attention["reason"])
            registered = {n: j.get("status") for n, j in jobs.items() if j is not None}
            publish("attention_required" if first_attention else "watching",
                    controller_status=controller_status, jobs=registered,
                    backup_errors=errors, active_exception_backups=sorted(pending), **observed)
        except Exception as error:
            no_read_seconds = time.monotonic() - (watch.last_success if watch.last_success is not None else started)
            if no_read_seconds >= STALL_SECONDS and first_attention is None:
                first_attention = {"reason": "controller_unobservable", "observed_at": time.time()}
            publish("attention_required" if first_attention else "retrying_read",
                    error=f"{type(error).__name__}: {error}",
                    seconds_since_successful_read=round(no_read_seconds, 3))
        remaining = min(POLL_SECONDS - (time.monotonic() - tick),
                        args.max_hours * 3600 - (time.monotonic() - started))
        if remaining > 0:
            time.sleep(remaining)
    backup_worker.shutdown(wait=True, cancel_futures=True)
    for name, future in pending.items():
        if future.done() and not future.cancelled() and future.exception() is None:
            recovered[name] = future.result()
    publish("observer_time_limit", manual_takeover_required=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
