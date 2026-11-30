"""Task-bounded local checkpoint mirroring over an already authenticated SSH master."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--control-path", required=True)
    parser.add_argument("--known-hosts", required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan["output_root"])
    process_lock = (root / "local_backup_watcher.lock").open("a")
    fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    remote_root = plan["remote_project"]
    ssh = ["ssh", "-S", args.control_path, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + args.known_hosts]
    tasks = {t["name"]: t for t in plan["tasks"]}
    verified = set()
    started = time.time()
    watcher = root / "local_backup_watcher.json"
    while time.time() - started < (plan["wall_limit_hours"] + 1) * 3600:
        try:
            command = "cat " + shlex.quote(remote_root + "/" + str(root / "controller_status.json"))
            raw = subprocess.check_output([*ssh, args.host, command], text=True, timeout=30)
            state = json.loads(raw)
            if state["plan_sha256"] != sha(args.plan):
                raise ValueError("Remote reconstruction plan identity differs")
            (root / "remote_controller_status.json").write_text(json.dumps(state, indent=2) + "\n")
            subprocess.run(["rsync", "-rltz", "--include=" + plan["job_prefix"] + "*.json",
                            "--include=" + plan["job_prefix"] + "*.log", "--exclude=*",
                            "-e", shlex.join(ssh), args.host + ":" + remote_root + "/results/agent_feedback/jobs/",
                            "results/agent_feedback/jobs/"], check=True, timeout=120)
            for name, row in state.get("models", {}).items():
                if name not in {"I", "A1", "C1", "A2", "C2"} or name in verified:
                    continue
                if row.get("status") not in {"awaiting_local_backup", "completed"}:
                    continue
                destination = Path(tasks[name]["output"])
                destination.mkdir(parents=True, exist_ok=True)
                remote = args.host + ":" + remote_root + "/" + str(destination) + "/"
                rsync = ["rsync", "-rltz", "--partial", "--include=model/", "--include=model/***",
                         "--include=input_manifest.json", "--include=run_result.json",
                         "--include=artifact_manifest.json", "--exclude=*", "-e", shlex.join(ssh),
                         remote, str(destination) + "/"]
                subprocess.run(rsync, check=True, timeout=1200)
                manifest_path = destination / "artifact_manifest.json"
                manifest = json.loads(manifest_path.read_text())
                identity = sha(manifest_path)
                if identity != row["artifact_manifest_sha256"] or manifest["model"] != name:
                    raise ValueError("Checkpoint manifest identity differs")
                for item in manifest["files"]:
                    rel = PurePosixPath(item["path"])
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError("Invalid artifact path")
                    path = destination / rel
                    if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
                        raise ValueError("Local checkpoint verification failed: " + str(path))
                ack = {"model": name, "verified": True, "artifact_manifest_sha256": identity,
                       "verified_files": len(manifest["files"]), "verified_at": time.time()}
                (destination / "backup_verification.json").write_text(json.dumps(ack, indent=2) + "\n")
                target = remote_root + "/" + str(root / "backup_acks" / (name + ".json"))
                receiver = ("import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
                            "v=json.load(sys.stdin); p.parent.mkdir(parents=True,exist_ok=True); "
                            "old=json.loads(p.read_text()) if p.exists() else None; "
                            "assert old is None or (old.get('verified') is True and "
                            "old['model']==v['model'] and old['artifact_manifest_sha256']==v['artifact_manifest_sha256']); "
                            "tmp=p.with_suffix('.incoming'); tmp.write_text(json.dumps(old or v,indent=2)+'\\n'); tmp.replace(p)")
                cmd = "/usr/bin/python3 -c " + shlex.quote(receiver) + " " + shlex.quote(target)
                subprocess.run([*ssh, args.host, cmd], input=json.dumps(ack), text=True, check=True, timeout=30)
                verified.add(name)
                print(json.dumps({"backed_up": name, "files": len(manifest["files"]), "at": time.time()}), flush=True)
            watcher.write_text(json.dumps({"status": "watching", "heartbeat_at": time.time(),
                                          "verified_models": sorted(verified)}, indent=2) + "\n")
            if state["status"] in {"completed", "failed", "controller_error", "waiting_for_manual_resume"}:
                watcher.write_text(json.dumps({"status": state["status"], "finished_at": time.time(),
                                              "verified_models": sorted(verified)}, indent=2) + "\n")
                return
        except Exception as error:
            watcher.write_text(json.dumps({"status": "retrying_connection_or_backup", "heartbeat_at": time.time(),
                                          "error": str(error), "verified_models": sorted(verified)}, indent=2) + "\n")
            print(json.dumps({"backup_retry": str(error), "at": time.time()}), flush=True)
        time.sleep(30)
    watcher.write_text(json.dumps({"status": "watcher_time_limit", "verified_models": sorted(verified)}) + "\n")


if __name__ == "__main__":
    main()
