"""Mirror the explicit same-state operational repair and verify completed result bytes locally."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import time


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--control-path", required=True)
    parser.add_argument("--known-hosts", required=True)
    args = parser.parse_args()
    root = args.root
    if root.is_absolute() or ".." in root.parts or not root.name.startswith("same_state_recheck_"):
        raise ValueError("Use the registered project-relative evaluation root")
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "local_repair_mirror.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ssh = ["ssh", "-S", args.control_path, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + args.known_hosts]
    remote_project = "/home/yxsong/research_radar"
    started = time.monotonic()
    state_path = root / "local_repair_mirror_status.json"
    plan_sha = sha(root / "plan.json")
    while time.monotonic() - started < 8 * 3600:
        try:
            subprocess.run(["rsync", "-rltz", "--partial", "--exclude=*.lock", "--exclude=*.tmp",
                            "-e", shlex.join(ssh), args.host + ":" + remote_project + "/" + str(root) + "/",
                            str(root) + "/"], check=True, timeout=600)
            subprocess.run(["rsync", "-rltz", "--include=" + root.name + "_*.json",
                            "--include=" + root.name + "_*.log", "--exclude=*", "-e", shlex.join(ssh),
                            args.host + ":" + remote_project + "/results/agent_feedback/jobs/",
                            "results/agent_feedback/jobs/"], check=True, timeout=120)
            assert sha(root / "plan.json") == plan_sha
            remote_state = json.loads((root / "repair_sequence_status.json").read_text())
            status = {"status": "watching", "observed_at": time.time(),
                      "remote_status": remote_state["status"], "phase": remote_state["phase"]}
            if remote_state["status"] in {"completed", "failed"}:
                script = ("from pathlib import Path; import hashlib,json; p=Path(" + repr(remote_project + "/" + str(root)) + "); "
                          "files=[f for f in p.rglob('*') if f.is_file() and f.suffix in {'.json','.jsonl','.csv'}]; "
                          "print(json.dumps({str(f.relative_to(p)):hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in files}))")
                command = "/usr/bin/python3 -c " + shlex.quote(script)
                hashes = json.loads(subprocess.check_output([*ssh, args.host, command], text=True, timeout=180))
                for name, expected in hashes.items():
                    rel = PurePosixPath(name)
                    if rel.is_absolute() or ".." in rel.parts or sha(root / rel) != expected:
                        raise ValueError("Completed result mirror differs: " + name)
                status.update(status=remote_state["status"], final_result_hashes=hashes,
                              all_result_hashes_match=True, plan_sha256=plan_sha)
                state_path.write_text(json.dumps(status, indent=2) + "\n")
                return
            state_path.write_text(json.dumps(status, indent=2) + "\n")
        except Exception as error:
            state_path.write_text(json.dumps({"status": "retrying_mirror", "observed_at": time.time(),
                                              "error": str(error)}, indent=2) + "\n")
        time.sleep(30)
    state_path.write_text(json.dumps({"status": "mirror_time_limit", "manual_check_required": True}) + "\n")


if __name__ == "__main__":
    main()
