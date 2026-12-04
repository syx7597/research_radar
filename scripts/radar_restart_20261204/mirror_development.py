"""Back up the first domain development run and verify its completed output manifest."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path("results/radar_domain/restart_20261201_v1")
DATA = Path("data/radar_domain_recovery_v2/restart_20261201_v1")
JOBS = Path("results/agent_feedback/jobs")
JOB = "radar_restart_20261201_v1_generate_I_dev_supervised"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""): h.update(chunk)
    return h.hexdigest()


def save(value):
    path = ROOT / "development_backup_status.json"; temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n"); temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True); parser.add_argument("--control-path", required=True)
    parser.add_argument("--known-hosts", required=True); args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)
    ssh = ["ssh", "-S", args.control_path, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + args.known_hosts]
    base = args.host + ":/home/yxsong/research_radar/"
    def mirror(source, target, extra=()):
        result = subprocess.run(["rsync", "-rltz", "--partial", "--exclude=*.lock", "--exclude=*.tmp",
            *extra, "-e", shlex.join(ssh), base + str(source) + "/", str(target) + "/"],
            capture_output=True, text=True, timeout=300)
        if result.returncode not in (0, 23): raise RuntimeError(result.stderr.strip()[-500:])
    with (ROOT / "development_backup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        while time.monotonic() - start < 3 * 3600:
            try:
                mirror(ROOT, ROOT, ["--include=/tasks/", "--include=/tasks/**", "--include=/launches/", "--include=/launches/**",
                                    "--include=/run_binding.json", "--include=/freeze_record.json", "--exclude=*"])
                mirror(DATA, DATA)
                mirror(JOBS, JOBS, ["--include="+JOB+".json", "--include="+JOB+".log", "--exclude=*"])
                complete = ROOT / "tasks/generate_I_dev/complete.json"
                if complete.exists():
                    result = json.loads(complete.read_text()); expected = result["outputs_sha256"]
                    for name, digest in expected.items():
                        path = Path(name)
                        if (path.is_absolute() or ".." in path.parts
                                or not any(path.is_relative_to(p) for p in (DATA, ROOT, JOBS)) or sha(path) != digest):
                            raise ValueError("Completed model backup differs: " + name)
                    if str(DATA / "I_dev/rollouts.jsonl") not in expected:
                        raise ValueError("Completed development rollouts must be included")
                    save({"status": "completed", "observed_at": time.time(), "all_output_hashes_match": True,
                          "files_verified": len(expected), "complete_sha256": sha(complete),
                          "rollouts_sha256": expected[str(DATA / "I_dev/rollouts.jsonl")]})
                    return
                if (ROOT / "tasks/generate_I_dev/failed.json").exists():
                    save({"status": "task_failed", "observed_at": time.time(), "partial_files_preserved": True}); return
                save({"status": "watching", "observed_at": time.time(), "task": "generate_I_dev"})
            except Exception as error:
                save({"status": "retrying_backup", "observed_at": time.time(), "error": str(error)})
            time.sleep(30)
        save({"status": "backup_time_limit", "observed_at": time.time(), "manual_reconciliation_required": True})


if __name__ == "__main__": main()
