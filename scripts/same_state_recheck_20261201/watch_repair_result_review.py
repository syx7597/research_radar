"""Run the independent local recount once the complete mirror is available."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1")


def save(value):
    path = ROOT / "repair_recount_watcher_status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    with (ROOT / "repair_recount_watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / "parent_result_review.json").exists():
            raise FileExistsError("Independent result review already exists")
        started = time.monotonic()
        while time.monotonic() - started < 8 * 3600:
            try:
                mirror = json.loads((ROOT / "local_repair_mirror_status.json").read_text())
                sequence = json.loads((ROOT / "repair_sequence_status.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                save({"status": "waiting_for_mirror", "observed_at": time.time()})
                time.sleep(30)
                continue
            if mirror.get("status") == "failed" or sequence.get("status") == "failed":
                save({"status": "source_run_failed", "result_review_written": False, "observed_at": time.time()})
                return 1
            if sequence.get("phase") == "no_eligible_states":
                save({"status": "no_eligible_states", "result_review_written": False, "observed_at": time.time()})
                return 0
            if mirror.get("status") == "completed" and mirror.get("all_result_hashes_match") is True:
                command = [sys.executable, "scripts/same_state_recheck_20261201/verify_results.py", "--repair", "--root", str(ROOT)]
                with (ROOT / "independent_repair_recount.log").open("x") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600)
                review = ROOT / "parent_result_review.json"
                save({"status": "completed" if result.returncode == 0 else "recount_failed",
                      "observed_at": time.time(), "returncode": result.returncode,
                      "review_sha256": hashlib.sha256(review.read_bytes()).hexdigest() if review.exists() else None})
                return result.returncode
            save({"status": "waiting_for_complete_analysis", "phase": sequence.get("phase"), "observed_at": time.time()})
            time.sleep(30)
        save({"status": "watcher_time_limit", "result_review_written": False, "observed_at": time.time()})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
