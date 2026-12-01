"""Run the registered segment, assembly and original-analysis stages once."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import signal
import subprocess
import sys
import time

ROOT = Path("results/agent_feedback/rebuild_20261130_v2/same_state_completion_20261201_v2")


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
    with (ROOT / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = ROOT / "driver_status.json"
        if state_path.exists(): raise FileExistsError("Driver already recorded")
        plan = json.loads((ROOT / "plan.json").read_text())
        if plan.get("schema") != "same_state_completion_plan_v2" or plan.get("ready") is not True:
            raise ValueError("Frozen real completion plan required")
        state = {"status": "running", "controller_pid": os.getpid(), "started_at": time.time(), "stages": {},
                 "plan_sha256": hashlib.sha256((ROOT / "plan.json").read_bytes()).hexdigest(),
                 "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        env = dict(os.environ, PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
        for stage, wall_limit in (("run", 4 * 3600), ("assemble", 3600), ("analyze", 3600)):
            command = [sys.executable, "-u", "-m", "experiments.agent_feedback.same_state_completion_runs", stage]
            with (ROOT / (stage + ".controller.log")).open("x") as log:
                process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                state.update(phase=stage)
                state["stages"][stage] = {"pid": process.pid, "command": command, "started_at": time.time()}
                started = time.monotonic()
                while process.poll() is None:
                    state["heartbeat_at"] = time.time(); save(state_path, state)
                    if time.monotonic() - started > wall_limit:
                        os.killpg(process.pid, signal.SIGTERM)
                        try: process.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            # Segment watchdogs are independent sessions with
                            # inherited budget leases and their own deadlines.
                            os.killpg(process.pid, signal.SIGKILL); process.wait()
                        state["stages"][stage]["stop_reason"] = "driver_wall_limit"
                        break
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: pass
            code = process.wait()
            state["stages"][stage].update(returncode=code, finished_at=time.time())
            if code or state["stages"][stage].get("stop_reason"):
                state.update(status="failed", finished_at=time.time()); save(state_path, state)
                sequence_path = ROOT / "sequence_status.json"
                sequence = json.loads(sequence_path.read_text())
                if sequence.get("status") not in {"completed", "failed"}:
                    with (ROOT / "driver_failure_previous_state.json").open("x") as stream: json.dump(sequence, stream, indent=2)
                    sequence.update(status="failed", phase=stage + "_failed", driver_returncode=code, finished_at=time.time())
                    save(sequence_path, sequence)
                return 1
        state.update(status="completed", phase="analysis_completed", finished_at=time.time()); save(state_path, state)
        return 0


if __name__ == "__main__": raise SystemExit(main())
