"""Run the frozen same-state collection, construction, continuation and analysis once."""
import argparse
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


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
    protocol = json.loads(args.plan.read_text())
    root = Path(protocol["output_root"])
    assert args.plan == root / "plan.json"
    guard = (root / "sequence.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = root / "sequence_status.json"
    if state_path.exists():
        raise FileExistsError("Reconcile an existing sequence before scheduling another run")
    state = {"schema": "same_state_sequence_v1", "status": "running", "controller_pid": os.getpid(),
             "started_at": time.time(), "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
             "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "stages": {}}
    env = dict(os.environ)
    env.update(PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
    assert (root / "collection_binding.json").is_file()
    for stage, wall_limit in [("collect", 2 * 3600), ("cohort", 3600), ("resume", 2 * 3600), ("analyze", 3600)]:
        command = [sys.executable, "-u", "-m", "experiments.agent_feedback.rebuilt_same_state_runs",
                   stage, "--plan", str(args.plan)]
        if stage in ("collect", "resume"): command += ["--gpus", args.gpus]
        state["phase"] = stage
        started = time.monotonic()
        with (root / (stage + ".controller.log")).open("x") as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, env=env, start_new_session=True)
            state["stages"][stage] = {"pid": child.pid, "command": command, "started_at": time.time()}
            while child.poll() is None:
                state["heartbeat_at"] = time.time(); save(state_path, state)
                if time.monotonic() - started > wall_limit:
                    os.killpg(child.pid, signal.SIGTERM)
                    try: child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL); child.wait()
                    state["stages"][stage]["stop_reason"] = "sequence_stage_wall_limit"
                    break
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: pass
        code = child.wait()
        state["stages"][stage].update(returncode=code, finished_at=time.time())
        if stage == "cohort" and code == 0 and not json.loads((root / "cohort.json").read_text())["evaluation_possible"]:
            state.update(status="completed", phase="no_eligible_states", finished_at=time.time())
            save(state_path, state)
            return 0
        if code or state["stages"][stage].get("stop_reason"):
            state.update(status="failed", finished_at=time.time()); save(state_path, state)
            return 1
    state.update(status="completed", phase="analysis_completed", finished_at=time.time())
    save(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
