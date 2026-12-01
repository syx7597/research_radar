"""Detach the admitted same-state sequence as the ordinary experiment user."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time


def main():
    assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
    root = Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1")
    plan = root / "plan.json"
    assert (root / "collection_binding.json").is_file()
    assert json.loads((root / "probe_replay.json").read_text())["passed"]
    destination = root / "sequence_launch.json"
    if destination.exists() or (root / "sequence_status.json").exists():
        raise FileExistsError("Sequence already registered")
    command = [sys.executable, "-u", "scripts/same_state_recheck_20261201/run_sequence.py",
               "--plan", str(plan), "--gpus", "0,1,2,3"]
    env = dict(os.environ, PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1")
    with (root / "sequence.log").open("x") as log:
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    record = {"pid": process.pid, "user": "yxsong", "uid": os.geteuid(), "launched_at": time.time(),
              "command": command, "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
              "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with destination.open("x") as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
