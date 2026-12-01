"""Detach the already-frozen completion sequence as the ordinary user."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

root = Path("results/agent_feedback/rebuild_20261130_v2/same_state_completion_20261201_v2")
assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
if (root / "driver_launch.json").exists() or (root / "driver_status.json").exists():
    raise FileExistsError("Completion sequence already launched")
plan = root / "plan.json"
assert json.loads(plan.read_text())["ready"] is True
command = [sys.executable, "-u", "scripts/same_state_completion_20261201/run_sequence.py"]
with (root / "driver.log").open("x") as log:
    process = subprocess.Popen(command, env=dict(os.environ, PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1"),
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = {"pid": process.pid, "launched_at": time.time(), "user": "yxsong", "command": command,
          "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
          "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with (root / "driver_launch.json").open("x") as stream: json.dump(record, stream, indent=2)
print(json.dumps(record))
