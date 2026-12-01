"""Launch the explicitly reviewed, one-arm operational repair waiter."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

root = Path("results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1")
script = Path("scripts/same_state_recheck_20261201/complete_unstarted_arm.py")
assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
if (root / "repair_launch.json").exists() or (root / "repair_sequence_status.json").exists():
    raise FileExistsError("Repair already launched")
command = [sys.executable, "-u", str(script)]
with (root / "repair_controller.log").open("x") as log:
    process = subprocess.Popen(command, env=dict(os.environ, PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1"),
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = {"pid": process.pid, "user": "yxsong", "launched_at": time.time(), "command": command,
          "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(), "purpose": "Complete only original never-started A2 after three arms terminate"}
with (root / "repair_launch.json").open("x") as stream:
    json.dump(record, stream, indent=2); stream.write("\n")
print(json.dumps(record))
