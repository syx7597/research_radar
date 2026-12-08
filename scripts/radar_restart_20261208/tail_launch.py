"""Detach the one registered complete I development attempt."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

root = Path("results/radar_domain/discovery_tail_20261208_v1")
assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
assert json.loads((root / "plan.json").read_text())["ready"] is True
if (root / "launch.json").exists() or (root / "started.json").exists(): raise FileExistsError("Keep the earlier attempt")
command = [sys.executable, "-u", "-m", "experiments.radar_domain.discovery_tail_runs_20261208", "run"]
with (root / "supervisor.log").open("x") as log:
    process = subprocess.Popen(command, env=dict(os.environ, PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1"),
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
value = {"date": "2026-12-08", "pid": process.pid, "user": "yxsong", "launched_at": time.time(), "command": command,
         "plan_sha256": hashlib.sha256((root / "plan.json").read_bytes()).hexdigest(),
         "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with (root / "launch.json").open("x") as stream: json.dump(value, stream, indent=2)
print(json.dumps(value))
