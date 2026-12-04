"""Launch the frozen first domain development task as the ordinary account."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

ROOT = Path("results/radar_domain/restart_20261201_v1")
assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
binding = ROOT / "run_binding.json"
assert json.loads(binding.read_text())["ready"] is True
destination = ROOT / "launches/generate_I_dev.json"
if destination.exists() or (ROOT / "tasks/generate_I_dev").exists():
    raise FileExistsError("Initial development evaluation already has launch or task evidence")
destination.parent.mkdir(parents=True, exist_ok=True)
command = [sys.executable, "-u", "-m", "experiments.radar_domain.restarted_runs", "run", "--task", "generate_I_dev"]
with destination.with_suffix(".log").open("x") as stream:
    child = subprocess.Popen(command, env=dict(os.environ, PYTHONHASHSEED="20261003", PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"),
        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
record = {"date": "2026-12-04", "pid": child.pid, "user": "yxsong", "uid": os.geteuid(),
          "launched_at": time.time(), "command": command,
          "binding_sha256": hashlib.sha256(binding.read_bytes()).hexdigest(),
          "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with destination.open("x") as stream: json.dump(record, stream, indent=2); stream.write("\n")
print(json.dumps(record))
