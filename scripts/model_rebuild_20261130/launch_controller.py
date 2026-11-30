"""Idempotently launch the registered, detached server reconstruction controller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan["output_root"])
    identity = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    guard = (root / "launch.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX)
    record_path = root / "controller_launch.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        assert record["plan_sha256"] == identity
        print(json.dumps({**record, "already_launched": True}))
        return
    env = os.environ.copy()
    env.update(PYTHONHASHSEED="20261003", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
    with (root / "controller.log").open("xb") as log:
        process = subprocess.Popen([sys.executable, "-u", "scripts/model_rebuild_20261130/orchestrate.py",
                                    "--plan", str(args.plan)], stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    record = {"controller_pid": process.pid, "launched_at": time.time(), "plan_sha256": identity}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
