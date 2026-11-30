"""Complete base transfer, start server training, and keep verified local mirrors."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--control-path", required=True)
    parser.add_argument("--known-hosts", required=True)
    parser.add_argument("--download-pid", type=int, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan["output_root"])
    cache = Path("cache/model_rebuild_20261130")
    lock = (root / "local_driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / "local_driver_status.json"
    state = {"driver_pid": os.getpid(), "started_at": time.time(), "status": "running"}
    ssh = ["ssh", "-S", args.control_path, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + args.known_hosts]
    remote_project = plan["remote_project"]

    def publish(phase, **extra):
        state.update(phase=phase, heartbeat_at=time.time(), **extra)
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(status_path)
        print(json.dumps(state, ensure_ascii=False), flush=True)

    def remote(command, timeout=60):
        return subprocess.check_output([*ssh, args.host, command], text=True, timeout=timeout)

    try:
        publish("waiting_for_initial_range_transfer")
        initial_log = cache / "range_transfer_1.log"
        while subprocess.run(["lsof", "-t", "--", str(initial_log.resolve())],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            if time.time() - state["started_at"] > 3 * 3600:
                raise TimeoutError("Initial range transfer exceeded its wall-time allowance")
            time.sleep(5)
        round_number = 1
        while True:
            if time.time() - state["started_at"] > 3 * 3600:
                raise TimeoutError("Base recovery exceeded its wall-time allowance")
            publish("transferring_verified_length_ranges", transfer_round=round_number)
            destination = args.host + ":" + remote_project + "/.cache/base_restore_20261130/ranges/"
            with (cache / f"range_transfer_driver_{round_number}.log").open("w") as log:
                result = subprocess.run(["rsync", "-rlt", "--partial", "--stats", "--include=*/",
                                         "--include=*.part", "--exclude=*", "-e", shlex.join(ssh),
                                         str(cache / "ranges") + "/", destination],
                                        stdout=log, stderr=subprocess.STDOUT, timeout=7200)
            if result.returncode:
                publish("retrying_transfer_connection", last_returncode=result.returncode)
                time.sleep(30)
                round_number += 1
                continue
            marker = root / "base_model_verified_local.json"
            if marker.exists():
                assert json.loads(marker.read_text())["all_original_hashes_match"] is True
                # One final round after completion includes ranges created during the preceding listing.
                publish("final_range_transfer")
                subprocess.run(["rsync", "-rlt", "--partial", "--include=*/", "--include=*.part",
                                "--exclude=*", "-e", shlex.join(ssh), str(cache / "ranges") + "/",
                                destination], check=True, timeout=7200)
                break
            try:
                os.kill(args.download_pid, 0)
            except ProcessLookupError:
                raise RuntimeError("Base downloader ended without its verified completion marker")
            time.sleep(20)
            round_number += 1
        publish("assembling_and_hash_verifying_server_base")
        assembly = remote_project + "/" + str(root / "base_model_verified_server.json")
        query = "/usr/bin/test -f " + shlex.quote(assembly)
        exists = subprocess.run([*ssh, args.host, query]).returncode == 0
        if not exists:
            command = ("cd " + shlex.quote(remote_project) + " && .venv/bin/python "
                       ".cache/base_restore_20261130/assemble_base.py "
                       "--ranges .cache/base_restore_20261130/ranges "
                       "--range-manifest .cache/base_restore_20261130/range_manifest.json "
                       "--output " + shlex.quote(str(root / "base_model_verified_server.json")))
            remote(command, timeout=900)
        server_base = json.loads(remote("cat " + shlex.quote(assembly)))
        assert server_base["all_original_hashes_match"] is True
        (root / "base_model_verified_server.json").write_text(json.dumps(server_base, indent=2) + "\n")
        publish("launching_server_controller")
        command = ("cd " + shlex.quote(remote_project) + " && .venv/bin/python "
                   "scripts/model_rebuild_20261130/launch_controller.py --plan " + shlex.quote(str(args.plan)))
        launched = json.loads(remote(command))
        assert launched["plan_sha256"] == hashlib.sha256(args.plan.read_bytes()).hexdigest()
        (root / "controller_launch.json").write_text(json.dumps(launched, indent=2) + "\n")
        publish("server_training_and_local_checkpoint_mirroring", server_controller_pid=launched["controller_pid"])
        watcher = [sys.executable, "-u", "scripts/model_rebuild_20261130/sync_backups.py",
                   "--plan", str(args.plan), "--host", args.host, "--control-path", args.control_path,
                   "--known-hosts", args.known_hosts]
        with (root / "backup_watcher.log").open("a") as log:
            process = subprocess.Popen(watcher, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                publish("server_training_and_local_checkpoint_mirroring", local_watcher_pid=process.pid)
                time.sleep(30)
        record = json.loads((root / "local_backup_watcher.json").read_text())
        publish("finished", status=record["status"], verified_models=record["verified_models"])
    except BaseException as error:
        publish("attention_required", status="failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
