"""Verify the completed shared-success checkpoint and its complete local backup."""
import argparse
import json
import math
from pathlib import Path

from experiments.radar_domain.table_runtime import sha, verify_files

ROOT = Path("results/radar_domain/discovery_train_20261206_v1")
DATA = Path("data/radar_domain_recovery_v2/discovery_train_20261206_v1")
JOBS = Path("results/agent_feedback/jobs")


def review():
    read = lambda p: json.loads(Path(p).read_text())
    complete, backup = read(ROOT/"complete.json"), read(ROOT/"local_mirror_status.json")
    plan = read(ROOT/"plan.json")
    assert complete["status"] == backup["status"] == "completed"
    assert backup["all_output_hashes_match"] is True
    assert backup["complete_sha256"] == sha(ROOT/"complete.json")
    assert complete["plan_sha256"] == sha(ROOT/"plan.json") == read(ROOT/"freeze_record.json")["plan_sha256"]
    outputs = complete["outputs_sha256"]
    assert all(not Path(p).is_absolute() and ".." not in Path(p).parts
               and any(Path(p).is_relative_to(root) for root in (ROOT, DATA, JOBS)) for p in outputs)
    verify_files(outputs)
    run, worker = read(DATA/"run_result.json"), read(DATA/"worker_result.json")
    assert run["schema"] == "radar_discovery_success_training_result_v1"
    for field, expected in {"status": "completed", "stage": "shared_success_adaptation", "arm": "I_discovery",
                            "global_steps": 72, "actual_supervised_tokens": 161923, "actual_input_tokens": 3191539}.items():
        assert run[field] == worker[field] == expected, field
    assert "paired_settings" not in run
    assert read(run["config"]["path"]) == plan["config"]
    bindings = dict(outputs)
    for key in ("preparation", "config", "model_probe", "runtime_evidence", "input_manifest", "starting_training_result"):
        bindings[run[key]["path"]] = run[key]["sha256"]
    verify_files(bindings)
    assert read(run["model_probe"]["path"])["status"] == "passed"
    assert read(run["runtime_evidence"]["path"])["status"] == "passed"
    assert all(math.isfinite(float(v)) for event in run["loss_history"] for k, v in event.items()
               if k in ("loss", "grad_norm", "train_loss"))
    start = read(run["starting_training_result"]["path"])
    old = next(h for p, h in start["final_adapter_files_sha256"].items() if Path(p).name == "adapter_model.safetensors")
    new = sha(DATA/"model/adapter_model.safetensors")
    assert old != new
    assert run["final_adapter_files_sha256"][str(DATA/"model/adapter_model.safetensors")] == new
    for p, h in run["final_adapter_files_sha256"].items():
        assert outputs[p] == h
    for p in (ROOT/"complete.json", ROOT/"local_mirror_status.json", ROOT/"plan.json", Path(__file__).relative_to(Path.cwd())):
        bindings[str(p)] = sha(p)
    return {"schema": "radar_discovery_local_backup_review_v1", "date": "2026-12-06", "status": "passed",
        "all_output_hashes_match": True, "complete_sha256": sha(ROOT/"complete.json"),
        "files_verified": len(outputs), "outputs_sha256": outputs, "source_files_sha256": bindings,
        "stage": run["stage"], "arm": run["arm"], "optimizer_steps": run["global_steps"],
        "supervised_tokens": run["actual_supervised_tokens"], "input_tokens": run["actual_input_tokens"],
        "adapter_sha256": new, "starting_adapter_sha256": old, "weights_changed": True,
        "budget": complete["budget"], "model_performance_evaluated": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path)
    args = parser.parse_args(); result = review()
    if args.output:
        with args.output.open("x") as stream: json.dump(result, stream, indent=2); stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "files_verified", "optimizer_steps", "supervised_tokens", "budget")}))
