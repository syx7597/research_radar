"""Prepare the unchanged domain recipe for the restored ordinary account.

No model, CUDA, reference answers, or evaluation questions are opened here.
This writes preparation metadata, not a launch authorization or GPU reservation.
"""
import hashlib
import json
from pathlib import Path

SOURCE = Path("experiments/radar_domain/configs/table_runtime_v1")
DESTINATION = Path("experiments/radar_domain/configs/restart_20261201_v1")
REPORT = Path("results/radar_domain/restart_20261201_v1/preparation.json")
OLD_RUN = "data/radar_domain_recovery_v2/table_runs_v1"
NEW_RUN = "data/radar_domain_recovery_v2/restart_20261201_v1"
NAMES = ["train_I", "train_A", "train_C", "generate_I_dev", "generate_I_train", "generate_A_dev", "generate_C_dev"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if DESTINATION.exists() or REPORT.exists():
        raise FileExistsError("Keep the prior prepared configuration")
    DESTINATION.mkdir(parents=True)
    files = {}
    for name in NAMES:
        source = SOURCE / (name + ".json")
        old = json.loads(source.read_text())
        new = dict(old)
        new["runtime_user"] = "yxsong"
        new["job_id"] = "radar_restart_20261201_v1_" + name
        for field in ("adapter_dir", "collector_training_result"):
            if isinstance(new.get(field), str):
                new[field] = new[field].replace(OLD_RUN, NEW_RUN)
        if name.startswith("train_"):
            new["configuration_status"] = "prepared_pending_same_state_and_project_budget_binding"
        allowed = {"runtime_user", "job_id", "adapter_dir", "collector_training_result", "configuration_status"}
        assert all(new[k] == old[k] for k in old if k not in allowed)
        destination = DESTINATION / (name + ".json")
        destination.write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n")
        files[name] = {"source": str(source), "source_sha256": sha(source),
                       "prepared": str(destination), "prepared_sha256": sha(destination),
                       "changed_fields": [k for k in new if new[k] != old.get(k)]}
    initial = Path("data/radar_domain_recovery_v2/runtime_readiness_20261108/initial_v5/preparation.json")
    prepared = json.loads(initial.read_text())
    record = {"schema": "radar_restart_preparation_v1", "date": "2026-12-01",
              "status": "prepared_pending_public_diagnostic_and_budget_integration", "ready_to_launch": False,
              "model_runs_started": 0, "gpu_used": False, "evaluation_rows_opened": False,
              "account": "yxsong", "project": "/home/yxsong/research_radar",
              "python": "/home/yxsong/research_radar/.venv/bin/python", "configs": files,
              "initial_preparation": {"path": str(initial), "sha256": sha(initial)},
              "initial_summary": {k: prepared["arms"]["I"][k] for k in
                                  ("records", "supervised_tokens", "input_tokens", "max_context_tokens")},
              "data_output_root": NEW_RUN, "first_round_gpu_hour_cap": 8,
              "project_gpu_hour_cap": 72, "automatic_training_or_retry": False,
              "unchanged_recipe": ["same frozen data and executor", "same initial and continuation learning rates",
                  "same epochs, LoRA, seed and paired token budgets", "same inference budgets and split order"],
              "pending_before_gpu": ["Review completed same-state experiment",
                  "Reconcile all ledgers at actual launch; old domain prior 24.192471 is historical",
                  "Bind shared project budget lock and ordinary-account supervisor",
                  "Fresh idle-device and actual model smoke inside charged task"],
              "final_evaluation": {"configs_prepared": False, "questions": "24 basic + 12 composition",
                  "human_source_review_completed": 0, "AI_source_review_supported": 36,
                  "policy": "Fix development scheme/checkpoints and source-review record before final scoring."},
              "script_sha256": sha(__file__)}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"configs": len(files), "ready_to_launch": False, "initial_records": record["initial_summary"]["records"]}))


if __name__ == "__main__":
    main()
