#!/usr/bin/env bash
set -euo pipefail

test "$(id -un)" = yxsong
test "$(id -u)" -ne 0
RADAR_PROJECT=/home/yxsong/research_radar
RADAR_RESTORE=/home/yxsong/research_radar_restore_20261130
RADAR_PY="$RADAR_PROJECT/.venv/bin/python"

cd "$RADAR_PROJECT"
"$RADAR_PY" "$RADAR_RESTORE/verify_files.py" \
  --manifest "$RADAR_RESTORE/wheelhouse-v2.manifest.json" \
  --root "$RADAR_RESTORE/wheelhouse" \
  --output "$RADAR_RESTORE/wheelhouse_verification_v2.json"
"$RADAR_PY" -m pip install --no-index \
  --find-links "$RADAR_RESTORE/wheelhouse" --require-hashes \
  -r "$RADAR_RESTORE/requirements-linux-v2.lock" \
  --report "$RADAR_RESTORE/install_report_v2.json"
"$RADAR_PY" -m pip check
"$RADAR_PY" -m pip freeze --all > "$RADAR_RESTORE/environment_freeze.txt"
"$RADAR_PY" -m experiments.agent_feedback.run_job \
  --name environment_restore_20261130_v2 --gpus 0,1,2,3 --max-hours 0.0833333333 \
  -- "$RADAR_PY" "$RADAR_RESTORE/check_environment.py" \
  --output "$RADAR_RESTORE/environment_validation.json"
PYTHONHASHSEED=20261003 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false "$RADAR_PY" \
  -m experiments.radar_domain.table_training verify \
  --preparation data/radar_domain_recovery_v2/runtime_readiness_20261108/initial_v5/preparation.json \
  > "$RADAR_RESTORE/domain_preparation_verification.json"
printf '%s\n' 'ENVIRONMENT_AND_FROZEN_PREPARATION_VERIFIED'
