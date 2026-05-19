#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# =========================
# Editable settings
# =========================
SESSION_NAME="${SESSION_NAME:-flow_forecast_003_ens10}"
EXP_NAME="${EXP_NAME:-flow_forecast_003_ens10}"
TRAINING_RUN_DIR="${TRAINING_RUN_DIR:-data/models/flow_train_003}"

LOAD_EMA="${LOAD_EMA:-true}"
INIT_START="${INIT_START:-2020-01-01 00:00:00}"
INIT_END="${INIT_END:-2020-12-31 18:00:00}"
INIT_FREQ="${INIT_FREQ:-6h}"
LEAD_TIME="${LEAD_TIME:-10D}"
STEP_FREQ="${STEP_FREQ:-6h}"

ENSEMBLE_SIZE="${ENSEMBLE_SIZE:-10}"
INTEGRATION_STEPS="${INTEGRATION_STEPS:-25}"
NOISE_VARIANCE="${NOISE_VARIANCE:-1.0}"
N_STORE_FREQ="${N_STORE_FREQ:-4}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"

TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-gpu}"
TRAINER_DEVICES="${TRAINER_DEVICES:-1}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-auto}"

IO_RECREATE_STORE="${IO_RECREATE_STORE:-true}"
FORECAST_ENTRYPOINT="${FORECAST_ENTRYPOINT:-scripts.forecast_trusted_ckpt}"

cd "${REPO_DIR}"

SESSION_NAME="${SESSION_NAME}" \
FORECAST_ENTRYPOINT="${FORECAST_ENTRYPOINT}" \
bash scripts/run_forecast_tmux.sh \
  experiments=same_arch_flow_forecast \
  exp_name="${EXP_NAME}" \
  training_run_dir="${TRAINING_RUN_DIR}" \
  load_ema="${LOAD_EMA}" \
  init_start="${INIT_START}" \
  init_end="${INIT_END}" \
  init_freq="${INIT_FREQ}" \
  lead_time="${LEAD_TIME}" \
  step_freq="${STEP_FREQ}" \
  ensemble_size="${ENSEMBLE_SIZE}" \
  n_store_freq="${N_STORE_FREQ}" \
  batch_size="${BATCH_SIZE}" \
  num_workers="${NUM_WORKERS}" \
  trainer.accelerator="${TRAINER_ACCELERATOR}" \
  trainer.devices="${TRAINER_DEVICES}" \
  trainer.strategy="${TRAINER_STRATEGY}" \
  forecast_module.integration_steps="${INTEGRATION_STEPS}" \
  forecast_module.noise_variance="${NOISE_VARIANCE}" \
  io.recreate_store="${IO_RECREATE_STORE}" \
  "$@"
