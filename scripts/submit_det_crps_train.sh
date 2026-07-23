#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# =========================
# Editable settings
# =========================
SESSION_NAME="${SESSION_NAME:-det_crps_train_001}"
EXP_NAME="${EXP_NAME:-det_crps_train_001}"

DET_CKPT_PATH="${DET_CKPT_PATH:-data/models/det_train_001/best.ckpt}"
LOAD_DET_EMA="${LOAD_DET_EMA:-true}"
CRPS_ALPHA="${CRPS_ALPHA:-0.95}"
DDP_LOCAL_ENS="${DDP_LOCAL_ENS:-1}"

TOTAL_STEPS="${TOTAL_STEPS:-300000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"

TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-gpu}"
TRAINER_DEVICES="${TRAINER_DEVICES:-2}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-ddp}"
TRAINER_PRECISION="${TRAINER_PRECISION:-16-mixed}"

# Optional resume checkpoint for CRPS training. Leave empty to start fresh.
CKPT_PATH="${CKPT_PATH:-}"

cd "${REPO_DIR}"

CMD=(
  bash scripts/run_train_tmux.sh
  experiments=same_arch_det_crps_train
  exp_name="${EXP_NAME}"
  train_module.det_ckpt_path="${DET_CKPT_PATH}"
  train_module.load_det_ema="${LOAD_DET_EMA}"
  train_module.crps_alpha="${CRPS_ALPHA}"
  train_module.ddp_local_ens="${DDP_LOCAL_ENS}"
  train_module.total_steps="${TOTAL_STEPS}"
  batch_size="${BATCH_SIZE}"
  num_workers="${NUM_WORKERS}"
  trainer.accelerator="${TRAINER_ACCELERATOR}"
  trainer.devices="${TRAINER_DEVICES}"
  trainer.strategy="${TRAINER_STRATEGY}"
  trainer.precision="${TRAINER_PRECISION}"
)

if [[ -n "${CKPT_PATH}" ]]; then
  CMD+=("ckpt_path=${CKPT_PATH}")
fi

SESSION_NAME="${SESSION_NAME}" "${CMD[@]}"
