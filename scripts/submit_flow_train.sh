#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# =========================
# Editable settings
# =========================
SESSION_NAME="${SESSION_NAME:-flow_train_001}"
EXP_NAME="${EXP_NAME:-flow_train_001}"

TOTAL_STEPS="${TOTAL_STEPS:-500000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"

TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-gpu}"
TRAINER_DEVICES="${TRAINER_DEVICES:-1}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-auto}"

# Optional resume checkpoint. Leave empty to start fresh.
CKPT_PATH="${CKPT_PATH:-}"

cd "${REPO_DIR}"

CMD=(
  bash scripts/run_train_tmux.sh
  experiments=same_arch_flow_train
  exp_name="${EXP_NAME}"
  train_module.total_steps="${TOTAL_STEPS}"
  batch_size="${BATCH_SIZE}"
  num_workers="${NUM_WORKERS}"
  trainer.accelerator="${TRAINER_ACCELERATOR}"
  trainer.devices="${TRAINER_DEVICES}"
  trainer.strategy="${TRAINER_STRATEGY}"
)

if [[ -n "${CKPT_PATH}" ]]; then
  CMD+=("ckpt_path=${CKPT_PATH}")
fi

CMD+=("$@")

SESSION_NAME="${SESSION_NAME}" "${CMD[@]}"
