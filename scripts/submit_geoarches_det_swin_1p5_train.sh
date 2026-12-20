#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
EXP_NAME="${EXP_NAME:-geoarches_det_swin_1p5_001}"
export SESSION_NAME="${SESSION_NAME:-${EXP_NAME}}"

args=(
    experiments=geoarches_det_swin_1p5_train
    "exp_name=${EXP_NAME}"
    "train_module.total_steps=${TOTAL_STEPS:-300000}"
    "batch_size=${BATCH_SIZE:-1}"
    "trainer.accumulate_grad_batches=${ACCUMULATE_GRAD_BATCHES:-8}"
    "num_workers=${NUM_WORKERS:-8}"
    "trainer.devices=${TRAINER_DEVICES:-1}"
    "trainer.strategy=${TRAINER_STRATEGY:-auto}"
)
if [[ -n "${CKPT_PATH:-}" ]]; then
    args+=("ckpt_path=${CKPT_PATH}")
fi
exec bash scripts/run_train_tmux.sh "${args[@]}" "$@"
