#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
EXP_NAME="${EXP_NAME:-geoarches_det_swin_1p5_forecast}"
export SESSION_NAME="${SESSION_NAME:-${EXP_NAME}}"
TRAINING_RUN_DIR="${TRAINING_RUN_DIR:-data/models/geoarches_det_swin_1p5_001}"

# One initialization by default to limit full-resolution output volume.
INIT_START="${INIT_START:-2020-01-01 00:00:00}"
INIT_END="${INIT_END:-${INIT_START}}"

exec bash scripts/run_forecast_tmux.sh \
    experiments=geoarches_det_swin_1p5_forecast \
    "exp_name=${EXP_NAME}" \
    "training_run_dir=${TRAINING_RUN_DIR}" \
    "init_start=${INIT_START}" \
    "init_end=${INIT_END}" \
    "init_freq=${INIT_FREQ:-6h}" \
    "lead_time=${LEAD_TIME:-10D}" \
    "load_ema=${LOAD_EMA:-false}" \
    "batch_size=${BATCH_SIZE:-1}" \
    "num_workers=${NUM_WORKERS:-8}" \
    "$@"
