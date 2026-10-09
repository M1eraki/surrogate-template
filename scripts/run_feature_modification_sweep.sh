#!/usr/bin/env bash
#
# Run the SAE feature-modification sweep of MacMillan & Ouellette
# (2025, Sec. 3.1) for one event, one gamma after the other.
#
# Every gamma is one scripts/run_forecast_sae_tmux.sh submission in
# sae.mode=modify; this script only waits for each tmux session to end
# before starting the next, so the runs never compete for the GPU.
# gamma = 0 runs first: it must reproduce det_forecast_001 bit for bit,
# which evaluation.sae.feature_modification_heatwave checks.
#
# The default init range is the det_forecast_001 batch of 16 initial
# states that contains 2020-07-05 00 UTC, the start of heatwave event 1.
# det_forecast_001 batches 16 six-hourly states from 2020-01-01 00 UTC,
# so 2020-07-03 00 UTC (day 184 = 46 x 4 days) opens that batch; using
# the same batch keeps the gamma = 0 comparison exact.
#
# Usage (detach it, the sweep takes several runs):
#   nohup scripts/run_feature_modification_sweep.sh \
#       > logs/feature_modification_sweep.log 2>&1 &
#
#   # another feature or a subset of gammas
#   SAE_FEATURE=2036 GAMMAS="0 0.5" \
#       scripts/run_feature_modification_sweep.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

EVENT_TAG="${EVENT_TAG:-heatwave2020_event01}"
SAE_FEATURE="${SAE_FEATURE:-1838}"
GAMMAS="${GAMMAS:-0 -0.5 -0.1 -0.05 0.05 0.1 0.5}"
POLL_SECONDS="${POLL_SECONDS:-30}"
# Distinct prefixes let sweeps of different events run side by side;
# tmux refuses a second session with the same name.
SESSION_PREFIX="${SESSION_PREFIX:-fmod}"

export SAE_CACHE_DIR="${SAE_CACHE_DIR:-data/sae/layer7_graphcast_strict}"
export SAE_DICT="${SAE_DICT:-dict_m4096_k64}"
export SAE_CHECKPOINT="${SAE_CHECKPOINT:-sae_best.pt}"
export INIT_START="${INIT_START:-2020-07-03 00:00:00}"
export INIT_END="${INIT_END:-2020-07-06 18:00:00}"
export SAE_MODE=modify
export SAE_FEATURE

for gamma in ${GAMMAS}; do
    tag="${gamma#+}"
    tag="${tag//./p}"
    tag="${tag//-/m}"
    export SAE_GAMMA="${gamma}"
    export EXP_NAME="${EVENT_TAG}_sae_l7_${SAE_DICT#dict_}_modify_f${SAE_FEATURE}_g${tag}"
    export SESSION_NAME="${SESSION_PREFIX}-f${SAE_FEATURE}-g${tag}"

    echo "[$(date '+%F %T')] gamma=${gamma} -> data/forecasts/${EXP_NAME}"
    "${SCRIPT_DIR}/run_forecast_sae_tmux.sh"
    while tmux has-session -t "${SESSION_NAME}" 2>/dev/null; do
        sleep "${POLL_SECONDS}"
    done
    echo "[$(date '+%F %T')] gamma=${gamma} finished"
done
