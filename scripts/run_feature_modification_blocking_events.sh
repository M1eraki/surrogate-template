#!/usr/bin/env bash
#
# SAE feature-modification sweeps for the 2020 Ural blocking events,
# end to end, one step after the other:
#
#   1. the leading feature of the dictionary over calendar 2020, as
#      evaluation.sae.plot_sae_feature_maps ranks it (MODE=online,
#      RANK_BY=total); skipped when SAE_FEATURE is set;
#   2. for every event, scripts/run_feature_modification_sweep.sh over
#      GAMMAS, from the single initial state at 00 UTC of the event start
#      (det_forecast_001 ran batches of 16 states, so its gamma = 0
#      comparison may now differ at round-off level instead of bit for
#      bit; gamma != 0 against gamma = 0 is unaffected);
#   3. evaluation.sae.feature_modification_blocking on the finished
#      stores of that event.
#
# The sweep waits for every forecast to finish, so events run one after
# the other and never compete for the GPU. A failed evaluation is
# reported and the next event still runs; the exit status is non-zero
# if any event failed.
#
# Usage (detach it; seven events x seven gammas, one forecast each):
#   mkdir -p logs
#   nohup bash scripts/run_feature_modification_blocking_events.sh \
#       > logs/fmod_blocking_m8192_k128.log 2>&1 &
#
#   # another dictionary, a fixed feature, two events only
#   SAE_DICT=dict_m4096_k64 SAE_FEATURE=1838 EVENT_IDS="3 6" \
#       bash scripts/run_feature_modification_blocking_events.sh
#
#   # re-plot finished sweeps without running forecasts again
#   SKIP_SWEEP=1 SAE_FEATURE=1234 \
#       bash scripts/run_feature_modification_blocking_events.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
SAE_CACHE_DIR="${SAE_CACHE_DIR:-data/sae/layer7_graphcast_strict}"
SAE_DICT="${SAE_DICT:-dict_m8192_k128}"
SAE_CHECKPOINT="${SAE_CHECKPOINT:-sae_best.pt}"
GAMMAS="${GAMMAS:-0 -0.5 -0.1 -0.05 0.05 0.1 0.5}"
EVENTS_CSV="${EVENTS_CSV:-evaluation/lime/ural_blocking_events_2020.csv}"
# Empty: every event of EVENTS_CSV.
EVENT_IDS="${EVENT_IDS:-}"
SKIP_SWEEP="${SKIP_SWEEP:-0}"
DICT_TAG="${SAE_DICT#dict_}"
OUTPUT_DIR="${OUTPUT_DIR:-evaluation/sae_feature_modification_blocking_${DICT_TAG}}"
STORE_TEMPLATE="data/forecasts/ural_blocking2020_event{event}_sae_l7_${DICT_TAG}_modify_f{feature}_g{tag}/forecast.zarr"

SAE_PATH="${SAE_CACHE_DIR}/${SAE_DICT}/${SAE_CHECKPOINT}"
if [[ ! -f "${SAE_PATH}" ]]; then
    echo "Missing SAE checkpoint ${SAE_PATH}" >&2
    exit 1
fi
mkdir -p "${OUTPUT_DIR}"

log() {
    echo "[$(date '+%F %T')] $*"
}

# 1. Leading feature of the dictionary over calendar 2020.
if [[ -z "${SAE_FEATURE:-}" ]]; then
    ranking_png="${OUTPUT_DIR}/feature_maps_rank1_2020.png"
    log "Ranking the features of ${SAE_PATH} over 2020"
    MODE=online SPLIT=test RANK_BY=total N_FEATURES=1 N_COLUMNS=1 \
    SAE_PATH="${SAE_PATH}" \
    META_PATH="${SAE_CACHE_DIR}/train_meta.npz" \
    OUTPUT_PATH="${ranking_png}" \
        ${PYTHON_BIN} -m evaluation.sae.plot_sae_feature_maps
    SAE_FEATURE="$(awk -F, 'NR == 2 { print $2 }' "${ranking_png%.png}.csv")"
    if [[ -z "${SAE_FEATURE}" ]]; then
        echo "No feature in ${ranking_png%.png}.csv" >&2
        exit 1
    fi
fi
log "Feature ${SAE_FEATURE} of ${SAE_DICT}; gammas ${GAMMAS}"

failed=()
while IFS=, read -r event_id start_date _; do
    if [[ -n "${EVENT_IDS}" && " ${EVENT_IDS} " != *" ${event_id} "* ]]; then
        continue
    fi
    tag="$(printf '%02d' "${event_id}")"
    # One initial state: 00 UTC of the event start.
    init_start="$(date -ud "${start_date}" '+%F') 00:00:00"
    init_end="${init_start}"
    log "Event ${tag}: single init ${init_start}"

    # 2. One forecast per gamma, waiting for each.
    if [[ "${SKIP_SWEEP}" != "1" ]]; then
        EVENT_TAG="ural_blocking2020_event${tag}" \
        SAE_CACHE_DIR="${SAE_CACHE_DIR}" \
        SAE_DICT="${SAE_DICT}" \
        SAE_CHECKPOINT="${SAE_CHECKPOINT}" \
        SAE_FEATURE="${SAE_FEATURE}" \
        GAMMAS="${GAMMAS}" \
        INIT_START="${init_start}" \
        INIT_END="${init_end}" \
        SESSION_PREFIX="fmod-e${tag}" \
            "${SCRIPT_DIR}/run_feature_modification_sweep.sh"
    fi

    # 3. Gamma = 0 check, BINX and Z500 figures of this event.
    # shellcheck disable=SC2086  # GAMMAS is a list on purpose.
    if ${PYTHON_BIN} -m evaluation.sae.feature_modification_blocking \
            --event-id "${event_id}" \
            --feature "${SAE_FEATURE}" \
            --gammas ${GAMMAS} \
            --store-template "${STORE_TEMPLATE}" \
            --output-dir "${OUTPUT_DIR}"; then
        log "Event ${tag}: figures in ${OUTPUT_DIR}/event_${tag}_feature_${SAE_FEATURE}"
    else
        log "Event ${tag}: evaluation FAILED"
        failed+=("${event_id}")
    fi
done < <(tail -n +2 "${EVENTS_CSV}")

if (( ${#failed[@]} )); then
    log "Failed events: ${failed[*]}"
    exit 1
fi
log "All events done"
