#!/usr/bin/env bash
#
# Submit an SAE-substituted forecast through the standard launcher.
#
# This wrapper adds no tmux or logging logic of its own: it selects
# the forecast_sae entry point and delegates to run_forecast_tmux.sh.
# What it does add is the full set of overrides det_forecast_001 was
# run with, so the SAE store and the original store share the same
# initial states, lead times, batching and precision. Any mismatch
# there would contaminate the fidelity comparison with differences
# that have nothing to do with the dictionary.
#
# Usage:
#   scripts/run_forecast_sae_tmux.sh
#
#   # another dictionary from the sweep
#   SAE_DICT=dict_m4096_k64 scripts/run_forecast_sae_tmux.sh
#
#   # the final training step instead of the default sae_best.pt; its
#   # experiment name carries no _best suffix
#   SAE_CHECKPOINT=sae.pt scripts/run_forecast_sae_tmux.sh
#
#   # plumbing check: the hook is installed but passes activations
#   # through, over one batch of 16 initial states; the result must
#   # match det_forecast_001 on those states
#   SAE_MODE=identity INIT_END="2020-01-04 18:00:00" \
#       EXP_NAME=det_forecast_001_sae_identity_smoke \
#       SESSION_NAME=forecast-sae-identity-smoke \
#       scripts/run_forecast_sae_tmux.sh
#
#   # how well the dictionary describes the unmodified model's own
#   # rollout: reconstruct and record, but feed the original forward;
#   # daily initial states are plenty for per-step statistics
#   SAE_MODE=observe INIT_FREQ=24h scripts/run_forecast_sae_tmux.sh
#
#   # control: same per-token error norm as the reconstruction, but a
#   # random direction
#   SAE_MODE=matched_noise INIT_FREQ=24h scripts/run_forecast_sae_tmux.sh
#
#   # full-layer ablation: after block 8 (zero-based layer index 7),
#   # pass an all-zero hidden activation to the remaining blocks
#   SAE_MODE=zero LEAD_TIME=6h N_STORE_FREQ=1 \
#       EXP_NAME=det_forecast_001_zero_l7_lead6h \
#       SESSION_NAME=forecast-zero-l7-lead6h \
#       scripts/run_forecast_sae_tmux.sh
#
#   # feature intervention (MacMillan & Ouellette 2025, Sec. 3.1):
#   # scale feature 1838 by 1 + gamma on every step, keeping the SAE
#   # error; SAE_GAMMA=0 must reproduce det_forecast_001 bit for bit
#   SAE_CACHE_DIR=data/sae/layer7_graphcast_strict \
#       SAE_DICT=dict_m4096_k64 SAE_MODE=modify \
#       SAE_FEATURE=1838 SAE_GAMMA=0.1 scripts/run_forecast_sae_tmux.sh
#
#   # one substituted step and nothing else: the L1 question the
#   # dictionary was trained for, at a fortieth of the cost of the
#   # ten-day rollout
#   LEAD_TIME=6h N_STORE_FREQ=1 scripts/run_forecast_sae_tmux.sh
#
# The mode, a non-default init frequency and a non-default lead time
# are part of the default experiment name. They have to be:
# io.recreate_store=true deletes an existing store, and without them an
# observe run would silently overwrite the reconstruct forecast it is
# meant to be compared with. N_STORE_FREQ is not in the name, because
# it only ever accompanies a lead time that already is.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SAE_LAYER="${SAE_LAYER:-7}"
SAE_DICT="${SAE_DICT:-dict_m4096_k32}"
SAE_CACHE_DIR="${SAE_CACHE_DIR:-data/sae/layer${SAE_LAYER}}"
SAE_MODE="${SAE_MODE:-reconstruct}"
# Lowest validation reconstruction loss by default; sae.pt is the final
# training step.
SAE_CHECKPOINT="${SAE_CHECKPOINT:-sae_best.pt}"
INIT_FREQ="${INIT_FREQ:-6h}"
LEAD_TIME="${LEAD_TIME:-10D}"
N_STORE_FREQ="${N_STORE_FREQ:-4}"
# Only read by SAE_MODE=modify.
SAE_FEATURE="${SAE_FEATURE:-null}"
SAE_GAMMA="${SAE_GAMMA:-0.0}"

if [[ "${SAE_MODE}" == "modify" && "${SAE_FEATURE}" == "null" ]]; then
    echo "SAE_MODE=modify needs SAE_FEATURE" >&2
    exit 1
fi
# tmux session names may not contain dots: -0.05 -> m0p05.
GAMMA_TAG="${SAE_GAMMA#+}"
GAMMA_TAG="${GAMMA_TAG//./p}"
GAMMA_TAG="${GAMMA_TAG//-/m}"

DEFAULT_EXP="det_forecast_001_sae_l${SAE_LAYER}_${SAE_DICT#dict_}"
# Stores written before sae_best.pt existed used sae.pt under the bare
# name; io.recreate_store=true would delete them if the best-checkpoint
# run reused it.
case "${SAE_CHECKPOINT}" in
    sae.pt) ;;
    sae_best.pt) DEFAULT_EXP+="_best" ;;
    *)
        suffix="${SAE_CHECKPOINT%.pt}"
        DEFAULT_EXP+="_${suffix#sae_}"
        ;;
esac
if [[ "${SAE_MODE}" != "reconstruct" ]]; then
    DEFAULT_EXP+="_${SAE_MODE}"
fi
if [[ "${SAE_MODE}" == "modify" ]]; then
    DEFAULT_EXP+="_f${SAE_FEATURE}_g${GAMMA_TAG}"
fi
if [[ "${INIT_FREQ}" != "6h" ]]; then
    DEFAULT_EXP+="_init${INIT_FREQ}"
fi
if [[ "${LEAD_TIME}" != "10D" ]]; then
    DEFAULT_EXP+="_lead${LEAD_TIME}"
fi
EXP_NAME="${EXP_NAME:-${DEFAULT_EXP}}"

# The init range is an environment variable rather than a repeated
# Hydra override: passing the same key twice is not something to rely
# on for a run whose whole point is to match another run exactly.
INIT_START="${INIT_START:-2020-01-01 00:00:00}"
INIT_END="${INIT_END:-2020-12-31 18:00:00}"

export FORECAST_ENTRYPOINT="${FORECAST_ENTRYPOINT:-${PYTHON_BIN:-python} -m evaluation.sae.forecast_sae}"
export SESSION_NAME="${SESSION_NAME:-mymodel-forecast-sae-${EXP_NAME#det_forecast_001_sae_}}"

# Overrides copied from data/models/det_forecast_001/hydra/overrides.yaml,
# plus the precision it resolved to.
exec "${SCRIPT_DIR}/run_forecast_tmux.sh" \
    experiments=same_arch_det_forecast \
    "exp_name=${EXP_NAME}" \
    training_run_dir=data/models/det_train_001 \
    load_ema=true \
    "init_start=${INIT_START}" \
    "init_end=${INIT_END}" \
    "init_freq=${INIT_FREQ}" \
    "lead_time=${LEAD_TIME}" \
    step_freq=6h \
    ensemble_size=1 \
    "n_store_freq=${N_STORE_FREQ}" \
    batch_size=16 \
    num_workers=2 \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    trainer.strategy=auto \
    trainer.precision=32-true \
    io.recreate_store=true \
    "sae.layer_index=${SAE_LAYER}" \
    "sae.cache_dir=${SAE_CACHE_DIR}" \
    "sae.dict_name=${SAE_DICT}" \
    "sae.checkpoint=${SAE_CHECKPOINT}" \
    "sae.mode=${SAE_MODE}" \
    "sae.feature_index=${SAE_FEATURE}" \
    "sae.gamma=${SAE_GAMMA}" \
    "$@"
