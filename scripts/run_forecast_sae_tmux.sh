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
# The mode and a non-default init frequency are part of the default
# experiment name. They have to be: io.recreate_store=true deletes an
# existing store, and without them an observe run would silently
# overwrite the reconstruct forecast it is meant to be compared with.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SAE_LAYER="${SAE_LAYER:-7}"
SAE_DICT="${SAE_DICT:-dict_m4096_k32}"
SAE_MODE="${SAE_MODE:-reconstruct}"
INIT_FREQ="${INIT_FREQ:-6h}"

DEFAULT_EXP="det_forecast_001_sae_l${SAE_LAYER}_${SAE_DICT#dict_}"
if [[ "${SAE_MODE}" != "reconstruct" ]]; then
    DEFAULT_EXP+="_${SAE_MODE}"
fi
if [[ "${INIT_FREQ}" != "6h" ]]; then
    DEFAULT_EXP+="_init${INIT_FREQ}"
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
    lead_time=10D \
    step_freq=6h \
    ensemble_size=1 \
    n_store_freq=4 \
    batch_size=16 \
    num_workers=2 \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    trainer.strategy=auto \
    trainer.precision=32-true \
    io.recreate_store=true \
    "sae.layer_index=${SAE_LAYER}" \
    "sae.dict_name=${SAE_DICT}" \
    "sae.mode=${SAE_MODE}" \
    "$@"
