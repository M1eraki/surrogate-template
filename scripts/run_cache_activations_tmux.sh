#!/usr/bin/env bash
#
# Stage 1 of the SAE workflow: cache residual-stream activations.
#
# Both splits are cached in one tmux session, sequentially, because
# stage 2 needs the validation cache to detect dictionary overfitting.
# Override with SPLITS="train" to cache only one, or pass split=... as
# an argument to take full manual control.
#
# Pass training_run_dir and the run's own saved hydra/config.yaml
# supplies data, pipelines, network and ckpt_path. Prefer this over
# naming config groups by hand: the network width comes from the run
# itself, so the dictionary can never be built against the wrong
# architecture.
#
# Usage:
#   CONFIG_NAME=sae/sae_cache_graphcast \
#       scripts/run_cache_activations_tmux.sh \
#       training_run_dir=data/models/det_train_001
#
#   LAYER_INDEX=3 SESSION_NAME=sae-cache-l3 \
#       scripts/run_cache_activations_tmux.sh \
#       training_run_dir=data/models/det_train_001
#
#   # C1 random-model control: same config, untrained weights
#   SESSION_NAME=sae-cache-c1 \
#       scripts/run_cache_activations_tmux.sh \
#       training_run_dir=data/models/det_train_001 \
#       random_model=true out_dir=data/sae/layer7_c1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-mymodel-sae-cache}"
CONFIG_NAME="${CONFIG_NAME:-}"
CONDA_SH="${CONDA_SH:-/cerea_raid/users/chaopeng.ji/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-MyModel}"
LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/logs/${SESSION_NAME}}"
OMP_THREADS="${OMP_NUM_THREADS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LAYER_INDEX="${LAYER_INDEX:-7}"
SPLITS="${SPLITS:-train val}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-${SESSION_NAME}_${TIMESTAMP}}"
LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"
CMD_FILE="${LOG_ROOT}/${RUN_NAME}.cmd"
PID_FILE="${LOG_ROOT}/${RUN_NAME}.tmux_session"
LAUNCHER_FILE="${LOG_ROOT}/${RUN_NAME}.launcher.sh"
CMD_STRING="${PYTHON_BIN} -m MyModel.interpret.cache_activations"
if [[ -n "${CONFIG_NAME}" ]]; then
    if [[ ! "${CONFIG_NAME}" =~ ^[A-Za-z0-9_./-]+$ ]]; then
        echo "invalid Hydra CONFIG_NAME: ${CONFIG_NAME}" >&2
        exit 1
    fi
    CMD_STRING+=" --config-name=${CONFIG_NAME}"
fi
CMD_STRING+=" hydra.job.chdir=false"
HAS_SPLIT_OVERRIDE=0
HAS_LAYER_OVERRIDE=0

mkdir -p "${LOG_ROOT}"

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not found in PATH" >&2
    exit 1
fi

if [[ ! -f "${CONDA_SH}" ]]; then
    echo "conda init script not found: ${CONDA_SH}" >&2
    exit 1
fi

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
    echo "tmux session already exists: ${SESSION_NAME}" >&2
    echo "Attach with: tmux attach -t ${SESSION_NAME}" >&2
    exit 1
fi

for arg in "$@"; do
    if [[ "${arg}" == split=* ]]; then
        HAS_SPLIT_OVERRIDE=1
    fi
    if [[ "${arg}" == layer_index=* ]]; then
        HAS_LAYER_OVERRIDE=1
    fi
    CMD_STRING+=" $(printf '%q' "${arg}")"
done

# The layer is promoted to an environment variable because it also
# names the output directory, so it is worth being explicit about.
if [[ "${HAS_LAYER_OVERRIDE}" -eq 0 ]]; then
    CMD_STRING+=" layer_index=${LAYER_INDEX}"
fi

# An explicit split= argument means the caller drives the splits, so
# the loop collapses to that single run.
SPLITS_DISPLAY="${SPLITS}"
if [[ "${HAS_SPLIT_OVERRIDE}" -eq 1 ]]; then
    SPLITS="__from_args__"
    SPLITS_DISPLAY="(taken from split= argument)"
fi

CUDA_LINE=""
if [[ -n "${CUDA_DEVICES:-}" ]]; then
    CUDA_LINE="export CUDA_VISIBLE_DEVICES=\"${CUDA_DEVICES}\""
fi

printf '%s\n' "cd \"${REPO_DIR}\"" > "${CMD_FILE}"
printf '%s\n' "source \"${CONDA_SH}\"" >> "${CMD_FILE}"
printf '%s\n' "conda activate \"${CONDA_ENV_NAME}\"" >> "${CMD_FILE}"
printf '%s\n' "export OMP_NUM_THREADS=\"${OMP_THREADS}\"" >> "${CMD_FILE}"
printf '%s\n' "export PYTHONUNBUFFERED=1" >> "${CMD_FILE}"
if [[ -n "${CUDA_LINE}" ]]; then
    printf '%s\n' "${CUDA_LINE}" >> "${CMD_FILE}"
fi
if [[ "${SPLITS}" == "__from_args__" ]]; then
    printf '%s\n' "${CMD_STRING}" >> "${CMD_FILE}"
else
    for split in ${SPLITS}; do
        printf '%s\n' "${CMD_STRING} split=${split}" >> "${CMD_FILE}"
    done
fi

cat > "${LAUNCHER_FILE}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
set +u
source "${CONDA_SH}"
conda activate "${CONDA_ENV_NAME}"
set -u
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${OMP_THREADS}"
export PYTHONUNBUFFERED=1
${CUDA_LINE}
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Host: \$(hostname)" | tee -a "${LOG_FILE}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Workdir: ${REPO_DIR}" | tee -a "${LOG_FILE}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Session: ${SESSION_NAME}" | tee -a "${LOG_FILE}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Log: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Splits: ${SPLITS_DISPLAY}" | tee -a "${LOG_FILE}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Command: ${CMD_STRING}" | tee -a "${LOG_FILE}"
EOF

if [[ "${SPLITS}" == "__from_args__" ]]; then
    cat >> "${LAUNCHER_FILE}" <<EOF
${CMD_STRING} 2>&1 | tee -a "${LOG_FILE}"
EOF
else
    # pipefail plus set -e stop the run if a split fails, so a broken
    # train cache never silently leaves a stale val cache behind.
    cat >> "${LAUNCHER_FILE}" <<EOF
for split in ${SPLITS}; do
    echo "[\$(date '+%Y-%m-%d %H:%M:%S')] === split=\${split} ===" \\
        | tee -a "${LOG_FILE}"
    ${CMD_STRING} split="\${split}" 2>&1 | tee -a "${LOG_FILE}"
done
EOF
fi

cat >> "${LAUNCHER_FILE}" <<EOF
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Caching finished" \\
    | tee -a "${LOG_FILE}"
EOF
chmod +x "${LAUNCHER_FILE}"

tmux new-session -d -s "${SESSION_NAME}" "bash \"${LAUNCHER_FILE}\""
printf '%s\n' "${SESSION_NAME}" > "${PID_FILE}"

echo "Started tmux session: ${SESSION_NAME}"
echo "Layer index: ${LAYER_INDEX}"
echo "Splits: ${SPLITS_DISPLAY}"
echo "Log file: ${LOG_FILE}"
echo "Command file: ${CMD_FILE}"
echo "Attach: tmux attach -t ${SESSION_NAME}"
echo "Detach: Ctrl-b then d"
echo "Tail log: tail -f \"${LOG_FILE}\""
