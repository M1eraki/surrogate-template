#!/usr/bin/env bash
#
# Stage 2 of the SAE workflow: train a dictionary from the cache.
#
# The tmux session name doubles as the run identifier, so a sweep must
# override SESSION_NAME per run -- otherwise the second launch is
# refused because the session already exists. That refusal is the
# point: it stops a sweep from silently overwriting its own logs.
#
# Usage:
#   scripts/run_train_sae_tmux.sh
#
#   # GraphCast-style recipe
#   CONFIG_NAME=sae/sae_train_graphcast \
#       scripts/run_train_sae_tmux.sh
#
#   # (m, k) sweep, one session each
#   SESSION_NAME=sae-m8192 scripts/run_train_sae_tmux.sh \
#       sae.n_dict=8192 lr=7e-5
#   SESSION_NAME=sae-k16 scripts/run_train_sae_tmux.sh sae.k=16
#
#   # C2 frozen-dictionary control
#   SESSION_NAME=sae-c2 scripts/run_train_sae_tmux.sh \
#       freeze_decoder=true out_dir=data/sae/layer7/control_c2
#
#   # pin a GPU
#   CUDA_DEVICES=1 SESSION_NAME=sae-k64 \
#       scripts/run_train_sae_tmux.sh sae.k=64

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-mymodel-sae-train}"
CONFIG_NAME="${CONFIG_NAME:-}"
CONDA_SH="${CONDA_SH:-/cerea_raid/users/chaopeng.ji/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-MyModel}"
LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/logs/${SESSION_NAME}}"
OMP_THREADS="${OMP_NUM_THREADS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LAYER_INDEX="${LAYER_INDEX:-7}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-${SESSION_NAME}_${TIMESTAMP}}"
LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"
CMD_FILE="${LOG_ROOT}/${RUN_NAME}.cmd"
PID_FILE="${LOG_ROOT}/${RUN_NAME}.tmux_session"
LAUNCHER_FILE="${LOG_ROOT}/${RUN_NAME}.launcher.sh"
CMD_STRING="${PYTHON_BIN} -m MyModel.interpret.train_sae"
if [[ -n "${CONFIG_NAME}" ]]; then
    if [[ ! "${CONFIG_NAME}" =~ ^[A-Za-z0-9_./-]+$ ]]; then
        echo "invalid Hydra CONFIG_NAME: ${CONFIG_NAME}" >&2
        exit 1
    fi
    CMD_STRING+=" --config-name=${CONFIG_NAME}"
fi
CMD_STRING+=" hydra.job.chdir=false"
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
    if [[ "${arg}" == layer_index=* ]]; then
        HAS_LAYER_OVERRIDE=1
    fi
    CMD_STRING+=" $(printf '%q' "${arg}")"
done

# layer_index drives cache_dir, out_dir and exp_name, so it is exposed
# as an environment variable to keep sweeps on one layer consistent.
if [[ "${HAS_LAYER_OVERRIDE}" -eq 0 ]]; then
    CMD_STRING+=" layer_index=${LAYER_INDEX}"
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
printf '%s\n' "${CMD_STRING}" >> "${CMD_FILE}"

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
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Command: ${CMD_STRING}" | tee -a "${LOG_FILE}"
exec ${CMD_STRING} 2>&1 | tee -a "${LOG_FILE}"
EOF
chmod +x "${LAUNCHER_FILE}"

tmux new-session -d -s "${SESSION_NAME}" "bash \"${LAUNCHER_FILE}\""
printf '%s\n' "${SESSION_NAME}" > "${PID_FILE}"

echo "Started tmux session: ${SESSION_NAME}"
echo "Layer index: ${LAYER_INDEX}"
echo "Log file: ${LOG_FILE}"
echo "Command file: ${CMD_FILE}"
echo "Attach: tmux attach -t ${SESSION_NAME}"
echo "Detach: Ctrl-b then d"
echo "Tail log: tail -f \"${LOG_FILE}\""
