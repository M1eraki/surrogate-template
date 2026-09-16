#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-mymodel-train}"
CONDA_SH="${CONDA_SH:-/cerea_raid/users/chaopeng.ji/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-MyModel}"
LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/logs/${SESSION_NAME}}"
OMP_THREADS="${OMP_NUM_THREADS:-1}"
TRAIN_ENTRYPOINT="${TRAIN_ENTRYPOINT:-flow-train}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-${SESSION_NAME}_${TIMESTAMP}}"
LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"
CMD_FILE="${LOG_ROOT}/${RUN_NAME}.cmd"
PID_FILE="${LOG_ROOT}/${RUN_NAME}.tmux_session"
LAUNCHER_FILE="${LOG_ROOT}/${RUN_NAME}.launcher.sh"
CMD_STRING="${TRAIN_ENTRYPOINT} hydra.job.chdir=false"
HAS_PROGRESS_OVERRIDE=0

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
    if [[ "${arg}" == trainer.enable_progress_bar=* ]]; then
        HAS_PROGRESS_OVERRIDE=1
    fi
    if [[ "${arg}" == +trainer.enable_progress_bar=* ]]; then
        HAS_PROGRESS_OVERRIDE=1
    fi
    if [[ "${arg}" == callbacks.tqdm_pbar.refresh_rate=* ]]; then
        HAS_PROGRESS_OVERRIDE=1
    fi
    CMD_STRING+=" $(printf '%q' "${arg}")"
done

if [[ "${HAS_PROGRESS_OVERRIDE}" -eq 0 ]]; then
    CMD_STRING+=" callbacks.tqdm_pbar.refresh_rate=0"
fi

printf '%s\n' "cd \"${REPO_DIR}\"" > "${CMD_FILE}"
printf '%s\n' "source \"${CONDA_SH}\"" >> "${CMD_FILE}"
printf '%s\n' "conda activate \"${CONDA_ENV_NAME}\"" >> "${CMD_FILE}"
printf '%s\n' "export OMP_NUM_THREADS=\"${OMP_THREADS}\"" >> "${CMD_FILE}"
printf '%s\n' "export PYTHONUNBUFFERED=1" >> "${CMD_FILE}"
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
echo "Log file: ${LOG_FILE}"
echo "Command file: ${CMD_FILE}"
echo "Attach: tmux attach -t ${SESSION_NAME}"
echo "Detach: Ctrl-b then d"
echo "Tail log: tail -f \"${LOG_FILE}\""
