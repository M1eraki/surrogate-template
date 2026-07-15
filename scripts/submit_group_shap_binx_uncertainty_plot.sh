#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# =========================
# Editable settings
# =========================
SESSION_NAME="${SESSION_NAME:-group_shap_binx_uncertainty_plot_perm50}"
CONDA_SH="${CONDA_SH:-/cerea_raid/users/chaopeng.ji/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-MyModel}"
PYTHON_BIN="${PYTHON_BIN:-python}"

INPUT_GLOB="${INPUT_GLOB:-data/shap_analysis/shap_event*_????-??-??_uncertainty.nc}"
FIG_ROOT="${FIG_ROOT:-${REPO_DIR}/evaluation/lime/group_shap_flow_ensemble_binx_figures_perm50}"
DPI="${DPI:-180}"
PLOT_SCRIPT="${PLOT_SCRIPT:-evaluation/lime/plot_group_shap_flow_ensemble_binx.py}"

LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/logs/group_shap_binx_uncertainty_plot}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-${SESSION_NAME}_${TIMESTAMP}}"
LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"
CMD_FILE="${LOG_ROOT}/${RUN_NAME}.cmd"
PID_FILE="${LOG_ROOT}/${RUN_NAME}.tmux_session"
LAUNCHER_FILE="${LOG_ROOT}/${RUN_NAME}.launcher.sh"

mkdir -p "${LOG_ROOT}"

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not found in PATH" >&2
    exit 1
fi

if [[ ! -f "${CONDA_SH}" ]]; then
    echo "conda init script not found: ${CONDA_SH}" >&2
    exit 1
fi

if [[ ! -f "${REPO_DIR}/${PLOT_SCRIPT}" ]]; then
    echo "plot script not found: ${REPO_DIR}/${PLOT_SCRIPT}" >&2
    exit 1
fi

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
    echo "tmux session already exists: ${SESSION_NAME}" >&2
    echo "Attach with: tmux attach -t ${SESSION_NAME}" >&2
    exit 1
fi

{
    printf '%s\n' "cd \"${REPO_DIR}\""
    printf '%s\n' "source \"${CONDA_SH}\""
    printf '%s\n' "conda activate \"${CONDA_ENV_NAME}\""
    printf '%s\n' "INPUT_GLOB=\"${INPUT_GLOB}\""
    printf '%s\n' "FIG_ROOT=\"${FIG_ROOT}\""
    printf '%s\n' "DPI=\"${DPI}\""
    printf '%s\n' "for each matched NetCDF: ${PYTHON_BIN} ${PLOT_SCRIPT} --input-nc <nc> --output-dir <event-output> --dpi ${DPI}"
    printf '%s\n' "${PYTHON_BIN} ${PLOT_SCRIPT} --input-glob \"${INPUT_GLOB}\" --summary-target uncertainty --summary-only --output-dir \"${FIG_ROOT}\" --dpi ${DPI}"
} > "${CMD_FILE}"

cat > "${LAUNCHER_FILE}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a "${LOG_FILE}") 2>&1

set +u
source "${CONDA_SH}"
conda activate "${CONDA_ENV_NAME}"
set -u

cd "${REPO_DIR}"
export PYTHONUNBUFFERED=1

echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Host: \$(hostname)"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Workdir: ${REPO_DIR}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Session: ${SESSION_NAME}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Log: ${LOG_FILE}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Input glob: ${INPUT_GLOB}"
echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Figure root: ${FIG_ROOT}"

mkdir -p "${FIG_ROOT}"
mapfile -t files < <(compgen -G "${INPUT_GLOB}" | sort)
if (( \${#files[@]} == 0 )); then
    echo "No uncertainty NetCDF matched: ${INPUT_GLOB}" >&2
    exit 1
fi

echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Found \${#files[@]} uncertainty NetCDF file(s)."
for nc in "\${files[@]}"; do
    base="\$(basename "\${nc}" .nc)"
    out="${FIG_ROOT}/\${base}"
    echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Plotting \${nc} -> \${out}"
    "${PYTHON_BIN}" "${PLOT_SCRIPT}" \\
        --input-nc "\${nc}" \\
        --output-dir "\${out}" \\
        --dpi "${DPI}"
done

echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Plotting uncertainty event summary -> ${FIG_ROOT}"
"${PYTHON_BIN}" "${PLOT_SCRIPT}" \\
    --input-glob "${INPUT_GLOB}" \\
    --summary-target uncertainty \\
    --summary-only \\
    --output-dir "${FIG_ROOT}" \\
    --dpi "${DPI}"

echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Done"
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
