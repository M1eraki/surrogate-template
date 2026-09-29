#!/usr/bin/env bash
#
# Sweep the (m, k) grid for the sparse autoencoder.
#
# Runs strictly sequentially inside one tmux session. This is not a
# throughput choice: with in_memory=true each process holds its own
# ~57 GiB copy of the activation cache, so two concurrent runs need
# ~114 GiB and will fall over. Use in_memory=false if you really must
# overlap runs, at the cost of reading ~1.6 TB per run from disk.
#
# Points whose sae.pt already exists are skipped, so the sweep is
# restartable after a crash and will not redo the main dictionary.
# A failing point is reported and the sweep continues; losing one
# grid cell should not cost the other eight.
#
# lr follows the 1/sqrt(m) scaling from Gao et al. (2024) and k_aux
# stays at m/8, so both track the dictionary size automatically.
#
# Usage:
#   scripts/run_sae_sweep_tmux.sh
#
#   # GraphCast-style sweep
#   CONFIG_NAME=sae/sae_train_graphcast \
#       CACHE_DIR=data/sae/layer7_graphcast \
#       scripts/run_sae_sweep_tmux.sh
#
#   # a narrower sweep
#   SWEEP_M="4096" SWEEP_K="16 32 64" \
#       scripts/run_sae_sweep_tmux.sh
#
#   # pin a GPU and a different layer
#   LAYER_INDEX=3 CUDA_DEVICES=1 SESSION_NAME=sweep-l3 \
#       scripts/run_sae_sweep_tmux.sh
#
#   # retrain every point, replacing existing dictionaries (e.g. after
#   # changing the training recipe)
#   OVERWRITE=1 scripts/run_sae_sweep_tmux.sh
#
# With OVERWRITE=1 nothing is skipped, so restarting after a crash
# retrains the points that had already finished. Each sae.pt is only
# replaced when its run completes; history.json and the Hydra record
# in data/sae/runs/ are replaced by the new run.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-mymodel-sae-sweep}"
CONFIG_NAME="${CONFIG_NAME:-}"
CONDA_SH="${CONDA_SH:-/cerea_raid/users/chaopeng.ji/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-MyModel}"
LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/logs/${SESSION_NAME}}"
OMP_THREADS="${OMP_NUM_THREADS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LAYER_INDEX="${LAYER_INDEX:-7}"
SWEEP_M="${SWEEP_M:-2048 4096 8192}"
SWEEP_K="${SWEEP_K:-16 32 64}"
CACHE_DIR="${CACHE_DIR:-data/sae/layer${LAYER_INDEX}}"
OVERWRITE="${OVERWRITE:-0}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-${SESSION_NAME}_${TIMESTAMP}}"
LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"
CMD_FILE="${LOG_ROOT}/${RUN_NAME}.cmd"
PID_FILE="${LOG_ROOT}/${RUN_NAME}.tmux_session"
LAUNCHER_FILE="${LOG_ROOT}/${RUN_NAME}.launcher.sh"
EXTRA_ARGS=""
HYDRA_CONFIG_ARG=""
if [[ -n "${CONFIG_NAME}" ]]; then
    if [[ ! "${CONFIG_NAME}" =~ ^[A-Za-z0-9_./-]+$ ]]; then
        echo "invalid Hydra CONFIG_NAME: ${CONFIG_NAME}" >&2
        exit 1
    fi
    HYDRA_CONFIG_ARG="--config-name=${CONFIG_NAME}"
fi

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
    EXTRA_ARGS+=" $(printf '%q' "${arg}")"
done

CUDA_LINE=""
if [[ -n "${CUDA_DEVICES:-}" ]]; then
    CUDA_LINE="export CUDA_VISIBLE_DEVICES=\"${CUDA_DEVICES}\""
fi

printf '%s\n' "cd \"${REPO_DIR}\"" > "${CMD_FILE}"
printf '%s\n' "source \"${CONDA_SH}\"" >> "${CMD_FILE}"
printf '%s\n' "conda activate \"${CONDA_ENV_NAME}\"" >> "${CMD_FILE}"
printf '%s\n' "# sweep m=[${SWEEP_M}] k=[${SWEEP_K}]" >> "${CMD_FILE}"
for m in ${SWEEP_M}; do
    for k in ${SWEEP_K}; do
        printf '%s\n' \
            "${PYTHON_BIN} -m MyModel.interpret.train_sae ${HYDRA_CONFIG_ARG} hydra.job.chdir=false layer_index=${LAYER_INDEX} cache_dir=${CACHE_DIR} sae.n_dict=${m} sae.k=${k}" \
            >> "${CMD_FILE}"
    done
done

cat > "${LAUNCHER_FILE}" <<EOF
#!/usr/bin/env bash
set -uo pipefail
set +u
source "${CONDA_SH}"
conda activate "${CONDA_ENV_NAME}"
set -u
cd "${REPO_DIR}"
export OMP_NUM_THREADS="${OMP_THREADS}"
export PYTHONUNBUFFERED=1
${CUDA_LINE}

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[\$(stamp)] Host: \$(hostname)" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Workdir: ${REPO_DIR}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Session: ${SESSION_NAME}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Sweep m: ${SWEEP_M}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Sweep k: ${SWEEP_K}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Cache dir: ${CACHE_DIR}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Overwrite existing: ${OVERWRITE}" | tee -a "${LOG_FILE}"

failed=""
skipped=""
done_points=""

for m in ${SWEEP_M}; do
  for k in ${SWEEP_K}; do
    out_dir="${CACHE_DIR}/dict_m\${m}_k\${k}"
    if [[ "${OVERWRITE}" != "1" && -f "\${out_dir}/sae.pt" ]]; then
      echo "[\$(stamp)] SKIP m=\${m} k=\${k} (\${out_dir}/sae.pt exists)" \\
          | tee -a "${LOG_FILE}"
      skipped="\${skipped} m\${m}k\${k}"
      continue
    fi

    # lr ~ 1/sqrt(m), anchored at 1e-4 for m=4096; k_aux stays at m/8
    # so the AuxK revival bandwidth tracks the dictionary size.
    lr=\$(awk -v m="\${m}" 'BEGIN{printf "%.4e", 1.0e-4*sqrt(4096.0/m)}')
    k_aux=\$(( m / 8 ))

    echo "[\$(stamp)] === m=\${m} k=\${k} lr=\${lr} k_aux=\${k_aux} ===" \\
        | tee -a "${LOG_FILE}"

    if ${PYTHON_BIN} -m MyModel.interpret.train_sae ${HYDRA_CONFIG_ARG} hydra.job.chdir=false \\
        layer_index=${LAYER_INDEX} \\
        cache_dir=${CACHE_DIR} \\
        sae.n_dict="\${m}" \\
        sae.k="\${k}" \\
        sae.k_aux="\${k_aux}" \\
        lr="\${lr}"${EXTRA_ARGS} 2>&1 | tee -a "${LOG_FILE}"; then
      echo "[\$(stamp)] OK m=\${m} k=\${k}" | tee -a "${LOG_FILE}"
      done_points="\${done_points} m\${m}k\${k}"
    else
      echo "[\$(stamp)] FAILED m=\${m} k=\${k}" | tee -a "${LOG_FILE}"
      failed="\${failed} m\${m}k\${k}"
    fi
  done
done

echo "[\$(stamp)] Sweep finished" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Completed:\${done_points:- none}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Skipped:\${skipped:- none}" | tee -a "${LOG_FILE}"
echo "[\$(stamp)] Failed:\${failed:- none}" | tee -a "${LOG_FILE}"
EOF
chmod +x "${LAUNCHER_FILE}"

tmux new-session -d -s "${SESSION_NAME}" "bash \"${LAUNCHER_FILE}\""
printf '%s\n' "${SESSION_NAME}" > "${PID_FILE}"

echo "Started tmux session: ${SESSION_NAME}"
echo "Sweep m: ${SWEEP_M}"
echo "Sweep k: ${SWEEP_K}"
echo "Cache dir: ${CACHE_DIR}"
echo "Overwrite existing: ${OVERWRITE}"
echo "Log file: ${LOG_FILE}"
echo "Command file: ${CMD_FILE}"
echo "Attach: tmux attach -t ${SESSION_NAME}"
echo "Tail log: tail -f \"${LOG_FILE}\""
