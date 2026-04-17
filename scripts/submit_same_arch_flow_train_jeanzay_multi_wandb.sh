#!/bin/bash

set -euo pipefail
set -x

module purge
module load miniforge/25.9.1
module load arch/a100

conda activate MyModel

REPO_DIR="/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel"
cd "${REPO_DIR}"

EXP_NAME="${EXP_NAME:-same_arch_flow_train_jz_8gpu_wandb}"
HOURS="${HOURS:-20}"

if [[ -z "${IDRPROJ:-}" ]]; then
  echo "IDRPROJ is not set. Export it before running this script." >&2
  exit 1
fi

if [[ ! -f "${HOME}/.netrc" ]]; then
  echo "W&B credentials not found at ${HOME}/.netrc. Run 'wandb login' on the Jean Zay login node first." >&2
  exit 1
fi

python -m scripts.train --multirun \
  experiments=same_arch_flow_train \
  exp_name="${EXP_NAME}" \
  +computer=jeanzay_multi_wandb \
  hours="${HOURS}" \
  hydra.job.chdir=false \
  "$@"
