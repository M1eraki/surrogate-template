#!/bin/bash
#SBATCH --job-name=flow_train
#SBATCH --output=flow_train_%j.out
#SBATCH --error=flow_train_%j.err
#SBATCH --constraint=a100
#SBATCH --partition=gpu_p5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --hint=nomultithread
#SBATCH --account=jwo@a100

set -euo pipefail
set -x

module purge
module load miniforge/25.9.1
module load arch/a100

eval "$(conda shell.bash hook)"
conda activate MyModel

export WANDB_MODE=online
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=INFO

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}}"
EXP_NAME="${EXP_NAME:-same_arch_flow_train_jz_8gpu_wandb}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"

if [[ ! -d "${REPO_DIR}" ]]; then
  echo "REPO_DIR does not exist: ${REPO_DIR}" >&2
  exit 1
fi

if [[ ! -f "${HOME}/.netrc" ]]; then
  echo "W&B credentials not found at ${HOME}/.netrc. Run 'wandb login' on the Jean Zay login node first." >&2
  exit 1
fi

cd "${REPO_DIR}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"
echo "SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unknown}"
echo "REPO_DIR=${REPO_DIR}"
echo "EXP_NAME=${EXP_NAME}"
which python
python --version
nvidia-smi -L

srun python -m scripts.train \
  experiments=same_arch_flow_train \
  exp_name="${EXP_NAME}" \
  hydra.job.chdir=false \
  logger.mode=online \
  logger.offline=false \
  logger.log_model=false \
  batch_size="${BATCH_SIZE}" \
  num_workers="${NUM_WORKERS}" \
  trainer.accelerator=gpu \
  trainer.devices=8 \
  trainer.num_nodes=1 \
  trainer.precision=bf16-mixed \
  trainer.strategy=ddp \
  "$@"
