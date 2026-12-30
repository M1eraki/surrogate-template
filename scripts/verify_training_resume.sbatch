#!/bin/bash
#SBATCH --job-name=verify_resume
#SBATCH --partition=prepost
#SBATCH --account=jwo@h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=verify-resume-%j.log
#SBATCH --error=verify-resume-%j.log

# Submit from the checkout root. Each optional argument is a checkpoint path.
set -eo pipefail
module purge
module load "${MINIFORGE_MODULE:-miniforge/25.9.1}"
eval "$(conda shell.bash hook)"
conda activate "${JZ_ENV:-MyModel}"
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:$PWD/flow-core:$PWD/flow-train:$PWD/flow-forecast"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
verify_resume() {
    env LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" \
        python -B scripts/verify_training_resume.py "$@"
}
if (( $# == 0 )); then
    verify_resume
else
    for path in "$@"; do
        echo "Checking $path"
        verify_resume --checkpoint "$path"
    done
fi
