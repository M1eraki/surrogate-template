#!/bin/bash
#SBATCH --job-name=archive_model
#SBATCH --partition=prepost
#SBATCH --account=jwo@h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=20:00:00
#SBATCH --output=archive-model-%j.out
#SBATCH --error=archive-model-%j.err

# Submit after training finishes. Never remove the WORK checkpoint directory.
set -euo pipefail
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
SRC=${MODEL_ROOT:-${OUT_DIR:-${WORK:?}/XuanJi/data}/models}
DST=${MODEL_ARCHIVE_ROOT:-${STORE:?}/XuanJi/models}
source scripts/archive_verified.sh
if (( $# == 0 )); then set -- "${EXP_NAME:?Give a model directory name}"; fi
for NAME in "$@"; do
    [[ $NAME =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
    [[ -s "$SRC/$NAME/hydra/config.yaml" ]] || { echo "Missing config: $NAME" >&2; exit 1; }
    ckpt=$(find "$SRC/$NAME" -maxdepth 1 -type f -name '*.ckpt' -size +0c -print -quit)
    [[ -n $ckpt ]] || { echo "Missing checkpoint: $NAME" >&2; exit 1; }
    archive_verified "$NAME"
done
