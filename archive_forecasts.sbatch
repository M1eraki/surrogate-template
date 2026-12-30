#!/bin/bash
#SBATCH --job-name=archive_fc
#SBATCH --partition=prepost
#SBATCH --account=jwo@h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=20:00:00
#SBATCH --output=archive-%j.out
#SBATCH --error=archive-%j.err

# Submit from the checkout root with one or more forecast directory names.
# Old unmarked outputs require ALLOW_LEGACY_FORECAST=1 and DELETE_AFTER_VERIFY=0.
set -euo pipefail
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
SRC=${FORECAST_ROOT:-${SCRATCH:?}/XuanJi/forecasts}
DST=${ARCHIVE_ROOT:-${STORE:?}/XuanJi/forecasts}
source scripts/archive_verified.sh
DELETE_AFTER_VERIFY=${DELETE_AFTER_VERIFY:-1}
[[ $DELETE_AFTER_VERIFY == 0 || $DELETE_AFTER_VERIFY == 1 ]] || exit 2
if [[ $DELETE_AFTER_VERIFY == 1 ]]; then
    unset ALLOW_LEGACY_FORECAST
fi

if (( $# == 0 )); then
    set -- XuanJi_det_swin_1p5_{001,002,003,001_365days}
fi
for NAME in "$@"; do
    [[ $NAME =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
    SOURCE="$SRC/$NAME"
    exec 8>>"$SRC/.$NAME.lock"
    flock -n 8 || { echo "Forecast in use: $NAME" >&2; exit 1; }
    if [[ ! -e "$SOURCE" && -s "$DST/$NAME.tar" && -z ${EXPECTED_FORECAST_JOB:-} ]]; then
        echo "No source copy, skipping $NAME (archive not rechecked)"
        continue
    fi
    [[ -d "$SOURCE/forecast.zarr" && ! -L "$SOURCE" ]] || exit 1
    echo "Checking $NAME"
    python3 -B scripts/check_forecast_archives.py "$SOURCE/forecast.zarr" --require-complete
    archive_verified "$NAME"
    if [[ $DELETE_AFTER_VERIFY == 1 ]]; then
        echo "Removing verified forecast $SOURCE"
        rm -r --one-file-system -- "$SOURCE"
        echo "Deleted $SOURCE"
    fi
done
echo "Forecast archive job completed"
