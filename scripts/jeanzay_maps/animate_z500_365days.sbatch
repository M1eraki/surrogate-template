#!/bin/bash
#SBATCH --job-name=Z500_002
#SBATCH --partition=prepost
#SBATCH --account=jwo@h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=Z500-%j.out
#SBATCH --error=Z500-%j.err

# Submit from ~/XuanJi. ARCHIVE_PATH selects an explicit tar, including versioned copies.
set -eo pipefail
module purge
module load "${MINIFORGE_MODULE:-miniforge/25.9.1}"
eval "$(conda shell.bash hook)"
conda activate "${JZ_ENV:-MyModel}"
module load "${FFMPEG_MODULE:-ffmpeg/8.1}"
set -u
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
script=evaluation/jeanzay_maps/animate_forecast_daily00.py
if [[ ! -f $script ]]; then script=scripts/jeanzay_maps/animate_forecast_daily00.py; fi
name=${FORECAST_NAME:-XuanJi_det_swin_1p5_002_365days}
[[ $name =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
label=${LABEL:-XuanJi 002}
# Preserve the plot label, sanitizing only the filename component.
file_label=${label//[![:alnum:]_.-]/_}
out="${OUT_DIR:-$WORK/XuanJi/data}/animations/$name"
mkdir -p "$out"
root=${FORECAST_ROOT:-$SCRATCH/XuanJi/forecasts}
data="$root/$name/forecast.zarr"
if [[ -z ${ARCHIVE_PATH:-} && -d $root ]]; then
    exec 8>>"$root/.$name.lock"
    flock -s 8
fi
if [[ -n ${ARCHIVE_PATH:-} || ! -d $data ]]; then
    archive=${ARCHIVE_PATH:-}
    if [[ -z $archive ]]; then
        dir=${ARCHIVE_ROOT:-$STORE/XuanJi/forecasts}
        for f in "$dir/$name.tar" "$dir/${name}_"[0-9]*_[0-9]*.tar; do
            if [[ -s $f && ( -z $archive || $f -nt $archive ) ]]; then archive=$f; fi
        done
    fi
    [[ -s $archive ]] || { echo "Missing $data and no completed archive for $name" >&2; exit 1; }
    tmp=$(mktemp -d "$SCRATCH/z500-$SLURM_JOB_ID.XXXXXX")
    trap 'rm -rf --one-file-system -- "$tmp"' EXIT
    echo "Reading archive $archive"
    tar -xf "$archive" -C "$tmp" "$name/forecast.zarr"
    data="$tmp/$name/forecast.zarr"
elif [[ -f $root/$name/.forecast-status ]]; then
    grep -Eq '^complete [0-9]+$' "$root/$name/.forecast-status" ||
        { echo "Forecast not complete" >&2; exit 1; }
fi
flags=(--forecast-only)
suffix=forecast
if [[ ${WITH_ERA5:-0} == 1 ]]; then
    flags=()
    suffix=era5
fi
export MPLCONFIGDIR="$out/.mplconfig" OMP_NUM_THREADS=1
env LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" \
    python -Bu "$script" --forecast-path "$data" --init-time "2020-01-01 00:00:00" \
    --var-name geopotential --level 500 --height --require-days 365 \
    --label "$label" --fps "${FPS:-6}" --ffmpeg-path "$(command -v ffmpeg)" \
    --output "$out/Z500_daily00_${suffix}_${file_label}.mp4" "${flags[@]}"
