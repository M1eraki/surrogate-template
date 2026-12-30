#!/bin/bash
# Submit from the checkout root. Positional arguments are Hydra forecast overrides.
set -euo pipefail
cd "${REPO_DIR:-$(dirname "$0")}"
export REPO_DIR="$PWD"
: "${EXP_NAME:?Set EXP_NAME}"
export FORECAST_NAME=${FORECAST_NAME:-$EXP_NAME}
export FORECAST_ROOT=${FORECAST_ROOT:-${SCRATCH:?}/XuanJi/forecasts}
export EVAL_ROOT=${EVAL_ROOT:-${OUT_DIR:-${WORK:?}/XuanJi/data}/forecasts/evaluation}
[[ $FORECAST_NAME =~ ^[[:alnum:]][[:alnum:]_.-]*$ && $FORECAST_ROOT = /* ]] || exit 2
if [[ ${MODEL:-samearch} == flow ]]; then
    echo "MODEL=flow training only. No 1.5 degree Flow forecast entry point." >&2
    exit 2
fi
evaluate=${AUTO_EVAL:-true}
archive=${AUTO_ARCHIVE:-true}
for flag in "$evaluate" "$archive"; do
    [[ $flag == true || $flag == false ]] || { echo "Use true or false" >&2; exit 2; }
done
export DELETE_AFTER_VERIFY=${DELETE_AFTER_VERIFY:-1}
[[ $DELETE_AFTER_VERIFY == 0 || $DELETE_AFTER_VERIFY == 1 ]] || exit 2
logs="${OUT_DIR:-$WORK/XuanJi/data}/logs"
mkdir -p "$logs"
gpu=(--constraint=h100 --account=jwo@h100)
case ${GPU_ARCH:-h100} in
    a100) gpu=(--constraint=a100 --account=jwo@a100 --qos=qos_gpu_a100-t3) ;;
    h100) ;;
    *) echo "Use GPU_ARCH=h100 or a100" >&2; exit 2 ;;
esac

submit_stage() {
    local stage=$1 result
    shift
    result=$(sbatch --parsable --job-name="${stage}_$FORECAST_NAME" \
        --output="$logs/$stage-%j.out" --error="$logs/$stage-%j.err" "$@")
    last_id=${result%%;*}
    [[ $last_id =~ ^[0-9]+$ ]] || { echo "Unexpected job ID: $result" >&2; exit 1; }
    echo "$stage job $last_id"
}
dependency=()
if [[ -n ${FORECAST_AFTER_JOB:-} ]]; then
    [[ $FORECAST_AFTER_JOB =~ ^[0-9]+$ ]] || exit 2
    dependency=(--dependency="afterok:$FORECAST_AFTER_JOB" --kill-on-invalid-dep=yes)
fi
submit_stage forecast "${gpu[@]}" "${dependency[@]}" --nodes=1 --ntasks-per-node=1 --gres=gpu:1 \
    train_1p5.sbatch forecast "$@"
export EXPECTED_FORECAST_JOB="$last_id"
if [[ $evaluate == true ]]; then
    submit_stage eval "${gpu[@]}" --dependency="afterok:$last_id" --kill-on-invalid-dep=yes \
        evaluation/eval_hires_1p5.sbatch --var-levels all
fi
if [[ $archive == true ]]; then
    submit_stage archive --dependency="afterok:$last_id" --kill-on-invalid-dep=yes \
        archive_forecasts.sbatch "$FORECAST_NAME"
fi
echo "Logs: $logs"
