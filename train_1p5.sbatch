#!/bin/bash
#SBATCH --job-name=det1p5
#SBATCH --output=det1p5-%j.out
#SBATCH --error=det1p5-%j.err
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --account=jwo@h100

# Run from the checkout root. Usage:
#   MODEL=swin sbatch train_1p5.sbatch smoke  # or MODEL=samearch, MODEL=geoarches
#   MODEL=flow BATCH_SIZE=1 sbatch train_1p5.sbatch smoke  # 1.5 degree flow matching
#   sbatch train_1p5.sbatch smoke|train
#   sbatch --ntasks-per-node=1 --gres=gpu:1 train_1p5.sbatch forecast
#   bash train_1p5.sbatch a100 train [Hydra overrides...]  # 8 GPUs
#   bash train_1p5.sbatch a100 forecast                    # 1 GPU
#   bash train_1p5.sbatch probe-requeue                   # H100, one restart only
#   H100_NODES=2 bash train_1p5.sbatch requeue [Hydra overrides...]
#   bash train_1p5.sbatch a100 requeue [Hydra overrides...]
#   AUTO_FORECAST=true bash train_1p5.sbatch a100 requeue  # set EXP_NAME and INIT_END
# "bash train_1p5.sbatch check" uses the currently activated Python.
# Outputs below OUT_DIR:
#   models/<EXP_NAME>/          checkpoints and hydra config (smoke, train)
#   wandb/                      offline wandb runs (smoke, train)
# Forecasts go to FORECAST_ROOT (default $SCRATCH/XuanJi/forecasts).
set -eo pipefail
# Submit dependencies once from the login node. Requeues retain the training job ID.
submit_training_chain() {
    local forecast=${AUTO_FORECAST:-false} archive=${AUTO_ARCHIVE_MODEL:-false}
    if [[ $forecast != true && $archive != true ]]; then
        exec sbatch "$@"
    fi
    : "${EXP_NAME:?Set EXP_NAME for dependent jobs}"
    local job logs
    if [[ $forecast == true ]]; then
        [[ ${MODEL:-samearch} != flow ]] || { echo "Flow inference is unavailable" >&2; exit 2; }
        : "${SCRATCH:?Set SCRATCH}"
        logs="${OUT_DIR:-$WORK/XuanJi/data}/logs"
        mkdir -p "$logs"
        set -- --open-mode=append --output="$logs/train-%j.out" --error="$logs/train-%j.err" "$@"
        export REQUIRE_TRAINING_COMPLETE=1
    fi
    job=$(sbatch --parsable "$@")
    job=${job%%;*}
    echo "Training job $job"
    [[ $job =~ ^[0-9]+$ ]] || exit 1
    if [[ $forecast == true ]]; then
        # Training resume options and Hydra overrides must not select forecast weights.
        unset CKPT_PATH TRUSTED_FLOW_CKPT REQUIRE_TRAINING_COMPLETE
        FORECAST_AFTER_JOB="$job" BATCH_SIZE="${FORECAST_BATCH_SIZE:-8}" \
            bash submit_forecast_pipeline.sh
    fi
    if [[ $archive == true ]]; then
        exec sbatch --job-name=archive_model --account=jwo@h100 --partition=prepost \
            --dependency="afterok:$job" --kill-on-invalid-dep=yes \
            --output="archive-model-%j.out" --error="archive-model-%j.err" \
            archive_models.sbatch "$EXP_NAME"
    fi
    exit 0
}
# Only opt-in training and the probe request a warning signal. Slurm sends
# USR2 to job steps, where Lightning's existing handler saves and requeues.
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    case "${1:-}" in
        probe-requeue|requeue)
            logs="${WORK:?WORK must be set}/XuanJi/data/logs"
            mkdir -p "$logs"
            if [[ $1 == probe-requeue ]]; then
                exec sbatch --job-name=probe-requeue --nodes=1 --ntasks-per-node=1 \
                    --gres=gpu:1 --time=00:03:00 --signal=USR2@90 --requeue \
                    --open-mode=append --output="$logs/probe-%j.log" \
                    --error="$logs/probe-%j.log" "${BASH_SOURCE[0]}" probe-requeue
            fi
            submit_training_chain --nodes="${H100_NODES:-1}" --ntasks-per-node=4 --gres=gpu:4 \
                --signal=USR2@600 --requeue --open-mode=append \
                --output="$logs/det1p5-%j.out" --error="$logs/det1p5-%j.err" \
                "${BASH_SOURCE[0]}" "$@"
            ;;
    esac
fi
if [[ ${1:-} == probe-requeue ]]; then
    marker="${WORK:?}/XuanJi/data/logs/probe-${SLURM_JOB_ID}.requested"
    echo "job=$SLURM_JOB_ID restart_count=${SLURM_RESTART_COUNT:-0}"
    if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then
        [[ -f $marker ]] || { echo "FAIL: restarted without USR2 request"; exit 1; }
        echo "PASS: USR2 received and same job restarted"
        exit 0
    fi
    # A persistent marker prevents a second request even if the counter is lost.
    exec srun --ntasks=1 bash -c '
        marker=$1
        request_restart() {
            trap "" USR2
            (set -C; echo "$SLURM_JOB_ID" > "$marker") || exit 1
            echo "Received USR2, requesting requeue of $SLURM_JOB_ID"
            scontrol requeue "$SLURM_JOB_ID" || exit 1
            sleep 60
            echo "FAIL: requeue did not restart job"
            exit 1
        }
        trap request_restart USR2
        echo "Waiting for Slurm USR2"
        while true; do sleep 1; done
    ' bash "$marker"
fi
# Select A100 resources before Slurm allocates the job.
if [[ ${1:-} == a100 ]]; then
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        echo "Run 'bash train_1p5.sbatch a100 ...' from the login node." >&2
        exit 2
    fi
    shift
    case "${1:-}" in
        train|smoke|requeue) gpus=8 ;;
        forecast) gpus=1 ;;
        *) echo "Use bash train_1p5.sbatch a100 train|requeue|smoke|forecast" >&2; exit 2 ;;
    esac
    export GPU_ARCH=a100
    if [[ $1 != train && $1 != requeue ]]; then unset AUTO_ARCHIVE_MODEL AUTO_FORECAST; fi
    requeue_opts=()
    if [[ $1 == requeue ]]; then
        requeue_opts=(--signal=USR2@600 --requeue --open-mode=append)
    fi
    submit_training_chain --constraint=a100 --account=jwo@a100 --qos=qos_gpu_a100-t3 \
        --nodes=1 --ntasks-per-node="$gpus" --gres="gpu:$gpus" \
        --cpus-per-task=8 "${requeue_opts[@]}" "${BASH_SOURCE[0]}" "$@"
fi
mode=${1:-smoke}
if [[ $# -gt 0 ]]; then shift; fi
overrides=("$@")
auto_resume=false
if [[ $mode == requeue ]]; then
    auto_resume=true
    mode=train
fi
case "$mode" in
    check) ;;
    smoke|train|forecast)
        : "${SLURM_JOB_ID:?Use sbatch for GPU runs}"
        module purge
        module load "${MINIFORGE_MODULE:-miniforge/25.9.1}"
        case "${SLURM_JOB_ACCOUNT:-}" in
            *@a100) module load arch/a100 ;;
            *@h100) module load arch/h100 ;;
            *) module load "arch/${GPU_ARCH:-h100}" ;;
        esac
        eval "$(conda shell.bash hook)"
        conda activate "${JZ_ENV:-MyModel}"
        # A fresh shared directory per allocation, including requeues.
        tmp_parent=${JOB_TMP_ROOT:-${SCRATCH:?SCRATCH must be set}}
        [[ $tmp_parent = /* ]] || { echo "Use an absolute JOB_TMP_ROOT" >&2; exit 1; }
        mkdir -p "$tmp_parent"
        job_tmp=$(mktemp -d "$tmp_parent/j${SLURM_JOB_ID}.XXXXXX")
        trap 'rm -rf --one-file-system -- "$job_tmp"' EXIT
        if (( ${#job_tmp} > 72 )); then
            echo "Set JOB_TMP_ROOT to a shorter shared path for AF_UNIX sockets" >&2
            exit 1
        fi
        export TMPDIR="$job_tmp"
        # Preload Conda's C++ runtime for Python only, leaving srun's library paths intact.
        task_python=(env "LD_PRELOAD=${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}" python)
        ;;
    *) echo "Use check, smoke, train or forecast" >&2; exit 2 ;;
esac
set -u
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ "$mode" == forecast ]]; then
    need=(configs/forecast.yaml MyModel/trusted_forecast_cli.py scripts/check_forecast_archives.py
        flow-core/flow_core/__init__.py flow-forecast/flow_forecast/__main__.py)
    splits=(test)
else
    need=(configs/train.yaml MyModel/networks/transformer_swin_unet.py
        flow-train/flow_train/__main__.py flow-core/flow_core/__init__.py)
    splits=(train val)
fi
for item in "${need[@]}"; do
    [[ -f "$item" ]] || { echo "Missing $PWD/$item" >&2; exit 1; }
done
export PYTHONPATH="$PWD:$PWD/flow-core:$PWD/flow-train:$PWD/flow-forecast"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
work_root=${WORK:-/lustre/fswork/projects/rech/jwo/ukv19eg}
data_dir=${DATA_DIR:-$work_root/data/more_level_data}
out=${OUT_DIR:-$work_root/XuanJi/data}
model_root=${MODEL_ROOT:-$out/models}
[[ "$model_root" = /* ]] || { echo "Use an absolute MODEL_ROOT" >&2; exit 1; }
[[ "$data_dir" = /* && "$out" = /* ]] || { echo "Use absolute paths" >&2; exit 1; }
items=(mean_std_all_timefirst_spatial_avg_from_wb2_train_same_arch_240_121.pt)
for split in "${splits[@]}"; do
    items+=("wb2_${split}_same_arch_240_121_t1.zarr/.zmetadata")
done
for item in "${items[@]}"; do
    [[ -r "$data_dir/$item" ]] || { echo "Missing $data_dir/$item" >&2; exit 1; }
done
# wandb appends "wandb/" to logger.save_dir=$out, so runs land in $out/wandb.
# Its cache goes there as well instead of the small $HOME.
export WANDB_MODE=offline WANDB_CACHE_DIR="$out/wandb/.cache"

model=${MODEL:-samearch}
case "$model" in
    samearch)
        experiment=same_arch_swin_unet_1p5
        extra=("network.use_checkpoint=${CHECKPOINT_BLOCKS:-false}")
        ;;
    flow)
        if [[ $mode == forecast ]]; then
            echo "MODEL=flow supports training only. Flow inference requires a velocity integrator." >&2
            exit 2
        fi
        experiment=same_arch_flow_swin_unet_1p5
        extra=("network.use_checkpoint=${CHECKPOINT_BLOCKS:-true}")
        ;;
    swin)
        experiment=same_arch_swin_1p5
        extra=("network.use_checkpoint=${CHECKPOINT_BLOCKS:-true}")
        ;;
    geoarches)
        experiment=geoarches_det_swin_1p5
        extra=("network.gradient_checkpointing=${CHECKPOINT_BLOCKS:-true}")
        ;;
    *) echo "MODEL must be samearch, flow, swin or geoarches" >&2; exit 2 ;;
esac
name=${EXP_NAME:-${model}_1p5_4c17ea1_001}
if [[ "$mode" == smoke ]]; then
    name="${name}_smoke_${SLURM_JOB_ID}"
fi
run="$model_root/$name"

if [[ "$mode" == forecast ]]; then
    if [[ "${SLURM_NTASKS_PER_NODE:-1}" != 1 ]]; then
        echo "Forecast runs one process on one GPU: sbatch" \
            "--ntasks-per-node=1 --gres=gpu:1 train_1p5.sbatch forecast" >&2
        exit 1
    fi
    fc_name=${FORECAST_NAME:-$name}
    forecast_root=${FORECAST_ROOT:-${SCRATCH:?}/XuanJi/forecasts}
    [[ $forecast_root = /* && $fc_name =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
    fc_dir="$forecast_root/$fc_name"
    mkdir -p "$forecast_root"
    exec 8>>"$forecast_root/.$fc_name.lock"
    flock -n 8 || { echo "Forecast in use: $fc_name" >&2; exit 1; }
    [[ ! -L "$fc_dir" ]] || exit 1
    store="$fc_dir/forecast.zarr"
    ckpt=${CKPT_PATH:-$run/best.ckpt}
    restart=${RESTART:-false}
    init_start=${INIT_START:-2020-01-01 00:00:00}
    if [[ ! -r "$run/hydra/config.yaml" ]]; then
        echo "Missing training run $run/hydra/config.yaml" >&2; exit 1
    fi
    if [[ ! -r "$ckpt" ]]; then
        echo "Missing checkpoint $ckpt" >&2; exit 1
    fi
    # The forecast CLI swaps a ckpt_path outside training_run_dir for its
    # best.ckpt, so another checkpoint must come from the same run folder.
    if [[ "$(dirname "$ckpt")" != "$run" ]]; then
        echo "CKPT_PATH must be a checkpoint in $run" >&2; exit 1
    fi
    if [[ -e "$store" && "$restart" != true ]]; then
        echo "Existing $store. Set RESTART=true or a new FORECAST_NAME." >&2
        exit 1
    fi
    args=(
        "experiments=${experiment}_forecast" "exp_name=$fc_name"
        "training_run_dir=$run" "ckpt_path=$ckpt"
        "io.data_path=$data_dir/wb2_test_same_arch_240_121_t1.zarr"
        "io.store_path=$store" "io.restart=$restart"
        "hydra.run.dir=$fc_dir" hydra.job.chdir=false
        "init_start=$init_start" "init_end=${INIT_END:-$init_start}"
        "load_ema=${LOAD_EMA:-true}"
        trainer.precision=32-true
        ${INIT_FREQ:+"init_freq=$INIT_FREQ"}
        ${LEAD_TIME:+"lead_time=$LEAD_TIME"}
        ${BATCH_SIZE:+"batch_size=$BATCH_SIZE"}
        ${NUM_WORKERS:+"num_workers=$NUM_WORKERS"}
        ${overrides[@]+"${overrides[@]}"}
    )
    echo "model=$model run=$run ckpt=$ckpt python=$(command -v python)"
    echo "forecast=$store"
    if [[ -f COMMIT ]]; then cat COMMIT; fi
    export DASK_TEMPORARY_DIRECTORY="$TMPDIR"
    mkdir -p "$TMPDIR" "$fc_dir"
    echo "TMPDIR=$TMPDIR DASK_TEMPORARY_DIRECTORY=$DASK_TEMPORARY_DIRECTORY"
    printf '%q ' "${task_python[@]}" -m MyModel.trusted_forecast_cli "${args[@]}" \
        > "$fc_dir/command-${SLURM_JOB_ID}.txt"
    # Invalidate any previous success before restarting an existing store.
    printf 'running %s\n' "$SLURM_JOB_ID" > "$fc_dir/.forecast-status"
    srun --kill-on-bad-exit=1 \
        "${task_python[@]}" -m MyModel.trusted_forecast_cli "${args[@]}" |
        tee "$fc_dir/forecast-${SLURM_JOB_ID}.log"
    grep -Fq 'Completeness check passed' "$fc_dir/forecast-${SLURM_JOB_ID}.log" ||
        { echo "Missing final forecast completeness check" >&2; exit 1; }
    python -B scripts/check_forecast_archives.py --check-config "$store"
    printf 'complete %s\n' "$SLURM_JOB_ID" > "$fc_dir/.forecast-status.tmp"
    mv -T "$fc_dir/.forecast-status.tmp" "$fc_dir/.forecast-status"
    exit 0
fi

ckpt=${CKPT_PATH:-null}
restart_count=${SLURM_RESTART_COUNT:-0}
if [[ $auto_resume == true ]]; then
    for arg in "${overrides[@]}"; do
        case "$arg" in
            ckpt_path=*|trainer.default_root_dir=*)
                echo "For requeue use CKPT_PATH and EXP_NAME instead of $arg" >&2
                exit 2 ;;
        esac
    done
    # Only accept a new Lightning HPC checkpoint produced during this attempt.
    # An explicit CKPT_PATH is the starting point for the first allocation only.
    state="$run/.requeue-$SLURM_JOB_ID"
    latest=0
    for path in "$run"/hpc_ckpt_*.ckpt; do
        [[ ${path##*/} =~ ^hpc_ckpt_([0-9]+)\.ckpt$ ]] || continue
        version=$((10#${BASH_REMATCH[1]}))
        if (( version > latest )); then latest=$version; fi
    done
    if (( restart_count > 0 )); then
        if ! read -r previous baseline < "$state" ||
           (( previous + 1 != restart_count || latest <= baseline )); then
            echo "No new HPC checkpoint for job $SLURM_JOB_ID. Refusing stale restart." >&2
            exit 1
        fi
        ckpt="$run/hpc_ckpt_${latest}.ckpt"
        [[ -s $ckpt ]] || { echo "Empty checkpoint: $ckpt" >&2; exit 1; }
    elif [[ $ckpt == null && $latest != 0 ]]; then
        echo "Existing HPC checkpoints. Set CKPT_PATH or use a new EXP_NAME." >&2
        exit 1
    fi
    echo "job=$SLURM_JOB_ID restart_count=$restart_count ckpt_path=$ckpt"
fi
if [[ "$mode" == smoke ]]; then
    ckpt=null
    extra+=(trainer.max_steps=2 +trainer.limit_train_batches=2
        +trainer.limit_val_batches=1 +trainer.num_sanity_val_steps=0
        +trainer.log_every_n_steps=1)
fi
if [[ "$ckpt" != null && ! -r "$ckpt" ]]; then
    echo "Missing resume checkpoint $ckpt" >&2; exit 1
fi
if [[ "$mode" == train && "$ckpt" == null && -e "$run/hydra/config.yaml" ]]; then
    echo "Existing run $run. Set CKPT_PATH or use a new EXP_NAME." >&2; exit 1
fi

nodes=${SLURM_JOB_NUM_NODES:-1}
devices=${SLURM_NTASKS_PER_NODE:-4}
batch=${BATCH_SIZE:-2}
accum=${ACCUMULATE:-1}
echo "model=$model data=$data_dir output=$run python=$(command -v python)"
echo "wandb=$out/wandb"
echo "nodes=$nodes devices/node=$devices global batch=$((nodes*devices*batch*accum))"
if [[ -f COMMIT ]]; then cat COMMIT; fi
args=(
    "experiments=${experiment}_train" "exp_name=$name" "data.data_path=$data_dir"
    "hydra.run.dir=$run" hydra.job.chdir=false "trainer.default_root_dir=$run"
    "callbacks.model_checkpoint_best.dirpath=$run"
    "callbacks.model_checkpoint_last.dirpath=$run"
    "callbacks.model_checkpoint_step.dirpath=$run"
    callbacks.model_checkpoint_step.every_n_train_steps=5000
    callbacks.model_checkpoint_step.save_top_k=1
    callbacks.model_checkpoint_step.save_weights_only=false
    "logger.save_dir=$out" "logger.name=$name" ++logger.offline=true
    callbacks.tqdm_pbar.refresh_rate=0 "ckpt_path=$ckpt"
    "batch_size=$batch" "num_workers=${NUM_WORKERS:-4}"
    "trainer.devices=$devices" "trainer.num_nodes=$nodes"
    trainer.precision=bf16-mixed trainer.strategy=ddp
    "++trainer.accumulate_grad_batches=$accum"
    "train_module.total_steps=${TOTAL_STEPS:-700000}" "${extra[@]}"
    ${overrides[@]+"${overrides[@]}"}
)
if [[ "$mode" == check ]]; then
    python - "$model" <<'PY'
import sys, torch, lightning, hydra, tensorstore, wandb, zarr
from scipy.special import sph_harm_y
import flow_core, flow_train, MyModel.data
from MyModel.networks.same_arch_swin_unet import SameArchSwinUNet
from MyModel.modules.pole_cropped_train_module import PoleCroppedSameArchTrainModule
if sys.argv[1] == "flow":
    from MyModel.modules.pole_cropped_flow_train_module import PoleCroppedFlowTrainModule
elif sys.argv[1] == "swin":
    from MyModel.networks.same_arch_swin import SameArchSwin
elif sys.argv[1] == "geoarches":
    import axial_attention
    from MyModel.networks.geoarches_det_swin_network import GeoArchesDetSwinNetwork
print("Torch", torch.__version__, "CUDA build", torch.version.cuda)
print("flow_train", flow_train.__file__, "flow_core", flow_core.__file__)
PY
    exec python -m flow_train --cfg job --resolve "${args[@]}"
fi
mkdir -p "$TMPDIR" "$run" "$out/wandb"
echo "TMPDIR=$TMPDIR"
command_id=$SLURM_JOB_ID
if [[ $auto_resume == true ]]; then
    printf '%s %s\n' "$restart_count" "$latest" > "$state.tmp"
    mv "$state.tmp" "$state"
    if (( restart_count > 0 )); then command_id+="-$restart_count"; fi
fi
printf '%q ' "${task_python[@]}" -m flow_train "${args[@]}" > "$run/command-${command_id}.txt"
srun --kill-on-bad-exit=1 "${task_python[@]}" -m flow_train "${args[@]}"

