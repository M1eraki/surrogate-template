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
#   sbatch train_1p5.sbatch smoke|train
#   sbatch --ntasks-per-node=1 --gres=gpu:1 train_1p5.sbatch forecast
#   bash train_1p5.sbatch a100 train [Hydra overrides...]  # 8 GPUs
#   bash train_1p5.sbatch a100 forecast                    # 1 GPU
# "bash train_1p5.sbatch check" uses the currently activated Python.
# Outputs below OUT_DIR:
#   models/<EXP_NAME>/          checkpoints and hydra config (smoke, train)
#   wandb/                      offline wandb runs (smoke, train)
#   forecasts/<FORECAST_NAME>/  forecast.zarr and hydra config (forecast)
set -eo pipefail
# Select A100 resources before Slurm allocates the job.
if [[ ${1:-} == a100 ]]; then
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        echo "Run 'bash train_1p5.sbatch a100 ...' from the login node." >&2
        exit 2
    fi
    shift
    case "${1:-}" in
        train|smoke) gpus=8 ;;
        forecast) gpus=1 ;;
        *) echo "Use bash train_1p5.sbatch a100 train|smoke|forecast" >&2; exit 2 ;;
    esac
    export GPU_ARCH=a100
    exec sbatch --constraint=a100 --account=jwo@a100 --qos=qos_gpu_a100-t3 \
        --nodes=1 --ntasks-per-node="$gpus" --gres="gpu:$gpus" \
        --cpus-per-task=8 "${BASH_SOURCE[0]}" "$@"
fi
mode=${1:-smoke}
if [[ $# -gt 0 ]]; then shift; fi
overrides=("$@")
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
        # Preload Conda's C++ runtime for Python only, leaving srun's library paths intact.
        task_python=(env "LD_PRELOAD=${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}" python)
        ;;
    *) echo "Use check, smoke, train or forecast" >&2; exit 2 ;;
esac
set -u
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ "$mode" == forecast ]]; then
    need=(configs/forecast.yaml MyModel/trusted_forecast_cli.py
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
data_dir=${DATA_DIR:-/lustre/fswork/projects/rech/jwo/ukv19eg/data/more_level_data}
out=${OUT_DIR:-/lustre/fswork/projects/rech/jwo/ukv19eg/XuanJi/data}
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
    swin)
        experiment=same_arch_swin_1p5
        extra=("network.use_checkpoint=${CHECKPOINT_BLOCKS:-true}")
        ;;
    geoarches)
        experiment=geoarches_det_swin_1p5
        extra=("network.gradient_checkpointing=${CHECKPOINT_BLOCKS:-true}")
        ;;
    *) echo "MODEL must be samearch, swin or geoarches" >&2; exit 2 ;;
esac
name=${EXP_NAME:-${model}_1p5_4c17ea1_001}
if [[ "$mode" == smoke ]]; then
    name="${name}_smoke_${SLURM_JOB_ID}"
fi
run="$out/models/$name"

if [[ "$mode" == forecast ]]; then
    if [[ "${SLURM_NTASKS_PER_NODE:-1}" != 1 ]]; then
        echo "Forecast runs one process on one GPU: sbatch" \
            "--ntasks-per-node=1 --gres=gpu:1 train_1p5.sbatch forecast" >&2
        exit 1
    fi
    fc_name=${FORECAST_NAME:-$name}
    fc_dir="$out/forecasts/$fc_name"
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
    # Keep Dask spill files off the compute node's small temporary disk.
    export TMPDIR="$fc_dir/tmp_${SLURM_JOB_ID}"
    export DASK_TEMPORARY_DIRECTORY="$TMPDIR"
    mkdir -p "$TMPDIR"
    echo "TMPDIR=$TMPDIR DASK_TEMPORARY_DIRECTORY=$DASK_TEMPORARY_DIRECTORY"
    printf '%q ' "${task_python[@]}" -m MyModel.trusted_forecast_cli "${args[@]}" \
        > "$fc_dir/command-${SLURM_JOB_ID}.txt"
    exec srun --kill-on-bad-exit=1 \
        "${task_python[@]}" -m MyModel.trusted_forecast_cli "${args[@]}"
fi

ckpt=${CKPT_PATH:-null}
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
if sys.argv[1] == "swin":
    from MyModel.networks.same_arch_swin import SameArchSwin
elif sys.argv[1] == "geoarches":
    import axial_attention
    from MyModel.networks.geoarches_det_swin_network import GeoArchesDetSwinNetwork
print("Torch", torch.__version__, "CUDA build", torch.version.cuda)
print("flow_train", flow_train.__file__, "flow_core", flow_core.__file__)
PY
    exec python -m flow_train --cfg job --resolve "${args[@]}"
fi
# Keep fsspec temporary files on the same filesystem as the checkpoints.
export TMPDIR="$run/tmp_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$out/wandb"
echo "TMPDIR=$TMPDIR"
printf '%q ' "${task_python[@]}" -m flow_train "${args[@]}" > "$run/command-${SLURM_JOB_ID}.txt"
srun --kill-on-bad-exit=1 "${task_python[@]}" -m flow_train "${args[@]}"

