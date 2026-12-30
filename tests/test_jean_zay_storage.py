"""Small Slurm command doubles and real tar verification in temporary trees."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(env, *args, success=True):
    proc = subprocess.run(["bash", *args], env=env, cwd=ROOT, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    assert (proc.returncode == 0) == success, proc.stdout
    return proc.stdout


@pytest.fixture()
def job(tmp_path):
    with tempfile.TemporaryDirectory(dir="/tmp") as scratch:
        env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", HOME=str(tmp_path),
                   SLURM_SUBMIT_DIR=str(ROOT), SLURM_JOB_ID="123", EXP_NAME="test",
                   WORK=str(tmp_path / "work"), STORE=str(tmp_path / "store"),
                   SCRATCH=scratch, CONDA_PREFIX=str(tmp_path), REAL_PYTHON=sys.executable)
        for name, body in {
            "module": "exit 0", "conda": "exit 0",
            "sbatch": '''echo "$* expected=${EXPECTED_FORECAST_JOB:-} batch=${BATCH_SIZE:-} ckpt=${CKPT_PATH:-none} guard=${REQUIRE_TRAINING_COMPLETE:-0}" >> "$HOME/jobs"
wc -l < "$HOME/jobs"''',
            "python": '''if [[ $* == *rmse_test_style_hires.py* ]]; then echo "$*"; exit 0; fi
exec "$REAL_PYTHON" "$@"''',
            "srun": '''echo "$@"
test -d "$TMPDIR" || exit 4
if [[ $* == *trusted_forecast_cli* ]]; then
    dest="$SCRATCH/XuanJi/forecasts/test"
    mkdir -p "$dest/hydra"
    printf 'init_start: "2020-01-01"\ninit_end: "2020-01-01 06:00"\ninit_freq: 6h\nstep_freq: 6h\nlead_time: 12h\nensemble_size: 1\n' > "$dest/hydra/resolved_config.yaml"
    echo "Completeness check passed"
fi
exit "${MOCK_EXIT:-0}"''',
        }.items():
            tool = tmp_path / name
            tool.write_text("#!/bin/bash\n" + body + "\n")
            tool.chmod(0o755)
        data = Path(env["WORK"]) / "data/more_level_data"
        for split in ("train", "val", "test"):
            store = data / f"wb2_{split}_same_arch_240_121_t1.zarr"
            store.mkdir(parents=True)
            (store / ".zmetadata").touch()
        (data / "mean_std_all_timefirst_spatial_avg_from_wb2_train_same_arch_240_121.pt").touch()
        model = Path(env["WORK"]) / "XuanJi/data/models/test"
        (model / "hydra").mkdir(parents=True)
        (model / "hydra/config.yaml").write_text("config")
        (model / "best.ckpt").write_bytes(b"checkpoint")
        forecast = Path(scratch) / "XuanJi/forecasts/test"
        truth = forecast / "forecast.zarr/truth"
        truth.mkdir(parents=True)
        (truth / ".zattrs").write_text(json.dumps({"_ARRAY_DIMENSIONS":
                                                  ["init_time", "lead_time", "ensemble"]}))
        (truth / ".zarray").write_text(json.dumps({"shape": [2, 2, 1], "chunks": [1, 1, 1]}))
        for i in range(2):
            for j in range(2):
                (truth / f"{i}.{j}.0").write_bytes(b"chunk")
        (forecast / ".forecast-status").write_text("complete 123\n")
        yield env, forecast, model


def test_forecast_eval_archive(job):
    env, forecast, model = job
    env.update(RESTART="true", FORECAST_NAME="test")
    output = run(env, "train_1p5.sbatch", "forecast")
    assert f"ckpt_path={model}/best.ckpt" in output
    assert f"io.store_path={forecast}/forecast.zarr" in output
    assert not list(Path(env["SCRATCH"]).glob("j123.*"))
    env["EXPECTED_FORECAST_JOB"] = "123"
    output = run(env, "evaluation/eval_hires_1p5.sbatch")
    assert f"--forecast test={forecast}/forecast.zarr" in output
    assert f"--output-dir {env['WORK']}/XuanJi/data/forecasts/evaluation" in output
    run(dict(env, DELETE_AFTER_VERIFY="0"), "archive_forecasts.sbatch", "test")
    dst = Path(env["STORE"]) / "XuanJi/forecasts"
    assert forecast.is_dir() and (dst / "test.tar").exists()
    run(env, "archive_forecasts.sbatch", "test")
    assert not forecast.exists()
    version, = dst.glob("test_*_123.tar")
    with tarfile.open(version) as tar:
        assert tar.extractfile("test/forecast.zarr/truth/1.1.0").read() == b"chunk"
    subprocess.run([sys.executable, "scripts/check_forecast_archives.py", version],
                   cwd=ROOT, check=True)


@pytest.mark.parametrize("failure", [
    "missing", "empty", "wrong_job", "no_marker", "tar", "failed_run", "wrong_key", "wrong_shape",
])
def test_failed_job_keeps_source(job, failure):
    env, forecast, _ = job
    chunk = forecast / "forecast.zarr/truth/0.0.0"
    if failure == "missing":
        chunk.unlink()
    elif failure == "empty":
        chunk.write_bytes(b"")
    elif failure == "wrong_key":
        chunk.rename(chunk.with_name("c.0.0.0"))
    elif failure == "wrong_shape":
        (chunk.parent / ".zarray").write_text(json.dumps({"shape": [2, 4, 1], "chunks": [1, 2, 1]}))
        run(dict(env, RESTART="true"), "train_1p5.sbatch", "forecast", success=False)
    elif failure == "wrong_job":
        env["EXPECTED_FORECAST_JOB"] = "99"
    elif failure == "no_marker":
        (forecast / ".forecast-status").unlink()
    elif failure == "failed_run":
        run(dict(env, RESTART="true", MOCK_EXIT="7"), "train_1p5.sbatch", "forecast", success=False)
    else:
        fake = Path(env["HOME"]) / "tar"
        fake.write_text('#!/bin/bash\n[[ $1 == --compare ]] && exit 1\nexec /usr/bin/tar "$@"\n')
        fake.chmod(0o755)
    run(env, "archive_forecasts.sbatch", "test", success=False)
    assert forecast.is_dir() and not list(Path(env["STORE"]).rglob("*.tar"))


def test_training_and_model_archive(job):
    env, _, model = job
    output = run(dict(env, CKPT_PATH=str(model / "best.ckpt")), "train_1p5.sbatch", "requeue")
    assert f"trainer.default_root_dir={model}" in output
    assert not list(Path(env["SCRATCH"]).glob("j123.*"))
    run(env, "archive_models.sbatch", "test")
    assert (model / "best.ckpt").is_file()
    assert (Path(env["STORE"]) / "XuanJi/models/test.tar").is_file()


def test_dependencies(job):
    env, _, _ = job
    env.pop("SLURM_JOB_ID")
    run(env, "submit_forecast_pipeline.sh")
    run(dict(env, AUTO_ARCHIVE_MODEL="true"), "train_1p5.sbatch", "requeue")
    lines = (Path(env["HOME"]) / "jobs").read_text().splitlines()
    assert "--gres=gpu:1" in lines[0]
    assert "--dependency=afterok:1" in lines[1] and "expected=1" in lines[1]
    assert "evaluation/eval_hires_1p5.sbatch --var-levels all" in lines[1]
    assert "--dependency=afterok:2" in lines[2] and "archive_forecasts.sbatch test" in lines[2]
    assert "--signal=USR2@600" in lines[3]
    assert "--dependency=afterok:4" in lines[4] and "archive_models.sbatch test" in lines[4]


@pytest.mark.parametrize("network, overrides", [
    ("swin", ["network.n_heads=8"]),
    ("geoarches", ["network.use_constant_masks=true", "network.first_interaction_layer=linear"]),
])
def test_a100_training_pipeline(job, network, overrides):
    env, _, _ = job
    env.pop("SLURM_JOB_ID")
    env.update(MODEL=network, AUTO_FORECAST="true", AUTO_ARCHIVE_MODEL="true",
               BATCH_SIZE="1", FORECAST_BATCH_SIZE="8", CKPT_PATH="resume.ckpt")
    run(env, "train_1p5.sbatch", "a100", "requeue", *overrides)
    train, forecast, score, archive, model = (Path(env["HOME"]) / "jobs").read_text().splitlines()
    assert "--nodes=1 --ntasks-per-node=8 --gres=gpu:8" in train
    assert "--signal=USR2@600 --requeue" in train
    assert "batch=1 ckpt=resume.ckpt guard=1" in train
    assert "batch=8 ckpt=none guard=0" in forecast
    assert "--gres=gpu:1" in forecast
    assert all(arg in train and arg not in forecast for arg in overrides)
    assert "evaluation/eval_hires_1p5.sbatch --var-levels all" in score
    for stage in (train, forecast, score):
        assert "--constraint=a100" in stage
    for stage, dependency in [(forecast, 1), (score, 2), (archive, 3), (model, 1)]:
        assert f"--dependency=afterok:{dependency}" in stage
    assert "expected=2" in score and "expected=2" in archive
