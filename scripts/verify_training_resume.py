"""Run CPU resume checks from the project root, optionally on a real run checkpoint."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import lightning.pytorch as pl
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from flow_train.__main__ import checkpoint_fit_kwargs


class Verified(Exception):
    """Stop a read-only run before any training batch."""


class CheckResume(pl.Callback):
    def __init__(self, path, kwargs, stop=False):
        self.path = path
        self.kwargs = kwargs
        self.stop = stop
        self.checked = False

    def on_train_start(self, trainer, pl_module):
        # Independent CPU view of the saved tensors, before any optimizer step.
        saved = torch.load(self.path, map_location="cpu", mmap=True,
                           weights_only=self.kwargs.get("weights_only", True))
        if trainer.global_step != saved["global_step"]:
            raise AssertionError("Global step mismatch")
        if not saved["optimizer_states"][0]["state"] or not saved["lr_schedulers"]:
            raise AssertionError("No optimizer or scheduler state")
        actual = {
            "state_dict": pl_module.state_dict(),
            "optimizer_states": [opt.state_dict() for opt in trainer.optimizers],
            "lr_schedulers": [c.scheduler.state_dict() for c in trainer.lr_scheduler_configs],
        }
        for key, value in actual.items():
            torch.testing.assert_close(value, saved[key], rtol=0, atol=0, equal_nan=True)
        lr = [g["lr"] for g in trainer.optimizers[0].param_groups]
        if lr != saved["lr_schedulers"][0]["_last_lr"]:
            raise AssertionError("Scheduler and optimizer learning rates disagree")
        print(f"PASS {self.path.name} step={trainer.global_step} lr={lr} "
              "model+EMA, optimizer and scheduler match", flush=True)
        self.checked = True
        if self.stop:
            raise Verified


def run(cfg, root, loader, steps, path=None, stop=False):
    cfg.ckpt_path = str(path) if path else None
    model = instantiate(cfg.train_module)
    model.hparams["batch_size"] = cfg.batch_size
    kwargs = checkpoint_fit_kwargs(cfg)
    check = CheckResume(path, kwargs, stop) if path else None
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_steps=steps, max_epochs=-1,
                         logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, default_root_dir=str(root),
                         limit_val_batches=0, callbacks=[check] if check else [])
    try:
        trainer.fit(model, train_dataloaders=loader, ckpt_path=cfg.ckpt_path, **kwargs)
    except Verified:
        pass
    if check and not check.checked:
        raise AssertionError("Restore check did not run")
    return trainer


def verify_file(path, root):
    cfg = OmegaConf.load(path.parent / "hydra/config.yaml")
    cfg.trainer.default_root_dir = str(path.parent)
    run(cfg, root, DataLoader([0]), -1, path, stop=True)


def small_test(root, flow):
    name = "same_arch_flow" if flow else "same_arch"
    stats = root / "stats.pt"
    torch.save(dict(in_mean=torch.zeros(82), in_std=torch.ones(82),
                    res_mean=torch.zeros(82), res_std=torch.ones(82),
                    lat_weights=torch.ones(9), lat_values=torch.linspace(-90, 90, 9)), stats)
    with initialize_config_dir(version_base=None, config_dir=str(Path.cwd() / "configs")):
        cfg = compose(config_name="train", overrides=[
            f"experiments={name}_swin_unet_1p5_train", f"data.stats_path={stats}",
            f"trainer.default_root_dir={root}", "batch_size=1",
            "network.raw_grid_shape=[16,9]", "network.hires_features=16", "network.n_heads=2",
            "network.window_size=[4,2]", "network.shift_size=[2,1]",
            "network.hires_rope_max_l=2", "network.lowres_rope_max_l=1",
            "network.head_hidden_channels=8", "network.n_embedding=8",
            "network.use_checkpoint=false", "train_module.total_steps=10",
            "train_module.warmup_steps=3" if flow else "train_module.lr_warmup_steps=3",
        ])
    loader = DataLoader([{"truth": torch.randn(2, 10, 13, 16, 9)}] * 2, batch_size=1)
    path = root / f"{name}.ckpt"
    original = run(cfg, root, loader, 2)
    original.save_checkpoint(path, weights_only=False)
    (root / "hydra").mkdir(exist_ok=True)
    OmegaConf.save(cfg, root / "hydra/config.yaml")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if flow:
        legacy = root / "hpc_ckpt_1.ckpt"
        for key in ("level_var_indices", "surface_var_indices", "betas"):
            assert type(saved["hyper_parameters"][key]) is list
            saved["hyper_parameters"][key] = OmegaConf.create(saved["hyper_parameters"][key])
        torch.save(saved, legacy)
        with patch.dict(os.environ, TRUSTED_FLOW_CKPT=str(legacy)):
            verify_file(legacy, root)
            resumed = run(cfg, root, loader, 4, legacy)
            assert resumed.global_step == 4
            resumed.save_checkpoint(path, weights_only=False)
            torch.load(path, weights_only=True, map_location="cpu")
            cfg.ckpt_path = str(path)
            assert checkpoint_fit_kwargs(cfg) == {}
            verify_file(path, root)
            resumed = run(cfg, root, loader, 6, path)
            assert resumed.global_step == 6
    else:
        with patch.dict(os.environ, TRUSTED_FLOW_CKPT=str(path)):
            cfg.ckpt_path = str(path)
            assert checkpoint_fit_kwargs(cfg) == {}
            verify_file(path, root)
            resumed = run(cfg, root, loader, 4, path)
            assert resumed.global_step == 4
    # Under Slurm, Lightning auto-loads hpc_ckpt_* in default_root_dir
    # even with ckpt_path=None. Keep the uninterrupted reference isolated.
    with tempfile.TemporaryDirectory(dir=root) as reference:
        continuous = run(cfg, Path(reference), loader, resumed.global_step)
    assert continuous.global_step == resumed.global_step
    assert continuous.lr_scheduler_configs[0].scheduler.state_dict() == (
        resumed.lr_scheduler_configs[0].scheduler.state_dict()
    )
    assert [g["lr"] for g in continuous.optimizers[0].param_groups] == [
        g["lr"] for g in resumed.optimizers[0].param_groups
    ]
    print(f"PASS {name} LR matches uninterrupted run at step {resumed.global_step}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local checkpoint alongside hydra/config.yaml")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        if args.checkpoint:
            verify_file(args.checkpoint.resolve(strict=True), root)
        else:
            torch.manual_seed(42)
            small_test(root, False)
            small_test(root, True)


if __name__ == "__main__":
    main()
