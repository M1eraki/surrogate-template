#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Resolve forecast config from a completed training run.'''

from __future__ import annotations

from copy import deepcopy
import importlib
import inspect
from pathlib import Path
from typing import Iterable, Optional

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

_FORECAST_SECTIONS = (
    "data",
    "pre_pipeline",
    "post_pipeline",
    "network",
)
_TRAINING_CONFIG_CANDIDATES = (
    ("hydra", "config.yaml"),
    ("hydra", "config.yml"),
    (".hydra", "config.yaml"),
    (".hydra", "config.yml"),
    ("config.yaml",),
    ("config.yml",),
)
_TRAINING_CKPT_NAME = "best.ckpt"
_TRAIN_TO_FORECAST_TARGET_OVERRIDES = {
    "MyModel.modules.pole_cropped_train_module.PoleCroppedSameArchTrainModule": (
        "MyModel.modules.SameArchForecastModule"
    ),
    "MyModel.modules.SameArchFlowCRPSTrainModule": (
        "MyModel.modules.SameArchFlowForecastModule"
    ),
}


def _clone_node(node):
    if node is None:
        return None
    if isinstance(node, (DictConfig, ListConfig)):
        return OmegaConf.create(
            OmegaConf.to_container(node, resolve=False)
        )
    return deepcopy(node)


def _get_inference_config(cfg: DictConfig):
    r'''Return the canonical or historical inference-module node.'''
    inference_cfg = cfg.get("inference_module")
    forecast_cfg = cfg.get("forecast_module")
    if (
        inference_cfg is not None
        and (
            inference_cfg.get("_target_") not in (None, "")
            or forecast_cfg is None
        )
    ):
        return inference_cfg
    return forecast_cfg


def _synchronize_inference_aliases(cfg: DictConfig) -> None:
    r'''Merge both public keys and write equivalent detached config nodes.'''
    inference_cfg = cfg.get("inference_module")
    forecast_cfg = cfg.get("forecast_module")
    if inference_cfg is None and forecast_cfg is None:
        merged = OmegaConf.create({})
    elif inference_cfg is None:
        merged = _clone_node(forecast_cfg)
    elif forecast_cfg is None:
        merged = _clone_node(inference_cfg)
    else:
        # Historical ``forecast_module.*`` CLI overrides take precedence so
        # saved launch commands remain effective after the key rename.
        merged = OmegaConf.merge(inference_cfg, forecast_cfg)
    cfg.inference_module = _clone_node(merged)
    cfg.forecast_module = _clone_node(merged)


def _find_training_config_path(
        path_like: str | Path,
) -> Optional[Path]:
    path = Path(path_like).expanduser()
    if path.is_file():
        return path
    for parts in _TRAINING_CONFIG_CANDIDATES:
        candidate = path.joinpath(*parts)
        if candidate.exists():
            return candidate
    return None


def _derive_training_run_dir(
        config_path: Path,
) -> Path:
    if config_path.parent.name in {"hydra", ".hydra"}:
        return config_path.parent.parent
    return config_path.parent


def _resolve_training_config_path(
        cfg: DictConfig,
) -> Optional[Path]:
    explicit_dir = cfg.get("training_run_dir")
    if explicit_dir not in (None, ""):
        config_path = _find_training_config_path(explicit_dir)
        if config_path is None:
            raise FileNotFoundError(
                "Could not find hydra/config.yaml under "
                f"training_run_dir={explicit_dir!r}"
            )
        return config_path

    exp_name = cfg.get("exp_name")
    if exp_name in (None, ""):
        return None
    return _find_training_config_path(
        Path("data/models") / str(exp_name)
    )


def _import_target(target: str):
    module_name, _, attr_name = target.rpartition(".")
    if not module_name:
        raise ValueError(f"Invalid target path: {target!r}")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _infer_forecast_target(
        train_target: str,
) -> str:
    if train_target in _TRAIN_TO_FORECAST_TARGET_OVERRIDES:
        return _TRAIN_TO_FORECAST_TARGET_OVERRIDES[train_target]
    if train_target.endswith("TrainModule"):
        return f"{train_target[:-11]}ForecastModule"
    raise ValueError(
        "Cannot infer forecast module target from training "
        f"target {train_target!r}. Please set forecast_module explicitly."
    )


def _build_forecast_module_from_training_cfg(
        training_cfg: DictConfig,
) -> DictConfig:
    if training_cfg.get("inference_module") is not None:
        return _clone_node(training_cfg.inference_module)
    if training_cfg.get("forecast_module") is not None:
        return _clone_node(training_cfg.forecast_module)

    train_module_cfg = training_cfg.get("train_module")
    if (
        train_module_cfg is None
        or train_module_cfg.get("_target_") is None
    ):
        raise ValueError(
            "Training config does not define train_module._target_, "
            "so forecast_module cannot be inferred automatically."
        )

    forecast_target = _infer_forecast_target(
        train_module_cfg._target_
    )
    forecast_cls = _import_target(forecast_target)
    signature = inspect.signature(forecast_cls.__init__)
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    allowed_keys = {
        name
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }

    forecast_cfg = OmegaConf.create({
        "_target_": forecast_target,
    })
    for key, value in train_module_cfg.items():
        if key.startswith("_"):
            continue
        if key in {
            "network",
            "pre_pipeline",
            "post_pipeline",
            "log_scale_model",
        }:
            continue
        if accepts_kwargs or key in allowed_keys:
            forecast_cfg[key] = _clone_node(value)
    return forecast_cfg


def _missing_sections(
        cfg: DictConfig,
) -> list[str]:
    return [
        section for section in _FORECAST_SECTIONS
        if cfg.get(section) is None
    ]


def _forecast_target_missing(
        cfg: DictConfig,
) -> bool:
    inference_module_cfg = _get_inference_config(cfg)
    if inference_module_cfg is None:
        return True
    return inference_module_cfg.get("_target_") in (None, "")


def _default_forecast_ckpt_path(
        cfg: DictConfig,
) -> Optional[str]:
    exp_name = cfg.get("exp_name")
    if exp_name in (None, ""):
        return None
    return str(
        Path("data/models") / str(exp_name) / _TRAINING_CKPT_NAME
    )


def _should_replace_ckpt_path(
        cfg: DictConfig,
) -> bool:
    ckpt_path = cfg.get("ckpt_path")
    if ckpt_path in (None, ""):
        return True
    default_ckpt_path = _default_forecast_ckpt_path(cfg)
    return (
        default_ckpt_path is not None
        and str(ckpt_path) == default_ckpt_path
    )


def _ensure_forecast_module_links(
        cfg: DictConfig,
) -> None:
    inference_cfg = _get_inference_config(cfg)
    if inference_cfg is None:
        inference_cfg = OmegaConf.create({})
    inference_cfg = _clone_node(inference_cfg)
    inference_cfg.network = _clone_node(cfg.network)
    inference_cfg.pre_pipeline = _clone_node(
        cfg.pre_pipeline
    )
    inference_cfg.post_pipeline = _clone_node(
        cfg.post_pipeline
    )
    cfg.inference_module = _clone_node(inference_cfg)
    cfg.forecast_module = _clone_node(inference_cfg)


def _replace_forecast_sections_from_training_cfg(
        cfg: DictConfig,
        training_cfg: DictConfig,
        training_config_path: Path,
) -> None:
    for section in _FORECAST_SECTIONS:
        training_node = training_cfg.get(section)
        if training_node is None:
            raise ValueError(
                f"Training config at {training_config_path} "
                f"does not contain the required '{section}' "
                "section."
            )
        cfg[section] = _clone_node(training_node)


def _extract_forecast_module_runtime_overrides(
        forecast_module_cfg: DictConfig | None,
        training_forecast_module_cfg: DictConfig,
) -> DictConfig:
    overrides = OmegaConf.create({})
    if forecast_module_cfg is None:
        return overrides

    reserved_keys = {
        "_target_",
        "network",
        "pre_pipeline",
        "post_pipeline",
    }
    for key, value in forecast_module_cfg.items():
        if key in reserved_keys:
            continue
        if key not in training_forecast_module_cfg:
            overrides[key] = _clone_node(value)
    return overrides


def _should_replace_ckpt_from_training_run(
        cfg: DictConfig,
        training_run_dir: Path,
) -> bool:
    ckpt_path = cfg.get("ckpt_path")
    if ckpt_path in (None, ""):
        return True
    ckpt_path_obj = Path(str(ckpt_path))
    return ckpt_path_obj.parent != training_run_dir


def resolve_forecast_config(
        cfg: DictConfig,
) -> DictConfig:
    with open_dict(cfg):
        _synchronize_inference_aliases(cfg)
    missing_sections = _missing_sections(cfg)
    missing_target = _forecast_target_missing(cfg)
    explicit_training_run_dir = (
        cfg.get("training_run_dir") not in (None, "")
    )
    needs_training_config = (
        explicit_training_run_dir
        or bool(missing_sections)
        or missing_target
    )

    if not needs_training_config:
        with open_dict(cfg):
            _ensure_forecast_module_links(cfg)
        return cfg

    training_config_path = _resolve_training_config_path(cfg)
    if training_config_path is None:
        missing_parts: Iterable[str] = [*missing_sections]
        if missing_target:
            missing_parts = [
                *missing_parts,
                "forecast_module._target_",
            ]
        missing_display = ", ".join(missing_parts)
        raise ValueError(
            "Forecast config is missing required sections "
            f"({missing_display}). Either set them explicitly or "
            "provide exp_name/training_run_dir for a completed "
            "training run."
        )

    training_cfg = OmegaConf.load(training_config_path)
    training_run_dir = _derive_training_run_dir(
        training_config_path
    )

    with open_dict(cfg):
        cfg.training_run_dir = str(training_run_dir)

        if explicit_training_run_dir:
            _replace_forecast_sections_from_training_cfg(
                cfg,
                training_cfg,
                training_config_path,
            )
            training_forecast_module = (
                _build_forecast_module_from_training_cfg(
                    training_cfg
                )
            )
            runtime_forecast_overrides = (
                _extract_forecast_module_runtime_overrides(
                    cfg.get("forecast_module"),
                    training_forecast_module,
                )
            )
            cfg.forecast_module = OmegaConf.merge(
                training_forecast_module,
                runtime_forecast_overrides,
            )
        else:
            for section in missing_sections:
                training_node = training_cfg.get(section)
                if training_node is None:
                    raise ValueError(
                        f"Training config at {training_config_path} "
                        f"does not contain the required '{section}' "
                        "section."
                    )
                cfg[section] = _clone_node(training_node)

            if missing_target:
                inferred_forecast_module = (
                    _build_forecast_module_from_training_cfg(
                        training_cfg
                    )
                )
                existing_forecast_module = cfg.get(
                    "forecast_module"
                )
                if existing_forecast_module is None:
                    cfg.forecast_module = (
                        inferred_forecast_module
                    )
                else:
                    cfg.forecast_module = OmegaConf.merge(
                        inferred_forecast_module,
                        existing_forecast_module,
                    )

        _ensure_forecast_module_links(cfg)

        if explicit_training_run_dir:
            if _should_replace_ckpt_from_training_run(
                    cfg, training_run_dir,
            ):
                cfg.ckpt_path = str(
                    training_run_dir / _TRAINING_CKPT_NAME
                )
        elif _should_replace_ckpt_path(cfg):
            cfg.ckpt_path = str(
                training_run_dir / _TRAINING_CKPT_NAME
            )

    return cfg
