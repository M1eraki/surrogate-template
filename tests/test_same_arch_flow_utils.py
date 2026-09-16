#!/bin/env python
# -*- coding: utf-8 -*-
r'''Tests for same-arch flow utility helpers.'''

# System modules
import pickle

# External modules
import pytest
import torch
from omegaconf import OmegaConf

# Internal modules
from MyModel.modules.same_arch_flow_utils import torch_load_weights


def test_torch_load_weights_can_load_trusted_lightning_checkpoint(
        tmp_path,
) -> None:
    r'''Trusted Lightning checkpoints may include OmegaConf metadata.'''
    ckpt_path = tmp_path / "legacy_lightning.ckpt"
    torch.save(
        {
            "state_dict": {
                "network.weight": torch.ones(1),
            },
            "hyper_parameters": {
                "level_var_indices": OmegaConf.create([0, 1]),
            },
        },
        ckpt_path,
    )

    with pytest.raises(pickle.UnpicklingError):
        torch_load_weights(str(ckpt_path))

    payload = torch_load_weights(str(ckpt_path), trusted=True)

    torch.testing.assert_close(
        payload["state_dict"]["network.weight"],
        torch.ones(1),
    )
