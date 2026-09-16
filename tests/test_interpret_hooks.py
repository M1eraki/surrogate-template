# -*- coding: utf-8 -*-
r'''Tests for MyModel/interpret/hooks.py.

Covers block resolution through wrapper layers and the activation
recorder's hook lifecycle.
'''

# System modules

# External modules
import pytest
import torch

# Internal modules
from MyModel.interpret.hooks import (
    ActivationRecorder,
    resolve_transformer_blocks,
)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_network(n_blocks: int = 3) -> torch.nn.Module:
    r'''Return a module exposing a list of linear blocks.'''
    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(4, 4) for _ in range(n_blocks)]
    )
    return network


def _build_wrapped_network(depth: int = 1) -> torch.nn.Module:
    r'''Return a network nested under ``depth`` ``.model`` levels.'''
    network = _build_network()
    for _ in range(depth):
        wrapper = torch.nn.Module()
        wrapper.model = network
        network = wrapper
    return network


def _build_empty_chain(depth: int) -> torch.nn.Module:
    r'''Return a ``.model`` chain that never exposes blocks.'''
    module = torch.nn.Module()
    for _ in range(depth):
        wrapper = torch.nn.Module()
        wrapper.model = module
        module = wrapper
    return module


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestHooksFunctional:
    r'''End-to-end tests for activation recording.'''

    def test_recorder_captures_block_output(self) -> None:
        r'''Recorder stores the probed block's output tensor.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=1)
        in_tensor = torch.ones(2, 4)

        with recorder:
            expected = network.blocks[1](in_tensor)

        torch.testing.assert_close(
            recorder.activations, expected.detach()
        )

    def test_recorder_captures_last_forward_only(self) -> None:
        r'''Recorder keeps only the most recent forward pass.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)

        with recorder:
            network.blocks[0](torch.zeros(2, 4))
            expected = network.blocks[0](torch.ones(3, 4))

        assert recorder.activations.shape == (3, 4)
        torch.testing.assert_close(
            recorder.activations, expected.detach()
        )

    def test_hook_removed_after_context_exit(self) -> None:
        r'''Leaving the context detaches the forward hook.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)

        with recorder:
            network.blocks[0](torch.ones(2, 4))
        recorder.clear()
        network.blocks[0](torch.ones(2, 4))

        with pytest.raises(RuntimeError):
            _ = recorder.activations

    def test_hook_removed_when_forward_raises(self) -> None:
        r'''The hook is removed even if the forward pass fails.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)

        with pytest.raises(RuntimeError, match="boom"):
            with recorder:
                raise RuntimeError("boom")

        assert recorder._handle is None


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestHooksUnittest:
    r'''Isolated tests for block resolution and recorder state.'''

    def test_resolve_returns_direct_blocks(self) -> None:
        r'''Resolution finds blocks on the network itself.'''
        network = _build_network(n_blocks=2)

        blocks = resolve_transformer_blocks(network)

        assert len(blocks) == 2

    def test_resolve_unwraps_single_model_attribute(self) -> None:
        r'''Resolution unwraps one ``.model`` wrapper level.'''
        network = _build_wrapped_network(depth=1)

        blocks = resolve_transformer_blocks(network)

        assert len(blocks) == 3

    def test_resolve_unwraps_nested_model_attributes(self) -> None:
        r'''Resolution unwraps several ``.model`` wrapper levels.'''
        network = _build_wrapped_network(depth=3)

        blocks = resolve_transformer_blocks(network)

        assert len(blocks) == 3

    def test_negative_layer_index_selects_from_end(self) -> None:
        r'''A negative layer index addresses blocks from the end.'''
        network = _build_network(n_blocks=3)

        recorder = ActivationRecorder(network, layer_index=-1)

        assert recorder.block is network.blocks[-1]

    def test_keep_on_cpu_moves_activations(self) -> None:
        r'''keep_on_cpu stores activations on the CPU device.'''
        network = _build_network()
        recorder = ActivationRecorder(
            network, layer_index=0, keep_on_cpu=True
        )

        with recorder:
            network.blocks[0](torch.ones(2, 4))

        assert recorder.activations.device.type == "cpu"

    def test_activations_are_detached(self) -> None:
        r'''Stored activations carry no autograd history.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)

        with recorder:
            network.blocks[0](torch.ones(2, 4))

        assert not recorder.activations.requires_grad

    def test_entering_clears_previous_activations(self) -> None:
        r'''Entering the context drops stale activations.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)
        with recorder:
            network.blocks[0](torch.ones(2, 4))

        with recorder:
            with pytest.raises(RuntimeError):
                _ = recorder.activations


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestHooksErrors:
    r'''Error condition tests for hooks.'''

    def test_resolve_raises_without_blocks(self) -> None:
        r'''Resolution raises when no blocks exist anywhere.'''
        network = torch.nn.Module()

        with pytest.raises(AttributeError, match="blocks"):
            resolve_transformer_blocks(network)

    def test_resolve_raises_beyond_search_depth(self) -> None:
        r'''Resolution raises when nesting exceeds the depth.'''
        network = _build_empty_chain(depth=6)

        with pytest.raises(AttributeError, match="blocks"):
            resolve_transformer_blocks(network)

    def test_recorder_raises_on_out_of_range_index(self) -> None:
        r'''A too-large layer index raises IndexError.'''
        network = _build_network(n_blocks=3)

        with pytest.raises(IndexError, match="out of range"):
            ActivationRecorder(network, layer_index=3)

    def test_recorder_raises_on_too_negative_index(self) -> None:
        r'''A too-negative layer index raises IndexError.'''
        network = _build_network(n_blocks=3)

        with pytest.raises(IndexError, match="out of range"):
            ActivationRecorder(network, layer_index=-4)

    def test_activations_raise_before_forward(self) -> None:
        r'''Reading activations before a forward pass raises.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)

        with pytest.raises(RuntimeError, match="No activations"):
            _ = recorder.activations


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestHooksEdgeCases:
    r'''Boundary condition tests for hooks.'''

    def test_exit_without_enter_is_noop(self) -> None:
        r'''Exiting without entering leaves the handle unset.'''
        network = _build_network()
        recorder = ActivationRecorder(network, layer_index=0)

        recorder.__exit__()

        assert recorder._handle is None

    def test_single_block_network_resolves(self) -> None:
        r'''A one-block network is addressable at index zero.'''
        network = _build_network(n_blocks=1)

        recorder = ActivationRecorder(network, layer_index=0)

        assert recorder.layer_index == 0
