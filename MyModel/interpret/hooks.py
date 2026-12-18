#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Forward hooks capturing transformer residual-stream activations.

The blocks in :mod:`MyModel.networks.transformer` are plain pre-norm
residual blocks: :py:meth:`TransformerBlock.forward` returns
``in_tensor + gamma_attn * attn(...)`` followed by
``out_tensor + gamma_ffn * ffn(...)``.  The *output* of ``blocks[i]``
is therefore the residual stream after block ``i + 1``, which is the
direct analogue of the residual stream probed by sparse autoencoders
in language-model interpretability work.

For the same-arch transformer the captured tensor has shape
``(batch, 512, 1024)``: 512 tokens, one per ``2 x 2`` longitude and
latitude patch of the ``64 x 32`` grid, each carrying a 1024
dimensional hidden state.
'''

# System modules
import logging
from typing import Optional

# External modules
import torch

# Internal modules


main_logger = logging.getLogger(__name__)


__all__ = [
    "ActivationRecorder",
    "resolve_transformer_blocks",
]


# Thin wrappers such as ``SameArchTransformer`` keep the vendored
# transformer under ``.model``.  Nesting never exceeds a couple of
# levels, so the search for ``.blocks`` is bounded.
_MAX_UNWRAP_DEPTH = 4


def resolve_transformer_blocks(
        network: torch.nn.Module,
) -> torch.nn.ModuleList:
    r'''
    Locate the transformer block list inside a network.

    Networks in this project are often thin wrappers that keep the
    actual transformer under a ``model`` attribute (for example
    :class:`MyModel.networks.SameArchTransformer`).  This helper
    unwraps such attributes until it finds a ``blocks``
    :class:`torch.nn.ModuleList`.

    Parameters
    ----------
    network : torch.nn.Module
        Network, or wrapper around a network, holding transformer
        blocks.

    Returns
    -------
    torch.nn.ModuleList
        The list of transformer blocks.

    Raises
    ------
    AttributeError
        If no ``blocks`` module list is found within the search
        depth.

    Examples
    --------
    >>> import torch
    >>> inner = torch.nn.Module()
    >>> inner.blocks = torch.nn.ModuleList(
    ...     [torch.nn.Identity()]
    ... )
    >>> wrapper = torch.nn.Module()
    >>> wrapper.model = inner
    >>> len(resolve_transformer_blocks(wrapper))
    1
    '''
    candidate: Optional[torch.nn.Module] = network
    for _ in range(_MAX_UNWRAP_DEPTH):
        if candidate is None:
            break
        blocks = getattr(candidate, "blocks", None)
        if isinstance(blocks, torch.nn.ModuleList):
            return blocks
        candidate = getattr(candidate, "model", None)
    raise AttributeError(
        "Could not locate a 'blocks' ModuleList within "
        f"{type(network).__name__}. Pass the transformer itself or a "
        "wrapper exposing it under '.model'."
    )


class ActivationRecorder:
    r'''
    Capture the residual stream emitted by one transformer block.

    The recorder registers a forward hook on ``blocks[layer_index]``
    and stores that block's output.  It is meant to be used as a
    context manager so the hook is always removed, including when the
    forward pass raises.

    Parameters
    ----------
    network : torch.nn.Module
        Network, or wrapper around a network, holding transformer
        blocks.  Resolved with :func:`resolve_transformer_blocks`.
    layer_index : int, optional, default = 7
        Index of the probed block.  The default probes block 8 of 16,
        i.e. the middle of the processor, which carries the model's
        own concepts rather than a near-linear image of the input or
        of the output.
    keep_on_cpu : bool, optional, default = False
        If True, move captured activations to CPU immediately.  This
        keeps GPU memory flat when caching long runs, at the cost of a
        device-to-host copy per batch.

    Attributes
    ----------
    layer_index : int
        Index of the probed block.
    block : torch.nn.Module
        The probed block itself.

    Raises
    ------
    IndexError
        If ``layer_index`` is out of range for the network.

    Examples
    --------
    >>> import torch
    >>> network = torch.nn.Module()
    >>> network.blocks = torch.nn.ModuleList(
    ...     [torch.nn.Linear(4, 4)]
    ... )
    >>> recorder = ActivationRecorder(network, layer_index=0)
    >>> with recorder:
    ...     _ = network.blocks[0](torch.zeros(2, 4))
    >>> recorder.activations.shape
    torch.Size([2, 4])
    '''

    def __init__(
            self,
            network: torch.nn.Module,
            layer_index: int = 7,
            keep_on_cpu: bool = False,
    ) -> None:
        blocks = resolve_transformer_blocks(network)
        n_blocks = len(blocks)
        if not -n_blocks <= int(layer_index) < n_blocks:
            raise IndexError(
                f"layer_index={layer_index} is out of range for a "
                f"network with {n_blocks} blocks."
            )
        self.layer_index = int(layer_index)
        self.block = blocks[self.layer_index]
        self.keep_on_cpu = bool(keep_on_cpu)
        self._activations: Optional[torch.Tensor] = None
        self._handle: Optional[
            torch.utils.hooks.RemovableHandle
        ] = None

    def _store(
            self,
            module: torch.nn.Module,
            inputs: tuple,
            output: torch.Tensor,
    ) -> None:
        r'''
        Store the block output as the recorded activation.

        Parameters
        ----------
        module : torch.nn.Module
            The hooked block.  Unused.
        inputs : tuple
            Positional inputs to the block.  Unused.
        output : torch.Tensor
            Residual stream leaving the block, shaped
            ``(batch, n_tokens, n_features)``.
        '''
        activations = output.detach()
        if self.keep_on_cpu:
            activations = activations.cpu()
        self._activations = activations

    def __enter__(self) -> "ActivationRecorder":
        r'''
        Register the forward hook.

        Returns
        -------
        ActivationRecorder
            This recorder, so it can be bound in a ``with`` clause.
        '''
        self.clear()
        self._handle = self.block.register_forward_hook(self._store)
        return self

    def __exit__(self, *exc_info: object) -> None:
        r'''
        Remove the forward hook.

        Parameters
        ----------
        *exc_info : object
            Exception information supplied by the runtime.  Ignored,
            so exceptions propagate normally.
        '''
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def clear(self) -> None:
        r'''
        Drop the currently stored activation.

        Useful between batches to make a missing forward pass fail
        loudly instead of silently reusing stale activations.
        '''
        self._activations = None

    @property
    def activations(self) -> torch.Tensor:
        r'''
        Most recently captured residual stream.

        Returns
        -------
        torch.Tensor
            Activations shaped ``(batch, n_tokens, n_features)``.

        Raises
        ------
        RuntimeError
            If no forward pass has been recorded since the recorder
            was entered or cleared.
        '''
        if self._activations is None:
            raise RuntimeError(
                "No activations recorded. Run a forward pass inside "
                "the recorder context before reading activations."
            )
        return self._activations
