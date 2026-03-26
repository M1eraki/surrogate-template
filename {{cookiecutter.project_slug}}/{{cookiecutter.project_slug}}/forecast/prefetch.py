#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

r'''Prefetcher for asynchronous future-based iteration.

This module provides a :class:`Prefetcher` that submits work
to a Dask distributed client ahead of consumption, keeping a
bounded number of futures in flight.
'''

# System modules
import collections
import logging
from typing import Any, Callable, Iterable, Iterator, Tuple

main_logger = logging.getLogger(__name__)

__all__ = ['Prefetcher']


class Prefetcher:
    r'''Prefetch results from a Dask distributed client.

    Wraps an iterable of argument tuples and submits them
    to a distributed client, maintaining a bounded deque
    of in-flight futures.

    Parameters
    ----------
    client : Any
        A Dask distributed client with a ``submit`` method.
    items : Iterable[Tuple[Any, ...]]
        Iterable of argument tuples to submit.
    fn : Callable[..., Any]
        Callable to execute on the client.
    max_ahead : int
        Maximum number of futures to keep in flight.
        A value of 0 means at most 1 future at a time.
    priority : int
        Dask scheduling priority for submitted tasks.

    Attributes
    ----------
    _client : Any
        The distributed client.
    _fn : Callable[..., Any]
        The callable to submit.
    _iter : Iterator[Tuple[Any, ...]]
        Iterator over remaining items.
    _deque : collections.deque
        Deque of pending futures.
    _max_ahead : int
        Effective prefetch depth.
    _priority : int
        Dask priority value.
    '''

    def __init__(
        self,
        client: Any,
        items: Iterable[Tuple[Any, ...]],
        fn: Callable[..., Any],
        max_ahead: int = 1,
        priority: int = 0,
    ) -> None:
        self._client = client
        self._fn = fn
        self._iter = iter(items)
        self._deque: collections.deque = collections.deque()
        self._max_ahead = max(max_ahead, 1)
        self._priority = priority
        self._fill()

    def _fill(self) -> None:
        r'''Submit futures until deque reaches max_ahead.'''
        while len(self._deque) < self._max_ahead:
            try:
                args = next(self._iter)
            except StopIteration:
                break
            future = self._client.submit(
                self._fn, *args, priority=self._priority
            )
            self._deque.append(future)

    def __iter__(self) -> "Prefetcher":
        r'''Return self as the iterator.'''
        return self

    def __next__(self) -> Any:
        r'''Pop oldest future and return its result.

        Returns
        -------
        Any
            The result of the oldest pending future.

        Raises
        ------
        StopIteration
            When no more futures are pending.
        '''
        if not self._deque:
            raise StopIteration
        future = self._deque.popleft()
        result = future.result()
        self._fill()
        return result

    def __len__(self) -> int:
        r'''Return current number of pending futures.'''
        return len(self._deque)
