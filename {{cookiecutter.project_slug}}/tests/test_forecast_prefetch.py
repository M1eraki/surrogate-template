#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}
r'''Tests for forecast/prefetch.py -- Prefetcher class.'''

# System modules
from typing import Any, List, Tuple
from unittest.mock import MagicMock, call

# External modules
import pytest

# Internal modules
from {{cookiecutter.project_slug}}.forecast.prefetch import (
    Prefetcher,
)  # TDD: implementation pending


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_mock_client(
        results: List[Any],
) -> MagicMock:
    r'''Return a mock distributed.Client.

    Each call to ``client.submit(fn, *args, priority=p)``
    returns a mock future whose ``.result()`` yields the
    corresponding value from ``results`` in submission order.

    Parameters
    ----------
    results : List[Any]
        Ordered results for successive submit calls.

    Returns
    -------
    MagicMock
        A mock client with configured submit behaviour.
    '''
    client = MagicMock()
    futures = []
    for value in results:
        future = MagicMock()
        future.result.return_value = value
        futures.append(future)
    client.submit.side_effect = futures
    return client


def _identity_fn(*args: Any) -> Any:
    r'''Return args unchanged (placeholder callable).

    Parameters
    ----------
    *args : Any
        Positional arguments.

    Returns
    -------
    Any
        The arguments as passed.
    '''
    return args


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPrefetchFunctional:
    r'''End-to-end iteration tests for Prefetcher.'''

    def test_yields_results_in_order(self) -> None:
        r'''Prefetcher yields 5 results in submission order.'''
        # Arrange
        items = [(i,) for i in range(5)]
        expected = [10, 20, 30, 40, 50]
        client = _make_mock_client(expected)

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=3,
            priority=0,
        )
        results = list(prefetcher)

        # Assert
        assert results == expected

    def test_prefetch_depth_respected(self) -> None:
        r'''At most max_ahead futures are pending at any time.'''
        # Arrange
        max_ahead = 2
        items = [(i,) for i in range(5)]
        results_values = list(range(5))
        client = MagicMock()

        pending_count: List[int] = []
        submit_count = 0
        result_count = 0

        futures = []
        for value in results_values:
            future = MagicMock()
            future.result.return_value = value
            futures.append(future)

        def track_submit(
                fn: Any,
                *args: Any,
                **kwargs: Any,
        ) -> MagicMock:
            r'''Track submit calls and record depth.'''
            nonlocal submit_count
            f = futures[submit_count]
            submit_count += 1
            return f

        client.submit.side_effect = track_submit

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=max_ahead,
            priority=0,
        )

        # After init, _fill() should have submitted max_ahead
        pending_count.append(len(prefetcher))

        for _ in prefetcher:
            pending_count.append(len(prefetcher))

        # Assert
        assert all(
            count <= max_ahead
            for count in pending_count
        )

    def test_priority_forwarded_to_client_submit(
            self,
    ) -> None:
        r'''client.submit receives the configured priority.'''
        # Arrange
        items = [(1,), (2,)]
        client = _make_mock_client(["a", "b"])
        priority = 42

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=5,
            priority=priority,
        )
        list(prefetcher)

        # Assert
        for c in client.submit.call_args_list:
            assert c.kwargs.get("priority") == priority


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPrefetchUnittest:
    r'''Isolated unit tests for Prefetcher internals.'''

    def test_fill_submits_up_to_max_ahead(self) -> None:
        r'''After _fill(), deque has exactly max_ahead entries.'''
        # Arrange
        max_ahead = 3
        items = [(i,) for i in range(5)]
        client = _make_mock_client(list(range(5)))

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=max_ahead,
            priority=0,
        )

        # Assert
        assert len(prefetcher) == max_ahead
        assert client.submit.call_count == max_ahead

    def test_len_returns_deque_size(self) -> None:
        r'''len(prefetcher) reflects current deque size.'''
        # Arrange
        items = [(i,) for i in range(4)]
        client = _make_mock_client(list(range(4)))

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=2,
            priority=0,
        )
        initial_len = len(prefetcher)
        next(prefetcher)
        after_one_len = len(prefetcher)

        # Assert
        assert initial_len == 2
        assert after_one_len <= 2

    def test_iter_returns_self(self) -> None:
        r'''iter(prefetcher) is prefetcher.'''
        # Arrange
        items = [(1,)]
        client = _make_mock_client([42])

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=1,
            priority=0,
        )

        # Assert
        assert iter(prefetcher) is prefetcher


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestPrefetchEdgeCases:
    r'''Boundary condition tests for Prefetcher.'''

    def test_empty_input_yields_nothing(self) -> None:
        r'''Empty items produces no results.'''
        # Arrange
        client = MagicMock()

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=[],
            fn=_identity_fn,
            max_ahead=5,
            priority=0,
        )
        results = list(prefetcher)

        # Assert
        assert results == []
        client.submit.assert_not_called()

    def test_max_ahead_zero_submits_one_at_a_time(
            self,
    ) -> None:
        r'''max_ahead=0 means deque never exceeds 1 entry.'''
        # Arrange
        items = [(i,) for i in range(3)]
        expected = [10, 20, 30]
        client = MagicMock()

        futures = []
        for value in expected:
            future = MagicMock()
            future.result.return_value = value
            futures.append(future)
        client.submit.side_effect = futures

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=0,
            priority=0,
        )

        sizes: List[int] = [len(prefetcher)]
        results = []
        for value in prefetcher:
            sizes.append(len(prefetcher))
            results.append(value)

        # Assert
        assert results == expected
        assert all(s <= 1 for s in sizes)

    def test_max_ahead_larger_than_input(self) -> None:
        r'''max_ahead=10 with 3 items submits all 3 upfront.'''
        # Arrange
        items = [(i,) for i in range(3)]
        expected = [100, 200, 300]
        client = _make_mock_client(expected)

        # Act
        prefetcher = Prefetcher(
            client=client,
            items=items,
            fn=_identity_fn,
            max_ahead=10,
            priority=0,
        )

        # Assert -- all 3 submitted during _fill()
        assert client.submit.call_count == 3
        assert len(prefetcher) == 3

        results = list(prefetcher)
        assert results == expected
