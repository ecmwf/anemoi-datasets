# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets import MissingDateError
from anemoi.datasets.usage.gridded.indexing import expand_list_indexing

from ..dataset import Dataset
from ..dataset import FullIndex
from ..debug import Node
from ..debug import debug_indexing
from ..forwards import Forwards

LOG = logging.getLogger(__name__)


class RollingAverage(Forwards):
    """Average inclusive time-step windows, labelled by their anchor dates."""

    def __init__(self, dataset: Dataset, window: str | tuple[int, int, str]) -> None:
        """Initialize the RollingAverage class.

        Parameters
        ----------
        dataset : Dataset
            The dataset to be averaged with a rolling window.
        window : (int, int, str)
            The rolling average window (start, end, 'freq').
            'freq' means the window is in number of time steps in the dataset.
            Both start and end are inclusive, i.e. window = (-2, 2, 'freq') means a window of 5 time steps.
            Positive offsets select future data, e.g. (1, 1, 'freq') selects the next time step.
            Only anchor dates with a complete window in the dataset are retained.
            For now, only 'freq' is supported, in the future other units may be supported.
            Windows such as "[-2h, +2h]" are not supported yet.
        """
        super().__init__(dataset)
        if not (isinstance(window, (list, tuple)) and len(window) == 3):
            raise ValueError(f"Window must be (int, int, str), got {window}")
        if type(window[0]) is not int or type(window[1]) is not int or not isinstance(window[2], str):
            raise ValueError(f"Window must be (int, int, str), got {window}")
        if window[2] not in ["freq", "frequency"]:
            raise NotImplementedError(f"Window must be (int, int, 'freq'), got {window}")

        self.start, self.end = window[:2]
        if self.start > self.end:
            raise ValueError(f"Window start must be <= end, got {window}")
        self.offset = max(0, -self.start)
        self.trim_end = max(0, self.end)

        self.window_str = f"{self.start}-to-{self.end}"

    @property
    def shape(self):
        shape = list(self.forward.shape)
        shape[0] = len(self)
        return tuple(shape)

    def _window_slice(self, i: int) -> slice:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(f"Index out of range: {i}")
        anchor = i + self.offset
        return slice(anchor + self.start, anchor + self.end + 1)

    def _raise_if_missing_in_window(self, i: int, window: slice, forward_missing: set[int]) -> None:
        """Raise MissingDateError if any input in the requested window is missing."""
        for j in range(window.start, window.stop):
            if j in forward_missing:
                raise MissingDateError(
                    f"Rolling average window for date {self.dates[i]} "
                    f"overlaps with missing forward index {j} (date {self.forward.dates[j]})"
                )

    @expand_list_indexing
    def _get_window(self, n: FullIndex) -> NDArray[Any]:
        return self.forward[n]

    @debug_indexing
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        if not isinstance(n, tuple):
            n = (n,)

        first, rest = n[0], n[1:]
        if isinstance(first, int):
            window = self._window_slice(first)
            forward_missing = self.forward.missing
            if forward_missing:
                self._raise_if_missing_in_window(first, window, forward_missing)
            return np.nanmean(self._get_window((window,) + rest), axis=0)

        if isinstance(first, slice):
            first = range(*first.indices(len(self)))
        if isinstance(first, (list, tuple, range)):
            if not len(first):
                empty = np.empty((0, *self.shape[1:]), dtype=self.dtype)
                return empty[(slice(None),) + rest]
            return np.array([self[(i,) + rest] for i in first])

        raise TypeError(f"Expected int, slice, list or tuple as first element of tuple, got {type(first)}")

    def __len__(self) -> int:
        return max(0, len(self.forward) - self.offset - self.trim_end)

    @cached_property
    def dates(self) -> NDArray[np.datetime64]:
        """Get the anchor dates, not the dates of the shifted input values."""
        return self.forward.dates[self.offset : self.offset + len(self)]

    def tree(self) -> Node:
        return Node(self, [self.forward.tree()], window=self.window_str)

    @cached_property
    def missing(self) -> set[int]:
        """Get the missing data indices."""
        result = set()
        for i in self.forward.missing:
            first = max(0, i - self.offset - self.end)
            last = min(len(self) - 1, i - self.offset - self.start)
            result.update(range(first, last + 1))
        return result

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        return {}
