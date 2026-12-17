"""Sliding-window average along the step axis of a trajectory dataset."""

import datetime
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset
from anemoi.datasets.usage.dataset import Shape
from anemoi.datasets.usage.debug import Node
from anemoi.datasets.usage.debug import debug_indexing
from anemoi.datasets.usage.forwards import Forwards
from anemoi.datasets.usage.gridded.indexing import expand_list_indexing


class StepRollingAverage(Forwards):
    """Average inclusive windows along the step axis (axis -2).

    Input shape:  (dates, vars, ensembles, n_steps, cells)
    Output shape: (dates, vars, ensembles, n_output_steps, cells)

    The start and end are inclusive offsets from each anchor step. Only anchors
    with a complete window are retained, and output steps keep the anchor labels.
    """

    def __init__(self, dataset: Dataset, start: int, end: int) -> None:
        super().__init__(dataset)
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"start and end must be integers, got {start!r}, {end!r}")
        if start > end:
            raise ValueError(f"Window start must be <= end, got ({start}, {end})")
        self.start, self.end = start, end
        self.offset = max(0, -start)
        self.trim_end = max(0, end)
        self.window_str = f"{start}-to-{end}"
        self.n_output_steps = max(0, dataset.shape[-2] - self.offset - self.trim_end)

    def mutate(self) -> Dataset:
        return self

    @property
    def shape(self) -> Shape:
        s = list(self.forward.shape)
        s[-2] = self.n_output_steps
        return tuple(s)

    @cached_property
    def steps(self) -> NDArray:
        """Return the anchor steps, not the steps of shifted window values."""
        return self.forward.steps[self.offset : self.offset + self.n_output_steps]

    @property
    def step_start(self) -> datetime.timedelta:
        return self.steps[0].astype("timedelta64[s]").astype(datetime.timedelta)

    @property
    def step_end(self) -> datetime.timedelta:
        return self.steps[-1].astype("timedelta64[s]").astype(datetime.timedelta)

    @property
    def step_frequency(self) -> datetime.timedelta | None:
        if self.n_output_steps < 2:
            return None
        d = self.steps[1] - self.steps[0]
        return d.astype("timedelta64[s]").astype(datetime.timedelta)

    def _window_average(self, data: NDArray) -> NDArray:
        """Average each complete window along the step axis (axis -2)."""
        windows = []
        for i in range(self.n_output_steps):
            anchor = i + self.offset
            idx = [slice(None)] * data.ndim
            idx[-2] = slice(anchor + self.start, anchor + self.end + 1)
            windows.append(np.nanmean(data[tuple(idx)], axis=-2, keepdims=True))
        if not windows:
            return np.empty((*data.shape[:-2], 0, data.shape[-1]), dtype=data.dtype)
        return np.concatenate(windows, axis=-2)

    @debug_indexing
    @expand_list_indexing
    def __getitem__(self, n: Any) -> NDArray:
        if isinstance(n, tuple):
            result = self[n[0]]
            rest = n[1:]
            if not rest:
                return result
            if isinstance(n[0], (int, np.integer)):
                return result[rest]
            return result[(slice(None),) + rest]
        return self._window_average(self.forward[n])

    def tree(self) -> Node:
        return Node(self, [self.forward.tree()], window=self.window_str)

    def forwards_subclass_metadata_specific(self) -> dict:
        return {"start": self.start, "end": self.end}
