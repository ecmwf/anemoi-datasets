"""Non-overlapping block averages along trajectory steps."""

import datetime
import math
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


class BlockRollingAverage(Forwards):
    """Average consecutive, non-overlapping steps and label each block by its end step."""

    def __init__(self, dataset: Dataset, window: tuple[int, int, str] | list) -> None:
        super().__init__(dataset)
        if not (isinstance(window, (list, tuple)) and len(window) == 3):
            raise ValueError(f"window must be (int, int, str), got {window!r}")
        start, end, frequency = window
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"window offsets must be integers, got {window!r}")
        if start > end:
            raise ValueError(f"window start must be <= end, got {window!r}")
        if frequency not in ("freq", "frequency"):
            raise NotImplementedError(f"window frequency must be 'freq', got {window!r}")

        self.block_size = end - start + 1
        self.n_blocks = math.ceil(dataset.shape[-2] / self.block_size)
        self.window_spec = window

    def mutate(self) -> Dataset:
        return self

    @property
    def shape(self) -> Shape:
        shape = list(self.forward.shape)
        shape[-2] = self.n_blocks
        return tuple(shape)

    @cached_property
    def steps(self) -> NDArray:
        """Label each block with its final included step."""
        return self.forward.steps[self.block_size - 1 :: self.block_size]

    @property
    def step_start(self) -> datetime.timedelta:
        return self.steps[0].astype("timedelta64[s]").astype(datetime.timedelta)

    @property
    def step_end(self) -> datetime.timedelta:
        return self.steps[-1].astype("timedelta64[s]").astype(datetime.timedelta)

    @property
    def step_frequency(self) -> datetime.timedelta | None:
        if self.n_blocks < 2:
            return None
        difference = self.steps[1] - self.steps[0]
        return difference.astype("timedelta64[s]").astype(datetime.timedelta)

    def _block_average(self, data: NDArray) -> NDArray:
        blocks = []
        n_steps = data.shape[-2]
        for block in range(self.n_blocks):
            start = block * self.block_size
            end = min(start + self.block_size, n_steps)
            index = [slice(None)] * data.ndim
            index[-2] = slice(start, end)
            blocks.append(np.nanmean(data[tuple(index)], axis=-2, keepdims=True))
        if not blocks:
            return np.empty((*data.shape[:-2], 0, data.shape[-1]), dtype=data.dtype)
        return np.concatenate(blocks, axis=-2)

    @debug_indexing
    @expand_list_indexing
    def __getitem__(self, index: Any) -> NDArray:
        if isinstance(index, tuple):
            result = self[index[0]]
            rest = index[1:]
            if not rest:
                return result
            if isinstance(index[0], (int, np.integer)):
                return result[rest]
            return result[(slice(None),) + rest]
        return self._block_average(self.forward[index])

    def tree(self) -> Node:
        return Node(self, [self.forward.tree()], block_size=self.block_size)

    def forwards_subclass_metadata_specific(self) -> dict:
        return {"block_size": self.block_size, "window": self.window_spec}
