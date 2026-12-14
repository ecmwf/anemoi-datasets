# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import datetime
import logging
from functools import cached_property
from typing import Any

import numpy as np
from anemoi.utils.dates import frequency_to_seconds, frequency_to_string, frequency_to_timedelta
from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset, FullIndex, Shape, TupleIndex
from anemoi.datasets.usage.debug import Node, debug_indexing
from anemoi.datasets.usage.forwards import Forwards
from anemoi.datasets.usage.gridded.indexing import (
    apply_index_to_slices_changes,
    expand_list_indexing,
    index_to_slices,
    make_slice_or_index_from_list_or_tuple,
    update_tuple,
)

LOG = logging.getLogger(__name__)


class ExtrapolateFrequency(Forwards):
    """A dataset given more dates by repeating its latest data.

    Each date of the wrapped dataset is followed by new dates, one every
    ``frequency``, up to the next date of the wrapped dataset. The new dates
    return the data of the date they follow, unchanged, so at any date the
    data is the latest that was available. ``source_dates`` tells which date
    that is.
    """

    def __init__(self, dataset: Dataset, frequency: str) -> None:
        """Initialize the ExtrapolateFrequency class.

        Parameters
        ----------
        dataset : Dataset
            The dataset whose data is repeated.
        frequency : str
            The frequency of the new dates. The frequency of ``dataset`` must
            be a multiple of it.
        """
        super().__init__(dataset)
        self._frequency = frequency_to_timedelta(frequency)

        self.seconds = frequency_to_seconds(self._frequency)
        other_seconds = frequency_to_seconds(dataset.frequency)

        if self.seconds >= other_seconds:
            raise ValueError(
                f"Extrapolate frequency {frequency_to_string(self._frequency)} must be more frequent "
                f"than the dataset frequency {frequency_to_string(dataset.frequency)}"
            )

        if other_seconds % self.seconds != 0:
            raise ValueError(
                f"The dataset frequency {frequency_to_string(dataset.frequency)} must be a multiple "
                f"of the extrapolate frequency {frequency_to_string(self._frequency)}"
            )

        # How many dates each date of the wrapped dataset becomes.
        self.ratio = other_seconds // self.seconds

    def _read(self, wanted: NDArray[np.int64], index: TupleIndex | None = None) -> NDArray[Any]:
        """Read the wrapped dataset at the positions ``wanted``, which may repeat.

        Parameters
        ----------
        wanted : NDArray[np.int64]
            Positions in the wrapped dataset, one per date asked for.
        index : TupleIndex, optional
            A full index of slices; its first entry is replaced by ``wanted``.
            Without it, whole dates are read.

        Returns
        -------
        NDArray[Any]
            The data, with one entry per position in ``wanted``.
        """
        # Each position is read once, however many dates repeat it.
        positions, repeat = np.unique(wanted, return_inverse=True)
        positions = make_slice_or_index_from_list_or_tuple(positions.tolist())

        if index is not None:
            if len(wanted) == 0:
                positions = slice(0, 0)
            index, _ = update_tuple(index, 0, positions)
            data = self.forward[index]
        elif len(wanted) == 0:
            return np.empty((0,) + self.shape[1:], dtype=self.dtype)
        elif isinstance(positions, slice):
            data = self.forward[positions]
        else:
            data = np.stack([self.forward[i] for i in positions])

        # Positions that only go up were each read once and in the order asked for.
        if (np.diff(wanted) > 0).all():
            return data

        return data[repeat]

    @debug_indexing
    def _get_tuple(self, index: TupleIndex) -> NDArray[Any]:
        """Get the data for a tuple index.

        Parameters
        ----------
        index : TupleIndex
            The tuple index to retrieve data from.

        Returns
        -------
        NDArray[Any]
            The data for the tuple index.
        """
        if isinstance(index[0], (list, tuple)):
            return self._get_list_of_dates(index)

        return self._get_tuple_of_slices(index)

    def _get_list_of_dates(self, index: TupleIndex) -> NDArray[Any]:
        """Get the data for a tuple index whose first entry is a list of dates.

        The dates are looked up together, so dates that repeat the same data
        cost one read.

        Parameters
        ----------
        index : TupleIndex
            The tuple index to retrieve data from. Its first entry is a list of dates.

        Returns
        -------
        NDArray[Any]
            The data for the tuple index, with one entry per date in the list.
        """
        if any(isinstance(i, (list, tuple)) for i in index[1:]):
            raise IndexError("Only one list index is allowed")

        dates = np.array(index[0], dtype=np.int64)
        dates[dates < 0] += self._len
        if ((dates < 0) | (dates >= self._len)).any():
            raise IndexError(f"Index {list(index[0])} is out of range for a dataset of length {self._len}")

        index, _ = update_tuple(index, 0, slice(None))
        index, changes = index_to_slices(index, self.shape)
        return apply_index_to_slices_changes(self._read(dates // self.ratio, index), changes)

    @expand_list_indexing
    def _get_tuple_of_slices(self, index: TupleIndex) -> NDArray[Any]:
        """Get the data for a tuple index whose first entry is a date or a slice of dates.

        Parameters
        ----------
        index : TupleIndex
            The tuple index to retrieve data from.

        Returns
        -------
        NDArray[Any]
            The data for the tuple index.
        """
        index, changes = index_to_slices(index, self.shape)
        # The slices are already resolved against the shape, so their bounds are used as they are.
        wanted = np.arange(index[0].start, index[0].stop, index[0].step) // self.ratio
        return apply_index_to_slices_changes(self._read(wanted, index), changes)

    @debug_indexing
    def _get_slice(self, s: slice) -> NDArray[Any]:
        """Get the data for a slice of dates.

        Parameters
        ----------
        s : slice
            The slice to retrieve data from.

        Returns
        -------
        NDArray[Any]
            The data for the slice.
        """
        return self._read(np.arange(*s.indices(self._len)) // self.ratio)

    @debug_indexing
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        """Get the data at the specified index.

        Parameters
        ----------
        n : FullIndex
            The index to retrieve data from.

        Returns
        -------
        NDArray[Any]
            The data at the specified index.
        """
        if isinstance(n, tuple):
            return self._get_tuple(n)

        if isinstance(n, slice):
            return self._get_slice(n)

        if n < 0:
            n += self._len

        if not 0 <= n < self._len:
            raise IndexError(f"Index {n} is out of range for a dataset of length {self._len}")

        return self.forward[n // self.ratio]

    def __len__(self) -> int:
        """Get the number of dates.

        The last date of the wrapped dataset is repeated like the others, so
        the dataset ends one ``frequency`` before the wrapped dataset's next
        date would be.

        Returns
        -------
        int
            The number of dates.
        """
        return len(self.forward) * self.ratio

    @property
    def frequency(self) -> datetime.timedelta:
        """Get the frequency of the new dates."""
        return self._frequency

    @cached_property
    def dates(self) -> NDArray[np.datetime64]:
        """Get the dates: those of the wrapped dataset and the new ones after each of them."""
        steps = np.arange(self.ratio) * np.timedelta64(self.seconds, "s")
        return (np.asarray(self.forward.dates)[:, None] + steps[None, :]).reshape(-1)

    @cached_property
    def source_dates(self) -> NDArray[np.datetime64]:
        """Get, for each date, the date its data comes from: the latest earlier date of the wrapped dataset."""
        return np.repeat(np.asarray(self.forward.source_dates), self.ratio)

    @property
    def start_date(self) -> np.datetime64:
        """Get the first date."""
        return self.dates[0]

    @property
    def end_date(self) -> np.datetime64:
        """Get the last date."""
        return self.dates[-1]

    @property
    def shape(self) -> Shape:
        """Get the shape of the dataset."""
        return (self._len,) + self.forward.shape[1:]

    @cached_property
    def missing(self) -> set[int]:
        """Get the missing dates: every date that repeats a missing date of the wrapped dataset."""
        return {i * self.ratio + k for i in self.forward.missing for k in range(self.ratio)}

    def tree(self) -> Node:
        """Get the tree representation of the dataset.

        Returns
        -------
        Node
            The tree representation of the dataset.
        """
        return Node(self, [self.forward.tree()], extrapolate_frequency=frequency_to_string(self._frequency))

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get the metadata specific to the ExtrapolateFrequency subclass.

        Returns
        -------
        Dict[str, Any]
            The metadata specific to the ExtrapolateFrequency subclass.
        """
        return {"extrapolate_frequency": frequency_to_string(self._frequency)}
