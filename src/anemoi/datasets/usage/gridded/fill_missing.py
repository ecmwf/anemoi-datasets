# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from collections.abc import Callable
from functools import cached_property
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets import MissingDateError
from anemoi.datasets.usage.dataset import Dataset
from anemoi.datasets.usage.dataset import FullIndex
from anemoi.datasets.usage.dataset import TupleIndex
from anemoi.datasets.usage.debug import Node
from anemoi.datasets.usage.debug import debug_indexing
from anemoi.datasets.usage.forwards import Forwards
from anemoi.datasets.usage.gridded.indexing import apply_index_to_slices_changes
from anemoi.datasets.usage.gridded.indexing import expand_list_indexing
from anemoi.datasets.usage.gridded.indexing import flip_back
from anemoi.datasets.usage.gridded.indexing import index_to_slices
from anemoi.datasets.usage.gridded.indexing import positive_steps

LOG = logging.getLogger(__name__)

MAX_WARNINGS = 10


class MissingDatesFill(Forwards):
    """Class to handle filling missing dates in a dataset."""

    def __init__(self, dataset: Dataset) -> None:
        """Initialize the MissingDatesFill class.

        Parameters
        ----------
        dataset : Dataset
            The dataset with missing dates.
        """
        super().__init__(dataset)
        self._missing = set(dataset.missing)
        self._warnings: set[int] = set()

    @debug_indexing
    @expand_list_indexing
    def _get_tuple(self, index: TupleIndex) -> NDArray[Any]:
        """Get a tuple of data for the given index.

        Parameters
        ----------
        index : TupleIndex
            The index to retrieve data for.

        Returns
        -------
        NDArray[Any]
            The data for the given index.
        """
        index, changes = index_to_slices(index, self.shape)
        index, flips = positive_steps(index)
        if any(index[i].start >= index[i].stop for i in changes):
            raise IndexError(f"Index out of range for shape {self.shape}")

        # dates is never empty here: __getitem__ reads self.forward[n] first, which handles any slice
        # touching no missing date (including empty slices), so _get_tuple only runs when at least
        # one date is missing.
        dates = range(index[0].start, index[0].stop, index[0].step)
        rest = index[1:]

        # Several dates can be filled from the same source date, so read each one only once.
        reads = {}

        def read(n: int) -> NDArray[Any]:
            if n not in reads:
                reads[n] = self._read(n, rest)
            return reads[n]

        result = flip_back(np.stack([self._get_date(n, rest, read) for n in dates]), flips)
        return apply_index_to_slices_changes(result, changes)

    def _get_date(self, n: int, index: TupleIndex, read: Callable[[int], NDArray[Any]]) -> NDArray[Any]:
        """Get one date with ``read``, filled if missing."""
        try:
            return read(n)
        except MissingDateError:
            return self._fill(n, index, read)

    def _fill(self, n: int, index: TupleIndex = (), read: Callable[[int], NDArray[Any]] | None = None) -> NDArray[Any]:
        """Fill the missing date ``n`` from its closest available neighbours."""
        available = self._available
        k = int(np.searchsorted(available, n, side="right"))
        j = int(np.searchsorted(available, n, side="left"))
        a = int(available[k - 1]) if k > 0 else None
        b = int(available[j]) if j < len(available) else None
        return self._fill_missing(n, a, b, index, read or partial(self._read, index=index))

    @cached_property
    def _available(self) -> NDArray[np.int64]:
        """Sorted indices of the dates that are not missing, to find neighbours by bisection."""
        return np.setdiff1d(np.arange(self._len), np.fromiter(self._missing, dtype=np.int64, count=len(self._missing)))

    def _read(self, n: int, index: TupleIndex) -> NDArray[Any]:
        """Read date ``n`` of the forward dataset, with ``index`` applied to the other axes."""
        return self.forward[(n,) + index] if index else self.forward[n]

    def _get_slice(self, s: slice) -> NDArray[Any]:
        """Get a slice of data.

        Parameters
        ----------
        s : slice
            The slice to retrieve data for.

        Returns
        -------
        NDArray[Any]
            The data for the given slice.
        """
        return np.stack([self[i] for i in range(*s.indices(self._len))])

    @property
    def missing(self) -> set[int]:
        """Get the set of missing dates."""
        return set()

    @debug_indexing
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        """Get the data for the given index.

        Parameters
        ----------
        n : FullIndex
            The index to retrieve data for.

        Returns
        -------
        NDArray[Any]
            The data for the given index.
        """
        try:
            return self.forward[n]
        except MissingDateError:
            pass

        if isinstance(n, tuple):
            return self._get_tuple(n)

        if isinstance(n, slice):
            return self._get_slice(n)

        if n < 0:
            n += self._len

        return self._fill(n)

    def _issue_warning(self, n):
        return n not in self._warnings and len(self._warnings) < MAX_WARNINGS

    def _register_warning(self, n):
        self._warnings.add(n)
        if len(self._warnings) == MAX_WARNINGS:
            LOG.warning("Reached maximum number of warnings for missing dates. Further warnings will be suppressed.")


class MissingDatesClosest(MissingDatesFill):
    """Class to handle filling missing dates using the closest available date."""

    def __init__(self, dataset: Any, closest: str) -> None:
        """Initialize the MissingDatesClosest class.

        Parameters
        ----------
        dataset : Any
            The dataset with missing dates.
        closest : str
            The strategy to use for filling missing dates ('up' or 'down').
        """
        super().__init__(dataset)
        self.closest = closest
        self._closest = {}

    def _fill_missing(
        self, n: int, a: int | None, b: int | None, index: TupleIndex, read: Callable[[int], NDArray[Any]]
    ) -> NDArray[Any]:
        """Fill the missing date at the given index.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.
        index : TupleIndex
            The index to apply to the non-date axes, as slices.
        read : Callable[[int], NDArray[Any]]
            Reads a date of the forward dataset, with ``index`` applied.

        Returns
        -------
        NDArray[Any]
            The filled data for the missing date.
        """
        if n not in self._warnings:
            LOG.warning(f"Missing date at index {n} ({self.dates[n]})")
            if a is None and b is None:
                raise MissingDateError(f"Cannot fill index {n} ({self.dates[n]}): all dates are missing")
            if a is None:
                u = b
            elif b is None:
                u = a
            elif abs(n - a) == abs(b - n):
                if self.closest == "up":
                    u = b
                else:
                    u = a
            else:
                if abs(n - a) < abs(b - n):
                    u = a
                else:
                    u = b
            LOG.warning(f"Using closest date {u} ({self.dates[u]})")

            self._closest[n] = u
            self._warnings.add(n)

        return read(self._closest[n])

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get metadata specific to the subclass.

        Returns
        -------
        Dict[str, Any]
            The metadata specific to the subclass.
        """
        return {"closest": self.closest}

    def tree(self) -> Node:
        """Get the tree representation of the object.

        Returns
        -------
        Node
            The tree representation of the object.
        """
        return Node(self, [self.forward.tree()], closest=self.closest)


class MissingDatesInterpolate(MissingDatesFill):
    """Class to handle filling missing dates using interpolation."""

    def _fill_missing(
        self, n: int, a: int | None, b: int | None, index: TupleIndex, read: Callable[[int], NDArray[Any]]
    ) -> NDArray[Any]:
        """Fill the missing date at the given index using interpolation.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.
        index : TupleIndex
            The index to apply to the non-date axes, as slices.
        read : Callable[[int], NDArray[Any]]
            Reads a date of the forward dataset, with ``index`` applied.

        Returns
        -------
        NDArray[Any]
            The filled data for the missing date.
        """

        if a is None or b is None:
            raise MissingDateError(
                f"Cannot interpolate at index {n} ({self.dates[n]}). Are the first or last date missing?"
            )

        if not a < n < b:
            raise MissingDateError(
                f"Cannot interpolate at index {n} ({self.dates[n]}): the date is not listed as missing"
            )
        alpha = (n - a) / (b - a)

        if self._issue_warning(n):
            LOG.warning(f"Missing date at index {n} ({self.dates[n]})")
            LOG.warning(f"Interpolating between index {a} ({self.dates[a]}) and {b} ({self.dates[b]})")
            LOG.warning(f"Interpolation {1 - alpha:g} * ({self.dates[a]}) + {alpha:g} * ({self.dates[b]})")
            self._register_warning(n)

        return read(a) * (1 - alpha) + read(b) * alpha

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get metadata specific to the subclass.

        Returns
        -------
        Dict[str, Any]
            The metadata specific to the subclass.
        """
        return {}

    def tree(self) -> Node:
        """Get the tree representation of the object.

        Returns
        -------
        Node
            The tree representation of the object.
        """
        return Node(self, [self.forward.tree()])


class MissingDatesFillWithNaNs(MissingDatesFill):
    """Class to handle filling missing dates with NaNs."""

    def _fill_missing(
        self, n: int, a: int | None, b: int | None, index: TupleIndex, read: Callable[[int], NDArray[Any]]
    ) -> NDArray[Any]:
        """Fill the missing date at the given index with NaNs.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.
        index : TupleIndex
            The index to apply to the non-date axes, as slices.
        read : Callable[[int], NDArray[Any]]
            Reads a date of the forward dataset, with ``index`` applied.

        Returns
        -------
        NDArray[Any]
            An array filled with NaNs for the missing date.
        """
        if self._issue_warning(n):
            LOG.warning(f"Missing date at index {n} ({self.dates[n]}), filling with NaNs")
            self._register_warning(n)

        shape = tuple(len(range(s.start, s.stop, s.step)) for s in index) or self.shape[1:]
        return np.full(shape, np.nan, dtype=self.dtype)

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get metadata specific to the subclass.

        Returns
        -------
        Dict[str, Any]
            The metadata specific to the subclass.
        """
        return {}

    def tree(self) -> Node:
        """Get the tree representation of the object.

        Returns
        -------
        Node
            The tree representation of the object.
        """
        return Node(self, [self.forward.tree()])


class MissingDatesFillStatistics(MissingDatesFill):
    """Class to handle filling missing dates with statistical values."""

    def __init__(self, dataset: Any, method: str) -> None:
        """Initialize the MissingDatesFillStatistics class.

        Parameters
        ----------
        dataset : Any
            The dataset with missing dates.
        method : str
            The statistical method to use for filling missing dates ('mean', 'maximum', 'minimum').
        """
        super().__init__(dataset)
        self._method = method
        self._statistics = self.statistics[method]
        self._statistics = self._statistics.reshape((-1,) + (1,) * (len(self.shape) - 2))
        self._statistics = self._statistics.astype(self.dtype)

    def _fill_missing(
        self, n: int, a: int | None, b: int | None, index: TupleIndex, read: Callable[[int], NDArray[Any]]
    ) -> NDArray[Any]:
        """Fill the missing date at the given index with statistical values.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.
        index : TupleIndex
            The index to apply to the non-date axes, as slices.
        read : Callable[[int], NDArray[Any]]
            Reads a date of the forward dataset, with ``index`` applied.

        Returns
        -------
        NDArray[Any]
            An array filled with statistical values for the missing date.
        """

        if self._issue_warning(n):
            LOG.warning(f"Missing date at index {n} ({self.dates[n]}), filling with `{self._method}`")
            self._register_warning(n)

        return np.broadcast_to(self._statistics, self.shape[1:])[index]

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get metadata specific to the subclass.

        Returns
        -------
        Dict[str, Any]
            The metadata specific to the subclass.
        """
        return {"method": self._method}

    def tree(self) -> Node:
        """Get the tree representation of the object.

        Returns
        -------
        Node
            The tree representation of the object.
        """
        return Node(self, [self.forward.tree()], method=self._method)


def fill_missing_dates_factory(dataset: Any, method: str, kwargs: dict[str, Any]) -> Dataset:
    """Factory function to create an instance of a class to fill missing dates.

    Parameters
    ----------
    dataset : Any
        The dataset with missing dates.
    method : str
        The method to use for filling missing dates ('closest' or 'interpolate').
    kwargs : Dict[str, Any]
        Additional arguments for the method.

    Returns
    -------
    Dataset
        An instance of a class to fill missing dates.
    """
    if method == "closest":
        closest = kwargs.get("closest", "up")
        return MissingDatesClosest(dataset, closest=closest)

    if method == "interpolate":
        return MissingDatesInterpolate(dataset)

    if method.lower() in ("nans", "nan"):
        return MissingDatesFillWithNaNs(dataset)

    if method in ("mean", "maximum", "minimum"):
        return MissingDatesFillStatistics(dataset, method=method)

    raise ValueError(f"Invalid `fill_missing_dates` method '{method}'")
