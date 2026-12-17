# (C) Copyright 2024-2026 Anemoi contributors.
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
from anemoi.datasets.usage.dataset import Dataset, FullIndex, TupleIndex
from anemoi.datasets.usage.debug import Node, debug_indexing
from anemoi.datasets.usage.forwards import Forwards
from anemoi.datasets.usage.gridded.indexing import (
    apply_index_to_slices_changes,
    expand_list_indexing,
    index_to_slices,
    update_tuple,
)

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
        index, previous = update_tuple(index, 0, slice(None))
        result = self._get_slice(previous)
        return apply_index_to_slices_changes(result[index], changes)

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

        a, b = self._neighbours(n)
        return self._fill_missing(n, a, b)

    def _neighbours(self, n: int) -> tuple[int | None, int | None]:
        """Find the dates that are not missing on each side of a missing date.

        Parameters
        ----------
        n : int
            The index of the missing date.

        Returns
        -------
        tuple[int | None, int | None]
            The index of the previous and of the next available date; ``None`` where there is none.
        """
        a = next((i for i in range(n, -1, -1) if i not in self._missing), None)
        b = next((i for i in range(n, self._len) if i not in self._missing), None)
        return a, b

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

    def _fill_missing(self, n: int, a: int | None, b: int | None) -> NDArray[Any]:
        """Fill the missing date at the given index.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.

        Returns
        -------
        NDArray[Any]
            The filled data for the missing date.
        """
        if n not in self._warnings:
            LOG.warning(f"Missing date at index {n} ({self.dates[n]})")
            if a is None and b is None:
                raise MissingDateError(f"Cannot fill index {n} ({self.dates[n]}): all dates are missing")
            u = self._closest_index(n, a, b)
            LOG.warning(f"Using closest date {u} ({self.dates[u]})")

            self._closest[n] = u
            self._warnings.add(n)

        return self.forward[self._closest[n]]

    def _closest_index(self, n: int, a: int | None, b: int | None) -> int:
        """Choose which available date fills a missing date.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.

        Returns
        -------
        int
            The index of the nearer of the two dates. When they are equally near, ``closest``
            decides: the next one for 'up', the previous one otherwise.
        """
        if a is None:
            return b
        if b is None:
            return a
        if abs(n - a) == abs(b - n):
            return b if self.closest == "up" else a
        return a if abs(n - a) < abs(b - n) else b

    @cached_property
    def source_dates(self) -> NDArray[np.datetime64]:
        """Get, for each date, the date its data comes from: for a filled date, the date that fills it."""
        source_dates = np.array(self.forward.source_dates)
        for n in self._missing:
            a, b = self._neighbours(n)
            if a is not None or b is not None:
                source_dates[n] = source_dates[self._closest_index(n, a, b)]
        return source_dates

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

    def _fill_missing(self, n: int, a: int | None, b: int | None) -> NDArray[Any]:
        """Fill the missing date at the given index using interpolation.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.

        Returns
        -------
        NDArray[Any]
            The filled data for the missing date.
        """

        if a is None or b is None:
            raise MissingDateError(
                f"Cannot interpolate at index {n} ({self.dates[n]}). Are the first or last date missing?"
            )

        assert a < n < b, (a, n, b)
        alpha = (n - a) / (b - a)

        if self._issue_warning(n):
            LOG.warning(f"Missing date at index {n} ({self.dates[n]})")
            LOG.warning(f"Interpolating between index {a} ({self.dates[a]}) and {b} ({self.dates[b]})")
            LOG.warning(f"Interpolation {1 - alpha:g} * ({self.dates[a]}) + {alpha:g} * ({self.dates[b]})")
            self._register_warning(n)

        return self.forward[a] * (1 - alpha) + self.forward[b] * alpha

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

    def _fill_missing(self, n: int, a: int | None, b: int | None) -> NDArray[Any]:
        """Fill the missing date at the given index with NaNs.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.

        Returns
        -------
        NDArray[Any]
            An array filled with NaNs for the missing date.
        """
        if self._issue_warning(n):
            LOG.warning(f"Missing date at index {n} ({self.dates[n]}), filling with NaNs")
            self._register_warning(n)

        return np.full(self.shape[1:], np.nan, dtype=self.dtype)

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

    def _fill_missing(self, n: int, a: int | None, b: int | None) -> NDArray[Any]:
        """Fill the missing date at the given index with statistical values.

        Parameters
        ----------
        n : int
            The index of the missing date.
        a : Optional[int]
            The previous available date index.
        b : Optional[int]
            The next available date index.

        Returns
        -------
        NDArray[Any]
            An array filled with statistical values for the missing date.
        """

        if self._issue_warning(n):
            LOG.warning(f"Missing date at index {n} ({self.dates[n]}), filling with `{self._method}`")
            self._register_warning(n)

        return np.broadcast_to(self._statistics, self.shape[1:])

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
        # Taken out of the options, so that it is not read again as an option of its own.
        closest = kwargs.pop("closest", "up")
        return MissingDatesClosest(dataset, closest=closest)

    if method == "interpolate":
        return MissingDatesInterpolate(dataset)

    if method.lower() in ("nans", "nan"):
        return MissingDatesFillWithNaNs(dataset)

    if method in ("mean", "maximum", "minimum"):
        return MissingDatesFillStatistics(dataset, method=method)

    raise ValueError(f"Invalid `fill_missing_dates` method '{method}'")
