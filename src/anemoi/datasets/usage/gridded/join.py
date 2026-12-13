# (C) Copyright 2024-2026 Anemoi contributors.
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
from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset, FullIndex, Shape, TupleIndex
from anemoi.datasets.usage.debug import Node, Source, debug_indexing
from anemoi.datasets.usage.forwards import Combined
from anemoi.datasets.usage.gridded.indexing import (
    apply_index_to_slices_changes,
    expand_list_indexing,
    index_to_slices,
    update_tuple,
)
from anemoi.datasets.usage.misc import _auto_adjust, _open
from anemoi.datasets.usage.options import Options

LOG = logging.getLogger(__name__)


class Join(Combined):
    """Join the datasets along the variables axis."""

    def check_compatibility(self, d1: Dataset, d2: Dataset) -> None:
        """Check the compatibility of two datasets.

        Parameters
        ----------
        d1 : Dataset
            The first dataset.
        d2 : Dataset
            The second dataset.
        """
        super().check_compatibility(d1, d2)
        self.check_same_sub_shapes(d1, d2, drop_axis=1)

    def check_same_variables(self, d1: Dataset, d2: Dataset) -> None:
        """Check if the datasets have the same variables.

        Parameters
        ----------
        d1 : Dataset
            The first dataset.
        d2 : Dataset
            The second dataset.
        """
        # Turned off because we are joining along the variables axis
        pass

    def check_variables_compatibility(self, d1: Dataset, d2: Dataset) -> None:
        """Check if the datasets have the same units.

        Parameters
        ----------
        d1 : Dataset
            The first dataset.
        d2 : Dataset
            The second dataset.
        """
        # Turned off because we are joining along the variables axis
        pass

    def __len__(self) -> int:
        """Get the length of the joined dataset.

        Returns
        -------
        int
            The length of the joined dataset.
        """
        return len(self.datasets[0])

    @debug_indexing
    @expand_list_indexing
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
        index, changes = index_to_slices(index, self.shape)
        shape = [len(range(s.start, s.stop, s.step)) for s in index]
        shape[1] = self.shape[1]
        index, previous = update_tuple(index, 1, slice(None))

        # TODO: optimize if index does not access all datasets, so we don't load chunks we don't need
        # Each member writes its variables into the output, which saves a concatenation copy
        result = np.empty(shape, dtype=np.result_type(*[d.dtype for d in self.datasets]))
        start = 0
        for d in self.datasets:
            d._read_into(index, result[:, start : start + d.shape[1]])
            start += d.shape[1]

        return apply_index_to_slices_changes(result[:, previous], changes)

    @debug_indexing
    def _get_slice(self, s: slice) -> NDArray[Any]:
        """Get the data for a slice.

        Parameters
        ----------
        s : slice
            The slice to retrieve data from.

        Returns
        -------
        NDArray[Any]
            The data for the slice.
        """
        return np.stack([self[i] for i in range(*s.indices(self._len))])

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

        return np.concatenate([d[n] for d in self.datasets])

    @cached_property
    def shape(self) -> Shape:
        """Get the shape of the joined dataset."""
        cols = sum(d.shape[1] for d in self.datasets)
        return (len(self), cols) + self.datasets[0].shape[2:]

    def _overlay(self) -> Dataset:
        """Overlay the datasets.

        Returns
        -------
        Dataset
            The overlaid dataset.
        """
        indices = {}
        i = 0
        for d in self.datasets:
            for v in d.variables:
                indices[v] = i
                i += 1

        if len(indices) == i:
            # No overlay
            return self

        variables = [v[1:-1] for v in self.variables if v[0] == "(" and v[-1] == ")"]
        indices = list(indices.values())

        i = 0
        for d in self.datasets:
            ok = False
            for v in d.variables:
                if i in indices:
                    ok = True
                i += 1
            if not ok:
                LOG.warning("Dataset %r completely overridden.", d)

        Select = self.usage_factory_load("Select")

        return Select(self, indices, {"overlay": variables})

    @cached_property
    def variables(self) -> list[str]:
        """Get the variables of the joined dataset."""
        seen = set()
        result: list[str] = []
        for d in reversed(self.datasets):
            for v in reversed(d.variables):
                while v in seen:
                    v = f"({v})"
                seen.add(v)
                result.insert(0, v)

        return result

    @property
    def variables_metadata(self) -> dict[str, Any]:
        """Get the metadata of the variables."""
        result = {}
        variables = [v for v in self.variables if not (v.startswith("(") and v.endswith(")"))]

        for d in self.datasets:
            md = d.variables_metadata
            for v in variables:
                if v in md:
                    result[v] = md[v]

        if len(result) != len(variables):
            LOG.error("Some variables are missing metadata.")
            for v in variables:
                if v not in result:
                    LOG.error("Missing metadata for %r.", v)

        return result

    @cached_property
    def name_to_index(self) -> dict[str, int]:
        """Get the mapping of variable names to indices."""
        return {k: i for i, k in enumerate(self.variables)}

    @property
    def statistics(self) -> dict[str, NDArray[Any]]:
        """Get the statistics of the joined dataset."""
        return {
            k: np.concatenate([d.statistics[k] for d in self.datasets], axis=0) for k in self.datasets[0].statistics
        }

    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        """Get the statistics tendencies of the joined dataset.

        Parameters
        ----------
        delta : Optional[datetime.timedelta]
            The time delta for the tendencies.

        Returns
        -------
        Dict[str, NDArray[Any]]
            The statistics tendencies of the joined dataset. The variables of a dataset that has no
            tendency statistics for ``delta``, such as a static field, are NaN.

        Raises
        ------
        KeyError
            If none of the joined datasets has tendency statistics for ``delta``.
        """
        if delta is None:
            delta = self.frequency

        # A dataset without tendency statistics for this delta raises KeyError; it is kept as None.
        per_dataset = []
        for d in self.datasets:
            try:
                per_dataset.append(d.statistics_tendencies(delta))
            except KeyError:
                per_dataset.append(None)

        available = [stats for stats in per_dataset if stats is not None]
        if not available:
            raise KeyError(f"None of the joined datasets has tendency statistics for delta {delta!r}.")

        return {
            k: np.concatenate(
                [
                    stats[k] if stats is not None else np.full(len(d.variables), np.nan, dtype=available[0][k].dtype)
                    for d, stats in zip(self.datasets, per_dataset)
                ],
                axis=0,
            )
            for k in available[0]
        }

    def source(self, index: int) -> Source:
        """Get the source of the data at the specified index.

        Parameters
        ----------
        index : int
            The index to retrieve the source from.

        Returns
        -------
        Source
            The source of the data at the specified index.
        """
        i = index
        for dataset in self.datasets:
            if i < dataset.shape[1]:
                return Source(self, index, dataset.source(i))
            i -= dataset.shape[1]
        assert False

    @cached_property
    def missing(self) -> set[int]:
        """Get the missing data indices."""
        result: set[int] = set()
        for d in self.datasets:
            result = result | d.missing
        return result

    def tree(self) -> Node:
        """Get the tree representation of the dataset.

        Returns
        -------
        Node
            The tree representation of the dataset.
        """
        return Node(self, [d.tree() for d in self.datasets])

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get the metadata specific to the forwards subclass.

        Returns
        -------
        dict[str, Any]
            The metadata specific to the forwards subclass.
        """
        return {}

    def origin(self, index):
        assert isinstance(index, tuple) and len(index) == 4 and all(a > b >= 0 for a, b in zip(self.shape, index)), (
            tuple
        )

        i = index[1]
        for dataset in self.datasets:
            if i < dataset.shape[1]:
                return dataset.origin((index[0], i, index[2], index[3]))
            i -= dataset.shape[1]

        raise ValueError(f"Invalid index {index} {[d.shape for d in self.datasets]}")

    def project(self, projection) -> Any:
        """Fan the projection out into the joined datasets.

        A ``join`` partitions the *variables* across its constituents:
        each occupies a contiguous block along the variable axis (axis
        1), so the projection is shifted by minus the block's offset to
        land in that dataset's own variable coordinates. Variables
        outside a constituent compose to an empty selection there.

        Parameters
        ----------
        projection : ProjectionBase
            The projection, in the joined dataset's coordinates.

        Returns
        -------
        ProjectionBase
            The resolved projections of all constituents.
        """
        result = []
        offset = 0

        for dataset in self.datasets:
            for p in projection.ensure_list():
                result.append(dataset.project(p.offset(axis=1, amount=-offset)))
            offset += dataset.shape[1]

        return projection.list_or_single(result)


def join_factory(args: tuple, kwargs: dict, options: Options) -> Dataset:
    """Create a joined dataset.

    Parameters
    ----------
    args : tuple
        The positional arguments.
    kwargs : dict
        The keyword arguments.
    options : Options
        The options to use when opening the datasets.

    Returns
    -------
    Dataset
        The joined dataset.
    """
    datasets = kwargs.pop("join")
    assert isinstance(datasets, (list, tuple))
    assert len(args) == 0

    assert isinstance(datasets, (list, tuple))

    datasets = [_open(e, options) for e in datasets]

    if len(datasets) == 1:
        return datasets[0]._subset(**kwargs)

    datasets, kwargs = _auto_adjust(datasets, kwargs)

    return Join(datasets, options)._overlay()._subset(**kwargs)
