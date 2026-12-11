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
import os
from functools import cached_property
from typing import Any

import numpy as np
import zarr
from anemoi.utils.dates import frequency_to_timedelta
from numpy.typing import NDArray

from anemoi.datasets import MissingDateError
from anemoi.datasets.compat import read_into
from anemoi.datasets.usage.dataset import Dataset, FullIndex, Shape, TupleIndex
from anemoi.datasets.usage.debug import Node, Source, debug_indexing
from anemoi.datasets.usage.gridded.indexing import expand_list_indexing
from anemoi.datasets.usage.options import Options

from ..store import ZarrStore

LOG = logging.getLogger(__name__)


class GriddedZarr(ZarrStore):
    """A zarr dataset."""

    def __init__(self, group: zarr.Group, path: str = None, options: Options = None) -> None:
        super().__init__(group, path=path, options=options)
        self._missing = set()

    @property
    def missing(self) -> set[int]:
        """Return the missing dates of the dataset."""
        return self._missing

    def __len__(self) -> int:
        """Return the length of the dataset."""
        return self.data.shape[0]

    @debug_indexing
    @expand_list_indexing
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        """Retrieve an item from the dataset."""
        return self.data[n]

    def _read_into(self, index: TupleIndex, out: NDArray[Any]) -> None:
        """Decode a selection of slices straight into ``out``, without an intermediate array."""
        # The plain read raises for missing dates
        if self.missing or not read_into(self.data, index, out):
            super()._read_into(index, out)

    def _unwind(self, index: int | slice | list | tuple, rest: list, shape: tuple, axis: int, axes: list) -> iter:
        """Unwind the index for multi-dimensional indexing."""
        if not isinstance(index, (int, slice, list, tuple)):
            try:
                # NumPy arrays, TensorFlow tensors, etc.
                index = tuple(index.tolist())
                assert not isinstance(index, bool), "Mask not supported"
            except AttributeError:
                pass

        if isinstance(index, (list, tuple)):
            axes.append(axis)  # Dimension of the concatenation
            for i in index:
                yield from self._unwind((slice(i, i + 1),), rest, shape, axis, axes)
            return

        if len(rest) == 0:
            yield (index,)
            return

        for n in self._unwind(rest[0], rest[1:], shape, axis + 1, axes):
            yield (index,) + n

    @cached_property
    def chunks(self) -> TupleIndex:
        """Return the chunks of the dataset."""
        return self.data.chunks

    @cached_property
    def shape(self) -> Shape:
        """Return the shape of the dataset."""
        return self.data.shape

    @cached_property
    def dtype(self) -> np.dtype:
        """Return the data type of the dataset."""
        return self.data.dtype

    @cached_property
    def dates(self) -> NDArray[np.datetime64]:
        """Return the dates of the dataset."""
        return self.store["dates"][:]  # Convert to numpy

    @property
    def latitudes(self) -> NDArray[Any]:
        """Return the latitudes of the dataset."""
        try:
            return self.store["latitudes"][:]
        except KeyError:
            LOG.warning("No 'latitudes' in %r, trying 'latitude'", self)
            return self.store["latitude"][:]

    @property
    def longitudes(self) -> NDArray[Any]:
        """Return the longitudes of the dataset."""
        try:
            return self.store["longitudes"][:]
        except KeyError:
            LOG.warning("No 'longitudes' in %r, trying 'longitude'", self)
            return self.store["longitude"][:]

    @property
    def statistics(self) -> dict[str, NDArray[Any]]:
        """Return the statistics of the dataset."""
        return dict(
            mean=self.store["mean"][:],
            stdev=self.store["stdev"][:],
            maximum=self.store["maximum"][:],
            minimum=self.store["minimum"][:],
        )

    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        """Return the statistical tendencies of the dataset."""
        if delta is None:
            delta = self.frequency
        if isinstance(delta, int):
            delta = f"{delta}h"
        from anemoi.utils.dates import frequency_to_string, frequency_to_timedelta

        delta = frequency_to_timedelta(delta)
        delta = frequency_to_string(delta)

        def func(k: str) -> str:
            return f"statistics_tendencies_{delta}_{k}"

        return dict(
            mean=self.store[func("mean")][:],
            stdev=self.store[func("stdev")][:],
            maximum=self.store[func("maximum")][:],
            minimum=self.store[func("minimum")][:],
        )

    @property
    def resolution(self) -> str:
        """Return the resolution of the dataset."""
        return self.store.attrs["resolution"]

    @property
    def field_shape(self) -> tuple:
        """Return the field shape of the dataset."""
        try:
            return tuple(self.store.attrs["field_shape"])
        except KeyError:
            LOG.warning("No 'field_shape' in %r, assuming 1D fields", self)
            return (self.shape[-1],)

    @property
    def frequency(self) -> datetime.timedelta:
        """Return the frequency of the dataset."""
        try:
            return frequency_to_timedelta(self.store.attrs["frequency"])
        except KeyError:
            LOG.warning("No 'frequency' in %r, computing from 'dates'", self)
        dates = self.dates
        return dates[1].astype(object) - dates[0].astype(object)

    @property
    def name_to_index(self) -> dict[str, int]:
        """Return the name to index mapping of the dataset."""
        if "variables" in self.store.attrs:
            return {n: i for i, n in enumerate(self.store.attrs["variables"])}
        return self.store.attrs["name_to_index"]

    @property
    def variables(self) -> list[str]:
        """Return the variables of the dataset."""
        return [
            k
            for k, v in sorted(
                self.name_to_index.items(),
                key=lambda x: x[1],
            )
        ]

    @cached_property
    def constant_fields(self) -> list[str]:
        """Return the constant fields of the dataset."""
        result = self.store.attrs.get("constant_fields")
        if result is None:
            LOG.warning("No 'constant_fields' attribute in %r, computing them", self)
        return self.computed_constant_fields()

    @property
    def variables_metadata(self) -> dict[str, Any]:
        """Return the metadata of the variables."""
        return self.store.attrs.get("variables_metadata", {})

    def __repr__(self) -> str:
        """Return the string representation of the dataset."""
        return self.path

    def end_of_statistics_date(self) -> np.datetime64:
        """Return the end date of the statistics."""
        return self.dates[-1]

    def source(self, index: int) -> Source:
        """Return the source of the dataset."""
        return Source(self, index, info=self.path)

    def mutate(self) -> Dataset:
        """Mutate the dataset if it has missing dates."""

        if len(self.store.attrs.get("missing_dates", [])):
            LOG.warning(f"Dataset {self} has missing dates")
            return ZarrWithMissingDates(self.store, self.path).mutate()

        return self

    def tree(self) -> Node:
        """Return the tree representation of the dataset."""
        return Node(self, [], path=self.path)

    def get_dataset_names(self, names: set[str]) -> None:
        """Get the names of the datasets."""
        name, _ = os.path.splitext(os.path.basename(self.path))
        names.add(name)

    def collect_supporting_arrays(self, collected: set, *path: str) -> None:
        """Collect supporting arrays."""
        pass

    def collect_input_sources(self, collected: set) -> None:
        """Collect input sources."""
        pass

    @property
    def dataset_name(self) -> str:
        """Return the name of the dataset."""
        return self.store.attrs.get("recipe", {}).get("name", self.path)

    def usage_factory_load(self, name):
        # We need come here to get access to __package__
        return self._usage_factory_load(name, __package__)


class ZarrWithMissingDates(GriddedZarr):
    """A zarr dataset with missing dates."""

    def __init__(self, store: zarr.Group, path: str) -> None:
        """Initialize the ZarrWithMissingDates dataset with a path or zarr group."""
        super().__init__(store, path)

        missing_dates = self.store.attrs.get("missing_dates", [])
        missing_dates = {np.datetime64(x, "s") for x in missing_dates}
        self.missing_to_dates = {i: d for i, d in enumerate(self.dates) if d in missing_dates}
        self._missing = set(self.missing_to_dates)

    def mutate(self) -> "ZarrWithMissingDates":
        start, end, frequency = self.start_date, self.end_date, self.frequency
        size = self.data.shape[0]
        expected_size = ((end - start) // frequency) + 1

        if size == expected_size:
            return self

        from anemoi.datasets import __version__ as anemoi_version

        LOG.warning("=" * 80)
        LOG.warning(
            "!!!!! This datasets was created by a version of anemoi-datasets that encoded missing dates incorrectly."
        )
        LOG.warning(
            f"Please consider recreating this dataset with a newer version of anemoi-datasets (e.g. {anemoi_version} )"
        )
        LOG.warning("=" * 80)
        LOG.warning("Applying in memory fix...")
        LOG.warning("=" * 80)
        use_fix = int(os.environ.get("ANEMOI_DATASETS_MISSING_DATES_FIX_EXPERIMENTAL", 0))
        if use_fix:
            return ZarrWithMissingDatesFix(self.store, self.path)
        raise ValueError(
            f"Dataset {self} is not encoded correctly. Please recreate the dataset with a newer version of anemoi-datasets."
        )

    @property
    def missing(self) -> set[int]:
        """Return the missing dates of the dataset."""
        return self._missing

    @debug_indexing
    @expand_list_indexing
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        """Retrieve an item from the dataset."""
        if isinstance(n, int):
            if n in self.missing:
                self._report_missing(n)
            return self.data[n]

        if isinstance(n, slice):
            common = set(range(*n.indices(len(self)))) & self.missing
            if common:
                self._report_missing(list(common)[0])
            return self.data[n]

        if isinstance(n, tuple):
            first = n[0]
            if isinstance(first, int):
                if first in self.missing:
                    self._report_missing(first)
                return self.data[n]

            if isinstance(first, slice):
                common = set(range(*first.indices(len(self)))) & self.missing
                if common:
                    self._report_missing(list(common)[0])
                return self.data[n]

            if isinstance(first, (list, tuple)):
                common = set(first) & self.missing
                if common:
                    self._report_missing(list(common)[0])
                return self.data[n]

            raise TypeError(f"Unsupported index {n} {type(n)}, {first} {type(first)}")

        raise TypeError(f"Unsupported index {n} {type(n)}")

    def _report_missing(self, n: int) -> None:
        """Report a missing date."""
        raise MissingDateError(f"Date {self.missing_to_dates[n]} is missing (index={n})")

    def tree(self) -> Node:
        """Return the tree representation of the dataset."""
        return Node(self, [], path=self.path, missing=sorted(self.missing))

    @property
    def label(self) -> str:
        """Return the label of the dataset."""
        return "zarr*"


class ReIndex:
    def __init__(self, data, shape, index_mapping):
        self._len = shape[0]
        self.data = data
        self.shape = shape
        self.index_mapping = index_mapping

    def __getitem__(self, idx):

        match idx:
            case int():
                return self.data[self.index_mapping[idx]]

            case slice():
                indices = list(range(*idx.indices(self._len)))
                return np.stack([self.data[self.index_mapping[i]] for i in indices])

            case list():
                return np.stack([self.data[self.index_mapping[i]] for i in idx])

            case tuple():
                first, *rest = idx
                match first:
                    case int():
                        return self.data[self.index_mapping[first], *rest]

                    case slice():
                        indices = list(range(*first.indices(self._len)))
                        return np.stack([self.data[self.index_mapping[i], *rest] for i in indices])

                    case list():
                        return np.stack([self.data[self.index_mapping[i], *rest] for i in first])

            case _:
                raise TypeError(f"Unsupported index type: {type(idx)}")


class ZarrWithMissingDatesFix(ZarrWithMissingDates):
    """A zarr dataset with missing dates. Fix missing entries."""

    def __init__(self, store: zarr.Group, path: str) -> None:

        # First fix the dates

        stored_dates = store["dates"][:]

        start = stored_dates[0]
        end = stored_dates[-1]
        frequency = frequency_to_timedelta(store.attrs["frequency"])

        missing_dates = store.attrs.get("missing_dates", [])
        missing_dates = {np.datetime64(x, "s") for x in missing_dates}

        actual_dates = []
        date = start
        i = 0
        index_mapping = {}
        while date <= end:
            npdate = np.datetime64(date, "s")
            if npdate not in missing_dates:
                index_mapping[i] = len(index_mapping)
            i += 1

            actual_dates.append(npdate)
            date += frequency

        self._actual_dates = np.array(actual_dates)

        super().__init__(store, path)

        self.data = ReIndex(store["data"], self.shape, index_mapping)

    def mutate(self):
        return self

    @property
    def dates(self):
        return self._actual_dates

    @property
    def label(self) -> str:
        """Return the label of the dataset."""
        return "zarr?"

    @property
    def shape(self):
        s = super().shape
        return (len(self._actual_dates), *s[1:])

    def __len__(self):
        return len(self._actual_dates)


def open_gridded_zarr(group: zarr.Group, path: str = None, options: Options = None) -> Dataset:
    """Open a gridded Zarr store and auto-join a nested ``static/`` subgroup if present."""
    dynamic_ds = GriddedZarr(group, path, options=options).mutate()

    try:
        static_group = group["static"]
    except KeyError:
        return dynamic_ds

    if not isinstance(static_group, zarr.Group):
        return dynamic_ds

    from anemoi.datasets.usage.gridded.select import Select
    from anemoi.datasets.usage.gridded.static import StaticBroadcast, StaticJoin

    static_path = f"{path}/static" if path is not None else "<zarr>/static"
    static_raw = GriddedZarr(static_group, path=static_path, options=options)
    static_ds = StaticBroadcast(static_raw, reference_ds=dynamic_ds)

    joined = StaticJoin([dynamic_ds, static_ds], options=options or Options())

    original_order = group.attrs.get("all_variables")
    if original_order is not None and list(original_order) != list(joined.variables):
        indices = joined._reorder_to_columns(list(original_order))
        return Select(joined, indices, {"reorder": list(original_order)}).mutate()

    return joined
