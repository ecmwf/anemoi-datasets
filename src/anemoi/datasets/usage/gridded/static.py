# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

import datetime
import logging
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset, FullIndex, Shape
from anemoi.datasets.usage.debug import Node, Source, debug_indexing
from anemoi.datasets.usage.gridded.indexing import _extend_shape
from anemoi.datasets.usage.gridded.join import Join

LOG = logging.getLogger(__name__)


class StaticBroadcast(Dataset):
    """Adapts a 1-date static Zarr dataset to broadcast across a target dates array."""

    def __init__(self, static_ds: Dataset, reference_ds: Dataset) -> None:
        super().__init__()
        self.static_ds = static_ds
        self.reference_ds = reference_ds

        if static_ds.shape[0] != 1:
            raise ValueError(f"Static subgroup must have time dimension 1, got {static_ds.shape[0]}")
        if static_ds.shape[2:] != reference_ds.shape[2:]:
            raise ValueError(
                f"Static ensemble/grid shape {static_ds.shape[2:]} does not match "
                f"dynamic dataset shape {reference_ds.shape[2:]}"
            )

        self._dates = reference_ds.dates
        self._shape: Shape = (len(self._dates),) + static_ds.shape[1:]

    @cached_property
    def _static_array(self) -> NDArray[Any]:
        """Load the ``(n_static, ensemble, grid)`` array into RAM once per worker."""
        return np.asarray(self.static_ds[0])

    def __getstate__(self) -> dict[str, Any]:
        """Avoid pickling the cached array so worker processes load it lazily."""
        state = self.__dict__.copy()
        state.pop("_static_array", None)
        return state

    # --- Core Dataset properties ---

    @property
    def dates(self) -> NDArray[np.datetime64]:
        return self._dates

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def field_shape(self) -> Shape:
        return self.reference_ds.field_shape

    @property
    def dtype(self) -> np.dtype:
        return self.static_ds.dtype

    @property
    def variables(self) -> list[str]:
        return self.static_ds.variables

    @property
    def name_to_index(self) -> dict[str, int]:
        return self.static_ds.name_to_index

    @property
    def variables_metadata(self) -> dict[str, Any]:
        md = self.static_ds.variables_metadata
        result = {}
        for v in self.variables:
            entry = dict(md.get(v, {}))
            entry["constant_in_time"] = True
            result[v] = entry
        return result

    @property
    def latitudes(self) -> NDArray[Any]:
        return self.reference_ds.latitudes

    @property
    def longitudes(self) -> NDArray[Any]:
        return self.reference_ds.longitudes

    @property
    def frequency(self) -> datetime.timedelta:
        return self.reference_ds.frequency

    @property
    def resolution(self) -> str:
        return self.reference_ds.resolution

    @property
    def layout(self) -> str | None:
        return getattr(self.reference_ds, "layout", "gridded")

    @property
    def missing(self) -> set[int]:
        return self.reference_ds.missing

    @property
    def constant_fields(self) -> list[str]:
        return sorted(self.variables)

    @property
    def statistics(self) -> dict[str, NDArray[Any]]:
        return self.static_ds.statistics

    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        """Constant fields have zero tendency across any lead time."""
        n_vars = len(self.variables)
        zeros = np.zeros(n_vars, dtype=np.float64)
        return {
            "mean": zeros.copy(),
            "stdev": zeros.copy(),
            "minimum": zeros.copy(),
            "maximum": zeros.copy(),
        }

    # --- Indexing ---

    def __len__(self) -> int:
        return self._shape[0]

    @debug_indexing
    def __getitem__(self, index: FullIndex) -> NDArray[Any]:
        if index is Ellipsis:
            return np.broadcast_to(self._static_array[None, ...], self._shape)

        if isinstance(index, tuple):
            if any(x is Ellipsis for x in index):
                index = _extend_shape(index, self._shape)
            time_idx, rest = index[0], index[1:]
        else:
            time_idx, rest = index, ()

        # Slice variables/ensemble/grid first so we only broadcast what was requested
        base = self._static_array[rest] if rest else self._static_array

        n = len(self)

        # 1. Single timestep -> drops the time axis
        if isinstance(time_idx, (int, np.integer)):
            if time_idx < -n or time_idx >= n:
                raise IndexError(f"Index {time_idx} out of bounds for length {n}")
            return base

        base_arr = np.asarray(base)

        # 2. Slice -> determine output time length without materializing indices
        if isinstance(time_idx, slice):
            t_len = len(range(*time_idx.indices(n)))
            return np.broadcast_to(base_arr[None, ...], (t_len,) + base_arr.shape)

        # 3. Sequence / boolean mask / ndarray of time indices
        idx_arr = np.asarray(time_idx)
        if idx_arr.dtype == bool:
            if idx_arr.shape != (n,):
                raise IndexError(f"Boolean mask shape {idx_arr.shape} != ({n},)")
            t_len = int(idx_arr.sum())
            return np.broadcast_to(base_arr[None, ...], (t_len,) + base_arr.shape)

        if idx_arr.size > 0 and (np.any(idx_arr < -n) or np.any(idx_arr >= n)):
            raise IndexError(f"Time index out of bounds for length {n}")

        t_shape = idx_arr.shape
        expanded = base_arr[(None,) * idx_arr.ndim + (...,)]
        return np.broadcast_to(expanded, t_shape + base_arr.shape)

    # --- Introspection, metadata, and provenance ---

    def __repr__(self) -> str:
        return f"StaticBroadcast({self.static_ds!r})"

    def source(self, index: int) -> Source:
        return Source(self, index, self.static_ds.source(index))

    def tree(self) -> Node:
        return Node(self, [self.static_ds.tree()])

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        static_attrs = dict(self.static_ds.store.attrs) if hasattr(self.static_ds, "store") else {}
        return super().metadata_specific(
            static_shape=self.static_ds.shape,
            static_attrs=static_attrs,
            path=getattr(self.static_ds, "path", None),
            **kwargs,
        )

    def collect_input_sources(self, sources: list[Any]) -> None:
        self.static_ds.collect_input_sources(sources)

    def collect_supporting_arrays(self, collected: list[Any], *path: str) -> None:
        pass

    def get_dataset_names(self, names: set[str]) -> None:
        self.reference_ds.get_dataset_names(names)

    def usage_factory_load(self, name: str) -> Any:
        return self.reference_ds.usage_factory_load(name)

    def provenance(self) -> dict[str, Any]:
        return self.static_ds.provenance()

    def end_of_statistics_date(self) -> np.datetime64:
        return self.reference_ds.end_of_statistics_date()

    @property
    def dataset_name(self) -> str:
        return self.reference_ds.dataset_name

    def project(self, projection: Any) -> Any:
        remapped = []
        for p in projection.ensure_list():
            t_slice = p.slices[0]
            has_time = len(range(*t_slice.indices(len(self)))) > 0
            new_t = slice(0, 1, 1) if has_time else slice(0, 0, 1)
            remapped.append(projection.from_slices((new_t,) + p.slices[1:]))
        return self.static_ds.project(projection.list_or_single(remapped))


class StaticJoin(Join):
    """Internal Join combining a dynamic GriddedZarr with its nested StaticBroadcast."""

    def collect_supporting_arrays(self, collected: list[Any], *path: Any) -> None:
        # Dynamic and static subgroups live in the same Zarr store and share coordinates.
        self.datasets[0].collect_supporting_arrays(collected, *path)

    def get_dataset_names(self, names: set[str]) -> None:
        self.datasets[0].get_dataset_names(names)
