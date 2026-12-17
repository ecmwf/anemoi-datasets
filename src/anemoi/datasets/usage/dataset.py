# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import datetime
import json
import logging
import pprint
import warnings
from abc import ABC, abstractmethod
from functools import cached_property

try:
    from types import EllipsisType
except ImportError:
    # Python 3.9
    EllipsisType = type(Ellipsis)
from collections.abc import Sequence, Sized
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from anemoi.utils.dates import frequency_to_seconds, frequency_to_string, frequency_to_timedelta
from numpy.typing import NDArray

from anemoi.datasets.usage.debug import Node, Source

if TYPE_CHECKING:
    import matplotlib

LOG = logging.getLogger(__name__)


Shape = tuple[int, ...]
TupleIndex = tuple[Union[int, slice, EllipsisType], ...]
FullIndex = Union[int, slice, TupleIndex]


def _tidy(v: Any) -> Any:
    """Tidy up the input value.

    Parameters
    ----------
    v : Any
        The input value to tidy up.

    Returns
    -------
    Any
        The tidied value.
    """
    if isinstance(v, (list, tuple, set)):
        return [_tidy(i) for i in v]
    if isinstance(v, dict):
        return {k: _tidy(v) for k, v in v.items()}
    if isinstance(v, datetime.datetime):
        return v.isoformat()
    if isinstance(v, datetime.date):
        return v.isoformat()
    if isinstance(v, datetime.timedelta):
        return frequency_to_string(v)

    if isinstance(v, Dataset):
        # That can happen in the `arguments`
        # if a dataset is passed as an argument
        return repr(v)

    if isinstance(v, slice):
        return (v.start, v.stop, v.step)

    if isinstance(v, np.integer):
        return int(v)

    return v


class Dataset(ABC, Sized):
    arguments: dict[str, Any] = {}
    _name: str | None = None

    def mutate(self) -> "Dataset":
        """Give an opportunity to a subclass to return a new Dataset object of a different class, if needed.

        Returns
        -------
        Dataset
            The mutated dataset.
        """
        return self

    def swap_with_parent(self, parent: "Dataset") -> "Dataset":
        """Swap the current dataset with its parent dataset.

        Parameters
        ----------
        parent : Dataset
            The parent dataset.

        Returns
        -------
        Dataset
            The parent dataset.
        """
        return parent

    @cached_property
    def _len(self) -> int:
        """Cache and return the length of the dataset."""
        return len(self)

    def _subset(self, **kwargs: Any) -> "Dataset":
        """Create a subset of the dataset based on the provided keyword arguments.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments for creating the subset.

        Returns
        -------
        Dataset
            The subset of the dataset.
        """
        if not kwargs:
            return self.mutate()

        name = kwargs.pop("name", None)
        result = self.__subset(**kwargs)
        result._name = name

        return result

    @property
    def name(self) -> str | None:
        """Return the name of the dataset."""
        return self._name

    def __subset(self, **kwargs: Any) -> "Dataset":
        """Internal method to create a subset of the dataset based on the provided keyword arguments.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments for creating the subset.

        Returns
        -------
        Dataset
            The subset of the dataset.
        """
        if not kwargs:
            return self.mutate()

        ############
        # When adding a new option here, please also update `test_classes`
        ############

        # Must be before fill_missing_dates
        if "extend_start" in kwargs or "extend_end" in kwargs:
            Extend = self.usage_factory_load("Extend")

            extend_start = kwargs.pop("extend_start", None)
            extend_end = kwargs.pop("extend_end", None)
            return Extend(self, extend_start=extend_start, extend_end=extend_end)._subset(**kwargs).mutate()

        # Must be before the rest
        if "fill_missing_dates" in kwargs:
            fill_missing_dates_factory = self.usage_factory_load("fill_missing_dates_factory")

            fill_missing_dates = kwargs.pop("fill_missing_dates")
            ds = fill_missing_dates_factory(self, fill_missing_dates, kwargs)
            return ds._subset(**kwargs).mutate()

        if "start" in kwargs or "end" in kwargs:
            start = kwargs.pop("start", None)
            end = kwargs.pop("end", None)

            Subset = self.usage_factory_load("Subset")

            return (
                Subset(self, self._dates_to_indices(start, end), dict(start=start, end=end))._subset(**kwargs).mutate()
            )

        if "reaccumulate" in kwargs:
            Reaccumulate = self.usage_factory_load("Reaccumulate")

            if "interpolate_frequency" in kwargs:
                raise ValueError("Cannot use both `reaccumulate` and `interpolate_frequency`")
            if "frequency" not in kwargs:
                raise ValueError("`reaccumulate` requires `frequency` to also be specified")

            variables = kwargs.pop("reaccumulate")
            frequency = kwargs.pop("frequency")
            step = self._frequency_to_step(frequency)

            return Reaccumulate.from_step(self, step, variables)._subset(**kwargs).mutate()

        if "rolling_accumulate" in kwargs:
            Reaccumulate = self.usage_factory_load("Reaccumulate")

            if "window" not in kwargs:
                raise ValueError("`rolling_accumulate` requires `window` to also be specified")

            variables = kwargs.pop("rolling_accumulate")
            window = kwargs.pop("window")

            return Reaccumulate.from_window(self, window, variables)._subset(**kwargs).mutate()

        if "frequency" in kwargs:
            Subset = self.usage_factory_load("Subset")

            if "interpolate_frequency" in kwargs:
                raise ValueError("Cannot use both `frequency` and `interpolate_frequency`")

            frequency = kwargs.pop("frequency")
            return (
                Subset(self, self._frequency_to_indices(frequency), dict(frequency=frequency))
                ._subset(**kwargs)
                .mutate()
            )

        if "select" in kwargs:
            Select = self.usage_factory_load("Select")

            select = kwargs.pop("select")
            return Select(self, self._select_to_columns(select), {"select": select})._subset(**kwargs).mutate()

        if "drop" in kwargs:
            Select = self.usage_factory_load("Select")

            drop = kwargs.pop("drop")
            return Select(self, self._drop_to_columns(drop), {"drop": drop})._subset(**kwargs).mutate()

        if "reorder" in kwargs:
            Select = self.usage_factory_load("Select")

            reorder = kwargs.pop("reorder")
            return Select(self, self._reorder_to_columns(reorder), {"reorder": reorder})._subset(**kwargs).mutate()

        if "rename" in kwargs:
            Rename = self.usage_factory_load("Rename")

            rename = kwargs.pop("rename")
            return Rename(self, rename)._subset(**kwargs).mutate()

        if "rescale" in kwargs:
            Rescale = self.usage_factory_load("Rescale")

            rescale = kwargs.pop("rescale")
            return Rescale(self, rescale)._subset(**kwargs).mutate()

        if "statistics" in kwargs or "statistics_tendencies" in kwargs:
            Statistics = self.usage_factory_load("Statistics")

            statistics = kwargs.pop("statistics", None)
            statistics_tendencies = kwargs.pop("statistics_tendencies", None)

            return Statistics(self, statistics, statistic_tendencies=statistics_tendencies)._subset(**kwargs).mutate()

        if "mask" in kwargs:
            Masking = self.usage_factory_load("Masking")

            mask_file = kwargs.pop("mask")
            return Masking(self, mask_file)._subset(**kwargs).mutate()

        # Note: trim_edge should go before thinning
        if kwargs.get("trim_edge") is not None:
            TrimEdge = self.usage_factory_load("TrimEdge")

            edge = kwargs.pop("trim_edge")
            return TrimEdge(self, edge)._subset(**kwargs).mutate()

        if kwargs.get("thinning") is not None:
            Thinning = self.usage_factory_load("Thinning")

            thinning = kwargs.pop("thinning")
            method = kwargs.pop("method", "every-nth")
            return Thinning(self, thinning, method)._subset(**kwargs).mutate()

        if kwargs.get("area") is not None:
            Cropping = self.usage_factory_load("Cropping")

            bbox = kwargs.pop("area")
            return Cropping(self, bbox)._subset(**kwargs).mutate()

        if "number" in kwargs or "numbers" in kwargs or "member" in kwargs or "members" in kwargs:
            Number = self.usage_factory_load("Number")

            members = {}
            for key in ["number", "numbers", "member", "members"]:
                if key in kwargs:
                    members[key] = kwargs.pop(key)

            return Number(self, **members)._subset(**kwargs).mutate()

        if "set_missing_dates" in kwargs:
            MissingDates = self.usage_factory_load("MissingDates")

            set_missing_dates = kwargs.pop("set_missing_dates")
            return MissingDates(self, set_missing_dates)._subset(**kwargs).mutate()

        # Trajectory-specific: force base dates to be missing
        if "set_missing_base_dates" in kwargs:
            MissingBaseDates = self.usage_factory_load("MissingBaseDates")

            set_missing_base_dates = kwargs.pop("set_missing_base_dates")
            return MissingBaseDates(self, set_missing_base_dates)._subset(**kwargs).mutate()

        if "skip_missing_dates" in kwargs:
            SkipMissingDates = self.usage_factory_load("SkipMissingDates")

            if "expected_access" not in kwargs:
                raise ValueError("`expected_access` is required with `skip_missing_dates`")

            skip_missing_dates = kwargs.pop("skip_missing_dates")
            expected_access = kwargs.pop("expected_access")

            if skip_missing_dates:
                return SkipMissingDates(self, expected_access)._subset(**kwargs).mutate()

        if "interpolate_frequency" in kwargs:
            InterpolateFrequency = self.usage_factory_load("InterpolateFrequency")

            interpolate_frequency = kwargs.pop("interpolate_frequency")
            return InterpolateFrequency(self, interpolate_frequency)._subset(**kwargs).mutate()

        if "interpolate_variables" in kwargs:
            InterpolateNearest = self.usage_factory_load("InterpolateNearest")

            interpolate_variables = kwargs.pop("interpolate_variables")
            max_distance = kwargs.pop("max_distance", None)
            return InterpolateNearest(self, interpolate_variables, max_distance=max_distance)._subset(**kwargs).mutate()

        if "rolling_average" in kwargs:
            RollingAverage = self.usage_factory_load("RollingAverage")

            rolling_average = kwargs.pop("rolling_average")
            return RollingAverage(self, rolling_average)._subset(**kwargs).mutate()

        # Keep last
        if "shuffle" in kwargs:
            Subset = self.usage_factory_load("Subset")

            shuffle = kwargs.pop("shuffle")

            if shuffle:
                return Subset(self, self._shuffle_indices(), dict(shuffle=True))._subset(**kwargs).mutate()

        if tensors := kwargs.pop("tensors", None):
            Tensors = self.usage_factory_load("Tensors")

            return Tensors(self, tensors)._subset(**kwargs).mutate()

        if "step" in kwargs:
            SingleStepView = self.usage_factory_load("SingleStepView")

            step = kwargs.pop("step")
            kwargs.pop("steps", None)
            return SingleStepView(self, self._step_to_index(step))._subset(**kwargs).mutate()

        if "steps" in kwargs:
            StepSubset = self.usage_factory_load("StepSubset")

            steps = kwargs.pop("steps")
            return StepSubset(self, self._steps_to_indices(steps))._subset(**kwargs).mutate()

        # Trajectory-specific: step range selection
        if "step_start" in kwargs or "step_end" in kwargs or "step_frequency" in kwargs:
            StepSubset = self.usage_factory_load("StepSubset")

            step_start = kwargs.pop("step_start", None)
            step_end = kwargs.pop("step_end", None)
            step_frequency = kwargs.pop("step_frequency", None)
            indices = self._step_range_to_indices(step_start, step_end, step_frequency)
            return StepSubset(self, indices)._subset(**kwargs).mutate()

        # Trajectory-specific: explicit base-date filtering (no envelope logic)
        if "base_start" in kwargs or "base_end" in kwargs:
            Subset = self.usage_factory_load("Subset")

            base_start = kwargs.pop("base_start", None)
            base_end = kwargs.pop("base_end", None)
            indices = self._base_dates_to_indices(base_start, base_end)
            return Subset(self, indices, dict(base_start=base_start, base_end=base_end))._subset(**kwargs).mutate()

        if "base_frequency" in kwargs:
            Subset = self.usage_factory_load("Subset")

            base_frequency = kwargs.pop("base_frequency")
            indices = self._base_frequency_to_indices(base_frequency)
            return Subset(self, indices, dict(base_frequency=base_frequency))._subset(**kwargs).mutate()

        raise NotImplementedError("Unsupported arguments: " + ", ".join(kwargs))

    def _frequency_to_step(self, frequency: str) -> int:
        """Convert a frequency string to a step, i.e. the number of dataset
        timesteps per requested timestep.

        Parameters
        ----------
        frequency : str
            The frequency string.

        Returns
        -------
        int
            The step.
        """
        requested_frequency = frequency_to_seconds(frequency)
        dataset_frequency = frequency_to_seconds(self.frequency)

        if requested_frequency % dataset_frequency != 0:
            raise ValueError(
                f"Requested frequency {frequency} is not a multiple of the dataset frequency {self.frequency}. Did you mean to use `interpolate_frequency`?"
            )

        return requested_frequency // dataset_frequency

    def _frequency_to_indices(self, frequency: str) -> list[int]:
        """Convert a frequency string to a list of indices.

        Parameters
        ----------
        frequency : str
            The frequency string.

        Returns
        -------
        list of int
            The list of indices.
        """
        # Question: where do we start? first date, or first date that is a multiple of the frequency?
        step = self._frequency_to_step(frequency)

        return range(0, len(self), step)

    def _shuffle_indices(self) -> NDArray[Any]:
        """Return a shuffled array of indices.

        Returns
        -------
        numpy.ndarray
            The shuffled array of indices.
        """
        return np.random.permutation(len(self))

    def _dates_to_indices(
        self,
        start: None | str | datetime.datetime,
        end: None | str | datetime.datetime,
    ) -> list[int]:
        """Convert date range to a list of indices.

        Parameters
        ----------
        start : None, str, or datetime.datetime
            The start date.
        end : None, str, or datetime.datetime
            The end date.

        Returns
        -------
        list of int
            The list of indices.
        """
        from anemoi.datasets.usage.misc import as_first_date, as_last_date

        # TODO: optimize

        start = self.dates[0] if start is None else as_first_date(start, self.dates)
        end = self.dates[-1] if end is None else as_last_date(end, self.dates)

        return [i for i, date in enumerate(self.dates) if start <= date <= end]

    def _step_to_index(self, step: int | str) -> int:
        """Convert a step value (in hours) to a step-axis index.

        Parameters
        ----------
        step : int or str
            The forecast step in hours.

        Returns
        -------
        int
            Index into the step axis.
        """
        target = datetime.timedelta(hours=int(step))
        steps = self.steps
        for i, s in enumerate(steps):
            if s.astype("timedelta64[s]").astype(datetime.timedelta) == target:
                return i
        raise ValueError(f"step={step}h not found in dataset steps: {steps}")

    def _steps_to_indices(self, steps: int | str | list) -> list[int]:
        """Convert a collection of step values (in hours) to step-axis indices.

        Parameters
        ----------
        steps : int, str, or list
            Step values in hours.  A single value is treated as a 1-element list.

        Returns
        -------
        list of int
            Indices into the step axis.
        """
        if not isinstance(steps, (list, tuple)):
            steps = [steps]
        return [self._step_to_index(s) for s in steps]

    def _step_range_to_indices(
        self,
        step_start: int | str | None,
        step_end: int | str | None,
        step_frequency: int | str | None,
    ) -> list[int]:
        """Convert step_start/step_end/step_frequency to step-axis indices."""
        steps = self.steps
        td = [s.astype("timedelta64[s]").astype(datetime.timedelta) for s in steps]

        lo = datetime.timedelta(hours=int(step_start)) if step_start is not None else td[0]
        hi = datetime.timedelta(hours=int(step_end)) if step_end is not None else td[-1]
        freq = datetime.timedelta(hours=int(step_frequency)) if step_frequency is not None else None

        indices = [i for i, s in enumerate(td) if lo <= s <= hi]

        if freq is not None and len(indices) > 1:
            # Subsample: keep every freq-th step starting from the first
            base = td[indices[0]]
            indices = [i for i in indices if (td[i] - base) % freq == datetime.timedelta(0)]

        if not indices:
            raise ValueError(f"No steps found in range [{lo}, {hi}] with frequency {freq}. Available steps: {td}")
        return indices

    def _base_dates_to_indices(
        self,
        base_start: None | str | datetime.datetime,
        base_end: None | str | datetime.datetime,
    ) -> list[int]:
        """Convert base_start/base_end to base-date indices (direct, no envelope logic)."""
        from anemoi.datasets.usage.misc import as_first_date, as_last_date

        base_dates = self.base_dates

        lo = base_dates[0] if base_start is None else as_first_date(base_start, base_dates)
        hi = base_dates[-1] if base_end is None else as_last_date(base_end, base_dates)

        return [i for i, d in enumerate(base_dates) if lo <= d <= hi]

    def _base_frequency_to_indices(self, frequency: str) -> list[int]:
        """Convert a base_frequency string to base-date indices."""
        from anemoi.utils.dates import frequency_to_seconds

        requested = frequency_to_seconds(frequency)
        dataset = frequency_to_seconds(self.base_frequency)

        if requested % dataset != 0:
            raise ValueError(
                f"Requested base_frequency {frequency} is not a multiple of the dataset base_frequency {self.base_frequency}."
            )
        step = requested // dataset
        return list(range(0, len(self), step))

    def _select_to_columns(self, vars: str | list[str] | tuple[str] | set) -> list[int]:
        """Convert variable names to a list of column indices.

        Parameters
        ----------
        vars : str, list of str, tuple of str, or set
            The variable names.

        Returns
        -------
        list of int
            The list of column indices.
        """
        if isinstance(vars, set):
            # We keep the order of the variables as they are in the zarr file
            nvars = [v for v in self.name_to_index if v in vars]
            assert len(nvars) == len(vars)
            return self._select_to_columns(nvars)

        if not isinstance(vars, (list, tuple)):
            vars = [vars]

        for v in vars:
            if v not in self.name_to_index:
                raise ValueError(f"select: unknown variable: {v}, available: {list(self.name_to_index)}")
        return [self.name_to_index[v] for v in vars]

    def _drop_to_columns(self, vars: str | Sequence[str]) -> list[int]:
        """Convert variable names to a list of column indices to drop.

        Parameters
        ----------
        vars : str, list of str, tuple of str, or set
            The variable names.

        Returns
        -------
        list of int
            The list of column indices to drop.
        """
        if not isinstance(vars, (list, tuple, set)):
            vars = [vars]

        if not set(vars) <= set(self.name_to_index):
            raise ValueError(f"drop: unknown variables: {set(vars) - set(self.name_to_index)}")

        return sorted([v for k, v in self.name_to_index.items() if k not in vars])

    def _reorder_to_columns(self, vars: str | list[str] | tuple[str] | dict[str, int]) -> list[int]:
        """Convert variable names to a list of reordered column indices.

        Parameters
        ----------
        vars : str, list of str, tuple of str, or dict of str to int
            The variable names.

        Returns
        -------
        list of int
            The list of reordered column indices.
        """
        if isinstance(vars, str) and vars == "sort":
            # Sorting the variables alphabetically.
            # This is cruical for pre-training then transfer learning in combination with
            # cutout and adjust = 'all'

            indices = [self.name_to_index[k] for k, v in sorted(self.name_to_index.items(), key=lambda x: x[0])]
            assert set(indices) == set(range(len(self.name_to_index)))
            return indices

        if isinstance(vars, (list, tuple)):
            vars = {k: i for i, k in enumerate(vars)}

        indices = [self.name_to_index[k] for k, v in sorted(vars.items(), key=lambda x: x[1])]

        # Make sure we don't forget any variables
        assert set(indices) == set(range(len(self.name_to_index)))

        return indices

    def dates_interval_to_indices(
        self, start: None | str | datetime.datetime, end: None | str | datetime.datetime
    ) -> list[int]:
        """Convert date interval to a list of indices.

        Parameters
        ----------
        start : None, str, or datetime.datetime
            The start date.
        end : None, str, or datetime.datetime
            The end date.

        Returns
        -------
        list of int
            The list of indices.
        """
        return self._dates_to_indices(start, end)

    def provenance(self) -> dict[str, Any]:
        """Return the provenance information of the dataset.

        Returns
        -------
        dict
            The provenance information.
        """
        return {}

    def sub_shape(self, drop_axis: int) -> TupleIndex:
        """Return the shape of the dataset with one axis dropped.

        Parameters
        ----------
        drop_axis : int
            The axis to drop.

        Returns
        -------
        tuple
            The shape with one axis dropped.
        """
        shape = list(self.shape)
        shape.pop(drop_axis)
        return tuple(shape)

    @property
    def typed_variables(self) -> dict[str, Any]:
        """Return the variables with their types."""
        from anemoi.transform.variables import Variable

        constants = self.constant_fields

        result = {}
        for k, v in self.variables_metadata.items():
            # TODO: Once all datasets are updated, we can remove this
            v = v.copy()
            if k in constants:
                v["constant_in_time"] = True

            if "is_constant_in_time" in v:
                del v["is_constant_in_time"]

            result[k] = Variable.from_dict(k, v)

        return result

    def _input_sources(self) -> list[Any]:
        """Return the input sources of the dataset.

        Returns
        -------
        list
            The input sources.
        """
        sources = []
        self.collect_input_sources(sources)
        return sources

    def metadata(self) -> dict[str, Any]:
        """Return the metadata of the dataset.

        Returns
        -------
        dict
            The metadata.
        """
        import anemoi

        _, source_to_arrays = self._supporting_arrays_and_sources()

        sources = []
        for i, source in enumerate(self._input_sources()):
            source_metadata = source.dataset_metadata().copy()
            source_metadata["supporting_arrays"] = source_to_arrays[id(source)]
            sources.append(source_metadata)

        md = dict(
            version=anemoi.datasets.__version__,
            arguments=self.arguments,
            **self.dataset_metadata(),
            sources=sources,
            supporting_arrays=source_to_arrays[id(self)],
        )

        try:
            return json.loads(json.dumps(_tidy(md)))
        except Exception:
            LOG.exception("Failed to serialize metadata")
            pprint.pprint(md)

            raise

    @property
    def start_date(self) -> np.datetime64:
        """Return the start date of the dataset."""
        return self.dates[0]

    @property
    def end_date(self) -> np.datetime64:
        """Return the end date of the dataset."""
        return self.dates[-1]

    def dataset_metadata(self) -> dict[str, Any]:
        """Return the metadata of the dataset.

        Returns
        -------
        dict
            The metadata.
        """
        return dict(
            specific=self.metadata_specific(),
            frequency=self.frequency,
            variables=self.variables,
            variables_metadata=self.variables_metadata,
            shape=self.shape,
            dtype=str(self.dtype),
            start_date=self.start_date.astype(str),
            end_date=self.end_date.astype(str),
            name=self.name,
        )

    def _supporting_arrays(self, *path: str) -> dict[str, NDArray[Any]]:
        """Return the supporting arrays of the dataset.

        Parameters
        ----------
        *path : str
            The path components.

        Returns
        -------
        dict
            The supporting arrays.
        """

        def _path(path, name: str) -> str:
            return "/".join(str(_) for _ in [*path, name])

        result = {
            _path(path, "latitudes"): self.latitudes,
            _path(path, "longitudes"): self.longitudes,
        }
        collected = []

        self.collect_supporting_arrays(collected, *path)

        for path, name, array in collected:
            assert isinstance(path, tuple) and isinstance(name, str)
            assert isinstance(array, np.ndarray)

            name = _path(path, name)

            if name in result:
                raise ValueError(f"Duplicate key {name}")

            result[name] = array

        return result

    def supporting_arrays(self) -> dict[str, NDArray[Any]]:
        """Return the supporting arrays to be saved in the checkpoints.

        Returns
        -------
        dict
            The supporting arrays.
        """
        arrays, _ = self._supporting_arrays_and_sources()
        return arrays

    def _supporting_arrays_and_sources(self) -> tuple[dict[str, NDArray], dict[int, list[str]]]:
        """Return the supporting arrays and their sources.

        Returns
        -------
        tuple
            The supporting arrays and their sources.
        """
        source_to_arrays = {}

        # Top levels arrays
        result = self._supporting_arrays()
        source_to_arrays[id(self)] = sorted(result.keys())

        # Arrays from the input sources
        for i, source in enumerate(self._input_sources()):
            name = source.name if source.name is not None else f"source{i}"
            src_arrays = source._supporting_arrays(name)
            source_to_arrays[id(source)] = sorted(src_arrays.keys())

            for k in src_arrays:
                assert k not in result

            result.update(src_arrays)

        return result, source_to_arrays

    def collect_supporting_arrays(self, collected: list[tuple[tuple[str, ...], str, NDArray[Any]]], *path: str) -> None:
        """Collect supporting arrays.

        Parameters
        ----------
        collected : list of tuple
            The collected supporting arrays.
        *path : str
            The path components.
        """
        # Override this method to add more arrays
        pass

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        """Return specific metadata of the dataset.

        Parameters
        ----------
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        dict
            The specific metadata.
        """
        action = self.__class__.__name__.lower()
        # assert isinstance(self.frequency, datetime.timedelta), (self.frequency, self, action)
        return dict(
            action=action,
            variables=self.variables,
            shape=self.shape,
            frequency=(
                frequency_to_string(frequency_to_timedelta(self.frequency)) if self.frequency is not None else None
            ),
            start_date=self.start_date.astype(str),
            end_date=self.end_date.astype(str),
            **kwargs,
        )

    def __repr__(self) -> str:
        """Return the string representation of the dataset.

        Returns
        -------
        str
            The string representation.
        """
        return self.__class__.__name__ + "()"

    @property
    def grids(self) -> TupleIndex:
        """Return the grid shape of the dataset."""
        return (self.shape[-1],)

    def empty_item(self) -> NDArray[Any]:
        return np.zeros((*self.shape[1:-1], 0), dtype=self.dtype)

    def _read_into(self, index: TupleIndex, out: NDArray[Any]) -> None:
        """Write ``self[index]`` into ``out``. Subclasses can override it to skip the intermediate array."""
        data = self[index]
        if data.shape != out.shape:
            raise ValueError(f"{self}: shape of {index} is {data.shape}, expected {out.shape}")
        out[...] = data

    def _check(self) -> None:
        """Check for overridden private methods in the dataset."""
        common = Dataset.__dict__.keys() & self.__class__.__dict__.keys()
        overriden = [m for m in common if Dataset.__dict__[m] is not self.__class__.__dict__[m]]

        # Methods intentionally exposed as subclass hooks.
        allowed_overrides = {"_abc_impl", "_dates_to_indices", "_frequency_to_indices", "_read_into"}

        for n in overriden:
            if n.startswith("_") and not n.startswith("__") and n not in allowed_overrides:
                warnings.warn(f"Private method {n} is overriden in {self.__class__.__name__}")

    def _repr_html_(self) -> str:
        """Return the HTML representation of the dataset.

        Returns
        -------
        str
            The HTML representation.
        """
        return self.tree().html()

    @property
    def label(self) -> str:
        """Return the label of the dataset."""
        return self.__class__.__name__.lower()

    def computed_constant_fields(self) -> list[str]:
        """Return the computed constant fields of the dataset.

        Returns
        -------
        list of str
            The computed constant fields.
        """
        try:
            # If the tendencies are computed, we can use them
            return sorted(self._compute_constant_fields_from_statistics())
        except KeyError:
            # This can happen if the tendencies are not computed
            pass

        return sorted(self._compute_constant_fields_from_a_few_samples())

    def _compute_constant_fields_from_a_few_samples(self) -> list[str]:
        """Compute constant fields from a few samples.

        Returns
        -------
        list of str
            The computed constant fields.
        """
        import numpy as np

        # Otherwise, we need to compute them
        indices = set(range(len(self)))
        indices -= self.missing

        sample_count = min(4, len(indices))
        count = len(indices)

        p = slice(0, count, count // max(1, sample_count - 1))
        samples = list(range(*p.indices(count)))

        samples.append(count - 1)  # Add last
        samples = sorted(set(samples))
        indices = list(indices)
        samples = [indices[i] for i in samples]

        assert set(samples) <= set(indices)  # Make sure we have the samples

        first = None
        constants = [True] * len(self.variables)

        first = self[samples.pop(0)]

        for sample in samples:
            row = self[sample]
            for i, (a, b) in enumerate(zip(row, first)):
                if np.any(a != b):
                    constants[i] = False

        return [v for i, v in enumerate(self.variables) if constants[i]]

    def _compute_constant_fields_from_statistics(self) -> list[str]:
        """Compute constant fields from statistics.

        Returns
        -------
        list of str
            The computed constant fields.
        """
        result = []

        t = self.statistics_tendencies()

        for i, v in enumerate(self.variables):
            if t["mean"][i] == 0 and t["stdev"][i] == 0:
                result.append(v)

        return result

    def plot(
        self,
        date: int | datetime.datetime | np.datetime64 | str,
        variable: int | str,
        member: int = 0,
        **kwargs: Any,
    ) -> "matplotlib.pyplot.Axes":
        """For debugging purposes, plot a field.

        Parameters
        ----------
        date : int or datetime.datetime or numpy.datetime64 or str
            The date to plot.
        variable : int or str
            The variable to plot.
        member : int, optional
            The ensemble member to plot.
        **kwargs : Any
            Additional arguments to pass to matplotlib.pyplot.tricontourf.

        Returns
        -------
        matplotlib.pyplot.Axes
            The plot axes.
        """
        from anemoi.utils.devtools import plot_values

        values = self[self.to_index(date, variable, member)]

        return plot_values(values, self.latitudes, self.longitudes, **kwargs)

    def to_index(
        self,
        date: int | datetime.datetime | np.datetime64 | str,
        variable: int | str,
        member: int = 0,
    ) -> tuple[int, int, int]:
        """Convert date, variable, and member to indices.

        Parameters
        ----------
        date : int or datetime.datetime or numpy.datetime64 or str
            The date.
        variable : int or str
            The variable.
        member : int, optional
            The ensemble member.

        Returns
        -------
        tuple of int
            The indices.
        """
        from earthkit.data.utils.dates import to_datetime

        if not isinstance(date, int):
            date = np.datetime64(to_datetime(date)).astype(self.dates[0].dtype)
            index = np.where(self.dates == date)[0]
            if len(index) == 0:
                raise ValueError(
                    f"Date {date} not found in the dataset {self.dates[0]} to {self.dates[-1]} by {self.frequency}"
                )
            date_index = index[0]
        else:
            date_index = date

        date_index = int(date_index)  # because np.int64 is not instance of int

        if isinstance(variable, int):
            variable_index = variable
        else:
            if variable not in self.variables:
                raise ValueError(f"Unknown variable {variable} (available: {self.variables})")

            variable_index = self.name_to_index[variable]

        return (date_index, variable_index, member)

    @abstractmethod
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        """Get the item at the specified index.

        Parameters
        ----------
        n : FullIndex
            Index to retrieve.

        Returns
        -------
        NDArray[Any]
            Retrieved item.
        """

    @abstractmethod
    def __len__(self) -> int:
        """Return the length of the dataset.

        Returns
        -------
        int
            The length of the dataset.
        """

    @property
    @abstractmethod
    def variables(self) -> list[str]:
        """Return the list of variables in the dataset."""
        pass

    @property
    @abstractmethod
    def frequency(self) -> datetime.timedelta:
        """Return the frequency of the dataset."""
        pass

    @property
    @abstractmethod
    def dates(self) -> NDArray[np.datetime64]:
        """Return the dates in the dataset."""
        pass

    @property
    @abstractmethod
    def resolution(self) -> str:
        """Return the resolution of the dataset."""
        pass

    @property
    @abstractmethod
    def name_to_index(self) -> dict[str, int]:
        """Return the mapping of variable names to indices."""
        pass

    @property
    @abstractmethod
    def shape(self) -> Shape:
        """Return the shape of the dataset."""
        pass

    @property
    @abstractmethod
    def field_shape(self) -> Shape:
        """Return the shape of the fields in the dataset."""
        pass

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """Return the data type of the dataset."""
        pass

    @property
    @abstractmethod
    def latitudes(self) -> NDArray[Any]:
        """Return the latitudes in the dataset."""
        pass

    @property
    @abstractmethod
    def longitudes(self) -> NDArray[Any]:
        """Return the longitudes in the dataset."""
        pass

    @property
    @abstractmethod
    def variables_metadata(self) -> dict[str, Any]:
        """Return the metadata of the variables in the dataset."""
        pass

    def origins(self) -> dict:
        """Return the origin of each variable, including usage-time operations.

        Returns
        -------
        dict
            ``{variable: [origin, ...]}`` — the origin recorded when the
            dataset was created, extended with the usage-time operations
            of this view (see :meth:`components`).
        """
        return dict(self.components().compressed_origins())

    def variables_origins(self) -> dict:
        """Return a compressed, indexed representation of the variable origins.

        Returns
        -------
        dict
            ``{"datasets": [...], "origins": [...], "variables":
            {variable: [origin_index, dataset_index]}, "version": "1"}``
            (see ``ProjectionBase.variables_origins``).
        """
        return self.components().variables_origins()

    def components(self) -> Any:
        """Resolve this view onto the underlying zarr store(s).

        Builds a full-shape :class:`Projection` (one ``slice(0, n, 1)``
        per dimension of *this* view) and pushes it down the chain of
        usage-time wrappers with :meth:`project`. Every wrapper
        re-expresses the projection in its forward dataset's coordinates
        and recurses, so the result is one ``ProjectionStore`` per store
        region this view actually reads (a ``ProjectionList`` when there
        are several — e.g. behind a ``join``), each carrying the
        usage-time transformations traversed on the way down.

        The ``Projection`` class is layout-specific and resolved through
        :meth:`usage_factory_load`. Only the gridded layout provides one.

        Returns
        -------
        ProjectionBase
            The resolved projection(s) — see
            ``anemoi.datasets.usage.gridded.projection``.

        Raises
        ------
        NotImplementedError
            If the dataset's layout does not support origin tracking
            (e.g. tabular or trajectories datasets).
        """
        try:
            Projection = self.usage_factory_load("Projection")
        except ValueError:
            raise NotImplementedError(
                f"Origin tracking (origins(), variables_origins(), components()) is only supported for"
                f" gridded datasets, not for `{self.__class__.__name__}`"
            ) from None

        slices = tuple(slice(0, i, 1) for i in self.shape)
        return self.project(Projection(slices))

    # @abstractmethod
    def project(self, projection) -> Any:
        """Push a projection down to the underlying store(s).

        Each dataset class re-expresses ``projection`` in the coordinates
        of the dataset(s) it forwards to, and recurses; the zarr stores
        terminate the descent (see :meth:`components` for the overall
        flow). Subclasses that support origin tracking must override
        this.

        Parameters
        ----------
        projection : ProjectionBase
            The projection, in this dataset's coordinates.

        Returns
        -------
        ProjectionBase
            The projection(s) resolved onto the underlying store(s).
        """
        raise NotImplementedError(f"project() is not implemented for `{self.__class__.__name__}`")

    @abstractmethod
    @cached_property
    def missing(self) -> set[int]:
        """Return the set of missing indices in the dataset."""
        pass

    @abstractmethod
    @cached_property
    def constant_fields(self) -> list[str]:
        """Return the list of constant fields in the dataset."""
        pass

    @abstractmethod
    @cached_property
    def statistics(self) -> dict[str, NDArray[Any]]:
        """Return the statistics of the dataset."""
        pass

    @abstractmethod
    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        """Return the tendencies of the statistics in the dataset.

        Parameters
        ----------
        delta : datetime.timedelta, optional
            The time delta for computing tendencies.

        Returns
        -------
        dict
            The tendencies.
        """
        pass

    @abstractmethod
    def source(self, index: int) -> Source:
        """Return the source of the dataset at the specified index.

        Parameters
        ----------
        index : int
            The index.

        Returns
        -------
        Source
            The source.
        """
        pass

    @abstractmethod
    def tree(self) -> Node:
        """Return the tree representation of the dataset.

        Returns
        -------
        Node
            The tree representation.
        """
        pass

    @abstractmethod
    def collect_input_sources(self, sources: list[Any]) -> None:
        """Collect the input sources of the dataset.

        Parameters
        ----------
        sources : list
            The input sources.
        """
        pass

    @abstractmethod
    def get_dataset_names(self, names: set[str]) -> None:
        """Get the names of the datasets.

        Parameters
        ----------
        names : set of str
            The dataset names.
        """
        pass

    @abstractmethod
    def usage_factory_load(self, name: str) -> Any:
        """Load a usage factory by name."""
        pass

    def get_latitudes(self, i):
        return self.get_aux(i)[0]

    def get_longitudes(self, i):
        return self.get_aux(i)[1]

    def get_timedeltas(self, i):
        return self.get_aux(i)[2]

    def get_aux(self, i):
        # need to decide if Fields datasets need to implement this
        raise NotImplementedError(f"get_aux is not implemented for this dataset, {type(self)}")
