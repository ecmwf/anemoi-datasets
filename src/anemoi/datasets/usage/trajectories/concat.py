# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Concatenate trajectory datasets along the base-date axis."""

import datetime
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset
from anemoi.datasets.usage.gridded.concat import Concat
from anemoi.datasets.usage.trajectories.metadata import trajectory_metadata


class TrajectoryConcat(Concat):
    """Concatenate trajectory datasets along the base-date axis.

    Reuses the gridded concatenation data path while preserving
    the two temporal axes of the trajectories layout.
    """

    def __getitem__(self, index):
        # Normalize scalar indices against the complete base-date axis.
        first = index[0] if isinstance(index, tuple) and index else index

        if isinstance(first, (int, np.integer)):
            first = int(first)

            if first < 0:
                first += len(self)

            if not 0 <= first < len(self):
                raise IndexError("Trajectory index out of range")

            if isinstance(index, tuple):
                index = (first,) + index[1:]
            else:
                index = first

        # Handle empty temporal selections without reading any data.
        if isinstance(first, slice):
            if len(range(*first.indices(len(self)))) == 0:
                empty = np.empty(
                    (0,) + self.shape[1:],
                    dtype=self.dtype,
                )

                if isinstance(index, tuple):
                    return empty[(slice(None),) + index[1:]]

                return empty

        return super().__getitem__(index)

    def check_compatibility(self, d1: Dataset, d2: Dataset) -> None:
        """Check compatibility along all non-concatenated axes."""
        self.check_same_sub_shapes(d1, d2, drop_axis=0)

        super().check_compatibility(d1, d2)

        if d1.base_frequency != d2.base_frequency:
            raise ValueError(f"Incompatible base frequencies: {d1.base_frequency} and {d2.base_frequency}")

        if not np.array_equal(d1.steps, d2.steps):
            raise ValueError(f"Incompatible steps: {d1.steps} and {d2.steps}")

    @classmethod
    def check_dataset_compatibility(
        cls,
        datasets: list[Dataset],
        fill_missing_gaps: bool = False,
    ) -> list[Dataset]:
        """Validate chronological continuity along the base-date axis."""
        from anemoi.datasets.usage.trajectories.missing import (
            MissingTrajectoryDataset,
        )

        frequency = datasets[0].base_frequency

        if frequency is None or frequency <= datetime.timedelta(0):
            raise ValueError("A positive base frequency is required")

        delta = np.timedelta64(frequency)

        previous_end = None
        result = []

        for dataset in datasets:
            if len(dataset.shape) != 5:
                raise ValueError("Cannot concatenate gridded and trajectory datasets")

            if dataset.base_frequency != frequency:
                raise ValueError("Incompatible base frequencies")

            dates = dataset.base_dates

            if len(dates) == 0:
                raise ValueError("Cannot concatenate empty datasets")

            if not np.all(np.diff(dates) == delta):
                raise ValueError("Non-contiguous base dates within dataset")

            if previous_end is not None:
                if dates[0] <= previous_end:
                    raise ValueError("Overlapping or unordered base dates")

                if dates[0] != previous_end + delta:
                    if (dates[0] - previous_end) % delta != np.timedelta64(0, "s"):
                        raise ValueError("Trajectory base dates are not aligned with the base frequency")

                    if not fill_missing_gaps:
                        raise ValueError("Gap between trajectory base dates")

                    result.append(
                        MissingTrajectoryDataset(
                            result[-1],
                            previous_end + delta,
                            dates[0] - delta,
                        )
                    )

            result.append(dataset)
            previous_end = dates[-1]

        return result

    @property
    def dates(self) -> NDArray[np.datetime64]:
        """Trajectories have two temporal axes."""
        raise AttributeError("Trajectories datasets have two time axes. Use 'base_dates' and 'steps'.")

    @cached_property
    def base_dates(self) -> NDArray[np.datetime64]:
        """Return the concatenated base dates."""
        return np.concatenate([d.base_dates for d in self.datasets])

    def base_date(self, index: int) -> np.datetime64:
        """Return the base date at the given index."""
        return self.base_dates[index]

    @property
    def base_start_date(self) -> np.datetime64:
        return self.base_dates[0]

    @property
    def base_end_date(self) -> np.datetime64:
        return self.base_dates[-1]

    @property
    def base_frequency(self) -> datetime.timedelta:
        return self.datasets[0].base_frequency

    @property
    def steps(self) -> NDArray[np.timedelta64]:
        return self.datasets[0].steps

    @property
    def step_start(self) -> datetime.timedelta:
        return self.datasets[0].step_start

    @property
    def step_end(self) -> datetime.timedelta:
        return self.datasets[0].step_end

    @property
    def step_frequency(self) -> datetime.timedelta | None:
        return self.datasets[0].step_frequency

    @property
    def frequency(self) -> None:
        return None

    @property
    def start_date(self) -> np.datetime64:
        return self.base_dates[0] + self.steps[0]

    @property
    def end_date(self) -> np.datetime64:
        return self.base_dates[-1] + self.steps[-1]

    def _dates_to_indices(self, start: Any, end: Any) -> list[int]:
        """Filter trajectories by their complete valid-time envelope."""
        from anemoi.datasets.usage.misc import as_first_date, as_last_date

        valid_starts = self.base_dates + self.steps[0]
        valid_ends = self.base_dates + self.steps[-1]

        start = as_first_date(start, valid_starts) if start is not None else valid_starts[0]

        end = as_last_date(end, valid_ends) if end is not None else valid_ends[-1]

        return np.flatnonzero((valid_starts >= start) & (valid_ends <= end)).tolist()

    def _frequency_to_indices(self, frequency: str) -> list[int]:
        return self.datasets[0]._frequency_to_indices(frequency)

    def usage_factory_load(self, name: str) -> Any:
        return self.datasets[0].usage_factory_load(name)

    def statistics_tendencies(
        self,
        delta: datetime.timedelta | None = None,
    ) -> dict[str, NDArray[Any]]:
        if delta is None:
            delta = self.step_frequency

        if delta is None:
            raise ValueError("Cannot use a default tendencies delta: the steps are not uniformly spaced.")

        return self.datasets[0].statistics_tendencies(delta)

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        return super().metadata_specific(**trajectory_metadata(self), **kwargs)

    def dataset_metadata(self) -> dict[str, Any]:
        md = super().dataset_metadata()
        md.update(trajectory_metadata(self))
        return md
