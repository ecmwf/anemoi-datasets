# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Spatial cutout for trajectory datasets."""

import datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset
from anemoi.datasets.usage.gridded.grids import Cutout
from anemoi.datasets.usage.trajectories.metadata import trajectory_metadata


class TrajectoryCutout(Cutout):
    """Combine regional and global trajectory datasets along the spatial axis."""

    _grid_ndim = 5

    def check_same_frequency(self, d1: Dataset, d2: Dataset) -> None:
        """Check that the datasets have matching base and step frequencies."""
        if d1.base_frequency != d2.base_frequency:
            raise ValueError(
                f"{self.__class__.__name__}: Incompatible base frequencies: {d1.base_frequency} and {d2.base_frequency}"
            )

        if d1.step_frequency != d2.step_frequency:
            raise ValueError(
                f"{self.__class__.__name__}: Incompatible step frequencies: {d1.step_frequency} and {d2.step_frequency}"
            )

    def check_same_dates(self, d1: Dataset, d2: Dataset) -> None:
        """Check that the datasets have matching base dates and forecast steps."""
        if not np.array_equal(d1.base_dates, d2.base_dates):
            raise ValueError(f"{self.__class__.__name__}: Incompatible base dates")

        if not np.array_equal(d1.steps, d2.steps):
            raise ValueError(f"{self.__class__.__name__}: Incompatible forecast steps")

    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        """Return statistics tendencies, defaulting the delta to the step frequency."""
        if delta is None:
            delta = self.step_frequency
            if delta is None:
                raise ValueError(
                    "Cannot use a default tendencies delta: the steps of this dataset "
                    "are not uniformly spaced. Pass 'delta' explicitly."
                )
        return super().statistics_tendencies(delta)

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        return super().metadata_specific(**trajectory_metadata(self), **kwargs)

    def dataset_metadata(self) -> dict[str, Any]:
        md = super().dataset_metadata()
        md.update(trajectory_metadata(self))
        return md
