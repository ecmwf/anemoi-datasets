# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Statistics overrides for trajectory datasets."""

import datetime
from typing import Any

from numpy.typing import NDArray

from anemoi.datasets.usage.gridded.statistics import Statistics as GriddedStatistics
from anemoi.datasets.usage.trajectories.metadata import trajectory_metadata


class Statistics(GriddedStatistics):
    """Override statistics while preserving trajectory semantics."""

    def statistics_tendencies(
        self,
        delta: datetime.timedelta | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Return tendencies at the trajectory step frequency by default."""

        if delta is None:
            delta = self.step_frequency

            if delta is None:
                raise ValueError(
                    "Cannot use a default tendencies delta: the steps "
                    "of this dataset are not uniformly spaced. "
                    "Pass 'delta' explicitly."
                )

        return super().statistics_tendencies(delta)

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        return super().metadata_specific(**trajectory_metadata(self), **kwargs)

    def dataset_metadata(self) -> dict[str, Any]:
        md = super().dataset_metadata()
        md.update(trajectory_metadata(self))
        return md
