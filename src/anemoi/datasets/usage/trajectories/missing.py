# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Missing-base-date wrapper for trajectories datasets."""

import logging
from typing import Any

import numpy as np

from anemoi.datasets import MissingDateError
from anemoi.datasets.usage.dataset import Dataset
from anemoi.datasets.usage.forwards import Forwards
from anemoi.datasets.usage.gridded.missing import MissingDates
from anemoi.datasets.usage.trajectories.metadata import trajectory_metadata

LOG = logging.getLogger(__name__)


class MissingBaseDates(MissingDates):
    """Force base dates of a trajectories dataset to be missing.

    Same behaviour as the gridded :class:`MissingDates` wrapper, but the
    indices and date values refer to the ``base_dates`` axis (trajectories
    datasets have no single ``dates`` array).
    """

    def _axis_dates(self, dataset: Dataset) -> Any:
        return dataset.base_dates

    def _report_missing(self, n: int) -> None:
        raise MissingDateError(f"Base date {self._axis_dates(self.forward)[n]} is missing (index={n})")

    @property
    def reason(self) -> dict[str, Any]:
        """Provide the reason for the missing base dates."""
        return {"missing_base_dates": self.missing_dates}

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        return {"missing_base_dates": self.missing_dates}

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        return super().metadata_specific(**trajectory_metadata(self), **kwargs)

    def dataset_metadata(self) -> dict[str, Any]:
        md = super().dataset_metadata()
        md.update(trajectory_metadata(self))
        return md

    def statistics_tendencies(self, delta: Any = None) -> dict[str, Any]:
        """Delegate to the underlying dataset, which resolves a default delta
        from the step frequency for trajectories.
        """
        return self.forward.statistics_tendencies(delta)


class MissingTrajectoryDataset(Forwards):
    """Virtual segment of missing trajectories on the base-date axis."""

    def __init__(self, dataset, start, end):
        super().__init__(dataset)

        delta = np.timedelta64(dataset.base_frequency)

        self._base_dates = np.arange(
            start,
            end + delta,
            delta,
        ).astype(dataset.base_dates.dtype)

        self._missing = set(range(len(self._base_dates)))

    def __len__(self):
        return len(self._base_dates)

    @property
    def shape(self):
        return (len(self),) + self.forward.shape[1:]

    @property
    def base_dates(self):
        return self._base_dates

    def base_date(self, index):
        return self.base_dates[index]

    @property
    def base_start_date(self):
        return self.base_dates[0]

    @property
    def base_end_date(self):
        return self.base_dates[-1]

    @property
    def start_date(self):
        return self.base_dates[0] + self.steps[0]

    @property
    def end_date(self):
        return self.base_dates[-1] + self.steps[-1]

    @property
    def dates(self):
        raise AttributeError("Trajectories datasets have two time axes. Use 'base_dates' and 'steps'.")

    @property
    def frequency(self):
        return None

    @property
    def missing(self):
        return self._missing

    def __getitem__(self, index):
        from anemoi.datasets import MissingDateError

        raise MissingDateError(f"Missing trajectory base date: index={index}")

    def tree(self):
        from anemoi.datasets.usage.debug import Node

        return Node(
            self,
            [self.forward.tree()],
            start=str(self.base_start_date),
            end=str(self.base_end_date),
        )

    def forwards_subclass_metadata_specific(self):
        return {
            "start": str(self.base_start_date),
            "end": str(self.base_end_date),
        }

    def metadata_specific(self, **kwargs):
        from anemoi.datasets.usage.trajectories.metadata import (
            trajectory_metadata,
        )

        return super().metadata_specific(
            **trajectory_metadata(self),
            **kwargs,
        )

    def dataset_metadata(self):
        from anemoi.datasets.usage.trajectories.metadata import (
            trajectory_metadata,
        )

        md = super().dataset_metadata()
        md.update(trajectory_metadata(self))
        return md
