# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Temporal grid alignment for trajectory datasets."""

from math import lcm

import numpy as np


def common_time_grid(
    grids: list[tuple[int, int]],
) -> tuple[int, int]:
    """Find the intersection of regular temporal grids.

    Each grid is represented by (origin, frequency),
    expressed in a common integer time unit.

    Return the canonical origin and frequency of the
    common grid.

    No interpolation is performed.
    """

    if not grids:
        raise ValueError("No temporal grids provided")

    grids = [(int(origin), int(frequency)) for origin, frequency in grids]

    if any(frequency <= 0 for _, frequency in grids):
        raise ValueError("Frequency must be positive")

    period = lcm(*(frequency for _, frequency in grids))

    common = None

    for origin, frequency in grids:
        phase = origin % frequency

        dates = np.arange(
            phase,
            period,
            frequency,
            dtype=np.int64,
        )

        if common is None:
            common = dates
        else:
            common = np.intersect1d(
                common,
                dates,
                assume_unique=True,
            )

        if len(common) == 0:
            raise ValueError("No common temporal grid: incompatible phases")

    if len(common) != 1:
        raise ValueError("Unexpected number of common grid positions")

    return int(common[0]), period


def align_base_dates(base_dates, base_frequencies):
    """Select base dates belonging to a common temporal grid.

    Preserve the original coverage of each dataset.
    No interpolation or extrapolation of data is performed.
    """

    import datetime

    if not base_dates:
        raise ValueError("No base-date arrays provided")

    if len(base_dates) != len(base_frequencies):
        raise ValueError("Inconsistent number of temporal grids")

    grids = []
    arrays = []

    for dates, frequency in zip(base_dates, base_frequencies):
        dates = np.asarray(dates)

        if len(dates) == 0:
            raise ValueError("Empty base-date axis")

        values = dates.astype("datetime64[us]").astype(np.int64)

        interval = int(np.timedelta64(frequency) / np.timedelta64(1, "us"))

        if interval <= 0:
            raise ValueError("Invalid base frequency")

        if not np.all(np.diff(values) == interval):
            raise ValueError("Non-regular base-date axis")

        grids.append((int(values[0]), interval))
        arrays.append(values)

    origin, interval = common_time_grid(grids)

    indices = [np.flatnonzero((values - origin) % interval == 0).tolist() for values in arrays]

    if any(not selected for selected in indices):
        raise ValueError("No base dates on the common temporal grid for at least one dataset")

    frequency = datetime.timedelta(microseconds=interval)

    return indices, frequency
