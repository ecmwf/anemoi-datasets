# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for the intersection of regular temporal grids."""

import numpy as np
import pytest

from anemoi.datasets.usage.trajectories.alignment import (
    common_time_grid,
)


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (60, 180, 180),
        (360, 720, 720),
        (360, 480, 1440),
        (180, 300, 900),
        (120, 420, 840),
        (420, 780, 5460),
        (45, 120, 360),
        (45, 15, 45),
        (60, 60, 60),
    ],
)
def test_common_frequency(a, b, expected):

    origin, frequency = common_time_grid(
        [
            (0, a),
            (0, b),
        ]
    )

    assert frequency == expected
    assert origin == 0


@pytest.mark.parametrize(
    "grids",
    [
        [(0, 240), (120, 240)],
        [(0, 360), (60, 480)],
        [(0, 120), (30, 180)],
    ],
)
def test_incompatible_phases(grids):

    with pytest.raises(ValueError, match="common temporal grid"):
        common_time_grid(grids)


@pytest.mark.parametrize(
    "grids,expected_origin,expected_frequency",
    [
        ([(0, 360), (120, 480)], 1080, 1440),
        ([(0, 120), (60, 180)], 240, 360),
        ([(60, 120), (60, 180)], 60, 360),
        ([(0, 180), (0, 300), (0, 420)], 0, 6300),
        ([(0, 45), (15, 120)], 135, 360),
    ],
)
def test_common_grid_with_phases(
    grids,
    expected_origin,
    expected_frequency,
):

    origin, frequency = common_time_grid(grids)

    assert origin == expected_origin
    assert frequency == expected_frequency

    for start, interval in grids:
        assert (origin - start) % interval == 0
        assert frequency % interval == 0


def test_order_independence():

    grids = [
        (0, 120),
        (60, 180),
        (240, 300),
    ]

    assert common_time_grid(grids) == common_time_grid(list(reversed(grids)))


@pytest.mark.parametrize("frequency", [0, -60])
def test_invalid_frequency(frequency):

    with pytest.raises(ValueError):
        common_time_grid([(0, frequency)])


def test_empty_grids():

    with pytest.raises(ValueError):
        common_time_grid([])


def test_common_grid_negative_origins():

    assert common_time_grid(
        [
            (-120, 120),
            (-300, 300),
        ]
    ) == (0, 600)


def test_common_grid_single_grid():

    assert common_time_grid(
        [
            (150, 120),
        ]
    ) == (30, 120)


def test_common_grid_identical_grids():

    assert common_time_grid(
        [
            (30, 120),
            (30, 120),
            (30, 120),
        ]
    ) == (30, 120)


def test_common_grid_large_origins():

    origin = 1700000000

    phase, frequency = common_time_grid(
        [
            (origin, 2700),
            (origin, 7200),
        ]
    )

    assert frequency == 21600

    assert (phase - origin) % 2700 == 0
    assert (phase - origin) % 7200 == 0


@pytest.mark.parametrize(
    "a_minutes,b_minutes,common_minutes",
    [
        (360, 720, 720),
        (360, 480, 1440),
        (180, 300, 900),
        (120, 420, 840),
        (420, 780, 5460),
        (45, 120, 360),
    ],
)
def test_align_base_dates(
    a_minutes,
    b_minutes,
    common_minutes,
):
    import datetime

    from anemoi.datasets.usage.trajectories.alignment import (
        align_base_dates,
    )

    origin = np.datetime64("2021-01-01T00:00:00")

    a_interval = np.timedelta64(a_minutes, "m")
    b_interval = np.timedelta64(b_minutes, "m")
    common_interval = np.timedelta64(common_minutes, "m")

    boundary = origin + 4 * common_interval
    end = origin + 8 * common_interval

    a = np.arange(origin, boundary, a_interval)
    b = np.arange(boundary, end, b_interval)

    indices, frequency = align_base_dates(
        [a, b],
        [
            datetime.timedelta(minutes=a_minutes),
            datetime.timedelta(minutes=b_minutes),
        ],
    )

    assert frequency == datetime.timedelta(minutes=common_minutes)

    actual = np.concatenate(
        [
            a[indices[0]],
            b[indices[1]],
        ]
    )

    expected = np.arange(
        origin,
        end,
        common_interval,
    )

    np.testing.assert_array_equal(actual, expected)


def test_align_base_dates_incompatible_phases():
    import datetime

    from anemoi.datasets.usage.trajectories.alignment import (
        align_base_dates,
    )

    origin = np.datetime64("2021-01-01T00:00:00")

    a = origin + np.arange(4) * np.timedelta64(4, "h")

    b = origin + np.timedelta64(18, "h") + np.arange(4) * np.timedelta64(4, "h")

    with pytest.raises(ValueError, match="common temporal grid"):
        align_base_dates(
            [a, b],
            [
                datetime.timedelta(hours=4),
                datetime.timedelta(hours=4),
            ],
        )


def test_align_base_dates_single_retained_date():
    import datetime

    from anemoi.datasets.usage.trajectories.alignment import (
        align_base_dates,
    )

    origin = np.datetime64("2021-01-01T00:00:00")

    a = origin + np.arange(4) * np.timedelta64(6, "h")

    b = origin + np.timedelta64(24, "h") + np.arange(3) * np.timedelta64(8, "h")

    indices, frequency = align_base_dates(
        [a, b],
        [
            datetime.timedelta(hours=6),
            datetime.timedelta(hours=8),
        ],
    )

    assert indices == [[0], [0]]
    assert frequency == datetime.timedelta(hours=24)


def test_align_base_dates_without_retained_dates():
    import datetime

    from anemoi.datasets.usage.trajectories.alignment import (
        align_base_dates,
    )

    origin = np.datetime64("2021-01-01T00:00:00")

    a = origin + np.arange(4) * np.timedelta64(6, "h")

    b = origin + np.timedelta64(32, "h") + np.arange(2) * np.timedelta64(8, "h")

    with pytest.raises(ValueError, match="No base dates"):
        align_base_dates(
            [a, b],
            [
                datetime.timedelta(hours=6),
                datetime.timedelta(hours=8),
            ],
        )
