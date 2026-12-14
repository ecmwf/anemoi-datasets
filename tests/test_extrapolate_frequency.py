# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for ExtrapolateFrequency."""

import datetime

import numpy as np
import pytest
from test_data import mockup_open_zarr

from anemoi.datasets import MissingDateError, open_dataset
from anemoi.datasets.usage.gridded.extrapolate import ExtrapolateFrequency

# The test data changes from one day to the next only, so the source is daily:
# each of its dates then has its own values.
SOURCE = "test-2021-2021-1d-o96-abcd"

# Each daily date becomes four 6-hourly dates.
RATIO = 4


@mockup_open_zarr
def test_extrapolate_frequency_repeats_each_date():
    """Every source date is followed by copies of itself, the last one included."""
    source = open_dataset(SOURCE)
    ds = open_dataset(SOURCE, extrapolate_frequency="6h")

    assert isinstance(ds, ExtrapolateFrequency)
    assert len(ds) == len(source) * RATIO
    assert ds.shape == (len(source) * RATIO,) + source.shape[1:]
    assert ds.frequency == datetime.timedelta(hours=6)

    for n in (0, 1, RATIO - 1, RATIO, RATIO + 1, len(ds) - RATIO, len(ds) - 1):
        np.testing.assert_array_equal(ds[n], source[n // RATIO])
        assert ds[n].dtype == source.dtype

    assert not np.array_equal(ds[RATIO - 1], ds[RATIO])

    np.testing.assert_array_equal(ds[-1], source[-1])
    np.testing.assert_array_equal(ds[-RATIO - 1], source[-2])

    with pytest.raises(IndexError):
        ds[len(ds)]


@mockup_open_zarr
def test_extrapolate_frequency_dates():
    """The dates are regular; the source dates say where each date's data comes from."""
    source = open_dataset(SOURCE)
    ds = open_dataset(SOURCE, extrapolate_frequency="6h")

    assert len(ds.dates) == len(ds)
    assert (np.diff(ds.dates) == np.timedelta64(6, "h")).all()
    np.testing.assert_array_equal(ds.dates[::RATIO], source.dates)

    assert ds.start_date == source.start_date
    assert ds.end_date == source.end_date + np.timedelta64(18, "h")

    np.testing.assert_array_equal(ds.source_dates, np.repeat(source.dates, RATIO))

    # The data is never from the future, and never older than one source step.
    age = ds.dates - ds.source_dates
    assert age.min() == np.timedelta64(0, "h")
    assert age.max() == np.timedelta64(18, "h")

    # A dataset that repeats nothing holds the data of its own dates.
    np.testing.assert_array_equal(source.source_dates, source.dates)


@mockup_open_zarr
def test_extrapolate_frequency_slices_and_tuples():
    """Slices, tuples and lists give the same data as one date at a time."""
    ds = open_dataset(SOURCE, extrapolate_frequency="6h")

    for s in (slice(0, 20), slice(4, 15), slice(3, 40, 7), slice(0, 100, 18), slice(-8, None), slice(5, 5)):
        expected = [ds[i] for i in range(*s.indices(len(ds)))]
        result = ds[s]
        assert result.shape == (len(expected),) + ds.shape[1:]
        if expected:
            np.testing.assert_array_equal(result, np.stack(expected))

    np.testing.assert_array_equal(ds[4:15, 1], np.stack([ds[i] for i in range(4, 15)])[:, 1])
    np.testing.assert_array_equal(ds[3:40:7, :, :, 2:6], np.stack([ds[i] for i in range(3, 40, 7)])[..., 2:6])
    np.testing.assert_array_equal(ds[7, :, 0, :], ds[7][:, 0, :])
    np.testing.assert_array_equal(ds[[2, 9, 30], 0], np.stack([ds[i] for i in (2, 9, 30)])[:, 0])


@mockup_open_zarr
def test_extrapolate_frequency_missing_dates():
    """A missing source date is missing at each of its copies."""
    source = open_dataset(SOURCE.replace("test-", "missing-"))
    ds = open_dataset(SOURCE.replace("test-", "missing-"), extrapolate_frequency="6h")

    assert source.missing
    assert ds.missing == {i * RATIO + k for i in source.missing for k in range(RATIO)}

    first = min(ds.missing)
    with pytest.raises(MissingDateError):
        ds[first]

    np.testing.assert_array_equal(ds[first + RATIO], source[first // RATIO + 1])


@mockup_open_zarr
def test_extrapolate_frequency_with_start_and_end():
    """`start` and `end` given alongside select source dates, each of which is then repeated."""
    ds = open_dataset("test-2021-2023-1d-o96-abcd", start=2022, end=2022, extrapolate_frequency="6h")

    assert len(ds) == 365 * RATIO
    assert ds.dates[0] == np.datetime64("2022-01-01T00:00:00")
    assert ds.dates[-1] == np.datetime64("2022-12-31T18:00:00")
    assert ds.source_dates[-1] == np.datetime64("2022-12-31T00:00:00")


@mockup_open_zarr
def test_extrapolate_frequency_source_dates_follow_other_options():
    """The source dates stay right through later date selections and options that keep the dates."""
    held = {"dataset": SOURCE, "extrapolate_frequency": "6h"}

    ds = open_dataset(held, start="2021-03-01T06:00:00", end="2021-03-02T12:00:00", select=["a", "c"])

    assert ds.variables == ["a", "c"]
    np.testing.assert_array_equal(
        ds.dates,
        np.arange(np.datetime64("2021-03-01T06"), np.datetime64("2021-03-02T18"), np.timedelta64(6, "h")),
    )
    np.testing.assert_array_equal(
        ds.source_dates,
        np.array(["2021-03-01T00"] * 3 + ["2021-03-02T00"] * 3, dtype="datetime64[s]"),
    )
    np.testing.assert_array_equal(ds[0], ds[2])
    assert not np.array_equal(ds[2], ds[3])


@mockup_open_zarr
def test_extrapolate_frequency_after_frequency():
    """`frequency` thins the source first; the dates kept are then repeated."""
    source = open_dataset(SOURCE, frequency="2d")
    ds = open_dataset(SOURCE, frequency="2d", extrapolate_frequency="1d")

    assert len(ds) == len(source) * 2
    np.testing.assert_array_equal(ds[0], source[0])
    np.testing.assert_array_equal(ds[1], source[0])
    np.testing.assert_array_equal(ds[2], source[1])
    assert not np.array_equal(ds[1], ds[2])
    np.testing.assert_array_equal(ds.source_dates, np.repeat(source.dates, 2))


@mockup_open_zarr
def test_extrapolate_frequency_join():
    """Joined datasets share source dates only if they repeat the same dates."""
    held = {"dataset": SOURCE, "extrapolate_frequency": "6h"}
    other = {"dataset": "test-2021-2021-1d-o96-efgh", "extrapolate_frequency": "6h"}
    native = "test-2021-2021-6h-o96-efgh"

    ds = open_dataset(join=[held, other])
    np.testing.assert_array_equal(ds.source_dates, open_dataset(held).source_dates)

    ds = open_dataset(join=[held, native])
    with pytest.raises(NotImplementedError, match="different dates"):
        ds.source_dates


@mockup_open_zarr
def test_extrapolate_frequency_metadata():
    """The option is recorded, so the way the dataset was opened can be found later."""
    ds = open_dataset(SOURCE, extrapolate_frequency="6h")

    specific = ds.metadata_specific()
    assert specific["action"] == "extrapolatefrequency"
    assert specific["extrapolate_frequency"] == "6h"
    assert specific["frequency"] == "6h"
    assert specific["end_date"].startswith("2021-12-31T18")


@mockup_open_zarr
def test_extrapolate_frequency_rejects_bad_frequencies():
    """The new frequency must be shorter than the dataset's and divide it."""
    with pytest.raises(ValueError, match="more frequent"):
        open_dataset(SOURCE, extrapolate_frequency="1d")

    with pytest.raises(ValueError, match="more frequent"):
        open_dataset(SOURCE, extrapolate_frequency="2d")

    with pytest.raises(ValueError, match="multiple"):
        open_dataset(SOURCE, extrapolate_frequency="5h")

    with pytest.raises(ValueError, match="Cannot use both"):
        open_dataset(SOURCE, interpolate_frequency="6h", extrapolate_frequency="6h")
