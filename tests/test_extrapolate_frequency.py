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
from unittest.mock import patch

import numpy as np
import pytest
from test_data import mockup_open_zarr

from anemoi.datasets import MissingDateError, open_dataset
from anemoi.datasets.usage.gridded.extrapolate import ExtrapolateFrequency
from anemoi.datasets.usage.gridded.fill_missing import MissingDatesClosest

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

    # Reversed slices give the same dates whether or not other axes are indexed too.
    everything = np.stack([ds[i] for i in range(len(ds))])
    np.testing.assert_array_equal(ds[::-1], everything[::-1])
    np.testing.assert_array_equal(ds[::-1, 0], everything[::-1, 0])
    np.testing.assert_array_equal(ds[9::-1, 1], everything[9::-1, 1])
    np.testing.assert_array_equal(ds[30:3:-7, :, :, 2:6], everything[30:3:-7, :, :, 2:6])


@mockup_open_zarr
def test_extrapolate_frequency_lists_of_dates():
    """A list of dates gives the dates listed, in order, and reads each source date once."""
    ds = open_dataset(SOURCE, extrapolate_frequency="6h")
    everything = np.stack([ds[i] for i in range(len(ds))])

    for dates in ([0, 1, 2, 3, 4, 5], [5, 0, 5, 9], [-1, 0], [-1], [7], []):
        expected = everything[np.array(dates, dtype=int)]
        np.testing.assert_array_equal(ds[dates, :, :, 0:3], expected[:, :, :, 0:3])
        np.testing.assert_array_equal(ds[dates, 1], expected[:, 1])

    with pytest.raises(IndexError):
        ds[[0, len(ds)], 0]

    # Six dates that repeat two source dates take a single read of those two.
    store = type(ds.forward)
    read = store.__getitem__
    reads = []

    def counting(self, n):
        reads.append(n)
        return read(self, n)

    with patch.object(store, "__getitem__", counting):
        result = ds[[0, 1, 2, 3, 4, 5], :, :, 0:3]

    assert len(reads) == 1
    np.testing.assert_array_equal(result, everything[0:6, :, :, 0:3])


@mockup_open_zarr
def test_extrapolate_frequency_hourly_to_five_minutes():
    """An hourly dataset every 5 minutes: twelve dates per hour, each up to 55 minutes old."""
    source = open_dataset("test-2021-2021-1h-o96-abcd")
    ds = open_dataset("test-2021-2021-1h-o96-abcd", extrapolate_frequency="5m")

    assert len(ds) == len(source) * 12
    assert ds.frequency == datetime.timedelta(minutes=5)
    assert (np.diff(ds.dates) == np.timedelta64(5, "m")).all()
    assert ds.end_date == source.end_date + np.timedelta64(55, "m")

    assert (ds.source_dates[:12] == source.dates[0]).all()
    assert ds.source_dates[12] == source.dates[1]
    age = ds.dates - ds.source_dates
    assert age.min() == np.timedelta64(0, "m")
    assert age.max() == np.timedelta64(55, "m")

    # The test data changes at midnight: the last date of a day repeats 23:00, the next one is new.
    day = 24 * 12
    np.testing.assert_array_equal(ds[day - 1], source[23])
    np.testing.assert_array_equal(ds[day], source[24])
    assert not np.array_equal(ds[day - 1], ds[day])
    np.testing.assert_array_equal(ds[day - 3 : day + 3], np.stack([source[23]] * 3 + [source[24]] * 3))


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
def test_extrapolate_frequency_filled_with_closest_date():
    """A source date filled with its closest date reports that date, also when it is a later one."""
    name = SOURCE.replace("test-", "missing-")
    source = open_dataset(name)

    # 1 February is missing, between two available dates that are equally near.
    n = int(np.where(source.dates == np.datetime64("2021-02-01"))[0][0])
    assert n in source.missing

    ds = open_dataset(name, fill_missing_dates="closest", extrapolate_frequency="6h")
    assert isinstance(ds, ExtrapolateFrequency)
    assert isinstance(ds.forward, MissingDatesClosest)

    for closest, used in (("up", n + 1), ("down", n - 1)):
        ds = open_dataset(name, fill_missing_dates="closest", closest=closest, extrapolate_frequency="6h")

        assert not ds.missing
        np.testing.assert_array_equal(ds[n * RATIO + 1], source[used])
        assert (ds.source_dates[n * RATIO : (n + 1) * RATIO] == source.dates[used]).all()

        # Filled from a later date, the data is from the future; from an earlier one, it is older.
        age = (ds.dates - ds.source_dates)[n * RATIO : (n + 1) * RATIO]
        if closest == "up":
            assert (age < np.timedelta64(0, "h")).all()
        else:
            assert (age >= np.timedelta64(24, "h")).all()

        # Dates that needed no filling still hold their own source date.
        assert (ds.source_dates[(n + 1) * RATIO : (n + 2) * RATIO] == source.dates[n + 1]).all()


@mockup_open_zarr
def test_extrapolate_frequency_with_skip_missing_dates():
    """`skip_missing_dates` given alongside groups the new dates, not the source dates."""
    name = SOURCE.replace("test-", "missing-")
    held = open_dataset(name, extrapolate_frequency="6h")
    ds = open_dataset(name, extrapolate_frequency="6h", skip_missing_dates=True, expected_access=2)

    # The first source date is missing, so the first pair starts at the second one.
    first, second = ds[0]
    np.testing.assert_array_equal(first, held[RATIO])
    np.testing.assert_array_equal(second, held[RATIO + 1])

    # No pair reads a missing date.
    assert len(ds) < len(held) - 1
    assert all(i not in held.missing for pair in ds.indices for i in pair)


@mockup_open_zarr
def test_extrapolate_frequency_concat():
    """Concatenated datasets give their source dates one after the other."""
    first = {"dataset": "test-2021-2021-1d-o96-abcd", "extrapolate_frequency": "6h"}
    second = {"dataset": "test-2022-2022-1d-o96-abcd", "extrapolate_frequency": "6h"}

    ds = open_dataset(concat=[first, second])

    assert len(ds) == 2 * 365 * RATIO
    np.testing.assert_array_equal(
        ds.source_dates,
        np.concatenate([open_dataset(first).source_dates, open_dataset(second).source_dates]),
    )
    assert (np.diff(ds.dates) == np.timedelta64(6, "h")).all()
    assert ds.source_dates[-1] == np.datetime64("2022-12-31T00:00:00")

    assert ds.start_date == np.datetime64("2021-01-01T00:00:00")
    assert ds.end_date == np.datetime64("2022-12-31T18:00:00")

    # Reading across the place where the two datasets meet.
    a, b = open_dataset(first), open_dataset(second)
    n = len(a)
    np.testing.assert_array_equal(ds[n - 2 : n + 2], np.stack([a[-2], a[-1], b[0], b[1]]))


@mockup_open_zarr
def test_extrapolate_frequency_concat_with_a_gap():
    """The dates added to fill a gap between concatenated datasets are missing, and are their own source."""
    first = {"dataset": "test-2021-2021-1d-o96-abcd", "extrapolate_frequency": "6h"}
    third = {"dataset": "test-2023-2023-1d-o96-abcd", "extrapolate_frequency": "6h"}

    ds = open_dataset(concat=[first, third], fill_missing_gaps=True)

    year = 365 * RATIO
    assert len(ds) == 3 * year
    assert ds.missing == set(range(year, 2 * year))
    np.testing.assert_array_equal(ds.source_dates[:year], open_dataset(first).source_dates)
    np.testing.assert_array_equal(ds.source_dates[year : 2 * year], ds.dates[year : 2 * year])
    np.testing.assert_array_equal(ds.source_dates[2 * year :], open_dataset(third).source_dates)


@mockup_open_zarr
def test_extrapolate_frequency_with_start_and_end():
    """`start` and `end` given alongside select source dates, each of which is then repeated."""
    ds = open_dataset("test-2021-2023-1d-o96-abcd", start=2022, end=2022, extrapolate_frequency="6h")

    assert len(ds) == 365 * RATIO
    assert ds.dates[0] == np.datetime64("2022-01-01T00:00:00")
    assert ds.dates[-1] == np.datetime64("2022-12-31T18:00:00")
    assert ds.source_dates[-1] == np.datetime64("2022-12-31T00:00:00")

    # A start that falls between two source dates: the selection is made among the source
    # dates, so the dataset still begins on one of them, with all its copies.
    ds = open_dataset("test-2021-2023-1d-o96-abcd", start="2022-01-01T06:00:00", end=2022, extrapolate_frequency="6h")

    assert ds.dates[0] != np.datetime64("2022-01-01T06:00:00")
    assert ds.dates[0] == ds.source_dates[0]
    assert len(ds) % RATIO == 0
    assert ds.start_date == ds.dates[0]
    assert ds.end_date == np.datetime64("2022-12-31T18:00:00")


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

    assert ds.start_date == np.datetime64("2021-03-01T06:00:00")
    assert ds.end_date == np.datetime64("2021-03-02T12:00:00")
    assert ds.metadata_specific()["start_date"].startswith("2021-03-01T06")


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

    # The data of the repeated member is read through the join like on its own.
    alone = open_dataset(held)
    np.testing.assert_array_equal(ds[5][:4], alone[5])
    np.testing.assert_array_equal(ds[3:9, :4], alone[3:9])
    np.testing.assert_array_equal(ds[[2, 9, 30], 1], alone[[2, 9, 30], 1])


@mockup_open_zarr
def test_extrapolate_frequency_under_an_option_that_changes_the_dates():
    """An option that changes the dates on top does not guess the source dates."""
    ds = open_dataset({"dataset": SOURCE, "extrapolate_frequency": "6h"}, interpolate_frequency="3h")

    with pytest.raises(NotImplementedError, match="changes the dates"):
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

    # `frequency` alongside selects among the original dates, so it cannot be the new frequency.
    with pytest.raises(ValueError, match="original dates"):
        open_dataset(SOURCE, frequency="6h", extrapolate_frequency="6h")
