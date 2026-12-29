# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Tests for concatenating trajectory datasets along the base-date axis."""

import datetime

import numpy as np
import pytest
from test_trajectories import make_trajectories_zarr
from test_trajectories_mix import _add_statistics

from anemoi.datasets import open_dataset
from anemoi.datasets.usage.store import ZarrStore
from anemoi.datasets.usage.trajectories.concat import TrajectoryConcat
from anemoi.datasets.usage.trajectories.join import TrajectoryJoin


def make_dataset(
    name,
    offset_h=0,
    offset_value=0,
    variables=None,
):
    if variables is None:
        variables = ["a", "b", "c"]

    group = make_trajectories_zarr(
        n_dates=4,
        n_steps=5,
        n_vars=len(variables),
        n_cells=10,
        vars=variables,
        analytic=True,
    )

    group["base_dates"][:] = group["base_dates"][:] + np.timedelta64(offset_h, "h")

    group["data"][:] = group["data"][:] + offset_value

    _add_statistics(group)

    return ZarrStore.from_group(group, path=f"{name}.zarr")


@pytest.fixture
def members():
    a = make_dataset("a")
    b = make_dataset("b", offset_h=24, offset_value=10000)
    return a, b


@pytest.fixture(params=["explicit", "positional", "list"])
def concatenated(members, request):
    a, b = members

    if request.param == "explicit":
        ds = open_dataset(concat=[a, b])
    elif request.param == "positional":
        ds = open_dataset(a, b)
    else:
        ds = open_dataset([a, b])

    return ds


def test_class(concatenated):
    assert isinstance(concatenated, TrajectoryConcat)


def test_shape(concatenated):
    assert concatenated.shape == (8, 3, 1, 5, 10)
    assert len(concatenated) == 8


def test_base_dates(concatenated, members):
    expected = np.concatenate([d.base_dates for d in members])
    np.testing.assert_array_equal(concatenated.base_dates, expected)

    assert concatenated.base_start_date == expected[0]
    assert concatenated.base_end_date == expected[-1]
    assert concatenated.base_date(4) == expected[4]


def test_steps(concatenated, members):
    np.testing.assert_array_equal(concatenated.steps, members[0].steps)


def test_frequencies(concatenated):
    assert concatenated.frequency is None
    assert concatenated.base_frequency == datetime.timedelta(hours=6)
    assert concatenated.step_frequency == datetime.timedelta(hours=6)


def test_no_dates(concatenated):
    with pytest.raises(AttributeError):
        _ = concatenated.dates


def test_variables(concatenated):
    assert concatenated.variables == ["a", "b", "c"]


def test_full_array(concatenated, members):
    expected = np.concatenate([d[:] for d in members], axis=0)
    np.testing.assert_array_equal(concatenated[:], expected)


@pytest.mark.parametrize(
    "index",
    [
        0,
        3,
        4,
        7,
        slice(2, 6),
        slice(0, 8, 2),
        (slice(2, 6), slice(None), 0, slice(1, 3), slice(2, 5)),
        (4, 1, 0, 2, slice(None)),
    ],
)
def test_indexing(concatenated, members, index):
    expected = np.concatenate([d[:] for d in members], axis=0)
    np.testing.assert_array_equal(concatenated[index], expected[index])


def test_statistics(concatenated, members):
    for key, value in members[0].statistics.items():
        np.testing.assert_array_equal(concatenated.statistics[key], value)


def test_tendencies(concatenated, members):
    for key, value in members[0].statistics_tendencies().items():
        np.testing.assert_array_equal(concatenated.statistics_tendencies()[key], value)


def test_metadata(concatenated):
    md = concatenated.metadata()

    assert md["frequency"] is None
    assert md["base_frequency"] == "6h"
    assert md["step_frequency"] == "6h"

    assert md["base_start_date"] == str(concatenated.base_dates[0])
    assert md["base_end_date"] == str(concatenated.base_dates[-1])


def test_select_after_concat(concatenated, members):
    ds = open_dataset(concatenated, select=["a", "c"])

    expected = np.concatenate([d[:] for d in members], axis=0)
    expected = expected[:, [0, 2]]

    assert ds.shape == (8, 2, 1, 5, 10)
    np.testing.assert_array_equal(ds[:], expected)


def test_steps_after_concat(concatenated, members):
    ds = open_dataset(concatenated, steps=[6, 18])

    expected = np.concatenate([d[:] for d in members], axis=0)
    expected = expected[:, :, :, [0, 2], :]

    assert ds.shape == (8, 3, 1, 2, 10)
    np.testing.assert_array_equal(ds[:], expected)


def test_base_subset_after_concat(concatenated, members):
    ds = open_dataset(
        concatenated,
        base_start=datetime.datetime(2021, 1, 1, 12),
        base_end=datetime.datetime(2021, 1, 2, 6),
    )

    expected = np.concatenate([d[:] for d in members], axis=0)

    assert ds.shape == (4, 3, 1, 5, 10)
    np.testing.assert_array_equal(ds[:], expected[2:6])


def test_join_after_concat():
    a = make_dataset("a")
    b = make_dataset("b", 24, 10000)

    c = make_dataset("c", 0, 20000, ["d", "e"])
    d = make_dataset("d", 24, 30000, ["d", "e"])

    left = open_dataset(concat=[a, b])
    right = open_dataset(concat=[c, d])

    ds = open_dataset(left, right)

    expected = np.concatenate(
        [
            np.concatenate([a[:], b[:]], axis=0),
            np.concatenate([c[:], d[:]], axis=0),
        ],
        axis=1,
    )

    assert isinstance(ds, TrajectoryJoin)
    assert ds.shape == (8, 5, 1, 5, 10)
    assert ds.variables == ["a", "b", "c", "d", "e"]

    np.testing.assert_array_equal(ds[:], expected)


def test_concat_after_join():
    a = make_dataset("a")
    b = make_dataset("b", 24, 10000)

    c = make_dataset("c", 0, 20000, ["d", "e"])
    d = make_dataset("d", 24, 30000, ["d", "e"])

    first = open_dataset(a, c)
    second = open_dataset(b, d)

    ds = open_dataset(concat=[first, second])

    expected = np.concatenate(
        [
            np.concatenate([a[:], c[:]], axis=1),
            np.concatenate([b[:], d[:]], axis=1),
        ],
        axis=0,
    )

    assert isinstance(ds, TrajectoryConcat)
    assert ds.shape == (8, 5, 1, 5, 10)
    assert ds.variables == ["a", "b", "c", "d", "e"]

    np.testing.assert_array_equal(ds[:], expected)


def test_concat_after_concat():
    a = make_dataset("a")
    b = make_dataset("b", 24, 10000)
    c = make_dataset("c", 48, 20000)

    inner = open_dataset(concat=[a, b])
    ds = open_dataset(concat=[inner, c])

    expected = np.concatenate([a[:], b[:], c[:]], axis=0)

    assert ds.shape == (12, 3, 1, 5, 10)
    np.testing.assert_array_equal(ds[:], expected)


def test_concat_propagates_missing_base_dates():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a")
    b = make_dataset("b", offset_h=24, offset_value=10000)

    a = open_dataset(a, set_missing_base_dates=[1])
    b = open_dataset(b, set_missing_base_dates=[2])

    ds = open_dataset(concat=[a, b])

    assert ds.shape == (8, 3, 1, 5, 10)
    assert ds.missing == {1, 6}

    np.testing.assert_array_equal(ds[0], a[0])
    np.testing.assert_array_equal(ds[4], b[0])
    np.testing.assert_array_equal(ds[7], b[3])

    for index in [1, 6]:
        with pytest.raises(MissingDateError):
            ds[index]

        with pytest.raises(MissingDateError):
            ds[index, :, :, :, :]

    with pytest.raises(MissingDateError):
        ds[0:3]

    with pytest.raises(MissingDateError):
        ds[5:8]

    np.testing.assert_array_equal(
        ds[2:6],
        np.concatenate([a[2:4], b[0:2]], axis=0),
    )


def test_concat_rejects_gaps_by_default():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36, offset_value=10000)

    with pytest.raises(ValueError, match="Gap"):
        open_dataset(concat=[a, b])


def test_concat_fill_missing_gaps():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36, offset_value=10000)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    assert ds.shape == (10, 3, 1, 5, 10)
    assert ds.missing == {4, 5}

    expected_dates = a.base_dates[0] + np.arange(10) * np.timedelta64(6, "h")

    np.testing.assert_array_equal(ds.base_dates, expected_dates)

    np.testing.assert_array_equal(ds.steps, a.steps)
    np.testing.assert_array_equal(ds[3], a[3])
    np.testing.assert_array_equal(ds[6], b[0])

    for index in [4, 5]:
        with pytest.raises(MissingDateError):
            ds[index]

        with pytest.raises(MissingDateError):
            ds[index, :, :, :, :]

    with pytest.raises(MissingDateError):
        ds[3:7]

    np.testing.assert_array_equal(ds[0:4], a[:])
    np.testing.assert_array_equal(ds[6:10], b[:])


def test_concat_multiple_gaps():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36, offset_value=10000)
    c = make_dataset("c", offset_h=72, offset_value=20000)

    ds = open_dataset(
        concat=[a, b, c],
        fill_missing_gaps=True,
    )

    assert ds.shape == (16, 3, 1, 5, 10)
    assert ds.missing == {4, 5, 10, 11}

    expected_dates = a.base_dates[0] + np.arange(16) * np.timedelta64(6, "h")

    np.testing.assert_array_equal(ds.base_dates, expected_dates)

    np.testing.assert_array_equal(ds[0:4], a[:])
    np.testing.assert_array_equal(ds[6:10], b[:])
    np.testing.assert_array_equal(ds[12:16], c[:])

    for i in ds.missing:
        with pytest.raises(MissingDateError):
            ds[i]


@pytest.mark.parametrize("fill", [False, True])
def test_concat_rejects_misaligned_dates(fill):

    a = make_dataset("a")
    b = make_dataset("b", offset_h=25)

    with pytest.raises(ValueError, match="aligned"):
        open_dataset(
            concat=[a, b],
            fill_missing_gaps=fill,
        )


@pytest.mark.parametrize("fill", [False, True])
def test_concat_rejects_overlapping_dates(fill):

    a = make_dataset("a")
    b = make_dataset("b", offset_h=18)

    with pytest.raises(ValueError, match="Overlapping"):
        open_dataset(
            concat=[a, b],
            fill_missing_gaps=fill,
        )


def test_concat_negative_indexing():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=24, offset_value=10000)

    ds = open_dataset(concat=[a, b])

    expected = np.concatenate([a[:], b[:]], axis=0)

    for i in range(-len(ds), 0):
        np.testing.assert_array_equal(ds[i], expected[i])

        np.testing.assert_array_equal(
            ds[i, :, :, :, :],
            expected[i, :, :, :, :],
        )


def test_concat_negative_indexing_with_gaps():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36, offset_value=10000)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    np.testing.assert_array_equal(ds[-1], b[-1])
    np.testing.assert_array_equal(ds[-4], b[0])
    np.testing.assert_array_equal(ds[-7], a[3])
    np.testing.assert_array_equal(ds[-10], a[0])

    for i in [-5, -6]:
        with pytest.raises(MissingDateError):
            ds[i]


def test_concat_empty_slices_with_gaps():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    for i in [0, 4, 5, 6, 10]:
        result = ds[i:i]

        assert result.shape == (0, 3, 1, 5, 10)
        assert result.dtype == ds.dtype

        result = ds[i:i, :, :, :, :]

        assert result.shape == (0, 3, 1, 5, 10)


def test_concat_nested_gaps():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36, offset_value=10000)
    c = make_dataset("c", offset_h=72, offset_value=20000)

    ab = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    ds = open_dataset(
        concat=[ab, c],
        fill_missing_gaps=True,
    )

    assert ds.shape == (16, 3, 1, 5, 10)
    assert ds.missing == {4, 5, 10, 11}

    np.testing.assert_array_equal(ds[0:4], a[:])
    np.testing.assert_array_equal(ds[6:10], b[:])
    np.testing.assert_array_equal(ds[12:16], c[:])


def test_concat_existing_missing_and_gaps():

    a = open_dataset(
        make_dataset("a"),
        set_missing_base_dates=[1],
    )

    b = open_dataset(
        make_dataset("b", offset_h=36),
        set_missing_base_dates=[2],
    )

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    assert ds.missing == {1, 4, 5, 8}


def test_concat_base_subset_with_gaps():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    subset = open_dataset(
        ds,
        base_start=str(ds.base_dates[2]),
        base_end=str(ds.base_dates[7]),
    )

    assert subset.shape == (6, 3, 1, 5, 10)
    assert subset.missing == {2, 3}

    np.testing.assert_array_equal(subset.base_dates, ds.base_dates[2:8])

    np.testing.assert_array_equal(subset[0], a[2])
    np.testing.assert_array_equal(subset[4], b[0])

    with pytest.raises(MissingDateError):
        subset[2]


def test_concat_gap_preserves_date_dtype():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    assert ds.base_dates.dtype == a.base_dates.dtype


@pytest.mark.parametrize("index", [-11, 10, 100])
def test_concat_out_of_bounds(index):

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    with pytest.raises(IndexError):
        ds[index]

    with pytest.raises(IndexError):
        ds[index, :, :, :, :]


def test_concat_empty_multidimensional_slice():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    result = ds[4:4, 1, 0, 1:3, 2:6]

    assert result.shape == (0, 2, 4)
    assert result.dtype == ds.dtype


def test_join_after_concat_with_gaps():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a", variables=["a", "b", "c"])
    b = make_dataset(
        "b",
        offset_h=36,
        offset_value=10000,
        variables=["a", "b", "c"],
    )

    c = make_dataset(
        "c",
        offset_value=20000,
        variables=["d", "e"],
    )

    d = make_dataset(
        "d",
        offset_h=36,
        offset_value=30000,
        variables=["d", "e"],
    )

    ab = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    cd = open_dataset(
        concat=[c, d],
        fill_missing_gaps=True,
    )

    ds = open_dataset(ab, cd)

    assert ds.shape == (10, 5, 1, 5, 10)
    assert ds.variables == ["a", "b", "c", "d", "e"]
    assert ds.missing == {4, 5}

    np.testing.assert_array_equal(ds.base_dates, ab.base_dates)

    np.testing.assert_array_equal(
        ds[0:4],
        np.concatenate([a[:], c[:]], axis=1),
    )

    np.testing.assert_array_equal(
        ds[6:10],
        np.concatenate([b[:], d[:]], axis=1),
    )

    for i in [4, 5]:
        with pytest.raises(MissingDateError):
            ds[i]

        with pytest.raises(MissingDateError):
            ds[i, :, :, :, :]


def test_concat_after_join_with_gaps():
    from anemoi.datasets import MissingDateError

    a = make_dataset("a", variables=["a", "b", "c"])
    b = make_dataset(
        "b",
        offset_h=36,
        offset_value=10000,
        variables=["a", "b", "c"],
    )

    c = make_dataset(
        "c",
        offset_value=20000,
        variables=["d", "e"],
    )

    d = make_dataset(
        "d",
        offset_h=36,
        offset_value=30000,
        variables=["d", "e"],
    )

    ac = open_dataset(a, c)
    bd = open_dataset(b, d)

    ds = open_dataset(
        concat=[ac, bd],
        fill_missing_gaps=True,
    )

    assert ds.shape == (10, 5, 1, 5, 10)
    assert ds.variables == ["a", "b", "c", "d", "e"]
    assert ds.missing == {4, 5}

    np.testing.assert_array_equal(
        ds[0:4],
        np.concatenate([a[:], c[:]], axis=1),
    )

    np.testing.assert_array_equal(
        ds[6:10],
        np.concatenate([b[:], d[:]], axis=1),
    )

    for i in [4, 5]:
        with pytest.raises(MissingDateError):
            ds[i]

        with pytest.raises(MissingDateError):
            ds[i, :, :, :, :]


def test_join_after_concat_with_different_missing():
    from anemoi.datasets import MissingDateError

    a = open_dataset(
        make_dataset("a", variables=["a", "b", "c"]),
        set_missing_base_dates=[1],
    )

    b = make_dataset(
        "b",
        offset_h=36,
        offset_value=10000,
        variables=["a", "b", "c"],
    )

    c = make_dataset(
        "c",
        offset_value=20000,
        variables=["d", "e"],
    )

    d = open_dataset(
        make_dataset(
            "d",
            offset_h=36,
            offset_value=30000,
            variables=["d", "e"],
        ),
        set_missing_base_dates=[2],
    )

    ab = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    cd = open_dataset(
        concat=[c, d],
        fill_missing_gaps=True,
    )

    ds = open_dataset(ab, cd)

    assert ds.missing == {1, 4, 5, 8}

    for i in [0, 2, 3, 6, 7, 9]:
        np.testing.assert_array_equal(
            ds[i],
            np.concatenate([ab[i], cd[i]], axis=0),
        )

    for i in ds.missing:
        with pytest.raises(MissingDateError):
            ds[i]


def test_concat_gap_metadata():

    a = make_dataset("a")
    b = make_dataset("b", offset_h=36)

    ds = open_dataset(
        concat=[a, b],
        fill_missing_gaps=True,
    )

    metadata = ds.metadata()

    assert isinstance(metadata, dict)

    # Traverse the tree, including the virtual missing segment.
    assert ds.tree() is not None

    assert ds.base_start_date == a.base_dates[0]
    assert ds.base_end_date == b.base_dates[-1]


def test_concat_adjust_variables():

    a = make_dataset(
        "a",
        variables=["a", "b", "c"],
    )

    b = make_dataset(
        "b",
        offset_h=24,
        offset_value=10000,
        variables=["b", "c", "d"],
    )

    ds = open_dataset(
        concat=[a, b],
        adjust="variables",
    )

    assert ds.variables == ["b", "c"]
    assert ds.shape == (8, 2, 1, 5, 10)

    expected = np.concatenate(
        [a[:, 1:3], b[:, 0:2]],
        axis=0,
    )

    np.testing.assert_array_equal(ds[:], expected)

    np.testing.assert_array_equal(
        ds.base_dates,
        np.concatenate([a.base_dates, b.base_dates]),
    )


def test_concat_adjust_steps():

    a = make_dataset("a")

    b = make_dataset(
        "b",
        offset_h=24,
        offset_value=10000,
    )

    b_subset = open_dataset(
        b,
        steps=[6, 18, 30],
    )

    ds = open_dataset(
        concat=[a, b_subset],
        adjust="frequency",
    )

    assert ds.shape == (8, 3, 1, 3, 10)

    assert ds.base_frequency == datetime.timedelta(hours=6)
    assert ds.step_frequency == datetime.timedelta(hours=12)

    np.testing.assert_array_equal(
        ds.steps,
        b_subset.steps,
    )

    expected = np.concatenate(
        [a[:][:, :, :, [0, 2, 4], :], b_subset[:]],
        axis=0,
    )

    np.testing.assert_array_equal(ds[:], expected)


def test_concat_adjust_variables_and_frequency():

    a = make_dataset(
        "a",
        variables=["a", "b", "c"],
    )

    b = make_dataset(
        "b",
        offset_h=24,
        offset_value=10000,
        variables=["b", "c", "d"],
    )

    b_subset = open_dataset(
        b,
        steps=[6, 18, 30],
    )

    ds = open_dataset(
        concat=[a, b_subset],
        adjust=["variables", "frequency"],
    )

    assert ds.shape == (8, 2, 1, 3, 10)
    assert ds.variables == ["b", "c"]

    np.testing.assert_array_equal(
        ds.steps,
        b_subset.steps,
    )

    np.testing.assert_array_equal(
        ds.base_dates,
        np.concatenate([a.base_dates, b.base_dates]),
    )

    expected = np.concatenate(
        [
            a[:][:, 1:3, :, :, :][:, :, :, [0, 2, 4], :],
            b_subset[:][:, 0:2, :, :, :],
        ],
        axis=0,
    )

    np.testing.assert_array_equal(ds[:], expected)


def test_concat_adjust_rejects_disjoint_steps():

    a = open_dataset(
        make_dataset("a"),
        steps=[6, 18, 30],
    )

    b = open_dataset(
        make_dataset("b", offset_h=24),
        steps=[12, 24],
    )

    with pytest.raises(ValueError, match="common.*steps"):
        open_dataset(
            concat=[a, b],
            adjust=["variables", "frequency"],
        )


@pytest.mark.parametrize("adjust_first", [True, False])
def test_concat_adjust_base_frequency(adjust_first):

    a = make_dataset("a")
    b = make_dataset("b", offset_h=24, offset_value=10000)

    expected = np.concatenate([a[::2], b[::2]], axis=0)

    if adjust_first:
        a = open_dataset(a, base_frequency="12h")
    else:
        b = open_dataset(b, base_frequency="12h")

    ds = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    assert ds.base_frequency == datetime.timedelta(hours=12)
    assert ds.step_frequency == datetime.timedelta(hours=6)

    assert ds.shape == (4, 3, 1, 5, 10)

    np.testing.assert_array_equal(ds[:], expected)

    expected_dates = a.base_dates[0] + np.arange(4) * np.timedelta64(12, "h")

    np.testing.assert_array_equal(ds.base_dates, expected_dates)


@pytest.mark.parametrize("adjust", ["all", "dates", "start", "end"])
def test_concat_adjust_disjoint_base_dates(adjust):

    a = make_dataset("a")
    b = make_dataset("b", offset_h=24)

    with pytest.raises(ValueError):
        open_dataset(
            concat=[a, b],
            adjust=adjust,
        )


def test_concat_adjust_no_common_variables():

    a = make_dataset("a", variables=["a", "b", "c"])

    b = make_dataset(
        "b",
        offset_h=24,
        variables=["d", "e", "f"],
    )

    with pytest.raises(ValueError, match="No common variables"):
        open_dataset(
            concat=[a, b],
            adjust="variables",
        )


@pytest.mark.parametrize("fill", [False, True])
def test_concat_rejects_reversed_order(fill):

    a = make_dataset("a")
    b = make_dataset("b", offset_h=-24)

    with pytest.raises(ValueError):
        open_dataset(
            concat=[a, b],
            fill_missing_gaps=fill,
        )


def make_temporal_dataset(
    name,
    start,
    n_dates,
    base_minutes,
    n_steps,
    step_minutes,
    offset_value=0,
):
    """Build a trajectory dataset with arbitrary temporal frequencies."""

    group = make_trajectories_zarr(
        n_dates=n_dates,
        n_steps=n_steps,
        n_vars=3,
        n_cells=10,
        analytic=True,
    )

    dates = np.datetime64(start, "s") + np.arange(n_dates) * np.timedelta64(base_minutes, "m")

    steps = np.arange(1, n_steps + 1) * np.timedelta64(step_minutes, "m")

    group["base_dates"][:] = dates

    del group["steps"]

    group.create_array(
        "steps",
        data=steps,
        compressors=None,
    )

    group.attrs["frequency"] = f"{base_minutes}m"

    group["data"][:] = group["data"][:] + offset_value

    return ZarrStore.from_group(
        group,
        path=f"{name}.zarr",
    )


@pytest.mark.parametrize(
    "base_a,base_b,step_a,step_b,expected_base,expected_step",
    [
        (360, 720, 60, 180, 720, 180),
        (360, 480, 180, 300, 1440, 900),
        (180, 300, 120, 420, 900, 840),
        (420, 780, 420, 780, 5460, 5460),
        (45, 120, 45, 120, 360, 360),
    ],
)
def test_concat_adjust_both_temporal_axes(
    base_a,
    base_b,
    step_a,
    step_b,
    expected_base,
    expected_step,
):
    from datetime import timedelta

    origin = np.datetime64("2021-01-01T00:00:00")

    base_interval = np.timedelta64(expected_base, "m")

    step_interval = np.timedelta64(expected_step, "m")

    boundary = origin + 4 * base_interval

    a = make_temporal_dataset(
        name="a",
        start=origin,
        n_dates=4 * expected_base // base_a,
        base_minutes=base_a,
        n_steps=4 * expected_step // step_a,
        step_minutes=step_a,
    )

    b = make_temporal_dataset(
        name="b",
        start=boundary,
        n_dates=4 * expected_base // base_b,
        base_minutes=base_b,
        n_steps=4 * expected_step // step_b,
        step_minutes=step_b,
        offset_value=1000000,
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    expected_dates = origin + np.arange(8) * base_interval

    expected_steps = np.arange(1, 5) * step_interval

    np.testing.assert_array_equal(
        result.base_dates,
        expected_dates,
    )

    np.testing.assert_array_equal(
        result.steps,
        expected_steps,
    )

    assert result.base_frequency == timedelta(minutes=expected_base)

    assert result.step_frequency == timedelta(minutes=expected_step)

    assert result.shape == (8, 3, 1, 4, 10)

    expected_parts = []

    for dataset, base, step in [
        (a, base_a, step_a),
        (b, base_b, step_b),
    ]:
        original = dataset[:]

        date_indices = np.arange(
            0,
            len(dataset),
            expected_base // base,
        )

        step_indices = np.arange(1, 5) * (expected_step // step) - 1

        selected = np.take(
            original,
            date_indices,
            axis=0,
        )

        selected = np.take(
            selected,
            step_indices,
            axis=3,
        )

        expected_parts.append(selected)

    expected = np.concatenate(
        expected_parts,
        axis=0,
    )

    np.testing.assert_array_equal(
        result[:],
        expected,
    )

    for i in range(len(result)):
        np.testing.assert_array_equal(
            result[i],
            expected[i],
        )

    np.testing.assert_array_equal(
        result[2:6, 1:3, :, 1:3, 2:8],
        expected[2:6, 1:3, :, 1:3, 2:8],
    )


def test_concat_adjust_single_base_date_per_dataset():
    from datetime import timedelta

    a = make_temporal_dataset(
        name="a",
        start="2021-01-01T00:00:00",
        n_dates=4,
        base_minutes=360,
        n_steps=5,
        step_minutes=360,
    )

    b = make_temporal_dataset(
        name="b",
        start="2021-01-02T00:00:00",
        n_dates=3,
        base_minutes=480,
        n_steps=5,
        step_minutes=360,
        offset_value=1000000,
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    assert result.shape == (2, 3, 1, 5, 10)

    assert result.base_frequency == timedelta(hours=24)

    np.testing.assert_array_equal(
        result.base_dates,
        np.array(
            [
                "2021-01-01T00:00:00",
                "2021-01-02T00:00:00",
            ],
            dtype="datetime64[s]",
        ),
    )

    np.testing.assert_array_equal(
        result[0],
        a[0],
    )

    np.testing.assert_array_equal(
        result[1],
        b[0],
    )


def test_concat_adjust_compatible_base_phases():
    from datetime import timedelta

    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        8,
        360,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-03T02:00:00",
        6,
        480,
        5,
        360,
        offset_value=1000000,
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    expected_dates = np.array(
        [
            "2021-01-01T18:00:00",
            "2021-01-02T18:00:00",
            "2021-01-03T18:00:00",
            "2021-01-04T18:00:00",
        ],
        dtype="datetime64[s]",
    )

    np.testing.assert_array_equal(
        result.base_dates,
        expected_dates,
    )

    assert result.base_frequency == timedelta(hours=24)

    expected = np.concatenate(
        [a[:][[3, 7]], b[:][[2, 5]]],
        axis=0,
    )

    np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize("fill_missing_gaps", [False, True])
def test_concat_adjust_incompatible_base_phases(
    fill_missing_gaps,
):
    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        6,
        240,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-02T02:00:00",
        6,
        240,
        5,
        360,
    )

    with pytest.raises(
        ValueError,
        match="common temporal grid",
    ):
        open_dataset(
            concat=[a, b],
            adjust="frequency",
            fill_missing_gaps=fill_missing_gaps,
        )


def test_concat_adjust_empty_base_selection():
    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        4,
        360,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-02T08:00:00",
        2,
        480,
        5,
        360,
    )

    with pytest.raises(ValueError, match="No base dates"):
        open_dataset(
            concat=[a, b],
            adjust="frequency",
        )


def test_concat_adjust_frequency_with_gaps():
    from datetime import timedelta

    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        8,
        360,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-05T00:00:00",
        6,
        480,
        5,
        360,
        offset_value=1000000,
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
        fill_missing_gaps=True,
    )

    assert result.base_frequency == timedelta(hours=24)

    assert result.shape == (6, 3, 1, 5, 10)

    assert result.missing == {2, 3}

    expected_dates = np.arange(
        np.datetime64("2021-01-01"),
        np.datetime64("2021-01-07"),
        np.timedelta64(1, "D"),
    )

    np.testing.assert_array_equal(
        result.base_dates,
        expected_dates,
    )

    for i, dataset, j in [
        (0, a, 0),
        (1, a, 4),
        (4, b, 0),
        (5, b, 3),
    ]:
        np.testing.assert_array_equal(
            result[i],
            dataset[j],
        )


@pytest.mark.parametrize("frequency", [48, 72, 96])
def test_concat_adjust_then_base_frequency(frequency):
    from datetime import timedelta

    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        16,
        360,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-05T00:00:00",
        12,
        480,
        5,
        360,
        offset_value=1000000,
    )

    combined = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    result = open_dataset(
        combined,
        base_frequency=f"{frequency}h",
    )

    stride = frequency // 24

    assert result.base_frequency == timedelta(hours=frequency)

    np.testing.assert_array_equal(
        result.base_dates,
        combined.base_dates[::stride],
    )

    np.testing.assert_array_equal(
        result[:],
        combined[:][::stride],
    )


def test_concat_adjust_then_single_date():
    from datetime import timedelta

    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        4,
        360,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-02T00:00:00",
        3,
        480,
        5,
        360,
    )

    combined = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    result = open_dataset(
        combined,
        base_frequency="48h",
    )

    assert len(result) == 1

    assert result.base_frequency == timedelta(hours=48)

    np.testing.assert_array_equal(
        result[0],
        combined[0],
    )


def test_concat_adjust_preserves_selected_missing_dates():
    a = make_temporal_dataset(
        "a",
        "2021-01-01T00:00:00",
        8,
        360,
        5,
        360,
    )

    b = make_temporal_dataset(
        "b",
        "2021-01-03T00:00:00",
        6,
        480,
        5,
        360,
        offset_value=1000000,
    )

    a_missing = open_dataset(
        a,
        set_missing_base_dates=[
            "2021-01-01T06:00:00",
            "2021-01-02T00:00:00",
        ],
    )

    b_missing = open_dataset(
        b,
        set_missing_base_dates=[
            "2021-01-03T08:00:00",
            "2021-01-04T00:00:00",
        ],
    )

    result = open_dataset(
        concat=[a_missing, b_missing],
        adjust="frequency",
    )

    assert result.shape == (4, 3, 1, 5, 10)

    assert result.missing == {1, 3}

    np.testing.assert_array_equal(
        result[0],
        a[0],
    )

    np.testing.assert_array_equal(
        result[2],
        b[0],
    )


def make_statistics_dataset(
    name,
    offset_h,
    step_hours,
    offset_value=0,
    extra_deltas=(),
):
    """Build trajectories with stored statistics at several deltas."""
    from datetime import timedelta

    from anemoi.utils.dates import frequency_to_string

    group = make_trajectories_zarr(
        n_dates=4,
        n_steps=60 // step_hours,
        n_vars=3,
        n_cells=10,
        step_hours=list(range(step_hours, 61, step_hours)),
        analytic=True,
    )

    group["base_dates"][:] = group["base_dates"][:] + np.timedelta64(offset_h, "h")

    group["data"][:] = group["data"][:] + offset_value

    _add_statistics(
        group,
        step_frequency_h=step_hours,
    )

    data = group["data"][:]
    axes = (0, 2, 3, 4)

    for delta in extra_deltas:
        assert delta % step_hours == 0

        stride = delta // step_hours

        differences = data[..., stride:, :] - data[..., :-stride, :]

        label = frequency_to_string(timedelta(hours=delta))

        for key, values in {
            "mean": np.mean(differences, axis=axes),
            "stdev": np.std(differences, axis=axes),
            "maximum": np.max(differences, axis=axes),
            "minimum": np.min(differences, axis=axes),
        }.items():
            group.create_array(
                f"statistics_tendencies_{label}_{key}",
                data=values,
                compressors=None,
            )

    return ZarrStore.from_group(
        group,
        path=f"{name}.zarr",
    )


def assert_same_statistics(actual, expected):
    assert actual.keys() == expected.keys()

    for key in expected:
        np.testing.assert_array_equal(
            actual[key],
            expected[key],
        )


def test_concat_adjust_statistics_from_first_dataset():

    a = make_statistics_dataset(
        "a",
        0,
        3,
        extra_deltas=(15,),
    )

    b = make_statistics_dataset(
        "b",
        24,
        5,
        offset_value=1000000,
        extra_deltas=(15,),
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    assert_same_statistics(
        result.statistics,
        a.statistics,
    )

    assert not np.array_equal(
        result.statistics["mean"],
        b.statistics["mean"],
    )


def test_concat_adjust_default_tendencies():

    a = make_statistics_dataset(
        "a",
        0,
        3,
        extra_deltas=(15,),
    )

    b = make_statistics_dataset(
        "b",
        24,
        5,
        offset_value=1000000,
        extra_deltas=(15,),
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    assert result.step_frequency == datetime.timedelta(hours=15)

    assert_same_statistics(
        result.statistics_tendencies(),
        a.statistics_tendencies(15),
    )

    assert not np.array_equal(
        result.statistics_tendencies()["mean"],
        a.statistics_tendencies(3)["mean"],
    )

    assert not np.array_equal(
        result.statistics_tendencies()["mean"],
        b.statistics_tendencies(15)["mean"],
    )


def test_concat_adjust_explicit_tendencies_delta():

    a = make_statistics_dataset(
        "a",
        0,
        3,
        extra_deltas=(6, 15),
    )

    b = make_statistics_dataset(
        "b",
        24,
        5,
        extra_deltas=(15,),
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    for delta in (3, 6, 15):
        assert_same_statistics(
            result.statistics_tendencies(delta),
            a.statistics_tendencies(delta),
        )


def test_concat_adjust_missing_tendencies():

    a = make_statistics_dataset(
        "a",
        0,
        3,
    )

    b = make_statistics_dataset(
        "b",
        24,
        5,
        extra_deltas=(15,),
    )

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    assert result.step_frequency == datetime.timedelta(hours=15)

    # Ordinary statistics remain available.
    assert_same_statistics(
        result.statistics,
        a.statistics,
    )

    # Capture the original store error.
    with pytest.raises(KeyError) as original_error:
        a.statistics_tendencies(15)

    # Concatenation must propagate the same error.
    with pytest.raises(KeyError) as concat_error:
        result.statistics_tendencies()

    assert type(concat_error.value) is type(original_error.value)

    assert concat_error.value.args == (original_error.value.args)

    # An explicit available delta still works.
    assert_same_statistics(
        result.statistics_tendencies(3),
        a.statistics_tendencies(3),
    )


@pytest.mark.parametrize(
    "override_statistics,override_tendencies",
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_concat_adjust_statistics_override(
    override_statistics,
    override_tendencies,
):
    a = make_statistics_dataset(
        "a",
        0,
        3,
        extra_deltas=(15,),
    )

    b = make_statistics_dataset(
        "b",
        24,
        5,
        offset_value=1000000,
        extra_deltas=(15,),
    )

    stats_ref = make_statistics_dataset(
        "stats_ref",
        0,
        1,
        offset_value=2000000,
        extra_deltas=(15,),
    )

    tend_ref = make_statistics_dataset(
        "tend_ref",
        0,
        5,
        offset_value=3000000,
        extra_deltas=(15,),
    )

    kwargs = {}

    if override_statistics:
        kwargs["statistics"] = stats_ref

    if override_tendencies:
        kwargs["statistics_tendencies"] = tend_ref

    result = open_dataset(
        concat=[a, b],
        adjust="frequency",
        **kwargs,
    )

    expected_statistics = stats_ref if override_statistics else a

    expected_tendencies = tend_ref if override_tendencies else stats_ref if override_statistics else a

    assert result.step_frequency == datetime.timedelta(hours=15)

    assert_same_statistics(
        result.statistics,
        expected_statistics.statistics,
    )

    assert_same_statistics(
        result.statistics_tendencies(),
        expected_tendencies.statistics_tendencies(15),
    )

    original = open_dataset(
        concat=[a, b],
        adjust="frequency",
    )

    np.testing.assert_array_equal(
        result[:],
        original[:],
    )


def test_stepsubset_valid_time_envelope():
    from anemoi.datasets.usage.trajectories.subset import StepSubset

    source = make_statistics_dataset("source", 0, 3)

    # Original steps: 3h, 6h, ..., 60h.
    # Selected steps: 15h, 30h, 45h.
    result = StepSubset(source, [4, 9, 14])

    np.testing.assert_array_equal(
        result.steps,
        np.array([15, 30, 45], dtype="timedelta64[h]"),
    )

    np.testing.assert_array_equal(
        result.base_dates,
        source.base_dates,
    )

    assert result.start_date == (source.base_dates[0] + np.timedelta64(15, "h"))

    assert result.end_date == (source.base_dates[-1] + np.timedelta64(45, "h"))

    np.testing.assert_array_equal(
        result[:],
        source[:][..., [4, 9, 14], :],
    )


def test_nested_trajectory_subset_preserves_reasons():
    from anemoi.datasets.usage.trajectories.subset import Subset

    source = make_statistics_dataset("source", 0, 3)

    first = Subset(
        source,
        [0, 2, 3],
        {"base_start": "2021-01-01T00:00:00"},
    )

    second = Subset(
        first,
        [0, 1],
        {"base_end": "2021-01-01T12:00:00"},
    )

    assert second.reason == {
        "base_start": "2021-01-01T00:00:00",
        "base_end": "2021-01-01T12:00:00",
    }

    np.testing.assert_array_equal(
        second.base_dates,
        source.base_dates[[0, 2]],
    )

    np.testing.assert_array_equal(
        second[:],
        source[:][[0, 2]],
    )

    assert second.base_frequency == datetime.timedelta(hours=12)


def test_nested_trajectory_subset_clone_frequency():
    from anemoi.datasets.usage.trajectories.subset import Subset

    source = make_statistics_dataset("source", 0, 3)

    first = Subset(source, [0, 2], {"base_frequency": "12h"})

    second = Subset(first, [0], {"base_frequency": "24h"})

    cloned = second.clone(source)

    assert cloned.reason == second.reason

    assert cloned.base_frequency == second.base_frequency
    assert cloned.base_frequency == datetime.timedelta(hours=24)

    np.testing.assert_array_equal(cloned.base_dates, second.base_dates)

    np.testing.assert_array_equal(cloned[:], second[:])
