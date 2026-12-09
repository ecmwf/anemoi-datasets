# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for usage-time origin tracking (``Dataset.origins()`` and the projection machinery)."""

from typing import Any

import pytest
from test_data import mockup_open_zarr
from test_trajectories import make_trajectories_zarr
from test_trajectories import open_trajectories_zarr

from anemoi.datasets import open_dataset
from anemoi.datasets.usage.gridded.projection import Projection
from anemoi.datasets.usage.gridded.projection import _combine_slices
from anemoi.datasets.usage.gridded.projection import _indices_to_slices


def _origin(variable: str, k: int = 0) -> dict:
    """The origin that the mock zarr stores record for ``variable``."""
    return {"type": "source", "name": "test", "param": variable, "k": k}


def _resolve(length: int, s: slice) -> list[int]:
    """The positions of an axis of ``length`` selected by a projection slice."""
    return list(range(length)[_combine_slices(length, slice(0, length, 1), s)])


def _check_components(ds: Any, variables: str | None = None) -> None:
    """The store regions reached by ``components()`` must be exactly the view's variables and dates.

    ``variables`` gives the expected names in the stores, when a rename makes them differ from the view's.
    """
    reached_variables = set()
    reached_dates = set()
    for p in ds.components().ensure_list():
        reached_variables.update(p.store.variables[p.slices[1]])
        reached_dates.update(p.store.dates[p.slices[0]].tolist())

    assert reached_variables == set(ds.variables if variables is None else variables)
    assert reached_dates == set(ds.dates.tolist())


def _renamed(variable: str, k: int = 0, rename: dict | None = None) -> dict:
    """The origin of ``variable`` seen through a ``rename``."""
    step = {"name": "rename", "config": {"rename": rename}, "when": "dataset-usage", "type": "filter"}
    return {"type": "pipe", "when": "dataset-usage", "steps": [_origin(variable, k), step]}


# ---------------------------------------------------------------------------
# _indices_to_slices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "indices, expected",
    [
        ([], []),
        ([3], [slice(3, 4, 1)]),
        ([0, 1, 2], [slice(0, 3, 1)]),
        ([0, 2, 4, 5, 6], [slice(0, 6, 2), slice(5, 7, 1)]),
        ([3, 1, 2], [slice(1, 4, 1)]),
    ],
)
def test_indices_to_slices(indices: list[int], expected: list[slice]) -> None:
    """Indices are compressed into runs with a constant stride."""
    assert _indices_to_slices(indices) == expected


def test_indices_to_slices_duplicates() -> None:
    """Duplicate indices are rejected."""
    with pytest.raises(AssertionError):
        _indices_to_slices([1, 1])


# ---------------------------------------------------------------------------
# _combine_slices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "length, slices",
    [
        (10, [slice(0, 10, 1)]),
        (10, [slice(2, 8, 1), slice(1, 4, 1)]),
        (10, [slice(1, 10, 2), slice(1, 5, 2)]),
        (10, [slice(0, 10, 3), slice(0, 100, 1)]),
        (10, [slice(5, 10, 1), slice(6, 8, 1)]),
    ],
)
def test_combine_slices(length: int, slices: list[slice]) -> None:
    """Composing slices is the same as applying them one after the other."""
    expected = list(range(length))
    for s in slices:
        expected = expected[s]

    assert list(range(length)[_combine_slices(length, *slices)]) == expected


@pytest.mark.parametrize(
    "s, expected",
    [
        (slice(-3, 5, 1), [0, 1, 2, 3, 4]),
        (slice(-3, 2, 1), [0, 1]),
        (slice(-3, 0, 1), []),
        (slice(-2, 5, 2), [0, 2, 4]),
        (slice(-3, 5, 2), [1, 3]),
    ],
)
def test_combine_slices_negative_bounds(s: slice, expected: list[int]) -> None:
    """Negative bounds are positions before the axis, not positions counted from the end."""
    assert _resolve(5, s) == expected


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

SIZES = [3, 5]  # join of A (3 variables) and B (5 variables)


@pytest.mark.parametrize("member", range(len(SIZES)))
@pytest.mark.parametrize("view", [slice(0, 8, 1), slice(0, 1, 1), slice(1, 8, 2), slice(4, 8, 1)])
def test_join_projection_matches_concatenated_axis(view: slice, member: int) -> None:
    """A member of a join must see exactly the joined positions that fall into it."""
    offset, n = sum(SIZES[:member]), SIZES[member]
    shifted = Projection([slice(None), view, slice(None), slice(None)]).offset(axis=1, amount=-offset).slices[1]

    expected = [i - offset for i in range(sum(SIZES))[view] if offset <= i < offset + n]
    assert _resolve(n, shifted) == expected


@pytest.mark.parametrize(
    "indices, view",
    [
        ([0, 2, 3], slice(0, 3, 1)),  # whole selection
        ([0, 2, 3], slice(2, 3, 1)),  # last kept variable only (lies in the second run)
        ([0, 2, 3], slice(0, 1, 1)),  # first kept variable only
        ([0, 2, 3], slice(1, 3, 1)),  # spans the two runs
        ([0, 2, 3], slice(3, 3, 1)),  # nothing
        ([3, 1, 2], slice(0, 1, 1)),  # reorder: the view's first variable is 3
        ([5, 0, 4, 1], slice(0, 4, 2)),  # reorder with a stride
    ],
)
def test_select_projection_matches_selected_variables(indices: list[int], view: slice) -> None:
    """A selection keeping ``indices`` must resolve to exactly the variables picked by ``view`` on top of it."""
    n = 6  # variables in the store
    projection = Projection([slice(None), view, slice(None), slice(None)]).from_indices(axis=1, indices=indices)
    resolved = [i for p in projection.ensure_list() for i in _resolve(n, p.slices[1])]

    assert sorted(resolved) == sorted(indices[view])


def test_select_below_join_projection() -> None:
    """A selection inside the second member of a join receives a shifted (negative) slice."""
    n = 6  # variables in the store
    indices = [1, 3, 4]  # the member of the join selects these
    # The joined view keeps positions 2..4 of [A (3 variables), member (3 variables)],
    # i.e. the last variable of A and the first two of the member.
    shifted = Projection([slice(None), slice(2, 5, 1), slice(None), slice(None)]).offset(axis=1, amount=-3)
    projection = shifted.from_indices(axis=1, indices=indices)
    resolved = [i for p in projection.ensure_list() for i in _resolve(n, p.slices[1])]

    assert sorted(resolved) == [1, 3]


# ---------------------------------------------------------------------------
# Dataset.origins(), variables_origins() and components()
#
# Stacked selections or date subsets are merged into one wrapper by
# ``mutate()``; they stay stacked only with another wrapper in between,
# such as a ``rename`` or a ``join``.
# ---------------------------------------------------------------------------


@mockup_open_zarr
def test_origins_simple() -> None:
    """Each variable reports the origin stored in the dataset."""
    ds = open_dataset("test-2021-2021-6h-o96-abcd")

    assert ds.origins() == {v: [_origin(v)] for v in "abcd"}
    _check_components(ds)


@mockup_open_zarr
def test_origins_join() -> None:
    """A join reports the variables of all its members (of different sizes)."""
    ds = open_dataset(["test-2021-2021-6h-o96-abc-1", "test-2021-2021-6h-o96-defgh-2"])

    assert ds.origins() == {v: [_origin(v, 1 if v in "abc" else 2)] for v in "abcdefgh"}
    _check_components(ds)


@mockup_open_zarr
def test_origins_join_select() -> None:
    """A selection on top of a join reaches the selected variables in each member."""
    ds = open_dataset(["test-2021-2021-6h-o96-abcd-1", "test-2021-2021-6h-o96-efgh-2"], select=["b", "f", "g"])

    assert ds.origins() == {"b": [_origin("b", 1)], "f": [_origin("f", 2)], "g": [_origin("g", 2)]}
    _check_components(ds)


@mockup_open_zarr
def test_origins_join_member_select() -> None:
    """A selection inside the second member of a join."""
    ds = open_dataset(
        [
            "test-2021-2021-6h-o96-abcd-1",
            {"dataset": "test-2021-2021-6h-o96-efgh-2", "select": ["e", "g", "h"]},
        ],
        select=["d", "e", "g"],
    )

    assert ds.origins() == {"d": [_origin("d", 1)], "e": [_origin("e", 2)], "g": [_origin("g", 2)]}
    _check_components(ds)


@mockup_open_zarr
def test_origins_select_drop() -> None:
    """A drop on top of a non-contiguous selection."""
    rename = {"a": "x"}
    ds = open_dataset(open_dataset("test-2021-2021-6h-o96-abcd", select=["a", "c", "d"], rename=rename), drop=["d"])

    assert ds.origins() == {"x": [_renamed("a", rename=rename)], "c": [_renamed("c", rename=rename)]}
    _check_components(ds, variables="ac")


@mockup_open_zarr
def test_origins_reorder_select() -> None:
    """A selection on top of a reordering."""
    rename = {"b": "y"}
    ds = open_dataset(
        open_dataset("test-2021-2021-6h-o96-abcd", reorder=["d", "c", "b", "a"], rename=rename), select=["d"]
    )

    assert ds.origins() == {"d": [_renamed("d", rename=rename)]}
    _check_components(ds)


@mockup_open_zarr
def test_origins_concat() -> None:
    """A concat reports the origin of every period."""
    ds = open_dataset(["test-2021-2021-6h-o96-abcd-1", "test-2022-2022-6h-o96-abcd-2"])

    assert ds.origins() == {v: [_origin(v, 1), _origin(v, 2)] for v in "abcd"}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(start="2021-01-01", end="2021-01-31"),
        dict(frequency="12h"),
        dict(start="2021-02-01", end="2021-03-31", frequency="18h"),
    ],
)
@mockup_open_zarr
def test_components_dates(kwargs: dict) -> None:
    """Date subsets (possibly stacked) resolve to exactly the dates of the view."""
    ds = open_dataset("test-2021-2021-6h-o96-abcd", **kwargs)
    _check_components(ds)


@mockup_open_zarr
def test_components_stacked_dates() -> None:
    """A date subset on top of another date subset."""
    ds = open_dataset(
        open_dataset("test-2021-2021-6h-o96-abcd", frequency="12h", rename={"a": "x"}),
        start="2021-06-01",
        end="2021-06-30",
    )
    _check_components(ds, variables="abcd")


@mockup_open_zarr
def test_origins_rename() -> None:
    """A rename appears as a usage-time step, under the new name."""
    rename = {"a": "x"}
    ds = open_dataset("test-2021-2021-6h-o96-abcd", rename=rename)

    expected = {v: [_renamed(v, rename=rename)] for v in "bcd"}
    expected["x"] = [_renamed("a", rename=rename)]

    assert ds.origins() == expected


@mockup_open_zarr
def test_variables_origins() -> None:
    """The compressed representation indexes every variable into the origin and dataset tables."""
    ds = open_dataset(["test-2021-2021-6h-o96-abc-1", "test-2021-2021-6h-o96-defgh-2"])
    result = ds.variables_origins()

    assert result["version"] == "1"
    assert len(result["datasets"]) == 2
    assert set(result["variables"]) == set("abcdefgh")
    for v, (origin_index, dataset_index) in result["variables"].items():
        k = 1 if v in "abc" else 2
        assert result["origins"][origin_index] == _origin(v, k)
        assert result["datasets"][dataset_index].endswith(f"-{k}.zarr")


@pytest.mark.parametrize(
    "kwargs, wrapper",
    [
        (dict(interpolate_frequency="3h"), "InterpolateFrequency"),
        (dict(statistics="test-2021-2021-6h-o96-abcd"), "Statistics"),
    ],
)
@mockup_open_zarr
def test_origins_not_supported_for_wrapper(kwargs: dict, wrapper: str) -> None:
    """Wrappers that do not describe their usage-time step are reported, not skipped."""
    ds = open_dataset("test-2021-2021-6h-o96-abcd", **kwargs)

    with pytest.raises(NotImplementedError, match=f"not implemented for `{wrapper}`"):
        ds.origins()


def test_origins_not_supported_for_other_layouts() -> None:
    """Origin tracking is only implemented for gridded datasets."""
    ds = open_trajectories_zarr(make_trajectories_zarr())

    with pytest.raises(NotImplementedError, match="only supported for gridded datasets"):
        ds.origins()
