# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tendency statistics of gridded joins whose datasets do not all have them.

A typical case is a forecast dataset joined with static fields such as orography,
which are built without tendency statistics.
"""

import datetime

import numpy as np
import pytest
from test_trajectories_mix import make_gridded_zarr
from test_trajectories_mix import with_tendencies
from test_trajectories_mix import without_tendencies

from anemoi.datasets import open_dataset
from anemoi.datasets.usage.store import ZarrStore

KEYS = ("mean", "stdev", "maximum", "minimum")
SIX_HOURS = datetime.timedelta(hours=6)


def _gridded(variables: list[str], value: float | None) -> ZarrStore:
    """Gridded dataset whose 6h tendency statistics are ``value``, or which has none if ``value`` is None."""
    group = without_tendencies(make_gridded_zarr(n_dates=4, n_vars=len(variables), vars=variables))
    if value is not None:
        with_tendencies(group, "6h", value)
    return ZarrStore.from_group(group, path=f"{'-'.join(variables)}.zarr")


def test_dataset_without_tendencies_gives_nan() -> None:
    ds = open_dataset(join=[_gridded(["t", "u"], 1.0), _gridded(["oro"], None), _gridded(["q"], 2.0)])

    tendencies = ds.statistics_tendencies(SIX_HOURS)

    assert ds.variables == ["t", "u", "oro", "q"]
    for key in KEYS:
        np.testing.assert_array_equal(tendencies[key], [1.0, 1.0, np.nan, 2.0])


def test_first_dataset_without_tendencies_gives_nan() -> None:
    ds = open_dataset(join=[_gridded(["oro"], None), _gridded(["t"], 1.0)])

    tendencies = ds.statistics_tendencies(SIX_HOURS)

    for key in KEYS:
        np.testing.assert_array_equal(tendencies[key], [np.nan, 1.0])


@pytest.mark.parametrize(("first", "second", "expected"), [(1.0, None, np.nan), (None, 2.0, 2.0)])
def test_overlapping_variable_follows_the_dataset_its_data_comes_from(
    first: float | None, second: float | None, expected: float
) -> None:
    """The later dataset provides ``y``, so ``y`` takes its tendency statistics, or their absence, from it."""
    ds = open_dataset(join=[_gridded(["x", "y"], first), _gridded(["y"], second)])

    tendencies = ds.statistics_tendencies(SIX_HOURS)

    assert ds.variables == ["x", "y"]
    for key in KEYS:
        np.testing.assert_array_equal(tendencies[key], [first if first is not None else np.nan, expected])


def test_wrappers_on_top_of_the_join_apply_their_own_transform() -> None:
    join = [_gridded(["t", "u"], 1.0), _gridded(["oro"], None)]

    selected = open_dataset(join=join, select=["oro", "u"]).statistics_tendencies(SIX_HOURS)
    rescaled = open_dataset(join=join, rescale={"t": (10.0, 0.0)}).statistics_tendencies(SIX_HOURS)

    np.testing.assert_array_equal(selected["stdev"], [np.nan, 1.0])
    np.testing.assert_array_equal(rescaled["stdev"], [10.0, 1.0, np.nan])


def test_no_dataset_with_tendencies_raises() -> None:
    ds = open_dataset(join=[_gridded(["oro"], None), _gridded(["lsm"], None)])

    with pytest.raises(KeyError, match="None of the joined datasets"):
        ds.statistics_tendencies(SIX_HOURS)
