# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Build a trajectories dataset with 10-minute steps from a forecast source and forcings."""

import datetime

import earthkit.data as ekd
import numpy as np
import yaml

from anemoi.datasets import open_dataset
from anemoi.datasets.create.sources.mars.source import MarsSource
from anemoi.datasets.create.tasks import run_task

LATS = np.array([10.0, 10.0, 0.0, 0.0])
LONS = np.array([0.0, 10.0, 0.0, 10.0])
VARIABLES = ["a", "b"]


def _value(variable: str, basetime: datetime.datetime, step: datetime.timedelta) -> float:
    """Unique value per (variable, basetime, step), to check where each field lands."""
    return VARIABLES.index(variable) * 10_000 + basetime.hour * 100 + step.total_seconds() / 60


def _forecast_fields(self, argument):
    """Return fields at whatever (basetime, step) is asked for, as a plugin source would."""
    fields = []
    for valid_time, basetime in argument:
        step = valid_time - basetime
        for name in VARIABLES:
            fields.append(
                {
                    "data": {"values": np.full(LATS.shape, _value(name, basetime, step))},
                    "time": {"base_datetime": basetime, "step": step},
                    "parameter": {"variable": name, "units": "1"},
                    "geography": {"latitudes": LATS, "longitudes": LONS},
                }
            )
    return ekd.from_source("list-of-dicts", fields).to_fieldlist()


def _cos_local_time(valid_time: datetime.datetime) -> np.ndarray:
    """Expected ``cos_local_time`` forcing at the exact valid time."""
    hours = valid_time.hour + valid_time.minute / 60
    return np.cos((LONS / 15 + hours) % 24 / 24 * 2 * np.pi)


def test_trajectories_with_10_minute_steps(tmp_path, monkeypatch):
    # Stand-in for a forecast source with 10-minute output (e.g. a plugin reading
    # model files): a registered source name is reused because the recipe schema
    # is built once from the registered sources, so one defined here may be unknown.
    monkeypatch.setattr(MarsSource, "execute_forecast_dates", _forecast_fields)

    recipe = {
        "base_dates": {"start": "2021-01-01T00:00", "end": "2021-01-01T06:00", "frequency": "3h"},
        "steps": {"start": "0h", "end": "1h", "frequency": "10m"},
        "input": {
            "join": [
                {"mars": {"param": VARIABLES}},
                {"forcings": {"template": "${input.join.0.mars}", "param": ["cos_local_time"]}},
            ]
        },
        "output": {"layout": "trajectories"},
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    path = str(tmp_path / "traj.zarr")

    run_task("init", recipe=str(recipe_path), path=path, overwrite=True)
    run_task("load", path=path)
    run_task("finalise", path=path)

    ds = open_dataset(path)
    basetimes = [datetime.datetime(2021, 1, 1, h) for h in (0, 3, 6)]
    steps = [datetime.timedelta(minutes=m) for m in range(0, 61, 10)]

    assert sorted(ds.variables) == sorted(VARIABLES + ["cos_local_time"])
    assert ds.shape == (len(basetimes), len(ds.variables), 1, len(steps), len(LATS))
    assert list(ds.steps) == [np.timedelta64(int(s.total_seconds()), "s") for s in steps]
    assert ds.step_frequency == datetime.timedelta(minutes=10)

    data = ds[:]
    forcing = ds.variables.index("cos_local_time")
    for b, basetime in enumerate(basetimes):
        for s, step in enumerate(steps):
            for name in VARIABLES:
                np.testing.assert_array_equal(data[b, ds.variables.index(name), 0, s], _value(name, basetime, step))
            # Forcings follow the 10-minute steps, not the hour below.
            np.testing.assert_allclose(data[b, forcing, 0, s], _cos_local_time(basetime + step), atol=1e-6)

    # Selecting sub-hourly steps when opening the dataset.
    minutes = lambda d: (np.asarray(d.steps) / np.timedelta64(1, "m")).astype(int).tolist()  # noqa: E731
    assert minutes(open_dataset(path, steps=["10m", "30m", 1])) == [10, 30, 60]
    assert minutes(open_dataset(path, step_end="30m")) == [0, 10, 20, 30]
    assert minutes(open_dataset(path, step_frequency="30m")) == [0, 30, 60]

    single = open_dataset(path, step="20m")
    assert single.shape == (len(basetimes), len(ds.variables), 1, len(LATS))
    a = ds.variables.index("a")
    np.testing.assert_array_equal(single[1, a, 0], _value("a", basetimes[1], datetime.timedelta(minutes=20)))
