# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml
import zarr


@pytest.mark.parametrize(
    "start,end,expected",
    [
        pytest.param(
            "2021-01-01T00:00:00",
            "2021-01-01T23:59:59",
            [10.0, 20.0, 30.0, 40.0],
            id="full-day",
        ),
        pytest.param(
            "2021-01-01T06:00:00",
            "2021-01-01T12:00:00",
            [20.0, 30.0],
            id="sub-daily",
        ),
    ],
)
@pytest.mark.parametrize("finalise_parts", [1, 3])
def test_tabular_statistics_time_range(tmp_path, start, end, expected, finalise_parts):
    """Statistics must use observations within the requested interval."""

    csv_path = tmp_path / "observations.csv"
    recipe_path = tmp_path / "recipe.yaml"
    output_path = tmp_path / "observations.zarr"

    csv_path.write_text(
        "date,latitude,longitude,dbzh\n"
        "2021-01-01T00:05:35,55.0,15.0,\n"
        "2021-01-01T00:10:35,55.0,15.0,10.0\n"
        "2021-01-01T06:00:00,55.0,15.0,20.0\n"
        "2021-01-01T12:00:00,55.0,15.0,30.0\n"
        "2021-01-01T23:55:00,55.0,15.0,40.0\n"
    )

    recipe = {
        "name": "synthetic-observations",
        "description": "Tabular statistics regression test",
        "attribution": "Synthetic data",
        "licence": "CC0",
        "dates": {
            "start": "2021-01-01T00:00:00",
            "end": "2021-01-01T00:00:00",
            "frequency": "1d",
        },
        "input": {
            "csv": {
                "path": str(csv_path),
            },
        },
        "output": {
            "layout": "tabular",
            "format": "zarr2",
            "dtype": "float32",
            "sanitise": False,
            "date_indexing": "bisect",
            "rows_per_chunk": 2 if finalise_parts > 1 else 20000,
        },
        "build": {
            "group_by": 1,
            "max_fragment_size": 134217728,
            "allow_nans": True,
            "max_workers": 1,
            "validate_date_ranges": True,
        },
        "statistics": {
            "start": start,
            "end": end,
        },
    }

    recipe_path.write_text(yaml.safe_dump(recipe))

    cli = Path(sys.executable).with_name("anemoi-datasets")

    def run_cli(*args):
        result = subprocess.run(
            [str(cli), *map(str, args)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr

    if finalise_parts == 1:
        run_cli("create", recipe_path, output_path)
    else:
        run_cli("init", recipe_path, output_path)
        run_cli("load", output_path)
        run_cli("finalise", output_path, "--prepare")

        def load_part(part):
            run_cli(
                "finalise",
                output_path,
                "--load",
                "--parts",
                f"{part}/{finalise_parts}",
            )

        with ThreadPoolExecutor(max_workers=finalise_parts) as executor:
            list(
                executor.map(
                    load_part,
                    range(1, finalise_parts + 1),
                )
            )

        run_cli("finalise", output_path, "--tidy")
        run_cli("patch", output_path)

    store = zarr.open_group(str(output_path), mode="r")

    # Statistics selection must not remove observations.
    assert store["data"].shape[0] == 5

    expected = np.asarray(expected, dtype=np.float64)

    reference = {
        "mean": np.mean(expected),
        "stdev": np.std(expected),
        "minimum": np.min(expected),
        "maximum": np.max(expected),
    }

    for name, value in reference.items():
        np.testing.assert_allclose(
            store[name][:],
            [value],
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"Incorrect tabular {name}",
        )


@pytest.fixture
def irregular_dates():
    return np.array(
        [
            "2021-01-01T00:05:35",
            "2021-01-01T06:00:00",
            "2021-01-01T12:00:00",
            "2021-01-01T23:59:59",
            "2021-01-02T00:00:00",
            "2021-01-02T00:05:35",
            "2021-01-02T06:00:00",
            "2021-01-03T00:05:35",
            "2021-01-03T12:00:00",
        ],
        dtype="datetime64[s]",
    )


@pytest.mark.parametrize(
    "start,end,indices",
    [
        pytest.param(
            "2021-01-01T00:00:00",
            "2021-01-03T23:59:59",
            list(range(9)),
            id="multi-day",
        ),
        pytest.param(
            "2021-01-01T23:59:59",
            "2021-01-02T00:00:00",
            [3, 4],
            id="midnight-boundary",
        ),
        pytest.param(
            "2021-01-01T07:00:00",
            "2021-01-01T13:00:00",
            [2],
            id="between-observations",
        ),
        pytest.param(
            "2021-01-01",
            "2021-01-01",
            [0, 1, 2, 3],
            id="calendar-day",
        ),
        pytest.param(
            2021,
            2021,
            list(range(9)),
            id="calendar-year",
        ),
        pytest.param(
            "2021-01-01T12:00:00",
            "2021-01-01T12:00:00",
            [2],
            id="single-timestamp",
        ),
        pytest.param(
            "2021-01-01T06:01:00",
            "2021-01-01T06:02:00",
            [],
            id="empty-internal-interval",
        ),
        pytest.param(
            None,
            "2021-01-01T12:00:00",
            [0, 1, 2],
            id="explicit-end-only",
        ),
    ],
)
def test_tabular_statistics_boundaries(irregular_dates, start, end, indices):
    import datetime

    from anemoi.datasets.create.recipe.statistics import Statistics
    from anemoi.datasets.create.tabular.finalise import _daily_epochs

    dates = irregular_dates

    epochs = _daily_epochs(
        dates[0].astype(datetime.datetime),
        dates[-1].astype(datetime.datetime),
    )

    recipe = Statistics(start=start, end=end)

    stats_filter = recipe.tabular_statistics_filter(epochs, dates[-1])

    selected = stats_filter(dates, dates)

    np.testing.assert_array_equal(selected, dates[indices])


@pytest.mark.parametrize(
    "start,end",
    [
        pytest.param(
            "2021-01-02T12:00:00",
            "2021-01-01T12:00:00",
            id="reversed-interval",
        ),
        pytest.param(
            "2020-12-01",
            "2020-12-31",
            id="before-dataset",
        ),
        pytest.param(
            "2021-02-01",
            "2021-02-28",
            id="after-dataset",
        ),
    ],
)
def test_invalid_tabular_statistics_range(irregular_dates, start, end):
    import datetime

    from anemoi.datasets.create.recipe.statistics import Statistics
    from anemoi.datasets.create.tabular.finalise import _daily_epochs

    dates = irregular_dates

    epochs = _daily_epochs(
        dates[0].astype(datetime.datetime),
        dates[-1].astype(datetime.datetime),
    )

    recipe = Statistics(start=start, end=end)

    with pytest.raises(ValueError, match="Invalid tabular statistics date range"):
        recipe.tabular_statistics_filter(epochs, dates[-1])


@pytest.mark.parametrize(
    "start,end",
    [
        (None, None),
        ("0%", "80%"),
    ],
)
def test_tabular_relative_selection_compatibility(irregular_dates, start, end):
    import datetime

    from anemoi.datasets.create.recipe.statistics import Statistics
    from anemoi.datasets.create.tabular.finalise import _daily_epochs

    dates = irregular_dates

    epochs = _daily_epochs(
        dates[0].astype(datetime.datetime),
        dates[-1].astype(datetime.datetime),
    )

    recipe = Statistics(start=start, end=end)

    original = recipe.statistics_filter(epochs)

    corrected = recipe.tabular_statistics_filter(epochs, dates[-1])

    assert original == corrected
