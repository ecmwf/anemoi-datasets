# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

import datetime
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from anemoi.datasets import MissingDateError, open_dataset
from anemoi.datasets.compat import zarr_open, zarr_version
from anemoi.datasets.create.source import Source
from anemoi.datasets.create.sources import source_registry
from anemoi.datasets.create.sources.xarray import XArrayFieldList
from anemoi.datasets.create.tasks import run_task
from anemoi.datasets.misc.testing import default_test_indexing
from anemoi.datasets.misc.validate import validate_dataset
from anemoi.datasets.usage.gridded.select import Select
from anemoi.datasets.usage.gridded.static import StaticBroadcast, StaticJoin
from anemoi.datasets.usage.gridded.store import GriddedZarr

# ---------------------------------------------------------------------------
# Helpers for building synthetic Zarr stores directly (reading-side tests)
# ---------------------------------------------------------------------------


def _build_zarr_with_static(
    path: Path,
    *,
    n_dates: int = 8,
    dyn_vars: list[str] | None = None,
    static_vars: list[str] | None = None,
    all_variables: list[str] | None = None,
    n_ens: int = 1,
    n_grid: int = 12,
    missing_indices: list[int] | None = None,
    with_tendencies: bool = True,
    with_origins: bool = False,
    zarr_format: int = 2,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Create a gridded Zarr store with a nested ``static/`` subgroup.

    Returns the expected full dense array ``(n_dates, n_all, n_ens, n_grid)``
    in ``all_variables`` (or ``dyn_vars + static_vars``) order, plus expected
    per-variable statistics.
    """
    dyn_vars = dyn_vars or ["precip", "temp"]
    static_vars = static_vars or ["elevation"]
    missing_indices = missing_indices or []

    rng = np.random.default_rng(12345)
    dyn_data = rng.standard_normal((n_dates, len(dyn_vars), n_ens, n_grid)).astype(np.float32)
    static_data = rng.uniform(100.0, 2000.0, size=(1, len(static_vars), n_ens, n_grid)).astype(np.float32)

    for idx in missing_indices:
        dyn_data[idx] = np.nan

    start = np.datetime64("2022-01-01T00:00:00", "s")
    dates = start + np.arange(n_dates) * np.timedelta64(1, "h")
    lats = np.linspace(45.0, 48.0, n_grid, dtype=np.float64)
    lons = np.linspace(6.0, 10.0, n_grid, dtype=np.float64)

    root = zarr_open(str(path), "w", zarr_format=zarr_format)
    root.create_array("data", data=dyn_data, chunks=(4, len(dyn_vars), n_ens, n_grid))
    root.create_array("dates", data=dates)
    root.create_array("latitudes", data=lats)
    root.create_array("longitudes", data=lons)

    # Dynamic stats (computed on valid rows)
    valid_mask = np.ones(n_dates, dtype=bool)
    for idx in missing_indices:
        valid_mask[idx] = False
    valid_dyn = dyn_data[valid_mask].astype(np.float64)
    dyn_stats = {
        "mean": np.nanmean(valid_dyn, axis=(0, 2, 3)),
        "stdev": np.nanstd(valid_dyn, axis=(0, 2, 3)),
        "minimum": np.nanmin(valid_dyn, axis=(0, 2, 3)),
        "maximum": np.nanmax(valid_dyn, axis=(0, 2, 3)),
    }
    for k, v in dyn_stats.items():
        root.create_array(k, data=v)

    if with_tendencies:
        diff = dyn_data[1:].astype(np.float64) - dyn_data[:-1].astype(np.float64)
        for k, fn in (
            ("mean", np.nanmean),
            ("stdev", np.nanstd),
            ("minimum", np.nanmin),
            ("maximum", np.nanmax),
        ):
            root.create_array(f"statistics_tendencies_1h_{k}", data=fn(diff, axis=(0, 2, 3)))

    root.attrs.update(
        {
            "version": "0.22",
            "layout": "gridded",
            "variables": dyn_vars,
            "variables_metadata": {v: {"units": "kg m-2"} for v in dyn_vars},
            "constant_fields": [],
            "resolution": "1km",
            "field_shape": [3, 4],
            "frequency": "1h",
            "start_date": str(dates[0]),
            "end_date": str(dates[-1]),
            "missing_dates": [str(dates[i]) for i in missing_indices],
            "dtype": "float32",
            "shape": list(dyn_data.shape),
            "chunks": list(root["data"].chunks),
        }
    )
    if all_variables is not None:
        root.attrs["all_variables"] = all_variables
    if with_origins:
        root.attrs["origins"] = {
            "version": 1,
            "origins": [{"variables": dyn_vars, "origin": {"type": "source", "name": "dyn-src"}}],
        }

    # Static subgroup
    static_group = root.create_group("static")
    static_group.create_array("data", data=static_data, chunks=static_data.shape)
    static_f64 = static_data.astype(np.float64)
    static_stats = {
        "mean": np.nanmean(static_f64, axis=(0, 2, 3)),
        "stdev": np.nanstd(static_f64, axis=(0, 2, 3)),
        "minimum": np.nanmin(static_f64, axis=(0, 2, 3)),
        "maximum": np.nanmax(static_f64, axis=(0, 2, 3)),
    }
    for k, v in static_stats.items():
        static_group.create_array(k, data=v)

    static_group.attrs.update(
        {
            "layout": "gridded",
            "variables": static_vars,
            "variables_metadata": {v: {"units": "m", "constant_in_time": True} for v in static_vars},
            "constant_fields": sorted(static_vars),
            "resolution": "1km",
            "field_shape": [3, 4],
            "dtype": "float32",
            "shape": list(static_data.shape),
            "chunks": list(static_group["data"].chunks),
        }
    )
    if with_origins:
        static_group.attrs["origins"] = {
            "version": 1,
            "origins": [{"variables": static_vars, "origin": {"type": "source", "name": "static-src"}}],
        }

    # Build expected dense array & stats in logical variable order
    joined_vars = dyn_vars + static_vars
    joined_dense = np.concatenate([dyn_data, np.broadcast_to(static_data, (n_dates,) + static_data.shape[1:])], axis=1)
    joined_stats = {k: np.concatenate([dyn_stats[k], static_stats[k]], axis=0) for k in dyn_stats}

    if all_variables is not None:
        order = [joined_vars.index(v) for v in all_variables]
        expected_dense = joined_dense[:, order]
        expected_stats = {k: v[order] for k, v in joined_stats.items()}
    else:
        expected_dense = joined_dense
        expected_stats = joined_stats

    return expected_dense, expected_stats


# ---------------------------------------------------------------------------
# Reading-side unit tests: StaticBroadcast
# ---------------------------------------------------------------------------


def test_static_broadcast_validation(tmp_path: Path) -> None:
    path = tmp_path / "ds.zarr"
    _build_zarr_with_static(path, n_dates=6, n_ens=1, n_grid=12)
    root = zarr_open(str(path), "r")
    dyn = GriddedZarr(root, str(path))

    # Wrong time dimension (!= 1)
    bad_time = zarr_open(str(tmp_path / "bad_time.zarr"), "w")
    bad_time.create_array("data", data=np.zeros((2, 1, 1, 12), dtype=np.float32))
    bad_time.attrs["variables"] = ["elevation"]
    with pytest.raises(ValueError, match="time dimension 1"):
        StaticBroadcast(GriddedZarr(bad_time), reference_ds=dyn)

    # Wrong spatial/ensemble shape
    bad_grid = zarr_open(str(tmp_path / "bad_grid.zarr"), "w")
    bad_grid.create_array("data", data=np.zeros((1, 1, 1, 8), dtype=np.float32))
    bad_grid.attrs["variables"] = ["elevation"]
    with pytest.raises(ValueError, match="does not match"):
        StaticBroadcast(GriddedZarr(bad_grid), reference_ds=dyn)


def test_static_broadcast_indexing_and_zero_copy(tmp_path: Path) -> None:
    path = tmp_path / "ds.zarr"
    _build_zarr_with_static(path, n_dates=8, static_vars=["elev", "lsm"], n_ens=2, n_grid=12)
    root = zarr_open(str(path), "r")
    dyn = GriddedZarr(root, str(path))
    static_raw = GriddedZarr(root["static"], f"{path}/static")
    sb = StaticBroadcast(static_raw, reference_ds=dyn)

    raw_0 = np.asarray(static_raw[0])  # (2, 2, 12)
    full = np.broadcast_to(raw_0[None, ...], (8, 2, 2, 12))

    assert len(sb) == 8
    assert sb.shape == (8, 2, 2, 12)
    assert sb.dtype == np.float32
    assert sb.variables == ["elev", "lsm"]
    assert sb.constant_fields == ["elev", "lsm"]
    assert sb.field_shape == (3, 4)

    # Single integer indices (positive and negative)
    np.testing.assert_array_equal(sb[0], full[0])
    np.testing.assert_array_equal(sb[7], full[7])
    np.testing.assert_array_equal(sb[-1], full[-1])
    np.testing.assert_array_equal(sb[-8], full[-8])

    with pytest.raises(IndexError):
        _ = sb[8]
    with pytest.raises(IndexError):
        _ = sb[-9]

    # Slice returns zero-copy broadcast view (stride 0 along time axis)
    sl = sb[1:6:2]
    np.testing.assert_array_equal(sl, full[1:6:2])
    assert sl.strides[0] == 0

    # Empty slice
    empty = sb[0:0]
    assert empty.shape == (0, 2, 2, 12)

    # Ellipsis indexing
    np.testing.assert_array_equal(sb[...], full)
    np.testing.assert_array_equal(sb[..., 3:7], full[..., 3:7])
    np.testing.assert_array_equal(sb[2, ..., 5], full[2, ..., 5])

    # Tuple indexing including scalar and 1D time slice
    np.testing.assert_array_equal(sb[0:4, 1, 0, :5], full[0:4, 1, 0, :5])
    np.testing.assert_array_equal(sb[3, 1, 0, 5], full[3, 1, 0, 5])
    np.testing.assert_array_equal(sb[0:3, 1, 0, 5], full[0:3, 1, 0, 5])

    # List / ndarray time indices
    np.testing.assert_array_equal(sb[[0, 2, 7]], full[[0, 2, 7]])
    np.testing.assert_array_equal(sb[np.array([1, 5]), 0], full[np.array([1, 5]), 0])
    with pytest.raises(IndexError):
        _ = sb[[0, 99]]

    # Boolean mask
    mask = np.array([True, False, True, False, False, True, False, False])
    np.testing.assert_array_equal(sb[mask], full[mask])
    with pytest.raises(IndexError):
        _ = sb[np.array([True, False])]

    # Tendencies are float64 zeros
    for delta in (None, 1, "6h", datetime.timedelta(hours=12)):
        tend = sb.statistics_tendencies(delta)
        assert set(tend) == {"mean", "stdev", "minimum", "maximum"}
        for arr in tend.values():
            assert arr.dtype == np.float64
            np.testing.assert_array_equal(arr, np.zeros(2, dtype=np.float64))


def test_static_broadcast_pickle_drops_cache(tmp_path: Path) -> None:
    path = tmp_path / "ds.zarr"
    _build_zarr_with_static(path, n_dates=4)
    root = zarr_open(str(path), "r")
    dyn = GriddedZarr(root, str(path))
    static_raw = GriddedZarr(root["static"], f"{path}/static")
    sb = StaticBroadcast(static_raw, reference_ds=dyn)

    # Populate cached array
    arr_before = sb[0]
    assert "_static_array" in sb.__dict__

    # Pickle / unpickle (simulates DataLoader worker spawn)
    data = pickle.dumps(sb)
    sb2 = pickle.loads(data)
    assert "_static_array" not in sb2.__dict__

    # Reloads lazily and produces identical values
    np.testing.assert_array_equal(sb2[0], arr_before)
    assert "_static_array" in sb2.__dict__


# ---------------------------------------------------------------------------
# Reading-side integration tests: open_dataset auto-join, wrappers, formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zarr_format", [2, 3] if zarr_version >= 3 else [2])
def test_open_dataset_auto_join_and_reorder(tmp_path: Path, zarr_format: int) -> None:
    path = tmp_path / f"auto_join_v{zarr_format}.zarr"
    all_vars = ["elevation", "precip", "temp"]
    expected_dense, expected_stats = _build_zarr_with_static(
        path,
        n_dates=10,
        dyn_vars=["precip", "temp"],
        static_vars=["elevation"],
        all_variables=all_vars,
        with_tendencies=True,
        with_origins=True,
        zarr_format=zarr_format,
    )

    ds = open_dataset(str(path))
    assert isinstance(ds, Select)
    assert ds.variables == all_vars
    assert ds.shape == expected_dense.shape
    assert ds.constant_fields == ["elevation"]
    assert ds.typed_variables["elevation"].is_constant_in_time is True
    assert ds.layout == "gridded"

    # Full indexing matches expected dense array
    np.testing.assert_array_equal(ds[:], expected_dense)
    for i in range(len(ds)):
        np.testing.assert_array_equal(ds[i], expected_dense[i])
    np.testing.assert_array_equal(ds[2:7, :, 0, 1:5], expected_dense[2:7, :, 0, 1:5])

    # Statistics match
    for k, exp in expected_stats.items():
        np.testing.assert_allclose(ds.statistics[k], exp, rtol=1e-6)

    # Tendencies: elevation is 0, dynamic vars match root
    tend = ds.statistics_tendencies()
    for k in ("mean", "stdev", "minimum", "maximum"):
        assert tend[k].shape == (3,)
        assert tend[k][0] == 0.0

    # Metadata, supporting_arrays, tree, source, origins
    md = ds.metadata()
    assert md["variables"] == all_vars
    sup = ds.supporting_arrays()
    assert "latitudes" in sup and "longitudes" in sup
    assert ds.tree() is not None
    assert ds.source(0) is not None
    names: set[str] = set()
    ds.get_dataset_names(names)
    assert names == {f"auto_join_v{zarr_format}"}

    origins = ds.origins()
    assert set(origins) == set(all_vars)

    # Standard anemoi-datasets indexing & validation harness
    default_test_indexing(ds)
    validate_dataset(ds, detailed=False)

    # Opening via zarr.Group directly produces identical result
    ds_group = open_dataset(zarr_open(str(path), "r"))
    assert ds_group.variables == all_vars
    np.testing.assert_array_equal(ds_group[:], expected_dense)


def test_open_dataset_without_all_variables_uses_static_join(tmp_path: Path) -> None:
    path = tmp_path / "no_all_vars.zarr"
    expected_dense, _ = _build_zarr_with_static(
        path,
        n_dates=6,
        dyn_vars=["precip"],
        static_vars=["elevation"],
        all_variables=None,
    )

    ds = open_dataset(str(path))
    assert isinstance(ds, StaticJoin)
    assert ds.variables == ["precip", "elevation"]
    np.testing.assert_array_equal(ds[:], expected_dense)


def test_open_dataset_wrappers_and_missing_dates(tmp_path: Path) -> None:
    path = tmp_path / "missing_static.zarr"
    all_vars = ["elevation", "precip"]
    expected_dense, _ = _build_zarr_with_static(
        path,
        n_dates=10,
        dyn_vars=["precip"],
        static_vars=["elevation"],
        all_variables=all_vars,
        missing_indices=[3, 4],
        with_tendencies=True,
    )

    ds = open_dataset(str(path))
    assert ds.missing == {3, 4}
    assert ds.constant_fields == ["elevation"]

    # Missing dates raise MissingDateError
    with pytest.raises(MissingDateError):
        _ = ds[3]
    with pytest.raises(MissingDateError):
        _ = ds[2:5]

    # Non-missing dates return exact values
    np.testing.assert_array_equal(ds[0], expected_dense[0])
    np.testing.assert_array_equal(ds[5:8], expected_dense[5:8])

    # fill_missing_dates="closest" works cleanly for both dynamic and static
    ds_filled = open_dataset(str(path), fill_missing_dates="closest")
    assert ds_filled.missing == set()
    row3 = ds_filled[3]
    np.testing.assert_array_equal(row3[0], expected_dense[0, 0])  # static elevation unchanged
    assert not np.isnan(row3[1]).any()

    # select only static, select only dynamic, drop, start/end, frequency, rename
    ds_static_only = open_dataset(str(path), select=["elevation"])
    assert ds_static_only.variables == ["elevation"]
    assert ds_static_only.constant_fields == ["elevation"]
    np.testing.assert_array_equal(ds_static_only[0], expected_dense[0, :1])

    ds_dyn_only = open_dataset(str(path), drop=["elevation"])
    assert ds_dyn_only.variables == ["precip"]
    assert ds_dyn_only.constant_fields == []
    np.testing.assert_array_equal(ds_dyn_only[0], expected_dense[0, 1:])

    ds_sub = open_dataset(str(path), start="2022-01-01T05:00:00", end="2022-01-01T09:00:00", frequency="2h")
    assert len(ds_sub) == 3
    np.testing.assert_array_equal(ds_sub[:], expected_dense[5:10:2])

    ds_renamed = open_dataset(str(path), rename={"elevation": "orog"})
    assert ds_renamed.variables == ["orog", "precip"]


# ---------------------------------------------------------------------------
# Creation-side end-to-end tests
# ---------------------------------------------------------------------------


_CALL_COUNTER: dict[str, int] = {}


@source_registry.register("test_counting_static")
class _CountingStaticSource(Source):
    """Test source producing a 2D constant field and counting execute() calls."""

    def __init__(self, context: Any, key: str, param: str = "elevation", shape: tuple[int, int] = (4, 5)) -> None:
        super().__init__(context)
        self.key = key
        self.param = param
        self.shape = tuple(shape)

    def execute(self, argument: Any) -> Any:
        _CALL_COUNTER[self.key] = _CALL_COUNTER.get(self.key, 0) + 1
        ny, nx = self.shape
        y = np.arange(ny, dtype=np.float64) * 1000.0
        x = np.arange(nx, dtype=np.float64) * 1000.0
        lat = np.linspace(46.0, 47.0, ny)[:, None] * np.ones((1, nx))
        lon = np.ones((ny, 1)) * np.linspace(7.0, 9.0, nx)[None, :]
        vals = (np.arange(ny * nx, dtype=np.float32).reshape(ny, nx) * 10.0) + 500.0
        ds = xr.Dataset(
            data_vars={self.param: (("y", "x"), vals, {"units": "m"})},
            coords={
                "y": ("y", y, {"standard_name": "projection_y_coordinate", "units": "m"}),
                "x": ("x", x, {"standard_name": "projection_x_coordinate", "units": "m"}),
                "lat": (("y", "x"), lat, {"standard_name": "latitude", "units": "degrees_north"}),
                "lon": (("y", "x"), lon, {"standard_name": "longitude", "units": "degrees_east"}),
            },
        )
        return XArrayFieldList.from_xarray(ds)


def _create_source_zarr(
    path: Path, n_dates: int = 12, include_static_var: bool = False, start_iso: str = "2022-01-01T00:00:00"
) -> None:
    """Create a small xarray-readable Zarr source on disk."""
    ny, nx = 4, 5
    times = np.datetime64(start_iso, "ns") + np.arange(n_dates) * np.timedelta64(1, "h")
    y = np.arange(ny, dtype=np.float64) * 1000.0
    x = np.arange(nx, dtype=np.float64) * 1000.0
    lat = np.linspace(46.0, 47.0, ny)[:, None] * np.ones((1, nx))
    lon = np.ones((ny, 1)) * np.linspace(7.0, 9.0, nx)[None, :]

    rng = np.random.default_rng(7)
    precip = rng.uniform(0.0, 10.0, size=(n_dates, ny, nx)).astype(np.float32)

    data_vars: dict[str, Any] = {
        "precip": (("time", "y", "x"), precip, {"units": "kg m-2"}),
    }
    if include_static_var:
        lsm_2d = (np.arange(ny * nx, dtype=np.float32).reshape(ny, nx) % 2).astype(np.float32)
        lsm = np.broadcast_to(lsm_2d[None, ...], (n_dates, ny, nx)).copy()
        data_vars["lsm"] = (("time", "y", "x"), lsm, {"units": "1"})

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": times,
            "y": ("y", y, {"standard_name": "projection_y_coordinate", "units": "m"}),
            "x": ("x", x, {"standard_name": "projection_x_coordinate", "units": "m"}),
            "lat": (("y", "x"), lat, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": (("y", "x"), lon, {"standard_name": "longitude", "units": "degrees_east"}),
        },
    )
    ds.to_zarr(str(path), mode="w", zarr_format=2, consolidated=False)


def _run_full_create(recipe: dict[str, Any], output: Path, *, parallel_parts: int | None = None) -> None:
    import yaml

    recipe_file = output.parent / f"{output.stem}_recipe.yaml"
    recipe_file.write_text(yaml.safe_dump(recipe, sort_keys=False))

    run_task("init", recipe=str(recipe_file), path=str(output), overwrite=True)
    if parallel_parts is None:
        run_task("load", path=str(output))
        run_task("finalise", path=str(output))
    else:
        from anemoi.datasets.create.dataset import Dataset as CreateDataset

        groups = CreateDataset(str(output)).total_todo()
        for i in range(groups):
            run_task("load", path=str(output), parts=f"{i + 1}/{groups}")
        run_task("finalise", path=str(output), finalise_stage="prepare")
        for i in range(parallel_parts):
            run_task("finalise", path=str(output), finalise_stage="load", parts=f"{i + 1}/{parallel_parts}")
        run_task("finalise", path=str(output), finalise_stage="tidy")

    run_task("verify", path=str(output))


def _base_recipe(
    src_zarr: Path,
    *,
    counter_key: str,
    static_fields: bool | list[str] = True,
    missing: list[str] | None = None,
    tendencies: bool = True,
    zarr_format: str = "zarr2",
    group_by: int = 4,
) -> dict[str, Any]:
    dates_cfg: dict[str, Any] = {
        "start": "2022-01-01T00:00:00",
        "end": "2022-01-01T11:00:00",
        "frequency": "1h",
    }
    if missing:
        dates_cfg["missing"] = missing

    return {
        "name": "test-static-ds",
        "dates": dates_cfg,
        "input": {
            "join": [
                {
                    "xarray-zarr": {
                        "url": str(src_zarr),
                        "options": {"consolidated": False},
                        "param": ["precip"],
                    }
                },
                {
                    "repeated_dates": {
                        "mode": "constant",
                        "source": {
                            "test_counting_static": {
                                "key": counter_key,
                                "param": "elevation",
                            }
                        },
                    }
                },
            ]
        },
        "output": {
            "dtype": "float32",
            "format": zarr_format,
            "chunking": {"dates": 4, "ensembles": 1},
            "static_fields": static_fields,
        },
        "build": {
            "group_by": group_by,
        },
        "statistics": {
            "tendencies": tendencies,
        },
    }


def test_create_static_equivalence_and_skip_load(tmp_path: Path) -> None:
    src_zarr = tmp_path / "source.zarr"
    _create_source_zarr(src_zarr, n_dates=12)

    _CALL_COUNTER.clear()
    baseline_path = tmp_path / "baseline.zarr"
    static_path = tmp_path / "with_static.zarr"

    _run_full_create(_base_recipe(src_zarr, counter_key="baseline", static_fields=False), baseline_path)
    _run_full_create(_base_recipe(src_zarr, counter_key="static", static_fields=True), static_path)

    # Constant source was called once in init + 3 groups in load for baseline (4 calls),
    # but ONLY once in init and ZERO times in load for static_fields=True!
    assert _CALL_COUNTER["baseline"] == 4
    assert _CALL_COUNTER["static"] == 1

    # Check on-disk layout
    root_static = zarr_open(str(static_path), "r")
    assert "static" in root_static
    assert root_static["data"].shape == (12, 1, 1, 20)
    assert root_static["static"]["data"].shape == (1, 1, 1, 20)
    assert root_static.attrs["variables"] == ["precip"]
    assert root_static.attrs["all_variables"] == ["elevation", "precip"]
    assert root_static["static"].attrs["variables"] == ["elevation"]
    assert "_build" not in root_static

    root_base = zarr_open(str(baseline_path), "r")
    assert "static" not in root_base
    assert root_base["data"].shape == (12, 2, 1, 20)

    # Bit-for-bit reading equivalence via open_dataset
    ds_base = open_dataset(str(baseline_path))
    ds_static = open_dataset(str(static_path))

    assert ds_static.variables == ds_base.variables == ["elevation", "precip"]
    assert ds_static.shape == ds_base.shape == (12, 2, 1, 20)
    assert ds_static.constant_fields == ds_base.constant_fields == ["elevation"]
    np.testing.assert_array_equal(ds_static.dates, ds_base.dates)
    np.testing.assert_array_equal(ds_static.latitudes, ds_base.latitudes)
    np.testing.assert_array_equal(ds_static.longitudes, ds_base.longitudes)
    np.testing.assert_array_equal(ds_static[:], ds_base[:])

    for stat_key in ("mean", "stdev", "minimum", "maximum"):
        np.testing.assert_allclose(ds_static.statistics[stat_key], ds_base.statistics[stat_key], rtol=1e-12, atol=1e-12)

    t_base = ds_base.statistics_tendencies()
    t_static = ds_static.statistics_tendencies()
    for stat_key in ("mean", "stdev", "minimum", "maximum"):
        np.testing.assert_allclose(t_static[stat_key], t_base[stat_key], rtol=1e-12, atol=1e-12)


def test_create_static_explicit_list_mixed_source(tmp_path: Path) -> None:
    """Explicit static_fields list works when dynamic & static vars come from the same source."""
    src_zarr = tmp_path / "source_mixed.zarr"
    _create_source_zarr(src_zarr, n_dates=8, include_static_var=True)

    recipe = {
        "name": "test-mixed",
        "dates": {"start": "2022-01-01T00:00:00", "end": "2022-01-01T07:00:00", "frequency": "1h"},
        "input": {
            "xarray-zarr": {
                "url": str(src_zarr),
                "options": {"consolidated": False},
                "param": ["precip", "lsm"],
            }
        },
        "output": {
            "dtype": "float32",
            "chunking": {"dates": 4, "ensembles": 1},
            "static_fields": ["lsm"],
        },
        "build": {"group_by": 4},
        "statistics": {"tendencies": ["1h"]},
    }

    out = tmp_path / "mixed.zarr"
    _run_full_create(recipe, out)

    root = zarr_open(str(out), "r")
    assert root["data"].shape == (8, 1, 1, 20)
    assert root["static"]["data"].shape == (1, 1, 1, 20)
    assert root.attrs["variables"] == ["precip"]
    assert root.attrs["all_variables"] == ["lsm", "precip"]

    ds = open_dataset(str(out))
    assert ds.variables == ["lsm", "precip"]
    assert ds.constant_fields == ["lsm"]
    assert ds.shape == (8, 2, 1, 20)
    for t in range(1, 8):
        np.testing.assert_array_equal(ds[t, 0], ds[0, 0])


def test_create_static_with_missing_dates_and_parallel_parts(tmp_path: Path) -> None:
    src_zarr = tmp_path / "source_missing.zarr"
    _create_source_zarr(src_zarr, n_dates=12)

    missing = ["2022-01-01T05:00:00", "2022-01-01T06:00:00"]
    _CALL_COUNTER.clear()
    baseline_path = tmp_path / "baseline_missing.zarr"
    static_path = tmp_path / "static_missing.zarr"

    _run_full_create(
        _base_recipe(src_zarr, counter_key="bm", static_fields=False, missing=missing),
        baseline_path,
        parallel_parts=2,
    )
    _run_full_create(
        _base_recipe(src_zarr, counter_key="sm", static_fields=True, missing=missing),
        static_path,
        parallel_parts=2,
    )

    assert _CALL_COUNTER["sm"] == 1

    ds_base = open_dataset(str(baseline_path))
    ds_static = open_dataset(str(static_path))

    assert ds_static.missing == ds_base.missing == {5, 6}
    assert ds_static.variables == ds_base.variables == ["elevation", "precip"]
    for i in range(12):
        if i in {5, 6}:
            with pytest.raises(MissingDateError):
                _ = ds_static[i]
        else:
            np.testing.assert_array_equal(ds_static[i], ds_base[i])

    for k in ("mean", "stdev", "minimum", "maximum"):
        np.testing.assert_allclose(ds_static.statistics[k], ds_base.statistics[k], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            ds_static.statistics_tendencies()[k], ds_base.statistics_tendencies()[k], rtol=1e-12, atol=1e-12
        )


def test_create_static_with_forcings(tmp_path: Path) -> None:
    """static_fields=True splits constant forcings (cos_latitude) from time-varying ones (insolation)."""
    src_zarr = tmp_path / "source_forcings.zarr"
    # Use daytime hours (08:00-13:00 UTC) so solar insolation varies over time at 46-47N, 7-9E
    _create_source_zarr(src_zarr, n_dates=6, start_iso="2022-06-21T08:00:00")

    recipe = {
        "name": "test-forcings-static",
        "dates": {"start": "2022-06-21T08:00:00", "end": "2022-06-21T13:00:00", "frequency": "1h"},
        "input": {
            "join": [
                {
                    "xarray-zarr": {
                        "url": str(src_zarr),
                        "options": {"consolidated": False},
                        "param": ["precip"],
                    }
                },
                {
                    "forcings": {
                        "template": "${input.join.0.xarray-zarr}",
                        "param": ["cos_latitude", "sin_latitude", "insolation"],
                    }
                },
            ]
        },
        "output": {
            "dtype": "float32",
            "chunking": {"dates": 3, "ensembles": 1},
            "static_fields": True,
        },
        "build": {"group_by": 3},
        "statistics": {"tendencies": False},
    }

    out = tmp_path / "forcings_static.zarr"
    _run_full_create(recipe, out)

    root = zarr_open(str(out), "r")
    assert set(root.attrs["variables"]) == {"insolation", "precip"}
    assert set(root["static"].attrs["variables"]) == {"cos_latitude", "sin_latitude"}
    assert root["data"].shape == (6, 2, 1, 20)
    assert root["static"]["data"].shape == (1, 2, 1, 20)

    ds = open_dataset(str(out))
    assert ds.variables == ["cos_latitude", "insolation", "precip", "sin_latitude"]
    assert ds.constant_fields == ["cos_latitude", "sin_latitude"]
    assert ds.shape == (6, 4, 1, 20)


def test_create_static_validation_errors(tmp_path: Path) -> None:
    src_zarr = tmp_path / "source_err.zarr"
    _create_source_zarr(src_zarr, n_dates=4)

    # Unknown variable name
    with pytest.raises(ValueError, match="unknown variable"):
        _run_full_create(
            _base_recipe(src_zarr, counter_key="err1", static_fields=["does_not_exist"]),
            tmp_path / "err1.zarr",
        )

    # All variables marked static -> error
    with pytest.raises(ValueError, match="at least one dynamic variable"):
        _run_full_create(
            _base_recipe(src_zarr, counter_key="err2", static_fields=["elevation", "precip"]),
            tmp_path / "err2.zarr",
        )

    # static_fields=True when no constant fields exist -> graceful fallback (no static/ group)
    no_const_recipe = {
        "name": "test-no-const",
        "dates": {"start": "2022-01-01T00:00:00", "end": "2022-01-01T03:00:00", "frequency": "1h"},
        "input": {
            "xarray-zarr": {
                "url": str(src_zarr),
                "options": {"consolidated": False},
                "param": ["precip"],
            }
        },
        "output": {"dtype": "float32", "static_fields": True},
        "build": {"group_by": 4},
    }
    out = tmp_path / "no_const.zarr"
    _run_full_create(no_const_recipe, out)
    root = zarr_open(str(out), "r")
    assert "static" not in root


@pytest.mark.skipif(zarr_version < 3, reason="zarr3 format requires zarr-python >= 3")
def test_create_static_zarr3_format(tmp_path: Path) -> None:
    src_zarr = tmp_path / "source_z3.zarr"
    _create_source_zarr(src_zarr, n_dates=12)

    out = tmp_path / "static_z3.zarr"
    _run_full_create(
        _base_recipe(src_zarr, counter_key="z3", static_fields=True, zarr_format="zarr3", group_by=4),
        out,
    )

    assert os.path.exists(out / "zarr.json")
    ds = open_dataset(str(out))
    assert ds.variables == ["elevation", "precip"]
    assert ds.shape == (12, 2, 1, 20)
    assert ds.constant_fields == ["elevation"]


def test_inspect_and_copy_with_static(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from anemoi.datasets.commands.copy import ZarrCopier
    from anemoi.datasets.commands.inspect import InspectZarr

    src_zarr = tmp_path / "source_cli.zarr"
    _create_source_zarr(src_zarr, n_dates=12)

    out = tmp_path / "cli_static.zarr"
    _run_full_create(_base_recipe(src_zarr, counter_key="cli", static_fields=True), out)

    # Inspect runs cleanly and reports both variables and static subgroup
    InspectZarr().inspect_zarr(str(out), size=True)
    captured = capsys.readouterr().out
    assert "elevation" in captured
    assert "precip" in captured
    assert "Static" in captured

    # Copy preserves static/ subgroup and data
    copied = tmp_path / "cli_static_copy.zarr"
    ZarrCopier(
        source=str(out),
        target=str(copied),
        transfers=1,
        block_size=4,
        overwrite=True,
        resume=False,
        verbosity=0,
        nested=False,
        obfuscate=False,
        rechunk=None,
    ).run()

    ds_orig = open_dataset(str(out))
    ds_copy = open_dataset(str(copied))
    assert ds_copy.variables == ds_orig.variables
    assert ds_copy.shape == ds_orig.shape
    np.testing.assert_array_equal(ds_copy[:], ds_orig[:])
    for k in ("mean", "stdev", "minimum", "maximum"):
        np.testing.assert_allclose(ds_copy.statistics[k], ds_orig.statistics[k])
