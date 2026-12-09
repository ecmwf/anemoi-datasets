# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import gc

import numpy as np
import pytest


class _Context:
    def trace(self, *args):
        pass


def _write_repository(path):
    import icechunk
    import xarray as xr

    repository = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    dataset = xr.Dataset(
        {
            "t2m": (
                ("time", "lat", "lon"),
                np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.float32),
                {"units": "K"},
            ),
            "u10": (
                ("time", "lat", "lon"),
                np.full((2, 2, 2), 9, dtype=np.float32),
                {"units": "m/s"},
            ),
        },
        coords={
            "time": (
                "time",
                np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"),
                {"standard_name": "time"},
            ),
            "lat": ("lat", [10.0, 20.0], {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("lon", [30.0, 40.0], {"standard_name": "longitude", "units": "degrees_east"}),
        },
    )
    session = repository.writable_session("main")
    dataset.to_zarr(session.store, mode="w", zarr_format=3, consolidated=False)
    snapshot_id = session.commit("initial data")
    repository.create_tag("baseline", snapshot_id)
    return snapshot_id


def _update_t2m(path, increment):
    import icechunk
    import zarr

    repository = icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))
    session = repository.writable_session("main")
    group = zarr.open_group(session.store, mode="r+")
    group["t2m"][:] = group["t2m"][:] + increment
    session.commit("update t2m")


def _source(storage, **selector):
    from anemoi.datasets.create.sources import create_source

    return create_source(
        _Context(),
        {
            "icechunk": {
                "storage": str(storage),
                **selector,
                "param": "t2m",
                "flavour": {
                    "rules": {
                        "latitude": {"name": "lat"},
                        "longitude": {"name": "lon"},
                        "date": {"name": "time"},
                    }
                },
            }
        },
    )


def _read(source):
    return source.execute_valid_dates([datetime.datetime(2020, 1, 2)])


def test_icechunk_source_selectors_filtering_and_lazy_lifetime(tmp_path):
    pytest.importorskip("icechunk")
    pytest.importorskip("xarray")

    snapshot_id = _write_repository(tmp_path / "repo")
    branch_source = _source(tmp_path / "repo", branch="main")

    branch_fields = _read(branch_source)
    assert len(branch_fields) == 1
    assert branch_fields[0].get("parameter.variable") == "t2m"
    assert branch_fields[0].get("time.valid_datetime") == datetime.datetime(2020, 1, 2)

    _update_t2m(tmp_path / "repo", 100)
    updated_fields = _read(branch_source)
    np.testing.assert_array_equal(updated_fields[0].to_numpy(), [[105, 106], [107, 108]])

    del branch_source
    gc.collect()
    np.testing.assert_array_equal(branch_fields[0].to_numpy(), [[5, 6], [7, 8]])

    tag_fields = _read(_source(tmp_path / "repo", tag="baseline"))
    snapshot_fields = _read(_source(tmp_path / "repo", snapshot_id=snapshot_id))
    np.testing.assert_array_equal(tag_fields[0].to_numpy(), [[5, 6], [7, 8]])
    np.testing.assert_array_equal(snapshot_fields[0].to_numpy(), [[5, 6], [7, 8]])


@pytest.mark.parametrize(
    "selector",
    [
        {},
        {"branch": "main", "tag": "baseline"},
        {"snapshot_id": ""},
    ],
)
def test_icechunk_source_requires_exactly_one_non_empty_selector(tmp_path, selector):
    from anemoi.datasets.create.sources import create_source

    with pytest.raises(ValueError, match="exactly one"):
        create_source(
            _Context(),
            {"icechunk": {"storage": str(tmp_path / "repo"), **selector}},
        )


def test_s3_storage_supports_region_and_anonymous_access(monkeypatch):
    icechunk = pytest.importorskip("icechunk")
    from anemoi.datasets.create.sources.icechunk import _make_storage

    calls = {}

    def fake_s3_storage(**kwargs):
        calls.update(kwargs)
        return object()

    monkeypatch.setattr(icechunk, "s3_storage", fake_s3_storage)

    _make_storage(
        icechunk,
        {
            "type": "s3",
            "bucket": "icechunk-public-data",
            "prefix": "v1/era5_weatherbench2",
            "region": "us-east-1",
            "anonymous": True,
        },
    )

    assert calls == {
        "bucket": "icechunk-public-data",
        "prefix": "v1/era5_weatherbench2",
        "region": "us-east-1",
        "anonymous": True,
        "from_env": False,
    }
