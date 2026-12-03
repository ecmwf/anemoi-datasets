# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os

import numpy as np
import pytest

from anemoi.datasets.commands import compare as compare_module
from anemoi.datasets.commands.compare import compare_anemoi_datasets
from anemoi.datasets.compat import zarr_open


def _make_store(path: str, data: np.ndarray, chunks: tuple) -> None:
    """Create a minimal zarr store with a single "data" array."""
    group = zarr_open(path, "w")
    group.create_array("data", data=data, chunks=chunks)


@pytest.fixture
def datasets(tmp_path):
    data = np.arange(24 * 4 * 5, dtype=np.float64).reshape(24, 4, 5)

    reference = os.path.join(tmp_path, "reference.zarr")
    actual = os.path.join(tmp_path, "actual.zarr")

    # Chunked with a leading dimension of size 1, as is common for anemoi datasets
    _make_store(reference, data, chunks=(1, 4, 5))
    _make_store(actual, data.copy(), chunks=(1, 4, 5))

    return reference, actual, data


def test_compare_identical_datasets(datasets) -> None:
    reference, actual, _ = datasets

    errors = compare_anemoi_datasets(reference, actual, data=True)

    assert not errors


def test_compare_detects_different_values(datasets) -> None:
    reference, actual, data = datasets

    group = zarr_open(actual, "r+")
    group["data"][10, 2, 3] = data[10, 2, 3] + 1000.0

    errors = compare_anemoi_datasets(reference, actual, data=True)

    assert errors
    assert any("different" in repr(e) for e in errors._errors)


def test_compare_with_small_buffer_subdivides_non_leading_dimensions(datasets, monkeypatch) -> None:
    """Force a tiny memory budget so the buffer shape must be subdivided along
    dimensions other than the (size 1) leading one, exercising the multi-axis
    task splitting logic.
    """
    reference, actual, _ = datasets

    monkeypatch.setattr(compare_module, "MAX_MEMORY_PER_WORKER", 256)

    errors = compare_anemoi_datasets(reference, actual, data=True)
    assert not errors

    group = zarr_open(actual, "r+")
    group["data"][5, 1, 2] += 1.0

    errors = compare_anemoi_datasets(reference, actual, data=True)
    assert errors


@pytest.fixture
def datasets_with_coordinates(tmp_path):
    # Gaussian-like latitudes, as computed on one platform
    latitudes = np.linspace(88.57216851, -88.57216851, 20)
    longitudes = np.linspace(0.0, 360.0, 20, endpoint=False)
    data = np.zeros((2, 1, 1, 20), dtype=np.float32)

    reference = os.path.join(tmp_path, "reference.zarr")
    actual = os.path.join(tmp_path, "actual.zarr")
    for path in (reference, actual):
        group = zarr_open(path, "w")
        group.create_array("data", data=data, chunks=data.shape)
        group.create_array("latitudes", data=latitudes)
        group.create_array("longitudes", data=longitudes)

    return reference, actual, latitudes


def test_compare_coordinates_allow_platform_rounding(datasets_with_coordinates) -> None:
    """Coordinates one ULP apart compare equal."""
    reference, actual, latitudes = datasets_with_coordinates

    group = zarr_open(actual, "r+")
    group["latitudes"][:] = np.nextafter(latitudes, 0.0)
    assert not np.array_equal(group["latitudes"][:], latitudes)

    errors = compare_anemoi_datasets(reference, actual, data=True)

    assert not errors


@pytest.mark.parametrize("key", ["latitudes", "longitudes"])
def test_compare_coordinates_detects_real_differences(datasets_with_coordinates, key) -> None:
    """A coordinate shift well above rounding level is still reported."""
    reference, actual, _ = datasets_with_coordinates

    group = zarr_open(actual, "r+")
    values = group[key][:]
    values[3] += 1e-6
    group[key][:] = values

    errors = compare_anemoi_datasets(reference, actual, data=True)

    assert errors
    assert any(f"zarr.{key}" in repr(e) for e in errors._errors)
