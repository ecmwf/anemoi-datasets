# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""``ChunkAlignedWriteBuffer`` writes trajectory-shaped arrays in both Zarr formats."""

from pathlib import Path

import numpy as np
import pytest

from anemoi.datasets.buffering import ChunkAlignedWriteBuffer
from anemoi.datasets.compat import blosc_compressor
from anemoi.datasets.compat import get_zarr_format
from anemoi.datasets.compat import zarr_open
from anemoi.datasets.compat import zarr_version

# (base_dates, variables, ensembles, steps, cells), chunked as the trajectories layout does
SHAPE = (4, 3, 2, 5, 7)
CHUNKS = (1, 3, 1, 1, 7)

FORMATS = [
    2,
    pytest.param(3, marks=pytest.mark.skipif(zarr_version < 3, reason="Zarr format 3 needs zarr-python 3")),
]


def _array(path: Path, zarr_format: int):
    root = zarr_open(str(path), "w", zarr_format=zarr_format)
    return root.create_array(
        "data",
        shape=SHAPE,
        chunks=CHUNKS,
        dtype="float32",
        fill_value=np.nan,
        compressors=blosc_compressor(cname="lz4", clevel=5, shuffle=1, zarr_format=zarr_format),
    )


@pytest.mark.parametrize("zarr_format", FORMATS)
@pytest.mark.parametrize("max_cached_chunks", [1, 3, 1000])
def test_buffer_writes_every_chunk(tmp_path: Path, zarr_format: int, max_cached_chunks: int) -> None:
    """Writing one ``(variable, member, base_date, step)`` field at a time gives the expected array."""
    expected = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)

    array = _array(tmp_path / "test.zarr", zarr_format)
    assert get_zarr_format(array) == zarr_format

    # Fields arrive by (base_date, step) region, variables and members in any order,
    # as the trajectory cube yields them.
    with ChunkAlignedWriteBuffer(array, read_back=False, max_cached_chunks=max_cached_chunks) as buffer:
        for d in range(SHAPE[0]):
            for s in reversed(range(SHAPE[3])):
                for e in range(SHAPE[2]):
                    for v in reversed(range(SHAPE[1])):
                        buffer[d, v, e, s] = expected[d, v, e, s]

    reopened = zarr_open(str(tmp_path / "test.zarr"), "r")
    np.testing.assert_array_equal(reopened["data"][:], expected)


@pytest.mark.parametrize("zarr_format", FORMATS)
def test_buffer_read_back_keeps_untouched_values(tmp_path: Path, zarr_format: int) -> None:
    """With ``read_back``, a partly written chunk keeps the values already on disk."""
    array = _array(tmp_path / "test.zarr", zarr_format)
    array[:] = 1.0

    with ChunkAlignedWriteBuffer(array, read_back=True, max_cached_chunks=2) as buffer:
        buffer[0, 1, 0, 0] = np.full(SHAPE[4], 2.0, dtype=np.float32)

    data = zarr_open(str(tmp_path / "test.zarr"), "r")["data"][:]
    assert np.all(data[0, 1, 0, 0, :] == 2.0)
    data[0, 1, 0, 0, :] = 1.0
    assert np.all(data == 1.0)
