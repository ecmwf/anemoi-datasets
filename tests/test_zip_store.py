# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import multiprocessing
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from anemoi.datasets.compat import zarr_open
from anemoi.datasets.usage.store import open_zarr

ROWS = 256
COLUMNS = 2048
WORKERS = 4
READS_PER_WORKER = 500


def _make_zip(tmp_path: Path) -> Path:
    """Write a zarr store with one chunk per row, and zip it uncompressed."""
    directory = tmp_path / "test.zarr"
    root = zarr_open(str(directory), "w")
    data = np.arange(ROWS * COLUMNS, dtype="float64").reshape(ROWS, COLUMNS)
    root.create_array("data", data=data, chunks=(1, COLUMNS))

    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(directory).as_posix())
    return path


def _read_rows(array, seed: int, queue) -> None:
    """Read random rows and report how many failed or returned wrong values."""
    rng = np.random.default_rng(seed)
    failures = 0
    for row in rng.integers(0, ROWS, size=READS_PER_WORKER):
        expected = np.arange(row * COLUMNS, (row + 1) * COLUMNS, dtype="float64")
        try:
            failures += not np.array_equal(array[row], expected)
        except Exception:
            failures += 1
    queue.put(failures)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_zip_store_reads_in_forked_processes(tmp_path: Path) -> None:
    """Processes forked after a zip store was opened, like DataLoader workers, read correct data."""
    array = open_zarr(str(_make_zip(tmp_path)))["data"]
    # Read in the parent first, so that the archive is open when the workers are forked.
    assert array[0][0] == 0

    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    workers = [context.Process(target=_read_rows, args=(array, seed, queue)) for seed in range(WORKERS)]
    for worker in workers:
        worker.start()
    failures = [queue.get(timeout=120) for _ in workers]
    for worker in workers:
        worker.join()

    assert failures == [0] * WORKERS
