# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import fnmatch
import itertools
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from typing import Any

import numpy as np
import tqdm
import zarr
from anemoi.utils.dates import frequency_to_timedelta

from anemoi.datasets.create.statistics import STATISTICS
from anemoi.datasets.usage.store import open_zarr_store

from . import Command

LOG = logging.getLogger(__name__)

MAX_MEMORY_PER_WORKER = 2 * 1024 * 1024 * 1024  # 2 GB per CPU core

COORDINATES = ("latitudes", "longitudes")
COORDINATES_ATOL = 1e-9


class _Error:
    fatal = True

    def __init__(self, message):
        self.message = message


class Added(_Error):
    fatal = False

    def __repr__(self):
        return f"🆕 {self.message}"


class MissingOK(_Error):
    fatal = False

    def __repr__(self):
        return f"👻 {self.message}"


class Missing(_Error):
    def __repr__(self):
        return f"❌ {self.message}"


class Error(_Error):
    def __repr__(self):
        return f"❗ {self.message}"


class Warning(_Error):
    fatal = False

    def __repr__(self):
        return f"❗ {self.message}"


class ErrorCollector:
    def __init__(self):
        self._errors = []

    def added(self, info=None):
        self._errors.append(Added(info))

    def missing(self, info=None):
        self._errors.append(Missing(info))

    def missing_ok(self, info=None):
        self._errors.append(MissingOK(info))

    def error(self, info=None):
        self._errors.append(Error(info))

    def warning(self, info=None):
        self._errors.append(Warning(info))

    def __bool__(self):
        return any(e.fatal for e in self._errors)

    def report(self):
        print()
        print("-" * 80)
        for e in self._errors:
            print(e)
        print("-" * 80)
        print()

    def __repr__(self):
        return "\n" + "\n".join(repr(e) for e in self._errors) + "\n"


def _compare_arrays_partial(
    errors, a: zarr.Array, b: zarr.Array, slice_obj: tuple, path: str, tolerance=1e-6, close_ok=False
) -> None:
    """Compare two arrays."""
    a = a[slice_obj]
    b = b[slice_obj]

    if np.array_equal(a, b, equal_nan=True):
        return True

    if close_ok:
        rtol = tolerance
        max_val = max(np.nanmax(np.abs(a)), np.nanmax(np.abs(b)))
        atol = tolerance * max_val
        # Add a floor of 5 × float32-epsilon as absolute tolerance so that
        # earthkit-version-induced float32 rounding differences (e.g. in
        # accumulated-field subtraction) do not cause spurious test failures.
        float32_atol = 5.0 * float(np.finfo(np.float32).eps)  # ≈ 5.96e-7
        atol = max(atol, float32_atol)
        if np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
            return True

    close = "close" if np.allclose(a, b, equal_nan=True) else "different"

    errors.error(f"🧮 {path}: arrays are {close} {a[:]}, {b[:]} {a[:] - b[:]}")
    return False


def _compare_arrays(errors, a: zarr.Array, b: zarr.Array, path: str, tolerance=1e-6, close_ok=False) -> None:
    if a.shape != b.shape:
        errors.error(f"🧮 {path}: shapes are different {a.shape} != {b.shape}")
        return

    if a.dtype != b.dtype:
        errors.error(f"🧮 {path}: dtypes are different {a.dtype} != {b.dtype}")
        return

    max_workers = os.cpu_count() or 4
    max_memory = MAX_MEMORY_PER_WORKER

    # Divide by two because both arrays need to be in memory
    half_memory = max_memory // 2
    itemsize = a.dtype.itemsize
    chunk_size = math.prod(a.chunks) * itemsize  # Preferred buffer size if fits in memory
    buffer_size = chunk_size if chunk_size < half_memory else half_memory

    # The first (chunk) axis is often 1, so subdivide also other dimensions as needed
    # to bring the buffer shape down to buffer_size.
    buffer_shape = list(a.chunks)
    while math.prod(buffer_shape) * itemsize > buffer_size:
        i = max(range(len(buffer_shape)), key=lambda i: buffer_shape[i])
        if buffer_shape[i] == 1:
            break
        buffer_shape[i] = max(1, buffer_shape[i] // 2)
    buffer_shape = tuple(buffer_shape)
    buffer_size = math.prod(buffer_shape) * itemsize

    max_workers = max(min(max_workers, (half_memory * max_workers) // buffer_size), 1)

    size = itemsize * a.size
    if size <= buffer_size:
        return _compare_arrays_partial(errors, a, b, (slice(None),), path, tolerance, close_ok=close_ok)

    LOG.info(f"Comparing large arrays {path} using {max_workers} workers")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        tasks = []
        starts = itertools.product(*(range(0, s, step) for s, step in zip(a.shape, buffer_shape)))
        for start in tqdm.tqdm(list(starts), desc=f"Comparing {path}"):
            slice_obj = tuple(slice(i, min(i + step, s)) for i, step, s in zip(start, buffer_shape, a.shape))
            tasks.append(
                executor.submit(_compare_arrays_partial, errors, a, b, slice_obj, path, tolerance, close_ok=close_ok)
            )

        with tqdm.tqdm(total=len(tasks), desc=f"Comparing {path}", unit="part") as pbar:
            for future in as_completed(tasks):
                if not future.result():
                    return False
                pbar.update(1)

        return True


def _compare_coordinates(errors, a: zarr.Array, b: zarr.Array, path: str) -> None:
    """Compare two coordinate arrays, allowing for platform-dependent rounding."""
    a = a[:]
    b = b[:]

    if np.allclose(a, b, rtol=0, atol=COORDINATES_ATOL, equal_nan=True):
        return

    close = "close" if np.allclose(a, b, equal_nan=True) else "different"
    errors.error(f"🧮 {path}: arrays are {close} {a}, {b} {a - b}")


def _compare_zarrs(errors, reference, actual, data, *path) -> None:
    """Compare two datasets."""

    IGNORE_VALUES = (
        []
        if data
        else [
            "zarr.data",
        ]
    )

    IGNORE_MISSINGS = [
        "zarr.sums",
        "zarr.statistics_tendencies_12h_count",
        "zarr.statistics_tendencies_12h_has_nans",
        "zarr.statistics_tendencies_12h_squares",
        "zarr.statistics_tendencies_12h_sums",
        "zarr.statistics_tendencies_6h_count",
        "zarr.statistics_tendencies_6h_has_nans",
        "zarr.statistics_tendencies_6h_squares",
        "zarr.statistics_tendencies_6h_sums",
        "zarr.statistics_tendencies_1d_count",
        "zarr.statistics_tendencies_1d_has_nans",
        "zarr.statistics_tendencies_1d_squares",
        "zarr.statistics_tendencies_1d_sums",
        "zarr.count",
        "zarr.has_nans",
        "zarr.squares",
    ]

    reference_arrays = list(reference.keys())
    actual_arrays = list(actual.keys())

    for key in sorted(set(reference_arrays) | set(actual_arrays)):
        if key not in actual_arrays:
            if ".".join(path + (key,)) in IGNORE_MISSINGS:
                errors.missing_ok(f"🧮 {'.'.join(path)}.{key}")
            else:
                errors.missing(f"🧮 {'.'.join(path)}.{key}")
            continue

        if key not in reference_arrays:
            errors.added(f"🧮 {'.'.join(path)}.{key}")
            continue

    for key in sorted(set(reference_arrays) & set(actual_arrays)):
        a = reference[key]
        b = actual[key]

        if ".".join(path + (key,)) in IGNORE_VALUES:
            continue

        if isinstance(a, zarr.Group) and isinstance(b, zarr.Group):
            _compare_zarrs(errors, a, b, data, *path, key)
            continue

        if not isinstance(a, zarr.Array) or not isinstance(b, zarr.Array):
            errors.error(f"🧮 {'.'.join(path)}.{key}: types are different {type(a)} != {type(b)}")
            continue

        if a.shape != b.shape:
            errors.error(f"🧮 {'.'.join(path)}.{key}: shapes are different {a.shape} != {b.shape}")
            continue

        if a.dtype != b.dtype:
            errors.error(f"🧮 {'.'.join(path)}.{key}: dtypes are different {a.dtype} != {b.dtype}")
            continue

        is_statistic = key.startswith("statistics_") or key in STATISTICS
        # The main data array is float32; allow ULP-level rounding differences
        # that arise when the earthkit version changes the float32 computation
        # order (e.g. accumulated fields).
        is_data = key == "data"

        if key in COORDINATES:
            _compare_coordinates(errors, a, b, f"{'.'.join(path)}.{key}")
        elif "stdev" in key:
            # extend tolerance for standard deviation comparisons
            _compare_arrays(errors, a, b, f"{'.'.join(path)}.{key}", tolerance=1e-5, close_ok=is_statistic)
        else:
            _compare_arrays(errors, a, b, f"{'.'.join(path)}.{key}", close_ok=is_statistic or is_data)


def _compare_dot_zattrs(errors, reference: dict, actual: dict, *path) -> None:
    """Compare the attributes of two Zarr datasets."""

    IGNORE_VALUES = [
        "metadata.provenance_load",
        "metadata.uuid",
        "metadata.total_number_of_files",
        "metadata.total_size",
        "metadata.latest_write_timestamp",
        "metadata.version",
        "metadata.order_by",
        "metadata.recipe.output.order_by",
        # remapping templates changed from bare {key} to {metadata.key} form
        # when migrating to earthkit-data 1.0; ignore the stored template strings
        # so that references created before this change keep matching.
        "metadata.remapping",
        "metadata.recipe.build.remapping",
        # earthkit-data 1.0 returns None for area/grid from mock test data;
        # reference zarrs built with earthkit 0.x stored the actual values.
        "metadata.data_request.area",
        "metadata.data_request.grid",
        # In earthkit 1.0, renamed GRIB fields (e.g. tp → tp_accum_1h) trigger
        # the forcing-field skip in _data_request because parameter.variable !=
        # as_mars["param"].  References built with earthkit 0.x recorded the
        # renamed param in param_level/param_step; earthkit 1.0 omits them.
        "metadata.data_request.param_level",
        "metadata.data_request.param_step",
        # earthkit 1.0 restructured per-variable MARS request provenance: flat
        # mars.{key} (earthkit 0.x) moved to mars."metadata.mars".{key} (earthkit 1.0).
        # The variable name is part of the path so a wildcard is required.
        # This ignores only the mars provenance sub-dict; units and the new grib
        # sub-dict (paramId, shortName) are left intact for regression checking.
        "metadata.variables_metadata.*.mars",
        "metadata.recipe.build.validate_date_ranges",
    ]

    IGNORE_MISSINGS = [
        "metadata.history",
        "metadata.recipe.dates.group_by",
        "metadata.recipe.output.statistics",
        "metadata.recipe.output.flatten_grid",
        "metadata.recipe.output.order_by",
        "metadata.flatten_grid",
        # Field naming moved to anemoi.transform.naming ('variable_naming' in
        # the metadata): fields carry their name in the labels.name label and
        # no earthkit remapping is used any more.  References created before
        # this change still store a 'remapping' key.
        "metadata.remapping",
        "metadata.recipe.build.remapping",
        # earthkit 1.0 wrapped fields do not expose metadata.startStep /
        # metadata.endStep, so period and process are not computed for
        # accumulated variables (startStep == endStep == None skips the block
        # in result.py).  These fields exist in earthkit-0.x reference zarrs
        # but are absent in earthkit-1.0 output.
        "metadata.variables_metadata.*.period",
        "metadata.variables_metadata.*.process",
        # The 'variable/1' serialisation schema stores units under
        # parameter.units; references built with the legacy schema store a
        # top-level units key. The added parameter/vertical/schema keys are
        # reported as non-fatal Added entries.
        "metadata.variables_metadata.*.units",
    ]

    if type(reference) is not type(actual):
        if reference != actual:
            msg = f"🏷️ {'.'.join(path)}: {reference=} ({type(reference)}) != {actual=} ({type(actual)})"
            errors.error(msg)
        return

    if isinstance(reference, dict):
        reference_keys = set(reference.keys())
        actual_keys = set(actual.keys())
        for k in sorted(reference_keys | actual_keys):
            if k not in reference_keys:
                errors.added(f"🏷️ {'.'.join(path)}.{k}")
                continue

            if k not in actual_keys:
                _fp = ".".join(path + (k,))
                if _fp in IGNORE_MISSINGS or any(fnmatch.fnmatch(_fp, pat) for pat in IGNORE_MISSINGS):
                    errors.missing_ok(f"🏷️ {'.'.join(path)}.{k}")
                else:
                    errors.missing(f"🏷️ {'.'.join(path)}.{k}")
                continue

            _full_path = ".".join(path + (k,))
            if _full_path in IGNORE_VALUES or any(fnmatch.fnmatch(_full_path, pat) for pat in IGNORE_VALUES):
                continue

            _compare_dot_zattrs(errors, reference[k], actual[k], *path, k)

        return

    if isinstance(reference, list):
        if len(reference) != len(actual):
            errors.error(f"{'.'.join(path)} lengths are different reference={len(reference)} != actual={len(actual)}")
            return

        for i, (v, w) in enumerate(zip(reference, actual)):
            _compare_dot_zattrs(errors, v, w, *path, str(i))

        return

    if isinstance(reference, float) and isinstance(actual, float):
        if np.isnan(reference) and np.isnan(actual):
            return

        if np.isclose(reference, actual):
            return

    if reference != actual:
        # Frequencies in older fixtures are stored as ISO-8601 durations
        # ("PT6H") while newer recipes serialise them as the short form
        # ("6h"). Treat both forms as equal when they parse to the same
        # timedelta so the references stay valid.
        if isinstance(reference, str) and isinstance(actual, str):
            try:
                if frequency_to_timedelta(reference) == frequency_to_timedelta(actual):
                    return
            except (ValueError, TypeError):
                pass
            # Treat unit strings that are physically equivalent as equal
            # (e.g. 'K' == 'kelvin', 'dimensionless' == ''). Units.from_any
            # also normalises strings pint cannot parse, so GRIB prose such
            # as 'm of water equivalent' matches its earthkit-normalised
            # form 'm.of.water.equivalent'.
            try:
                from earthkit.utils.units.units import Units

                if Units.from_any(reference) == Units.from_any(actual):
                    return
            except Exception:
                pass

        msg = f"🏷️ {'.'.join(path)} {reference=} ({type(reference)}) != {actual=} ({type(actual)})"
        errors.error(msg)


def compare_anemoi_datasets(reference, actual, data) -> None:
    """Compare the actual dataset with the reference dataset."""

    actual = open_zarr_store(actual)
    reference = open_zarr_store(reference)

    errors = ErrorCollector()

    _compare_dot_zattrs(errors, dict(reference.attrs), dict(actual.attrs), "metadata")
    _compare_zarrs(errors, reference, actual, data, "zarr")

    errors.report()

    return errors


class Compare(Command):
    """Compare two datasets. This command compares the variables in two datasets and prints the mean of the common variables. It does not compare the data itself (yet)."""

    def add_arguments(self, command_parser: Any) -> None:
        """Add arguments to the command parser.

        Parameters
        ----------
        command_parser : Any
            The command parser to which arguments are added.
        """
        command_parser.add_argument(
            "--data",
            action="store_true",
            help="Compare data contents in addition to metadata.",
        )
        command_parser.add_argument("dataset1")
        command_parser.add_argument("dataset2")

    def run(self, args: Any) -> None:
        """Run the compare command with the provided arguments.

        Parameters
        ----------
        args : Any
            The arguments passed to the command.
        """

        if not args.data:
            LOG.warning(
                "Comparing Zarr metadata and statistics, not data contents. Use --data to compare data contents."
            )

        errors = compare_anemoi_datasets(args.dataset1, args.dataset2, data=args.data)
        if errors:
            raise RuntimeError("Datasets are different")


command = Compare
