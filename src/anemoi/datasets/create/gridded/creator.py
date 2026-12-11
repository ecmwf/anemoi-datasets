# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import glob
import json
import logging
import os
import time
from abc import abstractmethod
from typing import Any

import numpy as np
import tqdm
from anemoi.transform.variables import Variable
from anemoi.utils.dates import as_datetime, frequency_to_string, frequency_to_timedelta
from anemoi.utils.humanize import compress_dates, seconds_to_human

from anemoi.datasets.buffering import ReadAheadBuffer, WriteBehindBuffer
from anemoi.datasets.compat import get_zarr_format

from ..creator import Creator
from ..dataset import Dataset, _tidy_json
from ..parts import part_bounds
from ..statistics import StatisticsCollector
from .context import SimpleGriddedContext

LOG = logging.getLogger(__name__)


class GriddedCreator(Creator):
    def _metadata_dates(self):
        """Return the datetime values used for statistics metadata.

        Trajectories override this to return the base dates (factorised from
        ``(basetime, step)`` tuples).
        """
        return self.groups.provider.full_dates_list()

    def _metadata_date_range(self):
        """Return ``(start_date, end_date)`` for the dataset metadata.

        The default implementation uses the first/last of
        :meth:`_metadata_dates`.  Trajectories override this to return the
        envelope (basetime + step).
        """
        dates = self._metadata_dates()
        return dates[0], dates[-1]

    def _resolve_static_variables(self) -> list[str]:
        """Return the list of variables to store once in the ``static/`` subgroup."""
        return []

    def collect_metadata(self, metadata: dict):
        """Run the initialisation process for the dataset."""
        super().collect_metadata(metadata)

        dates = self._metadata_dates()
        frequency = self.groups.provider.frequency
        missing = self.groups.provider.missing

        all_variables = list(self.minimal_input.variables)
        static_variables = self._resolve_static_variables()
        all_vmd = self.minimal_input.variables_metadata

        if static_variables:
            static_set = set(static_variables)
            variables = [v for v in all_variables if v not in static_set]
            LOG.info(
                f"Found {len(all_variables)} variables "
                f"({len(variables)} dynamic: {', '.join(variables)}; "
                f"{len(static_variables)} static: {', '.join(static_variables)})."
            )
        else:
            variables = all_variables
            LOG.info(f"Found {len(variables)} variables : {', '.join(variables)}.")

        metadata["remapping"] = self.recipe.build.remapping
        # Read from the context rather than the recipe so that layouts whose
        # cube ordering is internal (e.g. trajectories) can provide their own
        # ``order_by`` without exposing it in the recipe schema.
        metadata["order_by"] = self.context().order_by

        metadata["dimensions"] = ["dates", "variables", "ensembles", "values"]

        metadata["resolution"] = self.minimal_input.resolution

        metadata["data_request"] = self.minimal_input.data_request
        metadata["field_shape"] = self.minimal_input.field_shape
        metadata["proj_string"] = self.minimal_input.proj_string

        if static_variables:
            metadata["variables_metadata"] = {v: all_vmd[v] for v in variables}
            metadata["variables"] = variables
            metadata["all_variables"] = all_variables
        else:
            metadata["variables_metadata"] = all_vmd
            # TODO: below may be common with tabular
            metadata["variables"] = variables

        start_date, end_date = self._metadata_date_range()
        metadata["start_date"] = start_date.isoformat()
        metadata["end_date"] = end_date.isoformat()
        metadata["frequency"] = frequency
        metadata["missing_dates"] = [_.isoformat() for _ in missing]

        # TODO:
        # ``dates`` are the values along the dataset's time axis: valid dates
        # for gridded, base dates for trajectories.  ``statistics_dates``
        # must receive the same kind so that the resulting filter boundaries
        # are consistent with ``dataset.dates`` used in
        # ``_compute_partial_statistics``.
        # This is for simplicity, for now, but they should arguably be valid dates
        # in both cases, statistics should be computed with data selection based
        # on valid dates, for instance setting the default statistics period to
        # the 20 most recent years of valid data should remove any data
        # that is not valid in this date range.
        # but this is not implemented yet.
        # related to the start and end being the "envelope" of the dates in the dataset.
        start, end = self.recipe.statistics.statistics_dates(dates)

        metadata["statistics_start_date"] = start
        metadata["statistics_end_date"] = end

        # metadata["variables_with_nans"] = variables_with_nans
        metadata["allow_nans"] = self.recipe.build.allow_nans

    @abstractmethod
    def initialise_dataset(self, dataset) -> None:
        pass

    def load_result(self, result: Any, dataset: Dataset) -> None:
        """Load the result into the dataset."""
        # There is one cube to load for each result.
        dates = list(result.group_of_dates)

        LOG.info(f"Loading cube for {len(dates)} dates")

        cube = result.get_cube()
        shape = cube.extended_user_shape
        dates_in_data = cube.user_coords["time.valid_datetime"]

        # LOG.debug(f"Loading {shape=} in {self.data_array.shape=}")

        def check_shape(cube, dates, dates_in_data):
            if cube.extended_user_shape[0] != len(dates):
                print(
                    f"Cube shape does not match the number of dates got {cube.extended_user_shape[0]}, expected {len(dates)}"
                )
                print("Requested dates", compress_dates(dates))
                print("Cube dates", compress_dates(dates_in_data))

                a = {as_datetime(_) for _ in dates}
                b = {as_datetime(_) for _ in dates_in_data}

                print("Missing dates", compress_dates(a - b))
                print("Extra dates", compress_dates(b - a))

                raise ValueError(
                    f"Cube shape does not match the number of dates got {cube.extended_user_shape[0]}, expected {len(dates)}"
                )

        check_shape(cube, dates, dates_in_data)

        def check_dates_in_data(dates_in_data, requested_dates):
            _requested_dates = [np.datetime64(_) for _ in requested_dates]
            _dates_in_data = [np.datetime64(_) for _ in dates_in_data]
            if _dates_in_data != _requested_dates:
                LOG.error("Dates in data are not the requested ones:")

                dates_in_data = set(dates_in_data)
                requested_dates = set(requested_dates)

                missing = sorted(requested_dates - dates_in_data)
                extra = sorted(dates_in_data - requested_dates)

                if missing:
                    LOG.error(f"Missing dates: {[_.isoformat() for _ in missing]}")
                if extra:
                    LOG.error(f"Extra dates: {[_.isoformat() for _ in extra]}")

                raise ValueError("Dates in data are not the requested ones")

        check_dates_in_data(dates_in_data, dates)

        def dates_to_indexes(dates, all_dates):
            x = np.array(dates, dtype=np.datetime64)
            y = np.array(all_dates, dtype=np.datetime64)
            bitmap = np.isin(x, y)
            return np.where(bitmap)[0]

        indexes = dates_to_indexes(dataset.dates, dates_in_data)

        dataset_vars = list(dataset.store.attrs["variables"])
        cube_vars = list(cube.user_coords["param_level"])
        if cube_vars == dataset_vars:
            var_map = None
        else:
            missing_vars = [v for v in dataset_vars if v not in cube_vars]
            if missing_vars:
                raise ValueError(
                    f"Loaded cube is missing expected dynamic variable(s): {missing_vars}. Cube variables: {cube_vars}"
                )
            var_map = {cube_vars.index(v): i for i, v in enumerate(dataset_vars)}

        with WriteBehindBuffer(dataset.data) as array:
            LOG.info(f"Loading array shape={shape}, indexes={len(indexes)}")
            self._load_cube(cube, array, indexes, var_map=var_map)

        # The units have been set during the first load, so we can check for consistency here
        old = dataset.typed_variables
        new = result.typed_variables
        if var_map is not None:
            new = {k: v for k, v in new.items() if k in old}

        Variable.check_compatibility(old, new)

    def check_dataset_name(self, path: str) -> None:
        from pathlib import Path

        from ..naming import check_dataset_name

        name = Path(path).stem

        dates = self.groups.provider.values
        frequency = self.groups.provider.frequency

        for message in check_dataset_name(
            name,
            resolution=self.minimal_input.resolution,
            start_date=dates[0],
            end_date=dates[-1],
            frequency=frequency,
            layout="gridded",
        ):
            LOG.warning("Dataset name warning: %s", message)

    ######################################################

    @abstractmethod
    def context(self):
        pass

    def _load_cube(self, cube: Any, array: Any, indexes: Any, var_map: dict[int, int] | None = None) -> None:
        """Load the cube into the array."""
        # There are several cubelets for each cube
        start = time.time()
        load = 0
        save = 0

        reading_chunks = None
        total = cube.count(reading_chunks)
        LOG.debug(f"Loading datacube: {cube}")

        def position(x: Any) -> int | None:
            if isinstance(x, str) and "/" in x:
                x = x.split("/")
                return int(x[0])
            return None

        bar = tqdm.tqdm(
            iterable=cube.iterate_cubelets(reading_chunks),
            total=total,
            desc=f"Loading datacube {cube}",
            position=position(self.parts),
        )
        for i, cubelet in enumerate(bar):
            bar.set_description(f"Loading {i}/{total}")

            local_indexes = cubelet.coords
            if var_map is not None:
                ds_var_idx = var_map.get(local_indexes[1])
                if ds_var_idx is None:
                    continue
                global_index = (int(indexes[local_indexes[0]]), ds_var_idx) + local_indexes[2:]
            else:
                global_index = (int(indexes[local_indexes[0]]),) + local_indexes[1:]

            now = time.time()
            data = cubelet.to_numpy()
            load += time.time() - now

            now = time.time()
            array[global_index] = data
            save += time.time() - now

        now = time.time()
        save += time.time() - now
        LOG.debug(
            f"Elapsed: {seconds_to_human(time.time() - start)}, "
            f"load time: {seconds_to_human(load)}, "
            f"write time: {seconds_to_human(save)}."
        )

    def finalise_dataset(self, dataset: Dataset) -> None:
        # Nothing to do here
        pass

    def _tendencies_to_compute(self, dataset: Dataset) -> dict[str, int]:
        """Return the tendencies to compute for the dataset, based on the recipe configuration."""
        frequency = dataset.frequency

        tendencies_config = self.recipe.statistics.tendencies
        if tendencies_config is None:
            # Tendencies are disabled by default.
            tendencies_config = False
        if tendencies_config is True:
            tendencies_list = [1, 3, 6, 12, 24]
        elif tendencies_config is False:
            tendencies_list = []
        else:
            tendencies_list = list(tendencies_config)

        tendencies = {}
        for delta in tendencies_list:
            td = frequency_to_timedelta(delta)
            ratio = td / frequency
            if int(ratio) == ratio:
                tendencies[frequency_to_string(td)] = int(ratio)
            else:
                LOG.warning(
                    f"Tendency delta {delta} is not a multiple of dataset frequency "
                    f"{frequency_to_string(frequency)}, skipping."
                )

        return tendencies

    def _compute_partial_statistics(self, dataset: Dataset, lo: int, hi: int) -> StatisticsCollector:
        """Compute the statistics of the rows ``[lo, hi)`` of the dataset.

        The ``D`` rows preceding ``lo`` (``D`` being the largest tendency delta, in rows) are
        read first and only used to prime the tendency windows, so that the tendencies of the
        first rows of ``[lo, hi)`` are computed. The collectors of contiguous ranges covering
        the dataset can therefore be merged without any further adjustment.

        Parameters
        ----------
        dataset : Dataset
            The dataset to read.
        lo : int
            First row of the range.
        hi : int
            End of the range (exclusive).

        Returns
        -------
        StatisticsCollector
            The collector for the range.
        """
        dates = dataset.dates
        tendencies = self._tendencies_to_compute(dataset)

        collector = StatisticsCollector(
            variables_names=self.variables_names,
            filter=self.recipe.statistics.statistics_filter(dates),
            tendencies=tendencies,
        )

        if hi <= lo:
            return collector

        # Warm-up rows, only needed for tendencies. On-disk dates include the
        # missing dates (as NaN rows), so a delta in rows is a delta in time.
        warm_up = max(lo - max(tendencies.values(), default=0), 0)

        # Batches are aligned on the chunks of the data array, and split at `lo`.
        step = dataset.data.chunks[0]
        bounds = sorted({warm_up, lo, hi} | set(range((warm_up // step + 1) * step, hi, step)))

        data = ReadAheadBuffer(dataset.data, start=warm_up // step)

        for i, j in tqdm.tqdm(list(zip(bounds[:-1], bounds[1:])), desc=f"Statistics [{lo}:{hi})"):
            if j <= lo:
                collector.prime(data[i:j], dates[i:j])
            else:
                collector.collect(data[i:j], dates[i:j])

        return collector

    def _statistics_part_path(self, index: int, lo: int, hi: int) -> str:
        return os.path.join(self.work_dir, f"statistics_part_{index:06d}-{lo:09d}-{hi:09d}.pkl")

    def _statistics_part_files(self) -> list[str]:
        # Loader pickles written by older versions (statistics_{group}-...pkl) are ignored.
        return sorted(glob.glob(os.path.join(self.work_dir, "statistics_part_*.pkl")))

    def finalise_prepare(self, dataset: Dataset) -> None:
        """Prepare stage: check that the dataset is fully loaded and remove stale partial statistics.

        Parameters
        ----------
        dataset : Dataset
            The dataset being finalised.
        """
        self.finalise_dataset(dataset)

        if "_build" in dataset.store and not dataset.ready():
            raise RuntimeError(
                f"Dataset {self.path} is not fully loaded ({dataset.todo_remaining()} groups remaining), "
                "run `anemoi-datasets load` before `finalise`."
            )

        # A previous run may have used a different number of parts.
        stale = self._statistics_part_files() + glob.glob(os.path.join(self.work_dir, "statistics_part_*.pkl.tmp"))
        for path in stale:
            os.unlink(path)
        if stale:
            LOG.info(f"Removed {len(stale)} stale partial statistics file(s) from {self.work_dir}")

    def finalise_load(self, dataset: Dataset) -> None:
        """Load stage: compute the statistics of the rows of this process's ``--parts``.

        The rows are split in contiguous ranges of whole chunks. The partial statistics are
        written to the work directory, and merged by the tidy stage.

        Parameters
        ----------
        dataset : Dataset
            The dataset being finalised.
        """
        nrows = dataset.data.shape[0]
        chunk_rows = dataset.data.chunks[0]
        nchunks = (nrows + chunk_rows - 1) // chunk_rows

        index, chunk_lo, chunk_hi = part_bounds(self.parts, nchunks)
        lo = min(chunk_lo * chunk_rows, nrows)
        hi = min(chunk_hi * chunk_rows, nrows)

        path = self._statistics_part_path(index, lo, hi)
        if os.path.exists(path):
            LOG.info(f"Statistics for part {index} (rows [{lo}:{hi})) already computed: {path}")
            return

        LOG.info(f"Computing statistics for part {index} ({self.parts}): rows [{lo}:{hi}) of {nrows}")

        collector = self._compute_partial_statistics(dataset, lo, hi)

        os.makedirs(self.work_dir, exist_ok=True)
        collector.serialise(path + ".tmp", group=index, start=lo, end=hi)
        os.replace(path + ".tmp", path)

    def _compute_and_store_static_statistics(self, dataset: Dataset) -> None:
        """Compute and store statistics for the nested ``static/`` subgroup."""
        static_group = dataset.store["static"]
        static_data = static_group["data"][:]
        static_vars = list(static_group.attrs["variables"])
        collector = StatisticsCollector(variables_names=static_vars)
        collector.collect(static_data, dataset.dates[:1])
        stats = collector.statistics()
        for name, data in stats.items():
            assert data.dtype == np.float64, f"Expected float64 {name}, got {data.dtype}"
            dataset.add_array(name=f"static/{name}", data=data, dimensions=("variable",), overwrite=True)

    def compute_and_store_statistics(self, dataset: Dataset) -> None:
        precomputed = self._statistics_part_files()
        if precomputed:
            LOG.info(f"Loading precomputed statistics from {self.work_dir} ({len(precomputed):,} files)")
            collector = self._statistics_collector_class().load_precomputed(dataset, precomputed)
            collector.add_to_dataset(dataset)
        else:
            if "_build" in dataset.store and dataset.total_todo() > 1:
                # The loaders do not compute statistics: if they ran in parallel, this
                # single process now reads the whole dataset.
                LOG.warning(
                    f"Computing the statistics of the full dataset ({dataset.data.shape[0]:,} dates) in a single "
                    "process. If the dataset was loaded in parallel (`load --parts`), also run the finalise in "
                    "parallel: `finalise --prepare`, then `finalise --load --parts i/n` for each part, then "
                    "`finalise --tidy`."
                )

            LOG.info("Computing statistics for the full dataset")
            collector = self._compute_partial_statistics(dataset, 0, dataset.data.shape[0])
            collector.add_to_dataset(dataset)

        if "static" in dataset.store:
            static_group = dataset.store["static"]
            recompute = self.kwargs.get("recompute_statistics", False)
            if recompute or not all(name in static_group for name in ("mean", "minimum", "maximum", "stdev")):
                self._compute_and_store_static_statistics(dataset)

    def _statistics_collector_class(self) -> type:
        return StatisticsCollector


class SimpleGriddedCreator(GriddedCreator):
    def context(self):
        return SimpleGriddedContext(self.recipe)

    def load_context(self, dataset: Dataset):
        ctx = self.context()
        if "_build" in dataset.store:
            skip_paths = dataset.store["_build"].attrs.get("static_skip_paths", [])
            ctx.skip_paths = {tuple(p) for p in skip_paths}
        return ctx

    def _resolve_static_variables(self) -> list[str]:
        if hasattr(self, "_cached_static_variables"):
            return self._cached_static_variables

        cfg = getattr(self.recipe.output, "static_fields", False)
        if not cfg:
            self._cached_static_variables = []
            return self._cached_static_variables

        all_vars = list(self.minimal_input.variables)
        if cfg is True:
            vmd = self.minimal_input.variables_metadata
            static_vars = [v for v in all_vars if vmd.get(v, {}).get("constant_in_time", False)]
        else:
            unknown = [v for v in cfg if v not in all_vars]
            if unknown:
                raise ValueError(
                    f"output.static_fields contains unknown variable(s): {unknown}. Available variables: {all_vars}"
                )
            static_set = set(cfg)
            static_vars = [v for v in all_vars if v in static_set]

        if not static_vars:
            LOG.info("output.static_fields enabled, but no static variables were identified; using standard layout.")
            self._cached_static_variables = []
            return self._cached_static_variables

        if len(static_vars) == len(all_vars):
            raise ValueError(
                "Cannot store all variables in the static/ subgroup; at least one dynamic variable is required."
            )

        self._cached_static_variables = static_vars
        return self._cached_static_variables

    def _detect_static_skip_paths(self, static_vars: set[str]) -> list[list[str]]:
        """Find Join child action paths that produce only static variables and are unreferenced."""
        import earthkit.data as ekd
        from earthkit.data.core.order import build_remapping

        from ..input.action import Join as JoinAction
        from .result import _field_metadata_callable, _with_name_levels

        ctx = self.minimal_input.context
        remapping = build_remapping(ctx.remapping)
        referenced = ctx.referenced_paths
        skip_paths: list[list[str]] = []

        def _is_referenced(path: tuple[str, ...]) -> bool:
            return any(ref[: len(path)] == path or path[: len(ref)] == ref for ref in referenced)

        def _walk(action: Any) -> None:
            if isinstance(action, JoinAction):
                skippable: list[Any] = []
                for child in action.actions:
                    if child.path not in ctx.results or _is_referenced(child.path):
                        _walk(child)
                        continue
                    fl = ctx.results[child.path]
                    if not isinstance(fl, ekd.FieldList) or len(fl) == 0:
                        _walk(child)
                        continue
                    fl_named = _with_name_levels(fl)
                    child_vars = {remapping(_field_metadata_callable(f))("param_level", default=None) for f in fl_named}
                    if child_vars and child_vars <= static_vars:
                        skippable.append(child)
                    else:
                        _walk(child)

                # Never skip every child of a Join (at least one child must run)
                if len(skippable) < len(action.actions):
                    for child in skippable:
                        skip_paths.append(list(child.path))
                return

            if hasattr(action, "actions"):
                for child in action.actions:
                    _walk(child)

        _walk(self.input.action.input)
        return skip_paths

    def initialise_dataset(self, dataset: Dataset) -> None:
        all_dates = self.groups.provider.full_dates_list()
        static_vars = self._resolve_static_variables()
        static_set = set(static_vars)
        all_vars = list(self.minimal_input.variables)
        dynamic_vars = [v for v in all_vars if v not in static_set]

        shape = (len(all_dates), len(dynamic_vars)) + self.minimal_input.shape[2:]

        assert len(shape) == 4, f"Expected 4D shape, got {shape}"

        coords = dict(self.minimal_input.coords)
        coords["dates"] = all_dates
        coords["variables"] = dynamic_vars
        chunks = self.recipe.output.get_chunking(coords)

        grid_points = self.minimal_input.grid_points
        compressors = self.recipe.output.get_compressors(get_zarr_format(dataset.store))

        # Create root arrays

        dataset.add_array(
            name="data",
            chunks=chunks,
            dtype=self.recipe.output.dtype,
            shape=shape,
            dimensions=("time", "variable", "ensemble", "cell"),
            fill_value=np.nan,
            compressors=compressors,
        )

        dataset.add_array(name="dates", data=np.array(all_dates, "<M8[s]"), dimensions=("time",))
        dataset.add_array(name="latitudes", data=grid_points[0], dimensions=("cell",))
        dataset.add_array(name="longitudes", data=grid_points[1], dimensions=("cell",))

        if static_vars:
            static_shape = (1, len(static_vars)) + self.minimal_input.shape[2:]
            static_coords = dict(coords)
            static_coords["dates"] = [all_dates[0]]
            static_coords["variables"] = static_vars
            raw_static_chunks = self.recipe.output.get_chunking(static_coords)
            static_chunks = tuple(min(c, s) for c, s in zip(raw_static_chunks, static_shape))

            static_data = dataset.add_array(
                name="static/data",
                chunks=static_chunks,
                dtype=self.recipe.output.dtype,
                shape=static_shape,
                dimensions=("time", "variable", "ensemble", "cell"),
                fill_value=np.nan,
                compressors=compressors,
            )

            cube = self.minimal_input.get_cube()
            cube_vars = list(cube.user_coords["param_level"])
            var_to_static_idx = {cube_vars.index(v): i for i, v in enumerate(static_vars)}
            for cubelet in cube.iterate_cubelets():
                local_idx = cubelet.coords
                static_idx = var_to_static_idx.get(local_idx[1])
                if static_idx is not None:
                    static_data[(0, static_idx) + local_idx[2:]] = cubelet.to_numpy()

            all_vmd = self.minimal_input.variables_metadata
            static_vmd = {}
            for v in static_vars:
                entry = dict(all_vmd.get(v, {}))
                entry["constant_in_time"] = True
                static_vmd[v] = entry

            static_attrs = json.loads(
                json.dumps(
                    {
                        "variables": static_vars,
                        "variables_metadata": static_vmd,
                        "constant_fields": sorted(static_vars),
                        "resolution": self.minimal_input.resolution,
                        "field_shape": self.minimal_input.field_shape,
                        "dtype": self.recipe.output.dtype,
                        "shape": list(static_data.shape),
                        "chunks": list(static_data.chunks),
                        "layout": "gridded",
                    },
                    default=_tidy_json,
                )
            )
            dataset.store["static"].attrs.update(static_attrs)
            self._compute_and_store_static_statistics(dataset)

            skip_paths = self._detect_static_skip_paths(static_set)
            if skip_paths:
                build_group = (
                    dataset.store["_build"] if "_build" in dataset.store else dataset.store.create_group("_build")
                )
                build_group.attrs["static_skip_paths"] = skip_paths
                LOG.info(f"Skipping purely-static action(s) during load: {skip_paths}")
