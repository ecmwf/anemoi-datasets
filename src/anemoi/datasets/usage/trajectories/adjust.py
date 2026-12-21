# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any

import numpy as np

from anemoi.datasets.usage.dataset import Dataset


def _trajectory_auto_adjust(
    datasets: list["Dataset"],
    kwargs: dict[str, Any],
    exclude: list[str] | None = None,
    *,
    require_common_dates: bool = False,
) -> tuple[list["Dataset"], dict[str, Any]]:
    """Automatically adjust trajectory datasets based on specified criteria.

    Parameters
    ----------
    datasets : List[Dataset]
        The list of datasets.
    kwargs : Dict[str, Any]
        Additional arguments.
    exclude : Optional[List[str]]
        List of keys to exclude from adjustment.
    require_common_dates : bool
        Require at least two regularly spaced common base dates when adjusting temporal axes.

    Returns
    -------
    tuple[List[Dataset], Dict[str, Any]]
        The adjusted datasets and remaining arguments.
    """
    if "adjust" not in kwargs:
        return datasets, kwargs

    adjust_list = kwargs.pop("adjust")
    if not isinstance(adjust_list, (tuple, list)):
        adjust_list = [adjust_list]

    ALIASES = {
        "all": ["select", "frequency", "start", "end"],
        "dates": ["start", "end", "frequency"],
        "variables": ["select"],
    }

    adjust_set = set()

    for a in adjust_list:
        adjust_set.update(ALIASES.get(a, [a]))

    if exclude is not None:
        adjust_set -= set(exclude)

    extra = set(adjust_set) - set(ALIASES["all"])
    if extra:
        raise ValueError(f"Invalid adjust keys: {extra}")

    subset_kwargs = [{} for _ in datasets]

    if "select" in adjust_set:
        assert "select" not in kwargs, "Cannot use 'select' in adjust and kwargs"

        variables = None

        for d in datasets:
            if variables is None:
                variables = set(d.variables)
            else:
                variables &= set(d.variables)

        if len(variables) == 0:
            raise ValueError("No common variables")

        for i, d in enumerate(datasets):
            if set(d.variables) != variables:
                subset_kwargs[i]["select"] = sorted(variables)

    if adjust_set & {"start", "end"} or (require_common_dates and "frequency" in adjust_set):
        common = datasets[0].base_dates

        for d in datasets[1:]:
            common = np.intersect1d(common, d.base_dates)

        if len(common) == 0:
            raise ValueError("No common trajectory base dates")

        if require_common_dates and (len(common) < 2 or not np.all(np.diff(common) == np.diff(common)[0])):
            raise ValueError("No regularly spaced common trajectory base dates")

    if "start" in adjust_set:
        assert "start" not in kwargs, "Cannot use 'start' in adjust and kwargs"

        start = min(common).astype(object)

        for i, d in enumerate(datasets):
            if start != d.base_dates[0]:
                subset_kwargs[i]["base_start"] = start

    if "end" in adjust_set:
        assert "end" not in kwargs, "Cannot use 'end' in adjust and kwargs"

        end = max(common).astype(object)

        for i, d in enumerate(datasets):
            if end != d.base_dates[-1]:
                subset_kwargs[i]["base_end"] = end

    if "frequency" in adjust_set:
        assert "frequency" not in kwargs, "Cannot use 'frequency' in adjust and kwargs"

    datasets = [d._subset(**subset_kwargs[i]) for i, d in enumerate(datasets)]

    if "frequency" in adjust_set:
        from anemoi.datasets.usage.trajectories.alignment import align_base_dates
        from anemoi.datasets.usage.trajectories.subset import Subset as TrajectorySubset

        indices, frequency = align_base_dates(
            [d.base_dates for d in datasets],
            [d.base_frequency for d in datasets],
        )

        datasets = [
            d
            if selected == list(range(len(d))) and d.base_frequency == frequency
            else TrajectorySubset(
                d,
                selected,
                {"base_frequency": frequency},
            ).mutate()
            for d, selected in zip(datasets, indices)
        ]

        datasets = _adjust_trajectory_steps(datasets)

    return datasets, kwargs


def _adjust_trajectory_steps(
    datasets: list["Dataset"],
) -> list["Dataset"]:
    """Select the common regularly spaced forecast steps."""

    common_steps = datasets[0].steps

    for d in datasets[1:]:
        common_steps = np.intersect1d(common_steps, d.steps)

    if any(not np.array_equal(d.steps, common_steps) for d in datasets):
        if len(common_steps) < 2 or not np.all(np.diff(common_steps) == np.diff(common_steps)[0]):
            raise ValueError("No regularly spaced common trajectory steps")

        from anemoi.datasets.usage.trajectories.subset import StepSubset

        datasets = [
            d
            if np.array_equal(d.steps, common_steps)
            else StepSubset(
                d,
                np.flatnonzero(np.isin(d.steps, common_steps)).tolist(),
            ).mutate()
            for d in datasets
        ]

    return datasets
