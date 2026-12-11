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
from unittest.mock import patch

import pytest
import yaml
from anemoi.transform.filter import Filter
from anemoi.transform.filters import filter_registry
from anemoi.utils.testing import GetTestArchive
from anemoi.utils.testing import GetTestData
from anemoi.utils.testing import skip_if_offline

from .utils.create import create_dataset
from .utils.mock_sources import LoadSource

# Don't import any anemoi.datasets* here,
# otherwise the "Filter" filter will be registered too late
# and not be part of the Recipe pydantic model


HERE = os.path.dirname(__file__)

# The regrid reference was generated on a platform whose scipy cKDTree breaks
# exact nearest-neighbour distance ties differently: 43 of the 10944 output
# points are equidistant between two source points, so the output cannot match
# bit-for-bit on every platform. Remove once the reference is regenerated
# (the failure message prints the upload command).
XFAIL_TESTS = {
    "regrid": "nearest-neighbour tie-breaking is platform-dependent; reference needs regenerating",
}

# find_yamls
NAMES = []
# Recipes with tendency statistics, also built with one loader per group and the finalise
# split into parts (`finalise --prepare`, `--load --parts i/n`, `--tidy`).
TENDENCY_NAMES = []
for path in glob.glob(os.path.join(HERE, "*.yaml")):
    name, _ = os.path.splitext(os.path.basename(path))
    with open(path) as f:
        conf = yaml.safe_load(f)
        if conf.get("skip_test", False):
            continue
        if conf.get("slow_test", False):
            NAMES.append(pytest.param(name, marks=pytest.mark.slow))
            continue
    if name in XFAIL_TESTS:
        NAMES.append(pytest.param(name, marks=pytest.mark.xfail(reason=XFAIL_TESTS[name], strict=False)))
        continue
    NAMES.append(name)
    if (conf.get("statistics") or {}).get("tendencies"):
        TENDENCY_NAMES.append(name)


# Used by pipe.yaml
@filter_registry.register("filter")
class FilterForTesting(Filter):
    def __init__(self, **kwargs):

        self.kwargs = kwargs

    _KEY_MAP = {"level": "vertical.level", "param": "parameter.variable"}

    def forward(self, data):
        kwargs = {self._KEY_MAP.get(k, k): v for k, v in self.kwargs.items()}
        return data.sel(**kwargs)


MARS_REQUESTS = os.path.join(HERE, "requests")

# Set to 1 to rewrite the recorded requests instead of checking them -- which also
# allows a request with no test data to be fetched from the live archive.
UPDATE_MARS_REQUESTS = os.environ.get("ANEMOI_UPDATE_MARS_REQUESTS") == "1"


def _load_baseline(name: str | None) -> dict | None:
    """Read the recorded requests for a recipe as ``md5 -> {count, request}``.

    Parameters
    ----------
    name : str | None
        The recipe name, or None when the caller is not parametrized by one.

    Returns
    -------
    dict | None
        The recorded requests, or None if the recipe has no baseline file. The two
        are distinct: an empty baseline means "asks MARS for nothing", while no
        baseline at all means nobody has recorded this recipe yet.
    """
    if name is None:
        return None
    path = os.path.join(MARS_REQUESTS, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return {e["md5"]: {"count": e["count"], "request": e["request"]} for e in json.load(f)}


def _mock_sources(name: str, get_test_data: GetTestData) -> LoadSource:
    """Build the mock source for a recipe.

    Handing the baseline mars requests over up front lets a changed request fail where it is built,
    before any retrieval.

    Parameters
    ----------
    name : str
        The recipe name.
    get_test_data : GetTestData
        Fixture used to download a request's recorded test data.

    Returns
    -------
    LoadSource
        The mock to patch ``from_source`` with.
    """
    baseline = None if UPDATE_MARS_REQUESTS else _load_baseline(name)
    expected = None if baseline is None else set(baseline)
    return LoadSource(get_test_data, expected=expected, fetch_missing=UPDATE_MARS_REQUESTS)


def _tally(requests: list) -> dict:
    """Collapse recorded requests to ``md5 -> {count, request}``.

    Counting rather than de-duplicating on purpose: retrieving the same field
    twice is a real defect.
    """
    tally: dict = {}
    for entry in requests:
        seen = tally.setdefault(entry["md5"], {"count": 0, "request": entry["request"]})
        seen["count"] += 1
    return tally


def _check_mars_requests(name: str, requests: list) -> None:
    """Assert the recipe asked MARS for exactly what it asked for last time.

    This is the half of the check that can only be made once the build has finished:
    that a baselined request was never asked for, and that none was asked for more
    often than before.

    Parameters
    ----------
    name : str
        The recipe name; names the file the requests are recorded in.
    requests : list
        What ``LoadSource`` recorded during the build.

    Raises
    ------
    AssertionError
        If the requests differ from the recorded ones.
    """
    path = os.path.join(MARS_REQUESTS, name + ".json")
    tally = _tally(requests)

    if UPDATE_MARS_REQUESTS:
        if tally:
            os.makedirs(MARS_REQUESTS, exist_ok=True)
            with open(path, "w") as f:
                json.dump([dict(md5=k, **v) for k, v in sorted(tally.items())], f, indent=2)
                f.write("\n")
        elif os.path.exists(path):
            os.remove(path)
        return

    expected = _load_baseline(name)
    if expected is None:
        assert not tally, (
            f"{name} issued {len(tally)} MARS request(s) but has no recorded baseline.\n"
            "Regenerate with ANEMOI_UPDATE_MARS_REQUESTS=1"
        )
        return

    # Only the baselined md5s are worth walking: ``LoadSource`` was handed this same
    # set and refuses anything outside it, so the build cannot have reached here
    # having asked for something new.
    assert not set(tally) - set(expected), "LoadSource.mars should have rejected an unbaselined request"

    errors = []
    for md5 in sorted(expected):
        was, now = expected[md5], tally.get(md5)
        if now is None:
            errors.append(f"  - no longer asked for:  {json.dumps(was['request'])}")
        elif was["count"] != now["count"]:
            errors.append(f"  ~ retrieved {was['count']}x -> {now['count']}x: {json.dumps(now['request'])}")

    assert not errors, (
        f"{name} no longer asks MARS for the same fields:\n"
        + "\n".join(errors)
        + "\n\nIf the change is intended, regenerate with ANEMOI_UPDATE_MARS_REQUESTS=1"
    )


SKIPPED_TESTS = ["recentre"]


@skip_if_offline
@pytest.mark.parametrize("name", NAMES)
def test_run(name: str, get_test_archive: GetTestArchive, get_test_data: GetTestData) -> None:
    """Run the test for the specified dataset.

    Parameters
    ----------
    name : str
        The name of the dataset.
    get_test_archive : callable
        Fixture to retrieve the test archive.
    get_test_data : GetTestData
        Fixture to retrieve a request's recorded test data.
    """
    _run(name, get_test_archive, get_test_data)


@skip_if_offline
@pytest.mark.parametrize("name", TENDENCY_NAMES)
@pytest.mark.parametrize("finalise_parts", [2, 3, 5])
def test_run_with_parallel_load_and_finalise(
    name: str, finalise_parts: int, get_test_archive: GetTestArchive, get_test_data: GetTestData
) -> None:
    """Build the dataset with one loader per group and the finalise split into ``finalise_parts`` parts.

    The statistics (including the tendencies) must match the reference, which was built in one process.

    Parameters
    ----------
    name : str
        The name of the dataset.
    finalise_parts : int
        The number of ``finalise --load --parts i/n`` parts.
    get_test_archive : callable
        Fixture to retrieve the test archive.
    get_test_data : GetTestData
        Fixture to retrieve a request's recorded test data.
    """
    _run(name, get_test_archive, get_test_data, finalise_parts=finalise_parts)


def _run(
    name: str, get_test_archive: GetTestArchive, get_test_data: GetTestData, finalise_parts: int | None = None
) -> None:
    """Build the dataset and compare it to the reference.

    Parameters
    ----------
    name : str
        The name of the dataset.
    get_test_archive : callable
        Fixture to retrieve the test archive.
    get_test_data : GetTestData
        Fixture to retrieve a request's recorded test data.
    finalise_parts : int, optional
        If set, load each group in its own ``load --parts`` call and split the finalise
        into ``finalise_parts`` parts.

    Raises
    ------
    AssertionError
        If the comparison fails.
    """
    if name in SKIPPED_TESTS:
        pytest.skip("Not ready yet")

    import requests

    load_source = _mock_sources(name, get_test_data)

    # The mars source calls ``FieldList.from_source``, which goes through
    # ``earthkit.data.from_source``: patching that one is enough.
    with patch("earthkit.data.from_source", load_source):
        from anemoi.datasets.create.creator import VERSION

        recipe = os.path.join(HERE, name + ".yaml")
        suffix = "" if finalise_parts is None else f"-load-per-group-finalise-in-{finalise_parts}-parts"
        output = os.path.join(HERE, name + suffix + ".zarr")

        create_dataset(recipe=recipe, output=output, delta=["12h"], finalise_parts=finalise_parts)

        _check_mars_requests(name, load_source.requests)

        missing_reference = False
        try:
            directory = get_test_archive(f"anemoi-datasets/create/mock-mars-{VERSION}/{name}.zarr.tgz")
        except requests.exceptions.HTTPError:
            missing_reference = True
            errors = [f"Reference data for {name} is missing, cannot compare."]

        if not missing_reference:
            from anemoi.datasets.commands.compare import compare_anemoi_datasets

            reference = os.path.join(directory, name + ".zarr")
            errors = compare_anemoi_datasets(reference=reference, actual=output, data=True)

        if errors or missing_reference:
            actual_path = os.path.realpath(output)

            print()
            print("⚠️ To update the reference data, run this:")
            print("cd " + os.path.dirname(actual_path))
            base = os.path.basename(actual_path)
            print(f"tar zcf {base}.tgz {base}")
            print(f"scp {base}.tgz data@anemoi.ecmwf.int:public/anemoi-datasets/create/mock-mars-{VERSION}/")
            print()
            raise AssertionError(f"Comparison failed {errors}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Then run pytest
    pytest.main([__file__, "-v", "-k", "nan"])
