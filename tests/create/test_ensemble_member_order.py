# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Order of the ensemble members on the ensemble axis of a gridded result.

earthkit-data 1.x stores ``ensemble.member`` as a string, so without help the
members of an ensemble sort as strings: 0, 1, 10, 11, 12, 2, 3, ... The
``patch`` given to ``to_cube`` normalises them to integers, but earthkit-data
only honours it when a non-empty remapping is given as well, which
``GriddedResult.get_cube`` ensures. These tests pin that behaviour, so that a
change in earthkit-data (or in ``get_cube``) cannot silently reorder the
members of a dataset.

At least 11 members are needed for the string and the numeric orders to
differ, and the fields are shuffled so that the order cannot come from the
order of the input.
"""

import datetime
import random
from types import SimpleNamespace

import numpy as np
import pytest
from anemoi.transform import Field
from anemoi.transform import FieldList

from anemoi.datasets.create.gridded.context import SimpleGriddedContext
from anemoi.datasets.create.gridded.result import SimpleGriddedResult
from anemoi.datasets.create.recipe.dates import StartEndDates
from anemoi.datasets.dates.groups import GroupOfDates

DATE = datetime.datetime(2020, 1, 1)
N_MEMBERS = 13
N_POINTS = 4


def _field(name: str, member: int | None) -> Field:
    """Build an in-memory field whose values all equal its member number."""
    components = dict(
        values=np.full(N_POINTS, float(member or 0)),
        parameter={"variable": name},
        time={"valid_datetime": DATE},
        geography={"latitudes": np.arange(float(N_POINTS)), "longitudes": np.arange(float(N_POINTS))},
        labels={"name": name},
    )
    if member is not None:
        # As earthkit-data stores it: a string.
        components["ensemble"] = {"member": str(member)}
    return Field.from_components(**components)


def _rebuilt(field: Field) -> Field:
    """Rebuild a field with ``set()``, as accumulations, forcings and filters do."""
    return Field.with_new_metadata(field, **{"labels.rebuilt": True})


def _shuffled(fields: list[Field], seed: int = 0) -> list[Field]:
    fields = list(fields)
    random.Random(seed).shuffle(fields)
    return fields


def _result(fields: list[Field]) -> SimpleGriddedResult:
    """Wrap the fields in a gridded result, as the gridded context does."""
    recipe = SimpleNamespace(build=SimpleNamespace(use_grib_paramid=False, variable_naming="default", remapping=None))
    context = SimpleGriddedContext(recipe)
    provider = StartEndDates(start=DATE.isoformat(), end=DATE.isoformat(), frequency="6h")
    group = GroupOfDates(provider.values, provider)
    return SimpleGriddedResult(context, group, FieldList.from_fields(fields))


def _members(fields: list[Field]) -> list:
    """Return the members of the ensemble axis of the cube built from the fields."""
    cube = _result(fields).get_cube()
    return list(cube.user_coords["ensemble.member"])


def _check_numeric_order(fields: list[Field], variables: list[str]) -> None:
    """Check the ensemble axis is in numeric order and the data follows it."""
    result = _result(fields)
    cube = result.get_cube()

    members = [int(m) for m in cube.user_coords["ensemble.member"]]
    assert members == list(range(N_MEMBERS)), members

    result.build_coords()
    assert [int(m) for m in result.ensembles] == list(range(N_MEMBERS)), result.ensembles
    assert list(result.variables) == variables, result.variables

    # Each field's values equal its member, so the data must follow the axis.
    data = cube.to_numpy().reshape(len(variables), N_MEMBERS, N_POINTS)
    for v in range(len(variables)):
        for i, member in enumerate(members):
            np.testing.assert_array_equal(data[v, i], member)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda m: _field("2t", m), id="from-components"),
        pytest.param(lambda m: _rebuilt(_field("2t", m)), id="rebuilt-by-set"),
        pytest.param(lambda m: _rebuilt(_field("2t", m)) if m % 2 else _field("2t", m), id="mixed"),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ensemble_members_in_numeric_order(build, seed: int) -> None:
    """Shuffled members are placed on the ensemble axis in numeric order."""
    fields = _shuffled([build(m) for m in range(N_MEMBERS)], seed)
    _check_numeric_order(fields, ["2t"])


def test_ensemble_members_in_numeric_order_several_variables() -> None:
    """Every variable gets the same numeric member order, whatever the order of the input."""
    fields = [_field("2t", m) for m in range(N_MEMBERS)]
    fields += [_rebuilt(_field("msl", m)) for m in range(N_MEMBERS)]
    _check_numeric_order(_shuffled(fields), ["2t", "msl"])


def test_deterministic_fields_are_member_zero() -> None:
    """Fields with no ensemble information form a single member, 0."""
    members = _members([_field("2t", None), _rebuilt(_field("msl", None))])
    assert [int(m) for m in members] == [0], members
