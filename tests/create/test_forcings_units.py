# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The units of a forcing field never come from its template's raw GRIB metadata."""

from typing import Any

import pytest

from anemoi.datasets.create.sources.forcings import _units_for
from anemoi.datasets.create.sources.forcings import _units_metadata


class _Field:
    """A forcing field built from a GRIB template: the raw ``metadata.units`` are the template's."""

    def __init__(self, variable: str, units: Any = None) -> None:
        self._keys = {"parameter.variable": variable, "parameter.units": units, "metadata.units": "K"}

    def get(self, key: str, default: Any = None) -> Any:
        value = self._keys.get(key)
        return default if value is None else value


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        (_Field("cos_latitude"), "dimensionless"),  # from the table
        (_Field("julian_day", units="dimensionless"), "dimensionless"),  # from the component
        (_Field("julian_day"), None),  # unknown: not the template's "K"
    ],
)
def test_units_for(field: _Field, expected: str | None) -> None:
    assert _units_for(field) == expected


def test_unknown_units_are_left_alone() -> None:
    # ``units=None`` would clobber the ``parameter.units`` component
    assert _units_metadata(_Field("julian_day")) == {}
    assert _units_metadata(_Field("cos_latitude")) == {"units": "dimensionless"}
