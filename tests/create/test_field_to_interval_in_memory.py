# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""``FieldToInterval`` on fields that carry no raw GRIB keys.

A field rebuilt by ``field.set()`` (a filter output, a computed field) no
longer exposes ``startStep``/``endStep``/``date``/``time``; its accumulation
window must then come from the earthkit ``time`` and ``proc`` components.
"""

import datetime

import numpy as np
import pytest
from anemoi.transform import FieldList

from anemoi.datasets.create.sources.accumulate.field_to_interval import FieldToInterval


def _field(step: datetime.timedelta, length: datetime.timedelta | None):
    base = datetime.datetime(2020, 1, 1, 0)
    spec = {
        "data": {"values": np.zeros(4)},
        "parameter": {"variable": "tp", "units": "m"},
        "time": {"base_datetime": base, "step": step},
        "geography": {"latitudes": np.zeros(4), "longitudes": np.arange(4.0)},
    }
    field = FieldList.from_dicts([spec])[0]
    if length is not None:
        field = field.set(**{"proc.time_method": "accum", "proc.time_value": length})
    return field


def test_in_memory_field_interval() -> None:
    interval = FieldToInterval()(_field(datetime.timedelta(hours=12), datetime.timedelta(hours=6)))
    assert interval.base == datetime.datetime(2020, 1, 1, 0)
    assert interval.min == datetime.datetime(2020, 1, 1, 6)
    assert interval.max == datetime.datetime(2020, 1, 1, 12)


def test_in_memory_field_without_length() -> None:
    with pytest.raises(ValueError, match="proc.time_value"):
        FieldToInterval()(_field(datetime.timedelta(hours=12), None))
