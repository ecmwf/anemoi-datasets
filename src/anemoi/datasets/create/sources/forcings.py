# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any

from anemoi.transform import Field
from anemoi.transform import FieldList

from anemoi.datasets.create.arguments import ForecastDates
from anemoi.datasets.create.arguments import ValidDates
from anemoi.datasets.create.ensembles import ensemble_member
from anemoi.datasets.create.source import Source

from . import source_registry

# This table is not complete and needs updating

UNITS = dict(
    cos_julian_day="dimensionless",
    cos_latitude="dimensionless",
    cos_local_time="dimensionless",
    cos_longitude="dimensionless",
    sin_julian_day="dimensionless",
    sin_latitude="dimensionless",
    sin_local_time="dimensionless",
    sin_longitude="dimensionless",
    cos_solar_zenith_angle="dimensionless",
    insolation="dimensionless",  # An alias for the one above
)


def _units_for(field: Any) -> str | None:
    """Return the units of a forcing field.

    Looks up the ``UNITS`` table by ``parameter.variable`` first so that
    forcing fields (e.g. cos_latitude) get the correct units even when the
    underlying template GRIB carries a different ``metadata.units`` value.
    """
    param_var = field.get("parameter.variable", default=None)
    if param_var is not None and param_var in UNITS:
        return UNITS[param_var]
    # Not ``metadata.units``: that is the raw GRIB key of the *template* (e.g.
    # "K" for a 2t template), which a forcing field must not report.
    units = field.get("parameter.units", default=None)
    return None if units is None else str(units)


def _units_metadata(field: Any) -> dict[str, str]:
    """The units to set on a forcing field: none when they are not known, so
    that ``units=None`` does not clobber the ``parameter.units`` component.
    """
    units = _units_for(field)
    return {} if units is None else {"units": units}


@source_registry.register("forcings")
class ForcingsSource(Source):
    def __init__(self, context: Any, template: Any, param: list[str]) -> None:
        super().__init__(context)
        self.template = template
        self.param = param

    # The members of the template, one forcing field per member ([0] for a
    # deterministic template). The earthkit forcings source can find them on
    # its own, but it looks them up under the wrong key of its own `unique()`
    # result and so always settles for the single member 0 -- which leaves an
    # ensemble dataset without forcings for every member but the first.
    # Passing `number` explicitly bypasses that search.
    def _numbers(self) -> list[int]:
        return sorted({ensemble_member(f) for f in self.template}) or [0]

    def execute_valid_dates(self, dates: ValidDates) -> Any:
        self.context.trace("\u2705", f"from_source(forcings, {self.template}, {self.param}")
        fields = FieldList.from_source(
            "forcings",
            source_or_dataset=self.template,
            date=list(dates),
            param=self.param,
            number=self._numbers(),
        )
        result = [Field.with_new_metadata(f, **_units_metadata(f)) for f in fields]
        return FieldList.from_fields(result)

    def execute_forecast_dates(self, dates: ForecastDates) -> Any:
        self.context.trace("\u2705", f"from_source(forcings, {self.template}, {self.param}")

        valid_times = [vt for vt, _bt in dates]
        fields = FieldList.from_source(
            "forcings",
            source_or_dataset=self.template,
            date=valid_times,
            param=self.param,
            number=self._numbers(),
        )

        # Index forcing fields by valid_datetime for quick lookup
        fields_by_vdt = {}
        for f in fields:
            fields_by_vdt.setdefault(f.time.valid_datetime(), []).append(f)

        # For each (valid_time, basetime) pair, clone the forcing fields
        # with the correct base_datetime/step metadata
        result = []
        for vt, bt in dates:
            # The step is the lead time itself, not a whole number of hours:
            # flooring it would place several sub-hourly points on the same step.
            meta = dict(
                base_datetime=bt,
                step=vt - bt,
            )
            for f in fields_by_vdt.get(vt, []):
                result.append(Field.with_new_metadata(f, **_units_metadata(f), **meta))

        return FieldList.from_fields(result)
