# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import json as json_mod
from typing import IO
from typing import Any
from typing import cast

import fsspec

from . import source_registry
from .xarray import XarraySourceBase


@source_registry.register("xarray_kerchunk")
class XarrayKerchunkSource(XarraySourceBase):
    """An Xarray data source that uses the `kerchunk` engine."""

    emoji = "🧱"

    def __init__(
        self,
        context: Any,
        json: str | dict,
        *args: str,
        json_options: dict[str, Any] | None = None,
        storage_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the XarrayKerchunkSource.

        Parameters
        ----------
        context : Any
            Context for the data source.
        json : str | dict
            Kerchunk JSON references as either a dictionary or path/URI to a file containing a JSON object.
        *args
            Additional positional arguments.
        json_options : dict[str, Any] | None, default = None
            Keyword arguments (besides `urlpath`) passed to `fsspec.open` for opening the references file, if any.
        storage_options : dict[str, Any] | None, default = None
            Storage options (besides `fo`) for loading referenced data. Passed to `xarray.open_dataset` under
            `backend_kwargs.storage_options` with `engine="zarr"`, equivalent to the `storage_options` parameter of
            `xarray.open_zarr`.
        **kwargs
            Additional keyword arguments.

        """
        super().__init__(context, *args, **kwargs)

        self.path_or_url = "reference://"

        if isinstance(json, str):
            options = json_options or {}
            options["urlpath"] = json  # ensure urlpath not pre-set in json_options
            with fsspec.open(**options) as f:
                json = json_mod.load(cast("IO[bytes]", f))

        if not isinstance(json, dict):
            msg = f"Loaded references must be a dict, got {type(json).__name__}."
            raise TypeError(msg)

        self.options = {
            "engine": "zarr",
            "backend_kwargs": {
                "consolidated": False,
                "storage_options": {
                    **(storage_options or {}),
                    "fo": json,  # last to override any setting in storage_options
                },
            },
        }
