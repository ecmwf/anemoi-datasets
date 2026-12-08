# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections.abc import Mapping
from typing import Any

from anemoi.datasets.create.types import DateList

from . import source_registry
from .xarray import XarraySourceBase
from .xarray import load_one


def _required_string(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Icechunk storage requires a non-empty {key!r}")
    return value


def _reject_unknown_keys(config: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown Icechunk storage option(s): {', '.join(sorted(unknown))}")


def _make_storage(icechunk: Any, storage: str | Mapping[str, Any]) -> Any:
    if isinstance(storage, str):
        if not storage.strip():
            raise ValueError("Icechunk storage path must not be empty")
        return icechunk.local_filesystem_storage(storage)
    if not isinstance(storage, Mapping):
        raise TypeError("Icechunk 'storage' must be a local path or a storage configuration mapping")

    config = dict(storage)
    storage_type = config.pop("type", None)
    if storage_type == "local":
        _reject_unknown_keys(config, {"path"})
        return icechunk.local_filesystem_storage(_required_string(config, "path"))
    if storage_type == "s3":
        _reject_unknown_keys(config, {"bucket", "prefix", "region", "anonymous"})
        region = config.get("region")
        if region is not None and (not isinstance(region, str) or not region.strip()):
            raise ValueError("Icechunk S3 storage 'region' must be a non-empty string")
        anonymous = config.get("anonymous", False)
        if not isinstance(anonymous, bool):
            raise TypeError("Icechunk S3 storage 'anonymous' must be a boolean")
        return icechunk.s3_storage(
            bucket=_required_string(config, "bucket"),
            prefix=config.get("prefix"),
            region=region,
            anonymous=anonymous,
            from_env=not anonymous,
        )
    if storage_type == "gcs":
        _reject_unknown_keys(config, {"bucket", "prefix"})
        return icechunk.gcs_storage(
            bucket=_required_string(config, "bucket"),
            prefix=config.get("prefix"),
            from_env=True,
        )
    if storage_type == "azure":
        _reject_unknown_keys(config, {"account", "container", "prefix"})
        prefix = config.get("prefix", "")
        if not isinstance(prefix, str):
            raise ValueError("Icechunk Azure storage 'prefix' must be a string")
        return icechunk.azure_storage(
            account=_required_string(config, "account"),
            container=_required_string(config, "container"),
            prefix=prefix,
            from_env=True,
        )

    raise ValueError("Icechunk storage 'type' must be one of 'local', 's3', 'gcs', or 'azure'")


@source_registry.register("icechunk")
class IcechunkSource(XarraySourceBase):
    """Read an Icechunk repository revision through the shared xarray field conversion."""

    emoji = "🧊"

    def __init__(
        self,
        context: Any,
        storage: str | Mapping[str, Any],
        branch: str | None = None,
        tag: str | None = None,
        snapshot_id: str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.flavour = kwargs.pop("flavour", None)
        self.patch = kwargs.pop("patch", None)
        self.options = kwargs.pop("options", {})
        if not isinstance(self.options, dict):
            raise TypeError("Icechunk 'options' must be a mapping of xarray.open_dataset options")

        selectors = {"branch": branch, "tag": tag, "snapshot_id": snapshot_id}
        self.selector = {key: value for key, value in selectors.items() if value is not None}
        if len(self.selector) != 1 or any(
            not isinstance(value, str) or not value.strip() for value in self.selector.values()
        ):
            raise ValueError("Specify exactly one non-empty Icechunk revision selector: branch, tag, or snapshot_id")

        self.storage = storage
        super().__init__(context, *args, **kwargs)

    def execute_valid_dates(self, dates: DateList):
        return load_one(
            self.emoji,
            self.context,
            list(dates),
            self.storage,
            options=self.options,
            flavour=self.flavour,
            patch=self.patch,
            opener=self.open_dataset,
            **self.kwargs,
        )

    def open_dataset(self, dataset: Any, options: dict[str, Any]) -> Any:
        try:
            import icechunk
        except ImportError as e:
            raise ImportError("Install Icechunk support with `pip install anemoi-datasets[icechunk]`") from e

        import xarray as xr

        repository = icechunk.Repository.open(_make_storage(icechunk, self.storage))
        session = repository.readonly_session(**self.selector)
        open_options = dict(options)
        engine = open_options.pop("engine", "zarr")
        if engine != "zarr":
            raise ValueError("Icechunk sources require xarray's 'zarr' engine")
        data = xr.open_dataset(session.store, engine="zarr", **open_options)

        def retain_session() -> None:
            _ = repository, session

        data.set_close(retain_session)
        return data
