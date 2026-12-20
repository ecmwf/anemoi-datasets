# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os
import threading
import zipfile

import numcodecs
import numpy as np
import zarr
from zarr.core.buffer import default_buffer_prototype

ZarrFileNotFoundError = FileNotFoundError


class S3Store(zarr.storage.ObjectStore):
    """We use our class to manage per bucket credentials"""

    def __init__(self, url: str) -> None:
        from obstore.store import S3Store

        try:
            from anemoi.utils.remote.s3 import s3_options
        except ImportError:
            from anemoi.utils.remote.s3 import _s3_options as s3_options

        store = S3Store.from_url(url, **s3_options(url))
        super().__init__(store=store, read_only=True)


def HTTPStore(url: str) -> zarr.storage.FsspecStore:
    return zarr.storage.FsspecStore.from_url(url)


DebugStore = zarr.storage.LoggingStore

DirectoryStore = zarr.storage.LocalStore


class ZipStore(zarr.storage.ZipStore):
    """A ZipStore that can be read from processes forked after it was opened.

    ``zipfile.ZipFile`` reads by seeking and then reading on a single file
    descriptor. A process forked after the store was opened, for example a
    PyTorch DataLoader worker that receives the dataset, inherits that
    descriptor and shares its file offset with its parent and siblings. Their
    reads then interleave and fail with ``zipfile.BadZipFile`` ("Overlapped
    entries", or a file name that differs from the directory) or return wrong
    bytes. For a read-only store opened from a path, the archive is therefore
    reopened the first time a forked process uses it.
    """

    @property
    def _zf(self) -> zipfile.ZipFile:
        """The open archive, reopened if this process did not open it."""
        try:
            zf = self.__dict__["_zf"]
        except KeyError:
            raise AttributeError("_zf") from None
        if self.read_only and self.path is not None and self.__dict__.get("_pid") != os.getpid():
            self._lock = threading.RLock()
            self._zf = zf = zipfile.ZipFile(
                self.path, mode="r", compression=self.compression, allowZip64=self.allowZip64
            )
        return zf

    @_zf.setter
    def _zf(self, value: zipfile.ZipFile) -> None:
        self.__dict__["_zf"] = value
        self.__dict__["_pid"] = os.getpid()


def LRUStoreCache(store: zarr.abc.store.Store, max_size: int | None) -> zarr.storage.WrapperStore:
    """Wrap a store in an in-memory cache of at most ``max_size`` bytes, evicting the least recently used keys."""
    # zarr-python 3 replaced LRUStoreCache with CacheStore, which is still experimental
    from zarr.experimental.cache_store import CacheStore

    return CacheStore(store, cache_store=zarr.storage.MemoryStore(), max_size=max_size)


def zarr_format_kwargs(zarr_format: int) -> dict:
    """Return the keyword arguments selecting the on-disk format of a new zarr store.

    Parameters
    ----------
    zarr_format : int
        The Zarr format to write (2 or 3).

    Returns
    -------
    dict
        The keyword arguments to pass to ``zarr.open_group``.
    """
    if zarr_format not in (2, 3):
        raise ValueError(f"Unsupported zarr_format={zarr_format}, expected 2 or 3")
    return {"zarr_format": zarr_format}


def get_zarr_format(node: zarr.Group | zarr.Array) -> int:
    """Return the Zarr format of a group or array."""
    return node.metadata.zarr_format


def blosc_compressor(
    cname: str = "zstd", clevel: int = 3, shuffle: int = 2, *, zarr_format: int
) -> "zarr.abc.codec.Codec | numcodecs.abc.Codec":
    """Return a Blosc compressor for zarr3.

    Parameters
    ----------
    cname : str
        The Blosc compressor name.
    clevel : int
        The compression level.
    shuffle : int
        The shuffle mode (0=none, 1=byte, 2=bit).
    zarr_format : int
        The Zarr format of the array the compressor is used for.

    Returns
    -------
    zarr.abc.codec.Codec | numcodecs.abc.Codec
        The Blosc compressor codec. Zarr format 2 arrays only accept numcodecs codecs.
    """
    zarr_format_kwargs(zarr_format)

    if zarr_format == 2:
        return numcodecs.Blosc(cname=cname, clevel=clevel, shuffle=shuffle)

    from zarr.codecs import BloscCodec

    shuffle_names = {0: "noshuffle", 1: "shuffle", 2: "bitshuffle"}
    return BloscCodec(cname=cname, clevel=clevel, shuffle=shuffle_names[shuffle])


def read_into(array: zarr.Array, selection: tuple, out: np.ndarray) -> None:
    """Read a basic selection of a zarr array straight into ``out``, which may be a strided view."""
    array.get_basic_selection(selection, out=default_buffer_prototype().nd_buffer.from_numpy_array(out))
