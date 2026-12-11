# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging

import numcodecs
import numpy as np
import zarr
from zarr.core.buffer import default_buffer_prototype

LOG = logging.getLogger(__name__)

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

ZipStore = zarr.storage.ZipStore


def lru_store_cache(store: "str | zarr.abc.store.Store", max_size: int) -> "zarr.abc.store.Store":
    """Wrap a store in an in-memory LRU cache.

    This is the zarr3 counterpart of zarr2's ``LRUStoreCache``: a ``CacheStore``
    backed by a ``MemoryStore``, evicting least recently used entries once
    ``max_size`` bytes are cached. ``CacheStore`` still lives in
    ``zarr.experimental``, so the store is returned unwrapped on the zarr3
    releases that predate it.

    Parameters
    ----------
    store : str or zarr.abc.store.Store
        The store to wrap. A path is turned into a ``LocalStore``.
    max_size : int
        Maximum size of the cache, in bytes.

    Returns
    -------
    zarr.abc.store.Store
        The cached store.
    """
    try:
        from zarr.experimental.cache_store import CacheStore
    except ImportError:
        LOG.warning("Store caching is not available with zarr %s, ignoring cache=%s.", zarr.__version__, max_size)
        return store

    if isinstance(store, str):
        store = DirectoryStore(store)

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
