"""OME-ZARR loading and empty-tile estimation."""

from __future__ import annotations

import contextvars
import functools
import logging
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Union

import dask.array as da
import numpy as np
import zarr
import zarr.storage

logger = logging.getLogger(__name__)


# The codec every array patchworks creates is written with. A ContextVar, so
# `with compression(...)` scopes it to one call without leaking into
# concurrent writers; set_compression() changes the process default.
_COMPRESSION: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "patchworks_compression", default="zstd"
)
_BLOSC_CNAMES = ("zstd", "lz4", "lz4hc", "zlib", "blosclz")


def parse_compression(spec: str) -> tuple[str, str | None, int | None]:
    """Validate a compression spec and split it into its parts.

    Parameters
    ----------
    spec : str
        `"zstd"` / `"zstd:<level>"` (default level 1), `"blosc"` /
        `"blosc:<cname>"` / `"blosc:<cname>:<level>"` (default `zstd`
        at level 5, byte-shuffled), or `"none"`. Case does not matter.

    Returns
    -------
    tuple
        `(kind, cname, level)`.

    Raises
    ------
    ValueError
        For anything else.
    """
    parts = str(spec).strip().lower().split(":")
    kind = parts[0]
    try:
        if kind == "none" and len(parts) == 1:
            return "none", None, None
        if kind == "zstd" and len(parts) <= 2:
            return "zstd", None, int(parts[1]) if len(parts) == 2 else 1
        if kind == "blosc" and len(parts) <= 3:
            cname = parts[1] if len(parts) >= 2 else "zstd"
            level = int(parts[2]) if len(parts) == 3 else 5
            if cname in _BLOSC_CNAMES:
                return "blosc", cname, level
    except ValueError:
        pass
    raise ValueError(
        f"unknown compression {spec!r}; use 'zstd', 'zstd:<level>', "
        "'blosc', 'blosc:<cname>', 'blosc:<cname>:<level>' "
        f"(cname one of {', '.join(_BLOSC_CNAMES)}), or 'none'"
    )


@contextmanager
def compression(spec: str):
    """Write every array created inside the block with *spec*.

    Covers everything patchworks writes -- stage stores, merged labels,
    pyramid levels -- which is how a whole `tile_process` or merge picks a
    codec.

    Parameters
    ----------
    spec : str
        The codec, as :func:`parse_compression` accepts it.

    Examples
    --------
    >>> from patchworks import compression, tile_process
    >>> with compression("blosc:lz4"):  # doctest: +SKIP
    ...     tile_process("image.zarr", fn)
    """
    parse_compression(spec)
    token = _COMPRESSION.set(spec)
    try:
        yield
    finally:
        _COMPRESSION.reset(token)


def set_compression(spec: str) -> None:
    """Set the codec for every array written from now on (default `zstd`).

    Prefer :func:`compression` to scope it; this suits a script that writes
    everything with one codec.

    Parameters
    ----------
    spec : str
        The codec, as :func:`parse_compression` accepts it.
    """
    parse_compression(spec)
    _COMPRESSION.set(spec)


def zarr_compressor_kwargs(zarr_format: int = 3) -> dict:
    """Keyword arguments pinning the compression codec for a new array.

    The codec is the active :func:`compression` (zstd level 1 unless
    changed). zstd is already zarr v3's default, but relying on a library
    default means the stores patchworks writes change silently if that
    default ever moves.

    The codec *object* depends on the format of the array being written, not
    on the installed zarr: zarr-python 3 can write a zarr-v2 array (which is
    what NGFF 0.4 needs), and a v2 array rejects `zarr.codecs` codecs --
    it wants the numcodecs ones.

    Parameters
    ----------
    zarr_format : int, optional
        Format of the array about to be created, 2 or 3 (default 3).

    Returns
    -------
    dict
        `compressors=` holding the codec that format expects (`None`
        for `"none"`).
    """
    kind, cname, level = parse_compression(_COMPRESSION.get())
    if kind == "none":
        return {"compressors": None}
    if zarr_format != 2:
        if kind == "zstd":
            from zarr.codecs import ZstdCodec

            return {"compressors": (ZstdCodec(level=level),)}
        from zarr.codecs import BloscCodec

        return {
            "compressors": (
                BloscCodec(cname=cname, clevel=level, shuffle="shuffle"),
            )
        }
    import numcodecs

    if kind == "zstd":
        return {"compressors": (numcodecs.Zstd(level=level),)}
    return {
        "compressors": (
            numcodecs.Blosc(
                cname=cname, clevel=level, shuffle=numcodecs.Blosc.SHUFFLE
            ),
        )
    }


_URL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def is_remote(path: Union[str, Path, None]) -> bool:
    """Whether *path* is a URL (`s3://`, `gs://`, `https://`, ...).

    zarr reads and writes those through fsspec, so a remote store works as
    input (and as the labels' destination). What must never happen is
    deriving a *local* scratch directory from one with `os.path`: that
    turns `s3://bucket/x.zarr` into a folder called `s3:` in the working
    directory.

    Parameters
    ----------
    path : str, Path or None
        The path to check; `file://` counts as local, None as not remote.

    Returns
    -------
    bool
    """
    text = str(path) if path is not None else ""
    return bool(_URL.match(text)) and not text.startswith("file://")


# A ".zip" path component: the archive name, then the end or a separator.
# A bare substring test also matched directories such as "my.zipfiles/".
_ZIP_PART = re.compile(r"^(.*?\.zip)(?=$|[/\\])(.*)$", re.IGNORECASE)


def split_zip_path(path: Union[str, Path]) -> "tuple[str, str] | None":
    """Split `bundle.zip/inner/group` into `(archive, inner)`.

    Parameters
    ----------
    path : str or Path
        A path that may run into a `.zip` bundle; either slash works.

    Returns
    -------
    tuple of str or None
        The archive and the path inside it (with `/`), or None when no
        path component ends in `.zip`.
    """
    m = _ZIP_PART.match(str(path))
    if m is None:
        return None
    # Zarr keys always use "/", whatever the OS spelled the path with.
    return m.group(1), m.group(2).replace("\\", "/").strip("/")


def open_zarr_source(
    store_path: Union[str, Path],
) -> tuple[Union[str, "zarr.storage.StoreLike"], str]:
    """Resolve a store path, transparently opening a `.zip` bundle.

    A store packed by `pixi run zip` is one file holding
    `<name>.zarr/...`. zarr reads it in place through a `ZipStore`, so
    nothing has to be unpacked first -- but a plain path string does not,
    and every reader here takes a path. This returns what zarr and dask
    should actually be handed, plus the prefix to prepend to a component.

    Parameters
    ----------
    store_path : str or Path
        A `.zarr` directory, or a `.zip` bundle containing one.

    Returns
    -------
    tuple
        `(source, prefix)`. For a directory, the path and `""`. For a
        bundle, an open read-only `ZipStore` and the store's name inside
        it, so a component is addressed as `f"{prefix}/{component}"`.

    Raises
    ------
    ValueError
        If a `.zip` does not hold exactly one top-level store.
    """
    split = split_zip_path(store_path)
    if split is None:
        return str(store_path), ""

    # The bundle may be addressed with a group path after it, e.g.
    # "scan.zarr.zip/labels/cells" -- callers build those by string-joining.
    archive_path, inner = split
    stat = os.stat(archive_path)
    prefix = _zip_top(
        os.path.abspath(archive_path), stat.st_mtime_ns, stat.st_size
    )
    if inner:
        prefix = f"{prefix}/{inner}"
    # A store of its own per caller: a ZipStore serves one read at a time,
    # and one shared by every level of every layer made napari wait for
    # each chunk in turn over the network.
    return zarr.storage.ZipStore(archive_path, mode="r"), prefix


@functools.lru_cache(maxsize=8)
def _zip_top(archive_path: str, mtime_ns: int, size: int) -> str:
    """The name of the one store in a bundle.

    Cached by the archive's version: reading the archive's whole index for
    it again for every level was a second index read each time, on top of
    the store's own.

    Parameters
    ----------
    archive_path : str
        The `.zip` bundle.
    mtime_ns, size : int
        The archive's modification time and size: part of the cache key
        only, so a rewritten bundle is read again.

    Returns
    -------
    str
        The top-level directory's name (`image.zarr`).

    Raises
    ------
    ValueError
        When the bundle holds no store, or several.
    """
    import zipfile

    with zipfile.ZipFile(archive_path) as archive:
        tops = {
            name.split("/", 1)[0] for name in archive.namelist() if "/" in name
        }
    if len(tops) != 1:
        raise ValueError(
            f"{archive_path} must contain exactly one top-level store; found "
            f"{sorted(tops) or 'nothing'}. Bundles written by "
            "`pixi run zip` always do."
        )
    return tops.pop()


def open_group_any(path: Union[str, Path], mode: str = "r"):
    """`zarr.open_group` that also accepts a path *inside* a .zip bundle.

    Callers build group paths by string-joining (`f"{store}/labels"`),
    which a bundle breaks: the archive is a file, not a directory. Split on
    the `.zip` instead, so `bundle.zip/labels/cells` resolves to the
    right group inside it.

    Parameters
    ----------
    path : str or Path
        The group: a directory, a URL, or a path into a bundle.
    mode : str, optional
        zarr's mode (default `"r"`); a bundle is read-only.

    Returns
    -------
    zarr.Group
    """
    source, prefix = open_zarr_source(path)
    return zarr.open_group(source, path=prefix, mode=mode)


#: Micrometres in one of a spatial axis' unit (the OME-Zarr names).
_UM_PER_UNIT = {
    "angstrom": 1e-4,
    "picometer": 1e-6,
    "nanometer": 1e-3,
    "micrometer": 1.0,
    "millimeter": 1e3,
    "centimeter": 1e4,
    "meter": 1e6,
    "inch": 25400.0,
}


def scale_and_offset(
    transforms: Any, ndim: int
) -> "tuple[list[float], list[float]] | None":
    """One scale and one translation for a list of coordinate transforms.

    Parameters
    ----------
    transforms : list of dict or None
        Applied in order; `scale`, `translation`, `identity` and
        `sequence` of those (OME-Zarr 0.4 to 0.6).
    ndim : int
        The number of axes.

    Returns
    -------
    tuple of list, or None
        `(scale, offset)`, a voxel `i` sitting at `scale * i + offset`;
        None when some transform is neither (a rotation, a scale stored as
        an array...).

    Examples
    --------
    >>> scale_and_offset([{"type": "scale", "scale": [2, 4]},
    ...                   {"type": "translation", "translation": [1, 0]},
    ...                   {"type": "scale", "scale": [10, 1]}], 2)
    ([20.0, 4.0], [10.0, 0.0])
    """
    scale, offset = [1.0] * ndim, [0.0] * ndim
    for t in transforms or []:
        kind = t.get("type")
        if kind == "identity":
            continue
        if kind == "sequence":
            inner = scale_and_offset(t.get("transformations"), ndim)
            if inner is None:
                return None
            by, plus = inner
        elif kind == "scale" and len(t.get("scale") or ()) == ndim:
            by, plus = [float(v) for v in t["scale"]], [0.0] * ndim
        elif kind == "translation" and len(t.get("translation") or ()) == ndim:
            by, plus = [1.0] * ndim, [float(v) for v in t["translation"]]
        else:
            return None
        scale = [s * b for s, b in zip(scale, by)]
        offset = [o * b + p for o, b, p in zip(offset, by, plus)]
    return scale, offset


def plain_multiscales(multiscales: Any) -> Any:
    """`multiscales` metadata as OME-Zarr 0.5 writes it, from any version.

    OME-Zarr 0.6 replaced a multiscale's `axes` by `coordinateSystems`,
    and nests each level's scale and translation in a `sequence`. Reading
    the older keys there found the pixels, but neither axes nor voxel size:
    volumes came out in voxels without a word.

    Parameters
    ----------
    multiscales : list of dict or None
        As stored.

    Returns
    -------
    list of dict or None
        The same when it is not 0.6; else a copy with `axes` (those of the
        coordinate system the levels map to) and one scale and translation
        per level.
    """
    if not isinstance(multiscales, list):
        return multiscales
    out = []
    for ms in multiscales:
        systems = ms.get("coordinateSystems") if isinstance(ms, dict) else None
        if not systems or "axes" in ms:
            out.append(ms)
            continue
        by_name = {c.get("name"): c for c in systems}
        first = ((ms.get("datasets") or [{}])[0]).get(
            "coordinateTransformations"
        ) or [{}]
        target = (first[-1].get("output") or {}).get("name")
        axes = (by_name.get(target) or systems[0]).get("axes") or []
        datasets = []
        for ds in ms.get("datasets") or []:
            found = scale_and_offset(
                ds.get("coordinateTransformations"), len(axes)
            )
            if found is None:
                logger.warning(
                    "level %s: a coordinate transformation other than a "
                    "scale and a translation is not read; its voxel size is "
                    "taken as unknown",
                    ds.get("path"),
                )
                transforms = []
            else:
                transforms = [
                    {"type": "scale", "scale": found[0]},
                    {"type": "translation", "translation": found[1]},
                ]
            datasets.append({**ds, "coordinateTransformations": transforms})
        plain = {
            k: v
            for k, v in ms.items()
            if k not in ("coordinateSystems", "coordinateTransformations")
        }
        out.append({**plain, "axes": axes, "datasets": datasets})
    return out


def multiscales_06(multiscales: list[dict]) -> list[dict]:
    """`multiscales` as OME-Zarr 0.6 writes them, from 0.5's.

    For the label images of a 0.6 image, which must be 0.6 as well.

    Parameters
    ----------
    multiscales : list of dict
        With `axes`, and a scale and translation per level.

    Returns
    -------
    list of dict
        With one coordinate system, `intrinsic`, every level maps to.
    """
    out = []
    for ms in multiscales:
        axes = ms["axes"]
        datasets = []
        for ds in ms["datasets"]:
            scale, offset = scale_and_offset(
                ds.get("coordinateTransformations"), len(axes)
            ) or ([1.0] * len(axes), [0.0] * len(axes))
            ends = {
                "input": {"path": ds["path"]},
                "output": {"name": "intrinsic"},
            }
            one = {"type": "scale", "scale": scale}
            transform = (
                {
                    "type": "sequence",
                    **ends,
                    "transformations": [
                        one,
                        {"type": "translation", "translation": offset},
                    ],
                }
                if any(offset)
                else {**one, **ends}
            )
            datasets.append({**ds, "coordinateTransformations": [transform]})
        rest = {k: v for k, v in ms.items() if k not in ("axes", "datasets")}
        out.append(
            {
                **rest,
                "coordinateSystems": [{"name": "intrinsic", "axes": axes}],
                "datasets": datasets,
            }
        )
    return out


def stored_multiscales(attrs: Any) -> Any:
    """A group's `multiscales`, wherever its version keeps them.

    Parameters
    ----------
    attrs : Mapping
        The zarr group's attributes.

    Returns
    -------
    list of dict or None
        As :func:`plain_multiscales` gives them; None without any.
    """
    attrs = dict(attrs)
    found = attrs.get("multiscales") or (attrs.get("ome") or {}).get(
        "multiscales"
    )
    return plain_multiscales(found)


def level_calibration(
    multiscale: dict, level: int
) -> "tuple[dict[str, float], dict[str, float]]":
    """Voxel size and offset of one pyramid level, in micrometres.

    Parameters
    ----------
    multiscale : dict
        A `multiscales` entry (:func:`plain_multiscales`).
    level : int
        The pyramid level.

    Returns
    -------
    tuple of dict
        `(size, offset)` per axis, the level's own transforms and then
        those of the whole multiscale applied, each axis converted from its
        `unit` (none: taken as micrometres). Empty when they are not a
        scale and a translation.
    """
    axes = [
        a if isinstance(a, dict) else {"name": a}
        for a in multiscale.get("axes") or []
    ]
    own = multiscale["datasets"][level].get("coordinateTransformations")
    if not own:
        return {}, {}
    found = scale_and_offset(
        [*own, *(multiscale.get("coordinateTransformations") or [])],
        len(axes),
    )
    if found is None:
        return {}, {}
    size, offset = {}, {}
    for axis, s, o in zip(axes, *found):
        um = _UM_PER_UNIT.get(str(axis.get("unit")).lower(), 1.0)
        size[axis["name"]] = s * um
        offset[axis["name"]] = o * um
    return size, offset


def from_zarr_any(path: Union[str, Path], component: str | None = None):
    """`dask.array.from_zarr` that also accepts a .zip bundle.

    Parameters
    ----------
    path : str or Path
        The store or array: a directory, a URL, or a path into a bundle.
    component : str, optional
        The array inside *path* (a pyramid level, `"0"`).

    Returns
    -------
    dask.array.Array
    """
    import dask.array as _da

    from ._chunks import view_chunks

    source, prefix = open_zarr_source(path)
    inner = _component(prefix, component) if component else prefix
    try:
        arr = zarr.open_array(source, path=inner or "", mode="r")
    except Exception:  # not an array: let dask say what it is
        return (
            _da.from_zarr(source, component=inner)
            if inner
            else _da.from_zarr(source)
        )
    # A sharded array's chunks are small: blocks of a plane of a shard
    return _da.from_zarr(arr, chunks=view_chunks(arr))


def _component(prefix: str, name: str) -> str:
    """Join a bundle prefix and a component, tolerating an empty prefix.

    Parameters
    ----------
    prefix : str
        The path inside the bundle; empty for its root.
    name : str
        The component below it.

    Returns
    -------
    str
    """
    return f"{prefix}/{name}" if prefix else name


def load_ome_zarr(
    store_path: Union[str, Path],
    channel: int | None = 0,
    level: int = 0,
    chunks: tuple[int, ...] | None = None,
) -> da.Array:
    """Load one spatial array from an OME-ZARR store.

    Parameters
    ----------
    store_path : str or Path
        Path to the OME-ZARR store (.zarr directory).
    channel : int, optional
        Channel index to select (axis is dropped). Pass `None` to keep it.
    level : int, optional
        Resolution pyramid level (0 = full resolution).
    chunks : tuple[int, ...], optional
        Target chunk shape for the returned dask array.

    Returns
    -------
    da.Array
        Shape `(z, y, x)` when *channel* is an int, or `(c, z, y, x)`
        when *channel* is None.

    Examples
    --------
    >>> arr = load_ome_zarr("image.zarr", channel=0)  # doctest: +SKIP
    >>> arr.shape  # doctest: +SKIP
    (128, 2048, 2048)
    """
    source, prefix = open_zarr_source(store_path)
    root = zarr.open_group(source, path=prefix, mode="r")
    _ms = stored_multiscales(root.attrs)
    try:
        path = _ms[0]["datasets"][level]["path"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"Cannot read OME-ZARR multiscales metadata at level {level} "
            f"in {store_path!r}"
        ) from exc

    zarr_chunks = chunks
    if chunks is None:
        from ._chunks import view_chunks

        # A sharded array's chunks are small: blocks of a plane of a shard
        zarr_chunks = view_chunks(root[path])
    if chunks is not None and channel is not None:
        zarr_ndim = len(root[path].shape)
        if zarr_ndim > len(chunks):
            zarr_chunks = (1,) * (zarr_ndim - len(chunks)) + tuple(chunks)

    arr = da.from_zarr(
        source, component=_component(prefix, path), chunks=zarr_chunks
    )
    if channel is not None:
        arr = _select_channel(arr, channel, _ms[0], store_path)
    return arr


def _select_channel(arr, channel: int, multiscale: dict, store_path):
    """Index *arr*'s channel axis, or leave it alone when there isn't one.

    `arr[channel]` used to be applied unconditionally, so on a
    single-channel store written as plain `zyx` the default `channel: 0`
    silently sliced away **z** instead. The result stayed a valid array, just
    one dimension short, and surfaced much later as a tile-count mismatch
    against the occupancy grid rather than as anything about channels.

    Parameters
    ----------
    arr : da.Array
        The full array as stored.
    channel : int
        Requested channel index.
    multiscale : dict
        The store's multiscales entry, read for its `axes`.
    store_path : str or Path
        Only used in messages.

    Returns
    -------
    da.Array
        *arr* with the channel axis indexed away, or unchanged when the store
        has no channel axis and channel 0 was requested.
    """
    axes = [
        (a.get("name") if isinstance(a, dict) else a) or ""
        for a in (multiscale.get("axes") or [])
    ]
    if "c" in axes:
        idx = axes.index("c")
        return arr[(slice(None),) * idx + (channel,)]

    # No axes metadata: fall back to shape. A 4-D array is c,z,y,x by the
    # convention this package writes; a 3-D one is z,y,x.
    if not axes and arr.ndim >= 4:
        return arr[channel]

    if channel:
        raise ValueError(
            f"channel={channel} was requested but {store_path!r} has no "
            f"channel axis (axes={axes or 'unknown'}, shape={arr.shape}). "
            "Set channel: null in the config for a single-channel image."
        )
    logger.info(
        "%s has no channel axis; ignoring channel=0 and using the whole "
        "array (shape %s).",
        store_path,
        arr.shape,
    )
    return arr


def _otsu_threshold(sample: np.ndarray) -> float:
    """Otsu threshold of *sample*; falls back to 0 if empty.

    Operates on the full distribution including zeros — zeros are background
    pixels and must be included so Otsu can find the signal/background boundary.

    A NumPy port of `skimage.filters.threshold_otsu` (same histogram: one
    bin per integer value for integer data, 256 bins otherwise, and the same
    between-class variance), so the empty-tile threshold does not quietly
    degrade to 0 when scikit-image, which is not a dependency, is missing.

    Parameters
    ----------
    sample : np.ndarray
        Intensity sample (any shape).

    Returns
    -------
    float
        The Otsu threshold; the single value for a constant sample, `0.0`
        for an empty one.
    """
    sample = np.asarray(sample).ravel()
    if sample.size == 0:
        return 0.0
    if np.issubdtype(sample.dtype, np.floating):
        sample = sample[np.isfinite(sample)]
        if sample.size == 0:
            return 0.0
    lo, hi = sample.min(), sample.max()
    if lo == hi:
        return float(lo)

    if np.issubdtype(sample.dtype, np.integer):
        counts = np.bincount((sample.astype(np.int64) - int(lo)).ravel())
        centers = np.arange(int(lo), int(hi) + 1, dtype=np.float64)
    else:
        counts, edges = np.histogram(sample, bins=256, range=(lo, hi))
        centers = (edges[:-1] + edges[1:]) / 2

    counts = counts.astype(np.float64)
    weight1 = np.cumsum(counts)
    weight2 = np.cumsum(counts[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean1 = np.cumsum(counts * centers) / weight1
        mean2 = (np.cumsum((counts * centers)[::-1]) / weight2[::-1])[::-1]
        variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    return float(centers[np.nanargmax(variance)])


def auto_empty_threshold(
    image: da.Array, channel: int | None, level: int
) -> float:
    """Pick an empty-tile threshold from a cheap bounded sample (Otsu).

    Parameters
    ----------
    image : da.Array
        Image to sample.
    channel : int or None
        Channel hint (kept for signature symmetry).
    level : int
        Pyramid level hint (kept for signature symmetry).

    Returns
    -------
    float
        Otsu threshold over a few small centred windows.
    """
    n = image.ndim
    win = [min(64 if i >= n - 3 else s, s) for i, s in enumerate(image.shape)]
    win = [min(w, 256) if i >= n - 2 else w for i, w in enumerate(win)]
    samples = []
    for frac in (0.33, 0.5, 0.66):
        # Clamp each window inside the array: an axis just longer than the
        # window gave a negative start, which Python reads from the end --
        # an empty or truncated sample instead of a full one.
        sl = tuple(
            slice(start, start + w)
            for start, w in (
                (min(max(0, int(s * frac) - w // 2), s - w), w)
                for s, w in zip(image.shape, win)
            )
        )
        samples.append(np.asarray(image[sl]).ravel())
    sample = np.concatenate(samples)
    thr = _otsu_threshold(sample)
    logger.info(
        "Auto empty_threshold=%.3g (Otsu on %d samples)", thr, len(samples)
    )
    return thr


def estimate_empty_tiles(
    image: Union[da.Array, str, Path],
    tile_shape: tuple[int, ...],
    threshold: float | None = None,
    channel: int | None = 0,
    level: int = 0,
    sample_window: tuple[int, ...] = (24, 256, 256),
) -> dict[str, Any]:
    """Fast preview of which tiles are background before processing.

    For each tile, reads a small centred window (`sample_window`) and tests
    whether its max exceeds *threshold*. Bounded I/O — runs in seconds to
    minutes on terabyte arrays.

    APPROXIMATE: only the tile centre is inspected. The actual `tile_process`
    run always tests the whole tile inline. Use this only to pick a threshold
    and gauge the empty fraction before committing to a full run.

    Parameters
    ----------
    image : da.Array or str or Path
        Dask array or OME-ZARR path.
    tile_shape : tuple[int, ...]
        Tile shape you plan to use, e.g. `(120, 697, 697)`.
    threshold : float, optional
        Empty cutoff (signal <= threshold → empty). None → Otsu on samples.
    channel, level : int, optional
        Used only when *image* is a path.
    sample_window : tuple[int, ...], optional
        Size of the centred window read per tile.

    Returns
    -------
    dict with keys:
        `threshold`, `n_tiles`, `n_occupied`, `empty_fraction`,
        `occupancy` (bool ndarray, one entry per tile in the grid).

    Examples
    --------
    >>> info = estimate_empty_tiles("image.zarr", (120, 697, 697))  # doctest: +SKIP
    >>> print(f"{info['empty_fraction']:.0%} of tiles are background")  # doctest: +SKIP
    >>> labels = tile_process("image.zarr", fn, tile_shape=(120, 697, 697),  # doctest: +SKIP
    ...                       skip_empty=True, empty_threshold=info["threshold"])
    """
    n_spatial = len(tile_shape)

    z_src: Any = None
    if isinstance(image, (str, Path)):
        _root = open_group_any(image)
        _rms = stored_multiscales(_root.attrs)
        try:
            _zpath = _rms[0]["datasets"][level]["path"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Cannot read OME-ZARR multiscales metadata at level {level} "
                f"in {image!r}"
            ) from exc
        z_src = _root[_zpath]
        sp_shape = tuple(z_src.shape[-n_spatial:])
    else:
        arr = image
        sp_shape = tuple(arr.shape[-n_spatial:])

    win = [min(w, t, s) for w, t, s in zip(sample_window, tile_shape, sp_shape)]
    grid = [int(np.ceil(s / t)) for s, t in zip(sp_shape, tile_shape)]

    _ch_prefix: tuple = ()
    if z_src is not None:
        n_leading = z_src.ndim - n_spatial
        if channel is not None and n_leading > 0:
            _ch_prefix = (0,) * (n_leading - 1) + (channel,)

    # Streaming single pass: store only per-tile max (a scalar) and a bounded
    # sample list for Otsu. The old approach stored every tile's full block in
    # `blocks` dict — for 2000 tiles × 24×256×256 × 2 bytes = ~6 GB in RAM.
    _MAX_OTSU_SAMPLES = 500
    samples: list[np.ndarray] = []
    tile_maxes: dict[tuple, float] = {}

    for idx in np.ndindex(*grid):
        sl: list[slice] = []
        for i, t, w, s in zip(idx, tile_shape, win, sp_shape):
            # Centre the window in this tile and keep it inside the tile.
            lo, hi = i * t, min((i + 1) * t, s)
            start = max(lo, min(lo + (hi - lo - w) // 2, hi - w))
            sl.append(slice(start, min(start + w, hi)))

        if z_src is not None:
            block = np.asarray(z_src[_ch_prefix + tuple(sl)])
        else:
            sub = (
                arr[(...,) + tuple(sl)]
                if arr.ndim > n_spatial
                else arr[tuple(sl)]
            )
            block = np.asarray(sub)

        tile_maxes[idx] = float(block.max()) if block.size else 0.0
        if threshold is None and len(samples) < _MAX_OTSU_SAMPLES:
            samples.append(block.ravel())
        # block freed here — not stored

    if threshold is None:
        threshold = _otsu_threshold(
            np.concatenate(samples) if samples else np.zeros(1)
        )

    occupancy = np.zeros(grid, dtype=bool)
    for idx, mx in tile_maxes.items():
        occupancy[idx] = mx > threshold

    n_tiles = int(occupancy.size)
    n_occ = int(occupancy.sum())
    empty_frac = 1.0 - n_occ / n_tiles if n_tiles else 0.0
    logger.info(
        "estimate_empty_tiles: threshold=%.4g  occupied %d/%d tiles  empty=%.0f%%",
        threshold,
        n_occ,
        n_tiles,
        empty_frac * 100,
    )
    return {
        "threshold": float(threshold),
        "n_tiles": n_tiles,
        "n_occupied": n_occ,
        "empty_fraction": empty_frac,
        "occupancy": occupancy,
    }
