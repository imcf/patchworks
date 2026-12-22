"""Drop label objects outside a size range, in place, after merge.

Meant to run once, globally, on the fully merged label array -- not per
tile, where an object's true size isn't known yet (a tile only sees
whatever fragment of it landed inside that tile's bounds, so a per-tile
filter would clip or drop objects that are only small, or only large,
*within one tile*).

Two-pass streaming algorithm, mirroring :func:`patchworks.relabel_sequential_zarr`
-- safe for arrays far larger than RAM. Pass 1 does a chunk-wise
unique+count to get every label's voxel count (bounded memory: a Python
dict keyed by label id, not the voxels themselves). Pass 2 builds a LUT
that zeroes labels outside `[min_voxels, max_voxels]` -- optionally
renumbering the survivors to a contiguous range in the same pass -- and
applies it chunk by chunk, writing back into the same store.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import zarr

from concurrent.futures import ThreadPoolExecutor

from ._chunks import chunk_slices, cpu_allocation, io_chunks
from ._progress import track

logger = logging.getLogger(__name__)

_LUT_WARN_THRESHOLD = 100_000_000  # warn when max_label > 100 M (LUT > 800 MB)

# Attributes recording how far an in-place size filter got, like the merge's
# `patchworks_merge_state`. Pass 2 rewrites the array through a renumbering
# LUT: a kill part-way leaves old and new ids side by side, and counting them
# again would merge unrelated objects that now share an id.
_FILTER_STATE = "patchworks_size_filter_state"
_FILTER_RESULT = "patchworks_size_filter"


def voxel_volume(voxel_size: "dict[str, float]") -> float:
    """Physical volume of one voxel, from a per-axis calibration.

    Axes missing from *voxel_size* are treated as 1.0 -- e.g. a 2-D
    calibration with no `z` gives an area, not a bogus volume shrunk by a
    fake axis. Units follow whatever *voxel_size* is in (micrometers for
    :func:`patchworks.plugins.ome_zarr.read_pixel_size`).

    Parameters
    ----------
    voxel_size : dict
        Per-axis physical size, e.g. `{"z": .., "y": .., "x": ..}`.

    Returns
    -------
    float
        Product of the given axis sizes.

    Examples
    --------
    >>> voxel_volume({"z": 0.24, "y": 0.10833, "x": 0.10833})
    0.0028164933359999997
    """
    vol = 1.0
    for size in voxel_size.values():
        vol *= size
    return vol


def min_voxels_for_volume(
    min_volume: float, voxel_size: "dict[str, float]"
) -> int:
    """Convert a physical volume threshold to a voxel count.

    Rounds up: an object must reach *min_volume* to survive, so a partial
    voxel's worth of extra volume should not tip it over the line.

    Parameters
    ----------
    min_volume : float
        Minimum object volume to keep, in the same physical units as
        *voxel_size* (micrometers³ for an NGFF calibration).
    voxel_size : dict
        Per-axis physical size -- see :func:`voxel_volume`.

    Returns
    -------
    int
        Minimum voxel count for an object to survive filtering.

    Examples
    --------
    >>> min_voxels_for_volume(5.0, {"z": 0.24, "y": 0.10833, "x": 0.10833})
    1776
    """
    return math.ceil(min_volume / voxel_volume(voxel_size))


def max_voxels_for_volume(
    max_volume: float, voxel_size: "dict[str, float]"
) -> int:
    """Convert a physical volume threshold to a voxel count.

    Rounds down, the mirror image of :func:`min_voxels_for_volume`: an
    object must not *exceed* *max_volume*, so a voxel count whose volume
    would tip past it must not survive.

    Parameters
    ----------
    max_volume : float
        Maximum object volume to keep, in the same physical units as
        *voxel_size* (micrometers³ for an NGFF calibration).
    voxel_size : dict
        Per-axis physical size -- see :func:`voxel_volume`.

    Returns
    -------
    int
        Maximum voxel count for an object to survive filtering.

    Examples
    --------
    >>> max_voxels_for_volume(5.0, {"z": 0.24, "y": 0.10833, "x": 0.10833})
    1775
    """
    return math.floor(max_volume / voxel_volume(voxel_size))


def _filter_params(
    min_voxels: "int | None", max_voxels: "int | None", relabel: bool
) -> dict:
    """The settings a recorded size filter is matched on.

    Parameters
    ----------
    min_voxels, max_voxels : int or None
        The filter's bounds.
    relabel : bool
        Whether the survivors were renumbered.

    Returns
    -------
    dict
        `min_voxels`, `max_voxels` (int or None) and `relabel` (bool).
    """
    return {
        "min_voxels": None if min_voxels is None else int(min_voxels),
        "max_voxels": None if max_voxels is None else int(max_voxels),
        "relabel": bool(relabel),
    }


def record_size_filter(
    z: "zarr.Array",
    min_voxels: "int | None",
    max_voxels: "int | None",
    relabel: bool,
    n_kept: int,
    n_removed: "int | None",
) -> None:
    """Record on a label array that it is size-filtered, and how.

    :func:`filter_labels_by_size` calls it when done; a merge that applied
    the same filter itself (from the tiles' sums) calls it too, so a later
    :func:`filter_labels_by_size` with these settings returns at once
    instead of rewriting the array.

    Parameters
    ----------
    z : zarr.Array
        The label array, open for writing.
    min_voxels, max_voxels : int or None
        The bounds applied.
    relabel : bool
        Whether the survivors were renumbered `1..N`.
    n_kept : int
        Objects left.
    n_removed : int or None
        Objects dropped; `None` when not known (read back as 0).
    """
    # Result first, state last: "done" is only ever seen with its result.
    z.attrs[_FILTER_RESULT] = {
        **_filter_params(min_voxels, max_voxels, relabel),
        "n_kept": int(n_kept),
        "n_removed": None if n_removed is None else int(n_removed),
    }
    z.attrs[_FILTER_STATE] = "done"


def filter_labels_by_size(
    store_path: str,
    component: str,
    min_voxels: "int | None" = None,
    max_voxels: "int | None" = None,
    *,
    relabel: bool = True,
    n_workers: "int | None" = None,
) -> "tuple[int, int]":
    """Drop label objects outside `[min_voxels, max_voxels]`, in place.

    Two-pass streaming scan (see module docstring) -- the array never has
    to fit in RAM.

    Parameters
    ----------
    store_path : str
        Path to the zarr store containing the label array.
    component : str
        Array name inside the store to filter in place.
    min_voxels : int, optional
        Objects with fewer voxels than this are zeroed (dropped). `None`
        (default) sets no lower bound. Use :func:`min_voxels_for_volume` to
        derive this from a physical volume and calibration.
    max_voxels : int, optional
        Objects with more voxels than this are zeroed (dropped) -- e.g. a
        segmentation artifact where several objects merged into one giant
        blob. `None` (default) sets no upper bound. Use
        :func:`max_voxels_for_volume` to derive this from a physical volume
        and calibration.
    relabel : bool, optional
        Renumber the surviving objects to a contiguous `1..N` range in
        the same LUT that drops the out-of-range ones (default `True`)
        -- otherwise the removed ids leave permanent gaps and survivors
        keep their original ids.
    n_workers : int, optional
        Threads reading and writing chunks. Default: the CPUs this process
        may use (the SLURM allocation on a cluster).

    Returns
    -------
    tuple of int
        `(n_kept, n_removed)`. When the array records a finished filter
        with the same bounds and *relabel*, its recorded result, without
        reading or writing the array again.

    Raises
    ------
    ValueError
        If neither *min_voxels* nor *max_voxels* is given.
    RuntimeError
        If an earlier filter of this array stopped while rewriting it, so
        its labels are part renumbered and part not.

    Examples
    --------
    >>> import zarr
    >>> root = zarr.open_group("labels.zarr", mode="w")  # doctest: +SKIP
    >>> root.create_array(
    ...     "labels", shape=(4, 4), chunks=(4, 4), dtype="int32"
    ... )[:] = [
    ...     [0, 1, 1, 0],
    ...     [0, 1, 1, 0],
    ...     [0, 0, 0, 2],
    ...     [0, 0, 0, 0],
    ... ]  # doctest: +SKIP
    >>> filter_labels_by_size("labels.zarr", "labels", min_voxels=2)  # doctest: +SKIP
    (1, 1)
    """
    if min_voxels is None and max_voxels is None:
        raise ValueError(
            "filter_labels_by_size needs min_voxels, max_voxels, or both"
        )

    root = zarr.open_group(store_path, mode="r+")
    z = root[component]
    params = _filter_params(min_voxels, max_voxels, relabel)
    state = z.attrs.get(_FILTER_STATE)
    if state == "running":
        raise RuntimeError(
            f"{store_path}/{component} was left half-filtered by an earlier "
            "size filter, so its labels are part renumbered and part not and "
            "cannot be filtered again. Re-run the segmentation for this label "
            "(delete the label group and its tiles.json) to rebuild it from "
            "scratch."
        )
    done = z.attrs.get(_FILTER_RESULT) if state == "done" else None
    if isinstance(done, dict) and {k: done.get(k) for k in params} == params:
        # A retry after a later failure (the pyramid, say): already filtered.
        logger.info(
            "filter_labels_by_size: %s/%s is already filtered (%s kept); "
            "nothing to do",
            store_path,
            component,
            done["n_kept"],
        )
        return int(done["n_kept"]), int(done.get("n_removed") or 0)
    # Other bounds than a finished filter's: its output is consistent, so
    # filtering it again is safe and runs.
    # Whole shards: threads writing chunks of one shard lose each other's
    slices = chunk_slices(z.shape, io_chunks(z))
    n_threads = max(1, int(n_workers or cpu_allocation()))

    # Pass 1, one chunk per thread; an all-zero chunk is skipped at once.
    def _count(sl):
        """Each object's voxels in one chunk (pass 1).

        Parameters
        ----------
        sl : tuple of slice
            The chunk.

        Returns
        -------
        tuple or None
            `(sl, ids, counts)` without the background, or None for an
            all-zero chunk.
        """
        block = np.asarray(z[sl])
        if not block.any():
            return None
        ids, n = np.unique(block, return_counts=True)
        fg = ids != 0
        return sl, ids[fg].astype(np.int64), n[fg].astype(np.int64)

    # Per-chunk (id, count) arrays, summed once at the end: vectorised, where
    # a per-object Python loop crawls on millions of objects.
    chunk_ids, chunk_counts, occupied = [], [], []
    with ThreadPoolExecutor(n_threads) as pool:
        for res in track(
            pool.map(_count, slices), "size filter: counting", len(slices)
        ):
            if res is not None:
                occupied.append(res[0])
                chunk_ids.append(res[1])
                chunk_counts.append(res[2])
    if chunk_ids:
        all_ids = np.concatenate(chunk_ids)
        all_counts = np.concatenate(chunk_counts)
    else:
        all_ids = all_counts = np.empty(0, dtype=np.int64)
    ids, inverse = np.unique(all_ids, return_inverse=True)
    if ids.size and ids[0] < 0:
        raise ValueError(
            f"label array contains negative label id {int(ids[0])}"
        )
    totals = np.zeros(ids.size, dtype=np.int64)
    np.add.at(totals, inverse, all_counts)

    keep = np.ones(ids.size, dtype=bool)
    if min_voxels is not None:
        keep &= totals >= min_voxels
    if max_voxels is not None:
        keep &= totals <= max_voxels
    kept = ids[keep]
    n_kept = int(kept.size)
    n_removed = int(ids.size) - n_kept

    # Up to the largest id seen, so removed ids map to 0.
    max_label = int(ids[-1]) if ids.size else 0
    if max_label > _LUT_WARN_THRESHOLD:
        logger.warning(
            "filter_labels_by_size: max_label=%d -> LUT size ~%.0f MB.",
            max_label,
            max_label * 8 / 1024**2,
        )
    lut = np.zeros(max_label + 1, dtype=np.int64)
    if n_kept:
        lut[kept] = np.arange(1, n_kept + 1) if relabel else kept

    # Pass 2 only where pass 1 found labels: a background chunk maps to
    # itself. Each task writes its own chunk, so the threads never share one.
    def _apply(sl):
        """Rewrite one chunk through the lookup table (pass 2).

        Parameters
        ----------
        sl : tuple of slice
            The chunk, read and written in place.
        """
        block = np.asarray(z[sl])
        z[sl] = lut[block].astype(z.dtype)

    if n_removed or relabel:
        # From here the array is being overwritten: a crash must leave
        # evidence, not something that looks like untouched input.
        z.attrs[_FILTER_STATE] = "running"
        with ThreadPoolExecutor(n_threads) as pool:
            for _ in track(
                pool.map(_apply, occupied),
                "size filter: writing",
                len(occupied),
            ):
                pass
    record_size_filter(z, min_voxels, max_voxels, relabel, n_kept, n_removed)

    bounds = "-".join(
        str(v) if v is not None else "" for v in (min_voxels, max_voxels)
    )
    logger.info(
        "filter_labels_by_size: dropped %d/%d object(s) outside [%s] voxels, "
        "%d remain",
        n_removed,
        ids.size,
        bounds,
        n_kept,
    )
    return n_kept, n_removed
