"""Zarr-native label merge: boundary scan → scipy CC → parallel relabel.

Three steps, all zarr-native with no dask task graph:
  1. Scan thin boundary slabs → touching label pairs (O(n_faces × face_area))
  2. scipy sparse connected_components on pairs → relabeling LUT
  3. Apply LUT to each chunk in parallel via multiprocessing.Pool

Trade-off: touching-label merge only (overlap_depth=0 semantics for merge).
IoU-overlap merge is not supported here. Keep overlap > 0 during segmentation
for boundary-cell context; trim the halo before staging so chunk boundaries
in the staged zarr are clean for this merge.

Public API
----------
`merge_tile_labels(labeled, write_to, ...)` — standalone merge for labeled
dask arrays or pre-staged zarr stores. Use this directly if you already have
per-tile labels and just need the boundary-stitching step.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import product as _iproduct
import multiprocessing as _mp
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import dask.array as da
import numpy as np
import zarr

from ._chunks import chunk_slices, cpu_allocation, dask_from_zarr, io_chunks
from ._io import is_remote, zarr_compressor_kwargs
from ._progress import track

logger = logging.getLogger(__name__)

_LUT_WARN_THRESHOLD = 100_000_000  # warn when max_label > 100 M (LUT > 800 MB)

# Attributes recording how far an in-place merge got. Needed because an
# in-place merge destroys its own input: a second pass over already-global ids
# would add the per-tile offsets again and can collide unrelated objects.
_MERGE_STATE = "patchworks_merge_state"
_MERGE_COUNT = "patchworks_n_objects"

# Per-worker globals set by _init_worker. The LUT is memory-mapped, so
# workers share one copy instead of each unpickling its own.
_merge_lut: "np.ndarray | None" = None
_merge_src: "zarr.Array | None" = None
_merge_dst: "zarr.Array | None" = None


def _init_worker(lut_path, staged_path, staged_comp, out_path, out_comp):
    """Initialise a merge worker process with the shared paths and LUT.

    Parameters
    ----------
    lut_path : str
        Path to the relabel lookup table (loaded memory-mapped, read-only).
    staged_path : str
        Path to the staged-labels zarr store.
    staged_comp : str
        Component name within the staged store.
    out_path : str
        Path to the output zarr store.
    out_comp : str
        Component name within the output store.

    Returns
    -------
    None
    """
    global _merge_lut, _merge_src, _merge_dst
    # Shared read-only via the OS page cache.
    _merge_lut = np.load(lut_path, mmap_mode="r")
    _merge_src = zarr.open_group(staged_path, mode="r")[staged_comp]
    _merge_dst = zarr.open_group(out_path, mode="r+")[out_comp]


def _reset_worker() -> None:
    """Drop the worker state after an in-process (single-worker) relabel.

    Otherwise the calling process keeps the LUT memory-mapped after the
    merge returns: on Linux its disk space is not freed although the file is
    deleted, and on Windows the temp directory cannot be removed at all.
    """
    global _merge_lut, _merge_src, _merge_dst
    _merge_lut = _merge_src = _merge_dst = None


def _relabel_chunk_worker(task: tuple) -> None:
    """Apply the relabel LUT to one chunk and write it to the output store.

    Parameters
    ----------
    task : tuple
        `(chunk_slice, offset)`. *chunk_slice* selects this chunk in both
        stores. *offset* is added to the chunk's non-zero (tile-local) ids
        before the LUT lookup, which is what makes them globally unique; pass
        0 when the store already holds global ids.

    Returns
    -------
    None
    """
    chunk_slice, offset = task
    src, dst = _merge_src, _merge_dst
    block = np.asarray(src[chunk_slice])
    nz = block > 0
    if not nz.any():
        dst[chunk_slice] = np.zeros(block.shape, dtype=dst.dtype)
        return
    lut = _merge_lut
    # Gather only the non-zero ids: labels are sparse, so this stays far
    # smaller than widening the whole block to int64.
    ids = block[nz].astype(np.int64) + int(offset)
    max_b = int(ids.max())
    if max_b >= len(lut):
        ext = np.arange(len(lut), max_b + 1, dtype=np.int64)
        lut = np.concatenate([lut, ext])
    out = np.zeros(block.shape, dtype=np.int64)
    out[nz] = lut[ids]
    dst[chunk_slice] = out.astype(dst.dtype)


def _boundary_face_specs(
    shape: tuple[int, ...], chunk_shape: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Enumerate interior chunk boundaries to scan for touching labels.

    Parameters
    ----------
    shape : tuple of int
        Array shape.
    chunk_shape : tuple of int
        Chunk shape.

    Returns
    -------
    list of tuple of int
        `(axis, position)` pairs, one per interior chunk boundary.
    """
    specs = []
    for ax, (s, cs) in enumerate(zip(shape, chunk_shape)):
        pos = cs
        while pos < s:
            specs.append((ax, pos))
            pos += cs
    return specs


def _transverse_shifts(n_face_axes: int, connectivity: int) -> list:
    """In-plane offsets to a neighbour across a face, for *connectivity*.

    One step across the face plus `k` steps within it is a neighbour when
    `1 + k <= connectivity` (:func:`scipy.ndimage.generate_binary_structure`).

    Parameters
    ----------
    n_face_axes : int
        The axes of the face (the array's axes but the one crossed).
    connectivity : int
        1 across faces only; 2 also across edges; 3 also across corners.

    Returns
    -------
    list of tuple of int
        The offsets, one entry per face axis, `(0, ...)` included.
    """
    from itertools import product

    return [
        d
        for d in product((-1, 0, 1), repeat=n_face_axes)
        if 1 + sum(map(abs, d)) <= connectivity
    ]


def _face_neighbours(grid, ax, face_axes, n_per_dim) -> list:
    """Flat indices of the far-side chunk and its neighbours across the face.

    One step along any face axes, inside the grid.

    Parameters
    ----------
    grid : sequence of int
        The near-side chunk's grid position.
    ax : int
        The axis crossed: the far side is one chunk further along it.
    face_axes : sequence of int
        The other axes.
    n_per_dim : sequence of int
        The chunk grid's shape.

    Returns
    -------
    list of int
        Row-major chunk indices.
    """
    from itertools import product

    out = []
    for d in product((-1, 0, 1), repeat=len(face_axes)):
        g = list(grid)
        g[ax] += 1  # *grid* was moved to the near side
        for a, k in zip(face_axes, d):
            g[a] += k
        if all(0 <= g[a] < n_per_dim[a] for a in face_axes):
            out.append(int(np.ravel_multi_index(tuple(g), n_per_dim)))
    return out


def _scan_touching_pairs(
    zarr_path: str,
    component: str,
    chunk_shape: tuple[int, ...],
    label_offsets: "np.ndarray | None" = None,
    n_workers: int = 1,
    has_labels: "np.ndarray | None" = None,
    progress: bool = False,
    connectivity: int = 1,
) -> np.ndarray:
    """Scan chunk-boundary slabs; return (N, 2) int64 array of touching pairs.

    Reads the boundary face one zarr-chunk column at a time so memory per read
    is bounded to one chunk (~200 MB). Reading the full face at once
    (slice(None) on face axes) would allocate face_area × 8 bytes in one shot —
    e.g. 37888 × 27392 × 8 = 8 GiB for a single z-face (OOM on real datasets).

    Parameters
    ----------
    zarr_path : str
        Path to the staged-labels zarr store.
    component : str
        Component name within the store.
    chunk_shape : tuple of int
        Chunk shape (sets the per-read column size).
    label_offsets : np.ndarray, optional
        Per-chunk id offset (row-major, see :func:`_offsets_from_counts`).
        When given, the store holds tile-local ids and the offsets are applied
        here, on the two chunks either side of each boundary -- so the pairs
        come out global without the store ever being rewritten. Each read is
        confined to one chunk column, so both sides are a single chunk and the
        offsets are plain scalars.
    n_workers : int
        Threads to scan with. Each task reads its own slab, so this is
        embarrassingly parallel and was needlessly serial.
    has_labels : np.ndarray, optional
        Per-chunk boolean: does this chunk hold any label? A boundary next to
        an empty chunk can never produce a touching pair, so those columns are
        not read at all. On a sparse image (`skip_empty`) that is most of
        them.
    progress : bool, optional
        Log the scan's progress (default False).
    connectivity : int
        Which neighbours touch, as :func:`scipy.ndimage.generate_binary_structure`
        counts them: 1 across faces only; 2 also across edges; 3 (in 3-D)
        also across corners. Must match the connectivity the tiles were
        labelled with. Above 1, each slab is read one voxel wider on every
        side across the face, so voxels touching diagonally across the
        boundary -- into a diagonal neighbour chunk too -- are paired.

    Returns
    -------
    np.ndarray
        `(N, 2)` int64 array of unique label pairs touching across a
        boundary.
    """
    root = zarr.open_group(zarr_path, mode="r")
    arr = root[component]
    shape = arr.shape
    n_per_dim = [(s + c - 1) // c for s, c in zip(shape, chunk_shape)]

    # One task per chunk-column of one boundary face. Each reads its own slab
    # and produces its own pairs, so they are independent.
    tasks: list[tuple[int, int, tuple[int, ...], int, int]] = []
    skipped = 0
    for ax, pos in _boundary_face_specs(shape, chunk_shape):
        face_axes = [a for a in range(arr.ndim) if a != ax]
        face_ranges = [range(0, shape[a], chunk_shape[a]) for a in face_axes]
        for offsets in _iproduct(*face_ranges):
            grid = [0] * arr.ndim
            for a, off in zip(face_axes, offsets):
                grid[a] = off // chunk_shape[a]
            grid[ax] = pos // chunk_shape[ax]
            b_idx = int(np.ravel_multi_index(tuple(grid), n_per_dim))
            grid[ax] -= 1  # the chunk on the near side of the boundary
            a_idx = int(np.ravel_multi_index(tuple(grid), n_per_dim))
            # A pair needs a non-zero label on *both* sides, so a boundary
            # touching an empty chunk cannot produce one -- don't read it.
            # Diagonally, the far side is b and its neighbours across the face.
            if has_labels is not None:
                far = (
                    [b_idx]
                    if connectivity <= 1
                    else _face_neighbours(grid, ax, face_axes, n_per_dim)
                )
                if not (has_labels[a_idx] and has_labels[far].any()):
                    skipped += 1
                    continue
            tasks.append((ax, pos, offsets, a_idx, b_idx))
    if skipped:
        logger.info(
            "boundary scan: skipping %d/%d columns that border an empty chunk",
            skipped,
            skipped + len(tasks),
        )

    shifts = _transverse_shifts(arr.ndim - 1, connectivity)

    def _one(task: tuple) -> "np.ndarray | None":
        """The touching pairs across one chunk column of one boundary face.

        Parameters
        ----------
        task : tuple
            `(ax, pos, offsets, a_idx, b_idx)`: the axis crossed, the
                boundary's position on it, the column's start on the face axes,
            and
            the chunks before and after the boundary (for their id offsets).

        Returns
        -------
        np.ndarray or None
            `(N, 2)` sorted unique pairs, or None when none touch.
        """
        ax, pos, offsets, a_idx, b_idx = task
        face_axes = [a for a in range(arr.ndim) if a != ax]
        if connectivity <= 1:
            sl: list = [slice(None)] * arr.ndim
            sl[ax] = slice(pos - 1, pos + 1)
            for a, off in zip(face_axes, offsets):
                sl[a] = slice(off, min(off + chunk_shape[a], shape[a]))
            slab = np.moveaxis(np.asarray(arr[tuple(sl)]), ax, 0)
            a_vals = slab[0].ravel().astype(np.int64)
            b_vals = slab[1].ravel().astype(np.int64)
            if label_offsets is not None:
                a_vals[a_vals > 0] += label_offsets[a_idx]
                b_vals[b_vals > 0] += label_offsets[b_idx]
            mask = (a_vals > 0) & (b_vals > 0) & (a_vals != b_vals)
            if not mask.any():
                return None
            pairs = np.sort(
                np.stack([a_vals[mask], b_vals[mask]], axis=1), axis=1
            )
            return np.unique(pairs, axis=0)
        # Diagonal neighbours: the near plane over this chunk column, the far
        # plane one voxel wider on every face axis (zero beyond the array),
        # compared at every in-plane shift the connectivity allows. The far
        # margin lies in other chunks, so its offsets are per voxel.
        near_sl: list = [slice(None)] * arr.ndim
        far_sl: list = [slice(None)] * arr.ndim
        near_sl[ax] = slice(pos - 1, pos)
        far_sl[ax] = slice(pos, pos + 1)
        pads, sizes, starts = [], [], []
        for a, off in zip(face_axes, offsets):
            stop = min(off + chunk_shape[a], shape[a])
            lo, hi = max(off - 1, 0), min(stop + 1, shape[a])
            near_sl[a] = slice(off, stop)
            far_sl[a] = slice(lo, hi)
            pads.append((1 - (off - lo), 1 - (hi - stop)))
            sizes.append(stop - off)
            starts.append(off - 1)
        near = np.moveaxis(np.asarray(arr[tuple(near_sl)]), ax, 0)[0]
        far = np.moveaxis(np.asarray(arr[tuple(far_sl)]), ax, 0)[0]
        near = near.astype(np.int64)
        far = np.pad(far.astype(np.int64), pads)
        if label_offsets is not None:
            near[near > 0] += label_offsets[a_idx]
            far_grid = [
                np.clip(
                    (s0 + np.arange(n + 2)) // chunk_shape[a],
                    0,
                    n_per_dim[a] - 1,
                )
                for a, s0, n in zip(face_axes, starts, sizes)
            ]
            coords = [0] * arr.ndim
            coords[ax] = pos // chunk_shape[ax]
            for a, g in zip(face_axes, far_grid):
                coords[a] = g
            idx = np.ravel_multi_index(
                tuple(np.ix_(*[np.atleast_1d(c) for c in coords])), n_per_dim
            )
            far_off = np.asarray(label_offsets)[np.squeeze(idx, axis=ax)]
            far = np.where(far > 0, far + far_off, 0)
        found = []
        for d in shifts:
            window = tuple(slice(1 + k, 1 + k + n) for k, n in zip(d, sizes))
            b_vals = far[window].ravel()
            a_vals = near.ravel()
            mask = (a_vals > 0) & (b_vals > 0) & (a_vals != b_vals)
            if mask.any():
                found.append(np.stack([a_vals[mask], b_vals[mask]], axis=1))
        if not found:
            return None
        pairs = np.sort(np.vstack(found), axis=1)
        return np.unique(pairs, axis=0)

    nw = max(1, min(n_workers, len(tasks)))
    if nw <= 1:
        results = list(
            track(
                (_one(t) for t in tasks),
                "scan boundaries",
                len(tasks),
                enabled=progress,
            )
        )
    else:
        # Reads and decompression release the GIL, so threads scale here and
        # nothing has to be pickled across processes.
        with ThreadPoolExecutor(max_workers=nw) as pool:
            results = list(
                track(
                    pool.map(_one, tasks),
                    "scan boundaries",
                    len(tasks),
                    enabled=progress,
                )
            )

    all_pairs = [r for r in results if r is not None]
    if not all_pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.unique(np.vstack(all_pairs), axis=0)


def _pair_stats(a_ids: np.ndarray, b_ids: np.ndarray):
    """Overlap counts of `(a, b)` pairs and each side's voxel counts.

    Parameters
    ----------
    a_ids, b_ids : np.ndarray
        Two label arrays of the same region, of the same shape.

    Returns
    -------
    tuple
        `(pairs, inter, a_area, b_area)`: *pairs* `(N, 2)` overlapping
        ids, *inter* their overlap in voxels, and the areas as dicts
        `{id: voxels}`, background excluded.
    """
    a = np.asarray(a_ids, dtype=np.int64).ravel()
    b = np.asarray(b_ids, dtype=np.int64).ravel()
    both = (a > 0) & (b > 0)
    if both.any():
        # One int64 key per pair: a 1-D unique is ~12x faster than unique
        # over rows, and the scan's threads otherwise wait on each other.
        a_both, b_both = a[both], b[both]
        base = int(b_both.max()) + 1
        if int(a_both.max()) < np.iinfo(np.int64).max // base:
            keys, inter = np.unique(a_both * base + b_both, return_counts=True)
            pairs = np.stack([keys // base, keys % base], axis=1)
        else:
            pairs, inter = np.unique(
                np.stack([a_both, b_both], axis=1), axis=0, return_counts=True
            )
    else:
        pairs = np.empty((0, 2), dtype=np.int64)
        inter = np.empty(0, dtype=np.int64)
    a_u, a_n = np.unique(a[a > 0], return_counts=True)
    b_u, b_n = np.unique(b[b > 0], return_counts=True)
    return (
        pairs,
        inter,
        dict(zip(a_u.tolist(), a_n.tolist())),
        dict(zip(b_u.tolist(), b_n.tolist())),
    )


def _iou_face_pairs(
    windows: list[tuple[np.ndarray, np.ndarray]],
    threshold: float,
    scores: "list[float] | None" = None,
    weak: "list[tuple[int, int, float]] | None" = None,
) -> np.ndarray:
    """Pairs the two tiles agree are one object, over the overlap zone.

    A pair is joined when each is the other's best match and their overlap
    covers at least *threshold* of the smaller one. Measured against the
    smaller, not the union (IoU): a tile sees a cell crossing the zone cut
    off where its read region ends, and that cut version lies inside the
    whole one. Mutual best matches only, so one tile's merged blob cannot
    glue two cells together.

    Parameters
    ----------
    windows : list of tuple of np.ndarray
        Each two label arrays of one region, as seen by the tile on either
        side; counts are summed over all windows.
    threshold : float
        The overlap fraction of the smaller object needed to join.
    scores : list of float, optional
        Receives the overlap of every mutual best match.
    weak : list, optional
        Receives the mutual best matches below *threshold*, as
        `(a, b, score)`.

    Returns
    -------
    np.ndarray
        `(N, 2)` int64 pairs to join.
    """
    inter: dict[tuple[int, int], int] = {}
    a_area: dict[int, int] = {}
    b_area: dict[int, int] = {}
    for a_view, b_view in windows:
        pairs, counts, aa, ba = _pair_stats(a_view, b_view)
        for (ai, bi), c in zip(pairs.tolist(), counts.tolist()):
            inter[(ai, bi)] = inter.get((ai, bi), 0) + c
        for k, v in aa.items():
            a_area[k] = a_area.get(k, 0) + v
        for k, v in ba.items():
            b_area[k] = b_area.get(k, 0) + v
    best_a: dict[int, tuple[int, int]] = {}
    best_b: dict[int, tuple[int, int]] = {}
    for (a, b), c in inter.items():
        if c > best_a.get(a, (0, 0))[0]:
            best_a[a] = (c, b)
        if c > best_b.get(b, (0, 0))[0]:
            best_b[b] = (c, a)
    keep = []
    for a, (c, b) in best_a.items():
        if best_b[b][1] != a:
            continue
        score = c / min(a_area[a], b_area[b])
        if scores is not None:
            scores.append(score)
        if score >= threshold:
            keep.append((a, b))
        elif weak is not None:
            weak.append((a, b, score))
    return np.asarray(keep, dtype=np.int64).reshape(-1, 2)


def _load_halo(halo_dir: str, index: int, key: str) -> "np.ndarray | None":
    """One strip of a tile's halo file.

    Only that member is decompressed, not every side's.

    Parameters
    ----------
    halo_dir : str
        The directory of `<index>.npz` halo files.
    index : int
        The tile.
    key : str
        The strip: `"<axis>+"` (beyond the tile's end) or `"<axis>-"`
        (before its start).

    Returns
    -------
    np.ndarray or None
        The strip, or None when the file or the strip is missing.
    """
    path = os.path.join(halo_dir, f"{int(index)}.npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as npz:
        return npz[key] if key in npz.files else None


def _scan_iou_pairs(
    zarr_path: str,
    component: str,
    chunk_shape: tuple[int, ...],
    halo_dir: str,
    label_offsets: np.ndarray,
    threshold: float,
    n_workers: int = 1,
    progress: bool = False,
    has_labels: "np.ndarray | None" = None,
    weak_out: "list[tuple[int, int, float]] | None" = None,
) -> np.ndarray:
    """IoU-matched label pairs across every chunk (= tile) boundary.

    Touching-label merging joins *anything* that touches across a boundary,
    so two distinct cells pressed against each other at a seam become one.
    Here both tiles' predictions of the overlap zone are compared instead:
    tile A's halo strip beyond the boundary against B's staged core there,
    and B's halo strip against A's core on the other side. A pair is joined
    only when its IoU over that zone reaches *threshold* -- i.e. when the two
    tiles agree they saw the same object.

    A boundary with no halo on either side (a one-voxel-thick axis, e.g. 2-D
    tiles stacked in z) falls back to the IoU of the two boundary slices,
    which is Cellpose's own `stitch_threshold` rule for 2-D -> 3-D.

    Parameters
    ----------
    zarr_path, component : str
        The staged store and array (tile-local ids, one chunk per tile).
    chunk_shape : tuple of int
        Chunk (= tile) shape.
    halo_dir : str
        Directory of `<index>.npz` halo files from
        :func:`patchworks.stage_tile` (`halo_dir=`).
    label_offsets : np.ndarray
        Per-tile id offset (row-major), making ids global.
    threshold : float
        Minimum IoU to join a pair.
    n_workers : int
        Threads to scan with.
    progress : bool, optional
        Log progress.
    has_labels : np.ndarray of bool, optional
        Per tile, whether it holds any label. A face with an empty tile on
        either side is skipped: its halo strips are empty too (they keep
        only the core's ids), so nothing there can match.
    weak_out : list, optional
        Receives the mutual best matches below *threshold*, as
        `(a, b, score)`, for :func:`_rescue_small_pieces`.

    Returns
    -------
    np.ndarray
        `(N, 2)` int64 array of global label pairs to join.
    """
    arr = zarr.open_group(zarr_path, mode="r")[component]
    shape = arr.shape
    grid = [(s + c - 1) // c for s, c in zip(shape, chunk_shape)]
    slices = chunk_slices(shape, chunk_shape)

    tasks = []
    for ia in range(len(slices)):
        ga = np.unravel_index(ia, grid)
        for ax in range(arr.ndim):
            if ga[ax] + 1 < grid[ax]:
                gb = list(ga)
                gb[ax] += 1
                ib = int(np.ravel_multi_index(gb, grid))
                if has_labels is not None and not (
                    has_labels[ia] and has_labels[ib]
                ):
                    continue
                tasks.append((ia, ib, ax))

    def _one(task) -> np.ndarray:
        """The pairs to join across one tile boundary.

        Parameters
        ----------
        task : tuple
            `(ia, ib, ax)`: the tiles before and after the boundary, and the
            axis crossed.

        Returns
        -------
        tuple
            `(pairs, scores)` from :func:`_iou_face_pairs`.
        """
        ia, ib, ax = task
        oa, ob = int(label_offsets[ia]), int(label_offsets[ib])
        sa = slices[ia]
        pos = sa[ax].stop

        def glob(ids: np.ndarray, off: int) -> np.ndarray:
            """Tile-local ids made global, background kept at 0.

            Parameters
            ----------
            ids : np.ndarray
                The tile's labels.
            off : int
                The tile's id offset.

            Returns
            -------
            np.ndarray
                int64 ids.
            """
            ids = np.asarray(ids, dtype=np.int64)
            return np.where(ids > 0, ids + off, 0)

        hi = _load_halo(halo_dir, ia, f"{ax}+")  # A's view beyond pos
        lo = _load_halo(halo_dir, ib, f"{ax}-")  # B's view before pos
        sb = slices[ib]
        windows = []
        if hi is not None:
            w = min(hi.shape[ax], sb[ax].stop - pos)
            if w > 0:
                hi_sl = [slice(None)] * hi.ndim
                hi_sl[ax] = slice(0, w)
                region = list(sa)
                region[ax] = slice(pos, pos + w)
                windows.append(
                    (glob(hi[tuple(hi_sl)], oa), glob(arr[tuple(region)], ob))
                )
        if lo is not None:
            w = min(lo.shape[ax], pos - sa[ax].start)
            if w > 0:
                lo_sl = [slice(None)] * lo.ndim
                lo_sl[ax] = slice(lo.shape[ax] - w, lo.shape[ax])
                region = list(sa)
                region[ax] = slice(pos - w, pos)
                windows.append(
                    (glob(arr[tuple(region)], oa), glob(lo[tuple(lo_sl)], ob))
                )
        if not windows:
            # No halo either side: IoU of the two boundary slices.
            region = list(sa)
            region[ax] = slice(pos - 1, pos + 1)
            slab = np.moveaxis(np.asarray(arr[tuple(region)]), ax, 0)
            windows.append((glob(slab[0], oa), glob(slab[1], ob)))
        scores: list[float] = []
        weak: list[tuple[int, int, float]] = []
        pairs = _iou_face_pairs(windows, threshold, scores, weak)
        if weak_out is not None:
            weak_out.extend(weak)  # list.extend holds the GIL: thread-safe
        return pairs, scores

    nw = max(1, min(n_workers, len(tasks)))
    if nw <= 1:
        results = list(
            track(
                (_one(t) for t in tasks),
                "IoU boundaries",
                len(tasks),
                enabled=progress,
            )
        )
    else:
        with ThreadPoolExecutor(max_workers=nw) as pool:
            results = list(
                track(
                    pool.map(_one, tasks),
                    "IoU boundaries",
                    len(tasks),
                    enabled=progress,
                )
            )
    scores = np.asarray([v for _, sc in results for v in sc], dtype=float)
    if scores.size:
        # How well the tiles agreed across the seams: a low median means
        # they segment differently there, whatever the threshold.
        p10, p50 = np.percentile(scores, [10, 50])
        logger.info(
            "IoU stitching: %d match(es) across seams, overlap of the smaller "
            "p10 %.2f, median %.2f; %d (%.0f%%) at or above %.2f joined",
            scores.size,
            p10,
            p50,
            int((scores >= threshold).sum()),
            100 * float((scores >= threshold).mean()),
            threshold,
        )
    found = [r for r, _ in results if r.size]
    if not found:
        return np.empty((0, 2), dtype=np.int64)
    return np.unique(np.vstack(found), axis=0)


def _halo_counts(halo_dir: str, n_chunks: int) -> "list[int] | None":
    """Per-tile label counts recorded in the halo files, if all are there.

    Parameters
    ----------
    halo_dir : str
        The directory of `<index>.npz` halo files.
    n_chunks : int
        The number of tiles.

    Returns
    -------
    list of int or None
        One count per tile, or None when a file or its count is missing.
    """
    counts = []
    for i in range(n_chunks):
        path = os.path.join(halo_dir, f"{i}.npz")
        if not os.path.exists(path):
            return None
        with np.load(path) as npz:
            if "n" not in npz.files:
                return None
            counts.append(int(npz["n"]))
    return counts


def _build_relabel_lut(pairs: np.ndarray, max_label: int) -> np.ndarray:
    """Build a relabel LUT from touching pairs via connected components.

    Parameters
    ----------
    pairs : np.ndarray
        `(N, 2)` array of touching label pairs.
    max_label : int
        Largest label id present.

    Returns
    -------
    np.ndarray
        Lookup table mapping each old label to its merged (component) id.
    """
    if max_label > _LUT_WARN_THRESHOLD:
        logger.warning(
            "_build_relabel_lut: max_label=%d → LUT ~%.0f MB. "
            "Memory use is bounded but large LUTs slow the merge.",
            max_label,
            max_label * 8 / 1024**2,
        )
    lut = np.arange(max_label + 1, dtype=np.int64)
    if len(pairs) == 0 or max_label == 0:
        return lut
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = max_label + 1
    valid = (pairs[:, 0] < n) & (pairs[:, 1] < n)
    pairs = pairs[valid]
    if len(pairs) == 0:
        return lut
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)
    )
    n_cc, cc_of = connected_components(graph, directed=False)
    cc_min = np.full(n_cc, n, dtype=np.int64)
    np.minimum.at(cc_min, cc_of, np.arange(n, dtype=np.int64))
    return cc_min[cc_of]


def _create_zarr_label_array(
    group: zarr.Group,
    name: str,
    shape: tuple,
    chunks: tuple,
    dtype=np.int32,
    shards: "tuple | None" = None,
) -> zarr.Array:
    """Create (replacing any existing) a label array in *group*.

    Parameters
    ----------
    group : zarr.Group
        Parent group.
    name : str
        Array name (may be a nested path).
    shape : tuple
        Array shape.
    chunks : tuple
        Chunk shape.
    dtype : data-type, optional
        Label dtype (default `int32`). Matched to the staged store so the
        merge keeps wide (block-encoded) ids intact before they are compacted.
    shards : tuple, optional
        Shard shape (a multiple of *chunks*). Zarr v3 only: a v2 group gets
        plain chunks.

    Returns
    -------
    zarr.Array
        The newly created array, in *group*'s own zarr format (a v3 codec
        on a v2 array would be rejected).
    """
    if name in group:
        del group[name]
    kwargs = zarr_compressor_kwargs(group.metadata.zarr_format)
    if shards is not None and group.metadata.zarr_format >= 3:
        kwargs["shards"] = tuple(int(x) for x in shards)
    return group.create_array(
        name, shape=shape, chunks=chunks, dtype=dtype, **kwargs
    )


def _label_dtype(dtype, max_label: int) -> np.dtype:
    """*dtype*, or the narrowest wider signed int that holds *max_label*.

    Ids are renumbered to a global range, so a store that was fine per tile
    (Cellpose's uint16 masks, say) overflows once all tiles are summed --
    and a silent wrap-around gives unrelated objects the same id.

    Parameters
    ----------
    dtype : dtype-like
        The staged labels' dtype.
    max_label : int
        The highest id after the merge.

    Returns
    -------
    np.dtype

    Raises
    ------
    OverflowError
        When even int64 cannot hold *max_label*.
    """
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer) and max_label <= np.iinfo(dtype).max:
        return dtype
    for wider in (np.int32, np.int64):
        if max_label <= np.iinfo(wider).max:
            return np.dtype(wider)
    raise OverflowError(f"{max_label} labels do not fit in int64")


def _make_globally_unique(arr, shape: tuple, chunk_shape: tuple) -> int:
    """Renumber per-chunk local labels to a globally unique, compact range.

    Each tile writes local labels (`1..N`) that repeat across tiles, so the
    same value means different objects in different tiles. This streams the
    chunks in row-major order and remaps every chunk's non-zero labels to a
    fresh contiguous block `[base+1, …]`, leaving the store globally unique
    with `max_label == total objects` (compact, so the relabel LUT stays
    `O(n_objects)`). Background (0) stays 0. In place, one chunk in RAM.

    Parameters
    ----------
    arr : zarr.Array
        Writable staged label array.
    shape : tuple
        Array shape.
    chunk_shape : tuple
        Chunk (= tile) shape.

    Returns
    -------
    int
        New maximum label (number of objects across all tiles, before the
        cross-boundary merge fuses touching pairs).
    """
    limit = np.iinfo(arr.dtype).max
    base = 0
    for sl in chunk_slices(shape, chunk_shape):
        block = np.asarray(arr[sl])
        uniq = np.unique(block)
        uniq = uniq[uniq > 0]
        if uniq.size == 0:
            continue
        if base + uniq.size > limit:
            raise OverflowError(
                f"more than {limit} objects across tiles do not fit the "
                f"staged {arr.dtype} labels, which are renumbered in place; "
                "stage the labels as int32 (or wider)"
            )
        lut = np.zeros(int(uniq[-1]) + 1, dtype=np.int64)
        lut[uniq] = np.arange(1, uniq.size + 1) + base
        arr[sl] = lut[block].astype(arr.dtype)
        base += int(uniq.size)
    return base


def capped_output_chunks(
    chunk_shape: Sequence[int],
    caps: Sequence[int],
    *,
    min_fraction: float = 0.25,
) -> tuple[int, ...]:
    """Shrink each chunk to at most *cap*, staying an exact divisor.

    The merge's workers write one staged chunk at a time. As long as the output
    chunking divides the staged chunking, each write still covers whole output
    chunks, so concurrent workers never read-modify-write a chunk they share.
    A non-divisor cap would break that, so the largest divisor at or below the
    cap is used instead.

    A tile axis with no useful divisor keeps its own size rather than being
    shredded: `auto` tile sizing produces arbitrary integers (it takes a
    square root), and a prime axis above the cap has no divisor except 1 --
    which would mean one chunk per voxel along that axis.

    Parameters
    ----------
    chunk_shape : sequence of int
        Staged chunk (= tile) shape.
    caps : sequence of int
        Maximum chunk size per axis.
    min_fraction : float, optional
        Reject a divisor smaller than this fraction of the cap and keep the
        uncapped size instead. A slightly oversized chunk is a far smaller
        problem than a pathologically tiny one.

    Returns
    -------
    tuple of int
        Chunking for the merged output.

    Examples
    --------
    >>> capped_output_chunks((16, 2048, 2048), (16, 1024, 1024))
    (16, 1024, 1024)
    >>> capped_output_chunks((16, 1024, 1024), (16, 1024, 1024))
    (16, 1024, 1024)
    >>> capped_output_chunks((1031,), (1024,))  # prime: no usable divisor
    (1031,)
    """
    out = []
    for c, cap in zip(chunk_shape, caps):
        c, cap = int(c), int(cap)
        if c <= cap:
            out.append(c)
            continue
        divisor = next(d for d in range(cap, 0, -1) if c % d == 0)
        if divisor < max(1, int(cap * min_fraction)):
            logger.warning(
                "chunk axis %d has no divisor above %d under the cap %d; "
                "keeping %d rather than splitting it into %d-wide chunks.",
                c,
                int(cap * min_fraction),
                cap,
                c,
                divisor,
            )
            divisor = c
        out.append(divisor)
    return tuple(out)


def _offsets_from_counts(
    counts: Mapping[int, int] | Sequence[int], n_chunks: int
) -> np.ndarray:
    """Exclusive cumulative sum turning per-tile counts into id offsets.

    Each tile writes a dense `1..n_i`. Adding `offset[i] = sum(n_0..n_{i-1})`
    makes ids globally unique *and* compact in one step, with no read of the
    volume at all -- the whole job is O(n_tiles).

    Parameters
    ----------
    counts : mapping of int to int, or sequence of int
        Labels written per tile, keyed by (or ordered as) the row-major tile
        index. Tiles that were skipped may be absent from a mapping.
    n_chunks : int
        Total number of tiles/chunks in the store.

    Returns
    -------
    np.ndarray
        `offset` of length *n_chunks*; the total object count before
        boundary merging is `offset[-1] + counts[-1]`.
    """
    per_chunk = np.zeros(n_chunks, dtype=np.int64)
    if isinstance(counts, Mapping):
        for idx, n in counts.items():
            idx = int(idx)
            if not 0 <= idx < n_chunks:
                raise ValueError(
                    f"tile index {idx} is outside the {n_chunks}-chunk store"
                )
            per_chunk[idx] = int(n)
    else:
        if len(counts) != n_chunks:
            raise ValueError(
                f"got {len(counts)} counts for a {n_chunks}-chunk store"
            )
        per_chunk[:] = [int(n) for n in counts]
    if (per_chunk < 0).any():
        raise ValueError("label counts must be non-negative")
    offsets = np.zeros(n_chunks, dtype=np.int64)
    np.cumsum(per_chunk[:-1], out=offsets[1:])
    return offsets


def _pool_context():
    """Multiprocessing context for the relabel pool.

    `fork` on Linux, pinned explicitly: Python 3.14 changed the Linux
    default to `forkserver`, which (like `spawn`) re-imports the caller's
    main module in every worker. A script without an
    `if __name__ == "__main__":` guard -- the pipeline's own Snakemake
    `merge.py`, every example in the docs, most notebooks-turned-scripts --
    then re-runs its whole body per worker and the merge dies. The workers
    only need module-level state set by `_init_worker`, and the pool is
    started once staging has finished, so forking is safe here. Elsewhere
    (macOS, Windows) the platform default stands: fork is unsafe or absent.
    """
    if sys.platform.startswith("linux"):
        return _mp.get_context("fork")
    return _mp.get_context()


def _scratch_store(base: Union[str, Path, None], name: str) -> tuple[str, str]:
    """Path for a scratch zarr store, plus what to delete when done with it.

    With a *base* directory the store gets a unique name inside it, so two
    runs sharing a directory (two outputs side by side, or two label names
    written into one image) can never overwrite each other's scratch data.
    Without one, a fresh system temp directory holds it, and that directory is
    what gets removed afterwards so no empty `mkdtemp` shells pile up.

    Parameters
    ----------
    base : str, Path or None
        Directory to create the store in, or None for a system temp dir.
    name : str
        Short label for the store (`"stage"`, `"merge"`).

    Returns
    -------
    tuple of str
        `(store_path, cleanup_path)` -- pass *cleanup_path* to
        :func:`_remove_scratch` once the store is no longer needed.
    """
    if base is None:
        owned = tempfile.mkdtemp(prefix=f"pws_{name}_")
        return os.path.join(owned, f"{name}.zarr"), owned
    base = str(base)
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, f"_pws_{name}_{uuid.uuid4().hex[:12]}.zarr")
    return path, path


def _remove_scratch(cleanup_path: str | None) -> None:
    """Delete a scratch store (or the temp dir holding it); never raises.

    Parameters
    ----------
    cleanup_path : str or None
        The directory to delete; None deletes nothing.
    """
    if cleanup_path is None:
        return
    shutil.rmtree(cleanup_path, ignore_errors=True)
    logger.info("Removed scratch store %s", cleanup_path)


_LUT_PREFIX = "_pws_lut_"
# A merge keeps its LUT directory for its relabel pass only, which on a huge
# store can still run past a day; a week-old one was left by a killed run
# (SLURM time limit, OOM), not by a merge still running.
_LUT_STALE_SECONDS = 7 * 24 * 3600


def _store_free_scratch_parent(path: str) -> str:
    """The directory to put scratch files in when they cannot go in `/tmp`.

    Walks up from *path* to the directory that holds the outermost `*.zarr`
    on it, so scratch never lands inside an OME-Zarr store (where it ends up
    in zip and ISO exports and makes zarr warn on every group listing).

    Parameters
    ----------
    path : str
        The output array's path, normally `image.zarr/labels/<name>/0`.

    Returns
    -------
    str
        The first ancestor of *path* that is not inside a `.zarr` directory,
        or the directory holding *path* when it is in none.
    """
    parent = os.path.dirname(os.path.abspath(path))
    probe = parent
    while True:
        up = os.path.dirname(probe)
        if probe.endswith(".zarr"):
            parent = up
        if up == probe:
            return parent
        probe = up


def _clean_stale_lut_dirs(
    directory: str, max_age: float = _LUT_STALE_SECONDS
) -> list[str]:
    """Delete `_pws_lut_*` directories that a killed merge left behind.

    Only directories with that prefix and not modified for *max_age* seconds
    go, so a merge still running (several labels of one `run_multi` can share
    a parent) keeps its own. Errors are ignored: this is housekeeping.

    Parameters
    ----------
    directory : str
        The directory to look in. Not searched recursively.
    max_age : float
        The age in seconds, by modification time, from which a directory
        counts as stale.

    Returns
    -------
    list of str
        The paths removed.
    """
    removed: list[str] = []
    try:
        names = os.listdir(directory)
    except OSError:
        return removed
    now = time.time()
    for name in names:
        if not name.startswith(_LUT_PREFIX):
            continue
        path = os.path.join(directory, name)
        try:
            if (
                not os.path.isdir(path)
                or now - os.stat(path).st_mtime < max_age
            ):
                continue
        except OSError:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
        logger.info("Removed stale LUT scratch %s", path)
    return removed


def _lut_scratch_dir(lut_nbytes: int, fallback: str) -> str:
    """Create a temp directory with room for the merge LUT.

    The system temp dir (`$TMPDIR`, which SLURM usually points at node-local
    scratch) is preferred: it is local and fast to memory-map. On HPC nodes
    it is also often small or RAM-backed, and a LUT runs to hundreds of MB,
    so when it cannot hold the LUT with some headroom the directory is
    created next to the store holding *fallback* instead, never inside it
    unless that location is not writable:
    a killed run (SIGKILL) skips the cleanup, and a LUT left in an OME-Zarr
    store ends up in its exports. Stale `_pws_lut_*` directories from earlier
    killed runs are removed from there, and from inside the store where older
    versions put them.

    Parameters
    ----------
    lut_nbytes : int
        The LUT's size.
    fallback : str
        The output array's path, next to whose `.zarr` store the directory
        goes when the temp dir is short of space.

    Returns
    -------
    str
        The new directory.
    """
    tmp = tempfile.gettempdir()
    try:
        roomy = shutil.disk_usage(tmp).free > 2 * lut_nbytes + 64 * 1024**2
    except OSError:
        roomy = False
    if is_remote(fallback):
        return tempfile.mkdtemp(prefix="pws_lut_")
    parent = _store_free_scratch_parent(fallback)
    _clean_stale_lut_dirs(parent)
    _clean_stale_lut_dirs(os.path.dirname(os.path.abspath(fallback)))
    if roomy:
        return tempfile.mkdtemp(prefix="pws_lut_")
    logger.info(
        "Temp dir %s is short of space for a %.0f MB LUT; using %s",
        tmp,
        lut_nbytes / 1024**2,
        parent,
    )
    try:
        return tempfile.mkdtemp(prefix=_LUT_PREFIX, dir=parent)
    except OSError as exc:
        # The parent above a store can belong to someone else (a writable
        # `image.zarr` in a read-only project dir): a LUT that may leak into
        # the store beats a merge that fails.
        beside = os.path.dirname(os.path.abspath(fallback))
        logger.warning(
            "Cannot use %s for the LUT (%s); using %s", parent, exc, beside
        )
        return tempfile.mkdtemp(prefix=_LUT_PREFIX, dir=beside)


def _combine_tile_parts(
    parts_dir: str,
    offsets: np.ndarray,
    counts: np.ndarray,
    lut: np.ndarray,
) -> dict:
    """Every tile's object sums under its merged id, combined per object.

    Memory: about 136 bytes per (object, tile) piece, a few times over while
    sorting -- ~1.5 GB for 2.7 M cilia, against the LUT's 8 bytes per id
    already held. Tiles are read one at a time.

    Parameters
    ----------
    parts_dir : str
        The directory of `<index>.npz` per-tile sums
        (:func:`patchworks._distributed._save_partial`).
    offsets : np.ndarray
        Each tile's id offset, making its ids global.
    counts : np.ndarray
        Each tile's label count: tiles without labels have no file.
    lut : np.ndarray
        The merge's lookup table, global id to merged id.

    Returns
    -------
    dict
        Columns (`label`, `count`, sums...) with one row per merged object.

    Raises
    ------
    FileNotFoundError
        When a tile with labels has no file.
    """
    from ._tables import combine_partials

    parts = []
    missing = []
    for i in np.flatnonzero(counts > 0):
        path = os.path.join(parts_dir, f"{int(i)}.npz")
        try:
            with np.load(path) as f:
                part = {k: f[k] for k in f.files}
        except FileNotFoundError:
            missing.append(int(i))
            continue
        part["ids"] = lut[part["ids"] + int(offsets[i])]
        parts.append(part)
    if missing:
        raise FileNotFoundError(
            f"no object sums for {len(missing)} tile(s) with labels in "
            f"{parts_dir} (e.g. {missing[:3]}); measure the merged labels "
            "instead"
        )
    rows = sum(len(p["ids"]) for p in parts)
    logger.info(
        "zarr_native_merge: combining %d object piece(s) from %d tile(s)",
        rows,
        len(parts),
    )
    objects = combine_partials(parts)
    if objects is None:
        objects = {
            "label": np.empty(0, np.int64),
            "count": np.empty(0, np.int64),
        }
    return objects


def _rescue_small_pieces(weak, lut, objects, min_voxels) -> np.ndarray:
    """Pairs to join so a piece the size filter would drop rejoins its cell.

    Where two tiles disagree on a cell crossing their seam (a mutual best
    match below the IoU threshold), each keeps its own part, and the
    smaller part -- often a sliver -- fell under `min_voxels` and was
    erased, leaving the cell cut flat at the seam ("orphans": 7 % of the
    labels on the seams, against 0.2 % inside tiles). Joined to its match
    instead, it is part of a cell rather than a hole. Each small object
    joins one partner only (its best), so it cannot glue two cells.

    Parameters
    ----------
    weak : list of tuple
        The mutual best matches below the IoU threshold, `(a, b, score)`.
    lut : np.ndarray
        The merge's lookup table, global id to merged id.
    objects : dict
        The merged objects' table, with `label` and `count`.
    min_voxels : int or None
        The size filter's minimum; None rescues nothing.

    Returns
    -------
    np.ndarray
        `(N, 2)` int64 pairs to join as well.
    """
    if not weak or min_voxels is None or len(objects["label"]) == 0:
        return np.empty((0, 2), dtype=np.int64)
    order = np.argsort(objects["label"])
    labels = objects["label"][order]
    count = objects["count"][order]

    def size(root):
        """The merged size of each root id; 0 for an id with no row.

        Parameters
        ----------
        root : np.ndarray
            Merged ids.

        Returns
        -------
        np.ndarray
        """
        i = np.searchsorted(labels, root)
        i = np.minimum(i, len(labels) - 1)
        return np.where(labels[i] == root, count[i], 0)

    w = sorted(weak, key=lambda t: -t[2])
    pairs = np.asarray([(a, b) for a, b, _ in w], dtype=np.int64)
    ra, rb = lut[pairs[:, 0]], lut[pairs[:, 1]]
    small_a = size(ra) < int(min_voxels)
    small_b = size(rb) < int(min_voxels)
    keep, used = [], set()
    for k in np.flatnonzero((ra != rb) & (small_a | small_b)):
        small = [
            int(r)
            for r, is_small in ((ra[k], small_a[k]), (rb[k], small_b[k]))
            if is_small
        ]
        if any(r in used for r in small):
            continue  # already joined to its best match
        used.update(small)
        keep.append(pairs[k])
    return np.asarray(keep, dtype=np.int64).reshape(-1, 2)


def _size_filter_lut(lut, objects, min_voxels, max_voxels):
    """Drop merged objects outside `[min_voxels, max_voxels]`.

    They become background in *lut* and leave *objects*.

    Parameters
    ----------
    lut : np.ndarray
        The merge's lookup table, global id to merged id.
    objects : dict
        The merged objects' table, with `label` and `count`.
    min_voxels, max_voxels : int or None
        The bounds, in voxels; None for no bound.

    Returns
    -------
    tuple
        `(lut, objects)`, filtered.
    """
    count = objects["count"]
    keep = np.ones(len(count), bool)
    if min_voxels is not None:
        keep &= count >= int(min_voxels)
    if max_voxels is not None:
        keep &= count <= int(max_voxels)
    dropped = objects["label"][~keep]
    if dropped.size:
        gone = np.zeros(len(lut), bool)
        gone[dropped] = True
        lut = np.where(gone[lut], 0, lut)
    logger.info(
        "zarr_native_merge: size filter drops %d of %d object(s) "
        "outside [%s, %s] voxels",
        int((~keep).sum()),
        len(count),
        min_voxels if min_voxels is not None else 0,
        max_voxels if max_voxels is not None else "inf",
    )
    return lut, {k: v[keep] for k, v in objects.items()}


def zarr_native_merge(
    staged_path: str,
    staged_component: str,
    out_path: str,
    out_component: str,
    n_workers: int = 4,
    show_progress: bool = False,
    label_counts: "Mapping[int, int] | Sequence[int] | None" = None,
    sequential: bool = False,
    output_chunks: "Sequence[int] | None" = None,
    shard_output: bool = False,
    halo_dir: "str | Path | None" = None,
    iou_threshold: float = 0.5,
    connectivity: int = 1,
    parts_dir: "str | Path | None" = None,
    min_voxels: "int | None" = None,
    max_voxels: "int | None" = None,
    objects_out: "dict | None" = None,
) -> "int | None":
    """Zarr-native label merge: boundary scan → scipy CC → parallel relabel.

    Scales to 2000+ chunks where the dask_image approach stalls (O(n_chunks²)
    graph). Reads *staged_path/staged_component*, merges touching cross-boundary
    labels, writes result to *out_path/out_component*. No dask task graph.

    Parameters
    ----------
    staged_path : str
        Path to the staged-labels zarr store.
    staged_component : str
        Component name within the staged store.
    out_path : str
        Path to the output zarr store.
    out_component : str
        Component name within the output store.
    n_workers : int
        Number of worker processes for the parallel relabel.
    show_progress : bool
        Show a progress bar over the relabel chunks.
    label_counts : mapping or sequence of int, optional
        Labels written per chunk, when the producer recorded them (each chunk
        holding a dense `1..n_i`). Global ids are then `offset + local`
        with `offset` an exclusive cumulative sum -- O(n_chunks) arithmetic
        instead of reading and rewriting the entire store to renumber it.
        `None` falls back to the streaming renumber pass.

        A count of 0 also means that chunk holds no labels, so the merge can
        skip it outright -- neither reading it nor writing zeros over it. Zarr
        leaves an unwritten chunk unmaterialised and reads it back as the
        fill value, so on a sparse image this saves both I/O and disk.
    sequential : bool
        Renumber the merged labels to a contiguous `1..N`. Free here: the id
        domain is dense by construction, so the compaction is a `np.unique`
        over the LUT (length = object count) and folds into the same lookup,
        costing no extra pass over the volume.
    output_chunks : sequence of int, optional
        Chunking for the merged store. Must divide the staged chunk shape, so
        each worker's write still covers whole chunks. `None` mirrors the
        staged chunking. Use :func:`capped_output_chunks` to derive it.
    shard_output : bool
        Shards of one staged tile each; see :func:`merge_tile_labels`.
    halo_dir : str or Path, optional
        Halo strips saved by :func:`patchworks.stage_tile` (`halo_dir=`).
        Given, labels are joined across a boundary only when the two tiles'
        predictions of the overlap zone agree (IoU >= *iou_threshold*),
        instead of whenever they touch. See :func:`_scan_iou_pairs`.
    iou_threshold : float
        Minimum IoU to join two labels in that mode (default 0.5).
    connectivity : int
        Neighbourhood the tiles were labelled with (1 faces, 2 edges, 3
        corners); labels touching across a boundary that way are joined.
        Ignored in IoU mode, which joins by agreement, not by touch.
    parts_dir : str or Path, optional
        Per-tile object sums saved by :func:`patchworks.stage_tile`
        (`parts_dir=`), one `<index>.npz` per tile holding labels. They
        are combined through the merge's own lookup table into one row per
        merged object -- the object table, without reading the labels again
        -- and put in *objects_out*. Needs *label_counts*.
    min_voxels, max_voxels : int, optional
        With *parts_dir*: drop merged objects outside this size, decided
        from the combined counts and folded into the same lookup table, so
        the one relabel pass writes the filtered labels (no separate filter
        pass over the volume).
    objects_out : dict, optional
        Filled with the combined sums (`label`, `count`, `mean`,
        `m2`, `lo`, `hi`; see :func:`patchworks._tables.table_columns`),
        under the final ids, when *parts_dir* was used and the merge ran.

    Returns
    -------
    int or None
        The saved count (possibly `None`) for a completed in-place merge,
        regardless of the current layout. Otherwise, the object count when
        *sequential* is set, else `None`.

    Raises
    ------
    RuntimeError
        An earlier in-place merge was interrupted during relabeling.
    ValueError
        Invalid tile counts or output chunks differing from the source
        chunking when merging in place.
    OverflowError
        The merged labels exceed the capacity of the dtype when merging
        in place.
    """
    root = zarr.open_group(staged_path, mode="r+")
    arr = root[staged_component]
    in_place = (staged_path, staged_component) == (out_path, out_component)
    if in_place:
        # A second in-place pass would offset global ids again. Check the
        # saved state before using tile counts from the original layout.
        state = arr.attrs.get(_MERGE_STATE)
        if state == "running":
            raise RuntimeError(
                f"{out_path}/{out_component} was left half-merged by an "
                "earlier attempt, so its labels are part local and part "
                "global and cannot be merged again. Re-run the segmentation "
                "for this label (delete the label group and its tiles.json) "
                "to rebuild it from scratch."
            )
        if state == "done":
            n = arr.attrs.get(_MERGE_COUNT)
            logger.info(
                "zarr_native_merge: %s/%s is already merged (%s objects); "
                "nothing to do",
                out_path,
                out_component,
                n,
            )
            return n

    shape, chunk_shape = arr.shape, io_chunks(arr)

    n_per_dim = [(s + c - 1) // c for s, c in zip(shape, chunk_shape)]
    n_chunks = int(np.prod(n_per_dim))

    # Tile ids 1..n collide: offset them per tile (a cumulative sum of the
    # counts), or, without counts, renumber every chunk in place.
    if halo_dir is not None and label_counts is None:
        # IoU mode needs each tile's ids placed exactly as the halo files
        # number them, i.e. by the counts the tiles recorded.
        label_counts = _halo_counts(str(halo_dir), n_chunks)
        if label_counts is None:
            raise ValueError(
                f"IoU stitching needs every tile's label count: pass "
                f"label_counts, or a halo_dir holding one <index>.npz per "
                f"tile ({halo_dir} does not)"
            )
    if label_counts is not None:
        offsets = _offsets_from_counts(label_counts, n_chunks)
        counts_arr = (
            np.asarray(
                [label_counts.get(i, 0) for i in range(n_chunks)],
                dtype=np.int64,
            )
            if isinstance(label_counts, Mapping)
            else np.asarray(label_counts, dtype=np.int64)
        )
        max_label = int(offsets[-1] + counts_arr[-1]) if n_chunks else 0
    else:
        offsets = None
        counts_arr = None
        max_label = _make_globally_unique(arr, shape, chunk_shape)
    has_labels = None if counts_arr is None else counts_arr > 0
    logger.info(
        "zarr_native_merge: shape=%s chunks=%s max_label=%d (%s)",
        shape,
        chunk_shape,
        max_label,
        "offsets from tile counts" if offsets is not None else "renumber pass",
    )

    n_faces = len(_boundary_face_specs(shape, chunk_shape))
    if halo_dir is not None:
        logger.info(
            "zarr_native_merge: IoU-matching across %d boundary faces "
            "(threshold %.2f)…",
            n_faces,
            iou_threshold,
        )
        weak: list[tuple[int, int, float]] = []
        pairs = _scan_iou_pairs(
            staged_path,
            staged_component,
            chunk_shape,
            str(halo_dir),
            offsets,
            iou_threshold,
            n_workers=n_workers,
            progress=show_progress,
            has_labels=has_labels,
            weak_out=weak,
        )
    else:
        logger.info("zarr_native_merge: scanning %d boundary faces…", n_faces)
        pairs = _scan_touching_pairs(
            staged_path,
            staged_component,
            chunk_shape,
            label_offsets=offsets,
            n_workers=n_workers,
            has_labels=has_labels,
            progress=show_progress,
            connectivity=connectivity,
        )
    logger.info(
        "zarr_native_merge: %d touching pairs → building LUT", len(pairs)
    )

    lut = _build_relabel_lut(pairs, max_label)
    n_remapped = int((lut != np.arange(len(lut), dtype=np.int64)).sum())
    logger.info(
        "zarr_native_merge: %d labels remapped across boundaries", n_remapped
    )

    objects = None
    if parts_dir is not None:
        if offsets is None:
            raise ValueError("parts_dir needs label_counts")
        objects = _combine_tile_parts(str(parts_dir), offsets, counts_arr, lut)
        rescued = (
            _rescue_small_pieces(weak, lut, objects, min_voxels)
            if halo_dir is not None
            else np.empty((0, 2), dtype=np.int64)
        )
        if len(rescued):
            logger.info(
                "zarr_native_merge: %d piece(s) under the size filter joined "
                "to their match across a seam (below the IoU threshold)",
                len(rescued),
            )
            lut = _build_relabel_lut(np.vstack([pairs, rescued]), max_label)
            objects = _combine_tile_parts(
                str(parts_dir), offsets, counts_arr, lut
            )
        if min_voxels is not None or max_voxels is not None:
            lut, objects = _size_filter_lut(
                lut, objects, min_voxels, max_voxels
            )

    n_objects = None
    if sequential:
        # Every id in 1..max_label exists in the store (both paths above make
        # the domain dense), so the surviving ids are exactly the distinct LUT
        # values -- no scan of the volume is needed to find them.
        uniq, inverse = np.unique(lut, return_inverse=True)
        lut = inverse.astype(np.int64)
        n_objects = int(uniq.size - (1 if uniq.size and uniq[0] == 0 else 0))
        logger.info(
            "zarr_native_merge: renumbered to 1..%d in the same LUT", n_objects
        )
        if objects is not None:
            objects["label"] = np.searchsorted(uniq, objects["label"])

    # Relabel in place when output is input: safe once the boundary scan
    # is done, and each worker owns whole chunks.
    max_out = int(lut.max()) if lut.size else 0
    if in_place:
        if _label_dtype(arr.dtype, max_out) != arr.dtype:
            raise OverflowError(
                f"{max_out} labels do not fit {out_path}/{out_component}'s "
                f"{arr.dtype}, and an in-place merge cannot widen it; stage "
                "the labels as int32 (or wider)"
            )
        if output_chunks is not None and tuple(output_chunks) != tuple(
            chunk_shape
        ):
            raise ValueError(
                "output_chunks cannot differ from the source chunking when "
                "merging in place (the array is rewritten, not recreated)"
            )
        logger.info("zarr_native_merge: relabeling in place, no second store")

    out_root = zarr.open_group(out_path, mode="a")
    out_chunks = tuple(chunk_shape)
    if output_chunks is not None:
        out_chunks = tuple(int(c) for c in output_chunks)
        bad = [
            (i, c, o)
            for i, (c, o) in enumerate(zip(chunk_shape, out_chunks))
            if o <= 0 or c % o
        ]
        if bad:
            raise ValueError(
                "output_chunks must divide the staged chunk shape so workers "
                f"write whole chunks; axis/staged/output mismatches: {bad}"
            )
    if not in_place:
        # The staged dtype, unless the global ids outgrow it.
        _create_zarr_label_array(
            out_root,
            out_component,
            shape,
            out_chunks,
            dtype=_label_dtype(arr.dtype, max_out),
            shards=tuple(chunk_shape) if shard_output else None,
        )

    # Row-major, matching spatial_tiles' order -- so chunk i is tile i and the
    # offsets line up with the per-tile counts.
    slices = chunk_slices(shape, chunk_shape)
    # A chunk that wrote no labels is all background. Skipping it leaves the
    # output chunk unwritten, which zarr reads back as the fill value (0) and
    # never stores -- so an empty region costs neither I/O nor disk.
    tasks = [
        (sl, int(offsets[i]) if offsets is not None else 0)
        for i, sl in enumerate(slices)
        if has_labels is None or has_labels[i]
    ]
    if has_labels is not None and len(tasks) < n_chunks:
        logger.info(
            "zarr_native_merge: relabeling %d of %d chunks (%d hold no labels)",
            len(tasks),
            n_chunks,
            n_chunks - len(tasks),
        )
    n_w = max(1, min(n_workers, max(1, len(tasks))))
    logger.info(
        "zarr_native_merge: relabeling %d chunks with %d worker(s)…",
        len(tasks),
        n_w,
    )

    # Save LUT to a temp .npy file so workers memory-map it (shared OS page cache).
    # Pickling the LUT array directly via multiprocessing initargs would
    # deserialize a full copy per worker — e.g. 4 workers × 800 MB = 3.2 GB.
    _lut_dir = _lut_scratch_dir(lut.nbytes, out_path)
    lut_path = os.path.join(_lut_dir, "lut.npy")
    np.save(lut_path, lut)
    del lut  # parent no longer needs it; workers load via mmap

    if in_place:
        # From here the source is being overwritten. Record that, so a crash
        # leaves evidence the array is half-converted rather than looking like
        # untouched input to the next attempt.
        arr.attrs[_MERGE_STATE] = "running"

    try:
        if n_w <= 1:
            _init_worker(
                lut_path, staged_path, staged_component, out_path, out_component
            )
            it: Any = track(
                tasks, "relabel chunks", len(tasks), enabled=show_progress
            )
            try:
                for task in it:
                    _relabel_chunk_worker(task)
            finally:
                _reset_worker()
        else:
            with _pool_context().Pool(
                processes=n_w,
                initializer=_init_worker,
                initargs=(
                    lut_path,
                    staged_path,
                    staged_component,
                    out_path,
                    out_component,
                ),
            ) as pool:
                it = track(
                    pool.imap_unordered(_relabel_chunk_worker, tasks),
                    "relabel chunks",
                    # Only the chunks holding labels are relabelled: counted
                    # against all of them, it stopped at 29% and looked hung.
                    len(tasks),
                    enabled=show_progress,
                )
                for _ in it:
                    pass
    finally:
        shutil.rmtree(_lut_dir, ignore_errors=True)

    if in_place:
        # Every chunk is now global. Recording the count as well makes a retry
        # after a *later* failure (the pyramid, say) a cheap no-op instead of
        # forcing a full re-segmentation.
        arr.attrs[_MERGE_COUNT] = n_objects
        arr.attrs[_MERGE_STATE] = "done"

    if objects_out is not None and objects is not None:
        objects_out.update(objects)
    return n_objects


# ---------------------------------------------------------------------------
# Public standalone merge API
# ---------------------------------------------------------------------------


def merge_tile_labels(
    labeled: Union["da.Array", str, Path],
    write_to: Union[str, Path, None] = None,
    *,
    input_component: str = "labels",
    output_component: str = "labels",
    overlap: int = 0,
    sequential_labels: bool = False,
    n_workers: int | None = None,
    stage_dir: Union[str, Path, None] = None,
    keep_stage: bool = False,
    progress: bool = False,
    return_count: bool = False,
    label_counts: "Mapping[int, int] | Sequence[int] | None" = None,
    output_chunks: "Sequence[int] | None" = None,
    shard_output: bool = False,
    halo_dir: "str | Path | None" = None,
    iou_threshold: float = 0.5,
    connectivity: int = 1,
    parts_dir: "str | Path | None" = None,
    min_voxels: "int | None" = None,
    max_voxels: "int | None" = None,
    objects_out: "dict | None" = None,
) -> Union["da.Array", tuple["da.Array", Union[int, None]]]:
    """Merge per-tile labels into a globally consistent label array.

    Standalone merge step — use this when you already have per-tile labels
    (from your own segmentation pipeline) and just need the boundary stitching.

    Accepts either:

    - A **dask array** of per-tile integer labels (e.g. output of
      `dask.array.map_blocks` on your own segmentation function).
    - A **zarr store path** whose `input_component` array already contains
      per-tile labels written by your own pipeline.

    Labels that **touch** across tile boundaries are merged into a single ID.
    The merge is zarr-native (boundary scan → scipy connected components →
    parallel relabel) — no dask task graph, scales to thousands of tiles.

    Parameters
    ----------
    labeled : 'da.Array' or str or Path
        Per-tile label array. Either a dask array or a path to a zarr store
        that contains per-tile labels in `input_component`. A store is
        **modified**: unless `label_counts` is given, its per-tile ids are
        renumbered to a global range in place before the merge (the
        segmentation is unchanged, the ids are not). Copy it first if the
        original ids matter.
    write_to : str or Path, optional
        Output zarr store path. When None, an auto-temp store is used.
    input_component : str, optional
        Array name inside a zarr *input* store (ignored for dask arrays).
    output_component : str, optional
        Array name inside `write_to`. Default `"labels"`.
    overlap : int, optional
        If `labeled` is a dask array that was computed with `da.overlap`,
        pass the same depth here to trim the halos before merging.
        Set 0 (default) if the array has no overlap halos.
    sequential_labels : bool, optional
        Renumber the merged labels to a contiguous `1..N` range. Folded into
        the merge's own lookup table, so it costs no extra pass over the
        volume. Default False.
    label_counts : Mapping[int, int] or Sequence[int], optional
        Labels written per tile, when the producer recorded them (see
        :func:`patchworks.stage_tile`, which returns the count). Lets the
        merge derive every tile's global id range arithmetically instead of
        streaming the whole store to renumber it. `None` keeps the
        renumber pass.
    output_chunks : Sequence[int], optional
        Chunking for the merged store; must divide the staged chunk shape.
        Lets the merge write straight into a store you will keep (e.g. an
        OME-ZARR label group's level 0) instead of a scratch store that then
        has to be copied. See :func:`capped_output_chunks`.
    shard_output : bool, optional
        Store the output in shards of one staged tile each (zarr v3; the
        chunks above are inside them). Each relabel worker writes one tile,
        so it writes whole shards, and the result is sharded with no second
        pass over it. Ignored when relabeling in place.
    halo_dir : str or Path, optional
        IoU stitching: the halo strips :func:`patchworks.stage_tile` saved
        (its `halo_dir=`). Labels are then joined across a tile boundary
        only when both tiles' predictions of the overlap zone agree
        (IoU >= `iou_threshold`), so two cells pressed together at a seam
        stay two. `None` (default) joins whatever touches.
    iou_threshold : float, optional
        Minimum IoU for that join (default 0.5).
    connectivity : int, optional
        Neighbourhood the tiles were labelled with: 1 (default) faces, 2
        also edges, 3 also corners (`scipy.ndimage.generate_binary_structure`).
        Labels touching across a tile boundary that way are joined, so the
        result is that of labelling the whole image at once.
    parts_dir, min_voxels, max_voxels, objects_out : str or Path, optional
        Object sums saved per tile by :func:`stage_tile` (`parts_dir=`),
        combined into one row per merged object in *objects_out* -- the
        object table without a second read of the labels -- and an optional
        size filter applied in the same relabel pass. See
        :func:`zarr_native_merge`. Needs *label_counts*.
    n_workers : int, optional
        Parallel workers for the relabel step. Default `min(4, cpu_count)`.
    stage_dir : str or Path, optional
        Directory for the temp stage zarr when *labeled* is a dask array.
        Default: a system temp directory.
    keep_stage : bool, optional
        Keep the temp stage zarr after merging. Default False.
    progress : bool, optional
        Show a progress bar during the relabel step.
    return_count : bool, optional
        Also return the exact object count. Only meaningful (non-`None`)
        when `sequential_labels=True`, which already computes it for free
        while renumbering to `1..N` — otherwise no step here knows the
        final count without an extra full scan, so the second element is
        `None`. Useful to persist alongside the labels (e.g.
        `write_labels(..., n_objects=...)`) so a downstream consumer with
        the count can skip re-deriving the id set from the array itself.

    Returns
    -------
    da.Array
        Merged label array backed by `write_to`: the staged dtype (int32
        or wider for a dask input), widened if the global object count
        outgrows it. Or, when
        `return_count=True`, a `(labels, n_objects)` tuple —
        `n_objects` is `None` unless `sequential_labels=True`.

    Examples
    --------
    **From a dask array of per-tile labels:**

    >>> import dask.array as da  # doctest: +SKIP
    >>> from patchworks import merge_tile_labels  # doctest: +SKIP
    >>>
    >>> # your own tiling + segmentation
    >>> image = da.from_zarr("image.zarr").rechunk((1, 1024, 1024))  # doctest: +SKIP
    >>> labeled = image.map_blocks(my_segment_fn, dtype="int32",  # doctest: +SKIP
    ...                            meta=np.empty((0,) * image.ndim, dtype="int32"))
    >>>
    >>> merged = merge_tile_labels(labeled, write_to="labels.zarr", progress=True)  # doctest: +SKIP

    **From a pre-staged zarr store (your pipeline already wrote labels):**

    >>> merged = merge_tile_labels(  # doctest: +SKIP
    ...     "my_staged_labels.zarr",
    ...     input_component="raw_labels",
    ...     write_to="merged_labels.zarr",
    ...     sequential_labels=True,
    ... )

    **Trim overlap halos before merging:**

    >>> # if labeled was computed with da.overlap.overlap(depth=20)
    >>> merged = merge_tile_labels(labeled, write_to="labels.zarr", overlap=20)  # doctest: +SKIP
    """
    import dask.array as da

    nw = n_workers if n_workers is not None else min(4, cpu_allocation())

    # -- Stage dask array to zarr if needed --
    stage_cleanup: str | None = None  # set only when we create the stage
    staged_component = "staged"

    if isinstance(labeled, (str, Path)):
        stage_path = str(labeled)
        staged_component = input_component
    else:
        # labeled is a dask array
        if overlap > 0:
            labeled = da.overlap.trim_overlap(
                labeled, depth=overlap, boundary="none"
            )
        # The staged ids are renumbered to a global range in place, so a
        # narrow per-tile dtype (Cellpose's uint16) would overflow.
        if labeled.dtype.itemsize < 4:
            labeled = labeled.astype(np.int32)

        stage_path, stage_cleanup = _scratch_store(stage_dir, "stage")

        import dask

        from ._progress import dask_progress

    try:
        if stage_cleanup is not None:
            ctx = dask_progress("stage tiles", progress)
            logger.info("Staging per-tile labels to %s …", stage_path)
            with ctx:
                dask.compute(
                    labeled.to_zarr(
                        stage_path,
                        component=staged_component,
                        overwrite=True,
                        compute=False,
                    )
                )

        # -- Resolve output path --
        if write_to is not None:
            effective_out = str(write_to)
        else:
            effective_out, _ = _scratch_store(None, "merge")
            logger.info(
                "write_to not set — merged labels in auto-temp %s",
                effective_out,
            )

        # -- Merge (the sequential renumber rides along inside the LUT) --
        n_objects = zarr_native_merge(
            stage_path,
            staged_component,
            effective_out,
            output_component,
            n_workers=nw,
            show_progress=progress,
            label_counts=label_counts,
            sequential=sequential_labels,
            output_chunks=output_chunks,
            shard_output=shard_output,
            halo_dir=halo_dir,
            iou_threshold=iou_threshold,
            connectivity=connectivity,
            parts_dir=parts_dir,
            min_voxels=min_voxels,
            max_voxels=max_voxels,
            objects_out=objects_out,
        )
    finally:
        # -- Cleanup temp stage (only when we created it), even on failure:
        # a half-written stage is no use to a retry, which restages anyway.
        if stage_cleanup is not None:
            if keep_stage:
                logger.info("Keeping stage store %s", stage_path)
            else:
                _remove_scratch(stage_cleanup)

    result = dask_from_zarr(effective_out, component=output_component)
    return (result, n_objects) if return_count else result
