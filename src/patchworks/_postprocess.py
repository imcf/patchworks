"""Generic post-segmentation wrappers for patchworks.

These wrap any `fn(tile) -> labels` callable (a plugin, a custom function,
whatever `method` in the Snakemake workflow builds) so the same
post-processing applies regardless of which segmentation method produced the
labels.

Usage
-----
>>> from patchworks import tile_process, dilate_labels  # doctest: +SKIP
>>> from patchworks.plugins.dog import dog_label_fn  # doctest: +SKIP
>>>
>>> fn = dog_label_fn(low_sigma=1.0, high_sigma=3.0, threshold=0.02)  # doctest: +SKIP
>>> fn = dilate_labels(fn, iterations=2)  # doctest: +SKIP
>>> result = tile_process("image.zarr", fn, tile_shape=(1, 2048, 2048),  # doctest: +SKIP
...                       overlap=8, write_to="labels.zarr")
"""

from __future__ import annotations

from functools import partial
from typing import Callable, Sequence

import numpy as np


def dilate_labels(
    fn: Callable[[np.ndarray], np.ndarray],
    iterations: int = 1,
    *,
    use_gpu: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a segmentation callable to grow its labels after each tile.

    Applies a single-pass grey dilation to whatever `fn` returns, before
    `tile_process`/`stage_tile` trim the overlap halo and merge across
    tile boundaries — so dilated labels still stitch correctly at tile
    edges. Labels only grow into background: a voxel that already belongs
    to an object keeps it, so touching objects do not eat into each other
    (a bare max filter would let the higher id overwrite its neighbour).
    Where two labels grow into the same background voxel, the higher id
    takes it.

    Parameters
    ----------
    fn : Callable[[np.ndarray], np.ndarray]
        Any segmentation function with the `tile_process`/`stage_tile`
        contract (one tile in, integer label array out).
    iterations : int, optional
        Pixels to grow each label by (grey-dilation footprint size
        `2 * iterations + 1`, single pass). Default 1. Values `<= 0`
        disable dilation — `fn` is returned unwrapped.
    use_gpu : bool, optional
        Dilate via cupyx instead of scipy. Independent of whatever backend
        `fn` itself uses internally.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Picklable function ready for `tile_process`/`stage_tile`. If
        `iterations <= 0`, this is `fn` itself.
    """
    if iterations <= 0:
        return fn
    return partial(_run, fn=fn, iterations=iterations, use_gpu=use_gpu)


def _run(
    block: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    iterations: int,
    use_gpu: bool,
) -> np.ndarray:
    """Run `fn` on `block`, then grow the resulting labels.

    Parameters
    ----------
    block : np.ndarray
        One image tile.
    fn : Callable[[np.ndarray], np.ndarray]
        Segmentation function to run first.
    iterations : int
        Pixels to grow each label by.
    use_gpu : bool
        Dilate via cupyx instead of scipy.

    Returns
    -------
    np.ndarray
        Dilated integer label array, same shape as `fn`'s output.
    """
    labels = fn(block)
    size = 2 * iterations + 1

    if use_gpu:
        import cupy as cp
        from cupyx.scipy.ndimage import grey_dilation

        gpu = cp.asarray(labels)
        grown = grey_dilation(gpu, size=size)
        return cp.asnumpy(cp.where(gpu == 0, grown, gpu))

    from scipy.ndimage import grey_dilation

    labels = np.asarray(labels)
    grown = grey_dilation(labels, size=size)
    return np.where(labels == 0, grown, labels)


def fill_holes(
    fn: Callable[[np.ndarray], np.ndarray], *, per_plane: bool = False
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a segmentation callable to fill holes inside its objects.

    A hole is background with no path to the tile's border; it takes the
    label of the nearest object voxel (so a hole inside one object joins
    it, and one shared by two objects is split between them). Runs on the
    tile *with* its halo, before the halo is trimmed and tiles are merged,
    so a hole near a tile edge is judged with context.

    Parameters
    ----------
    fn : Callable[[np.ndarray], np.ndarray]
        Any segmentation function with the `tile_process` contract.
    per_plane : bool, optional
        Fill each z-plane of a 3-D tile separately (the usual meaning of
        "holes" in a stack). A thin z-tile leaves little room for a 3-D
        hole to be enclosed at all, since its top and bottom planes are
        border. Default `False` (3-D holes).

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Picklable function ready for `tile_process`/`stage_tile`.
    """
    return partial(_run_fill_holes, fn=fn, per_plane=per_plane)


def _fill_label_holes(labels: np.ndarray) -> np.ndarray:
    """Fill background enclosed by objects from the nearest object.

    Parameters
    ----------
    labels : np.ndarray
        A label image, 2-D or 3-D. Background touching its edge is outside,
        not a hole, and stays.

    Returns
    -------
    np.ndarray
        The filled labels; *labels* itself when there is nothing to fill.
    """
    from scipy import ndimage as ndi

    background = labels == 0
    if not background.any() or background.all():
        return labels
    regions, n = ndi.label(background)
    # Background components touching the border are outside, not holes.
    border = np.zeros(labels.shape, bool)
    for ax in range(labels.ndim):
        index = [slice(None)] * labels.ndim
        index[ax] = slice(0, 1)
        border[tuple(index)] = True
        index[ax] = slice(-1, None)
        border[tuple(index)] = True
    outside = np.unique(regions[border & background])
    holes = background & ~np.isin(regions, outside)
    if not holes.any():
        return labels
    # Nearest object voxel for every background voxel.
    nearest = ndi.distance_transform_edt(
        background, return_distances=False, return_indices=True
    )
    filled = labels.copy()
    filled[holes] = labels[tuple(ix[holes] for ix in nearest)]
    return filled


def _run_fill_holes(
    block: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    per_plane: bool,
) -> np.ndarray:
    """Run *fn* on a tile, then fill the holes in its labels.

    Parameters
    ----------
    block : np.ndarray
        The tile.
    fn : callable
        The segmentation function.
    per_plane : bool
        Fill each z plane of a 3-D result on its own, rather than in 3-D.

    Returns
    -------
    np.ndarray
        The labels without enclosed holes.
    """
    labels = np.asarray(fn(block))
    if per_plane and labels.ndim == 3:
        return np.stack([_fill_label_holes(plane) for plane in labels])
    return _fill_label_holes(labels)


def open_labels(
    fn: Callable[[np.ndarray], np.ndarray],
    radius: int | Sequence[int] = 1,
    *,
    per_plane: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a segmentation callable to remove thin spurs from its objects.

    A morphological opening applied to each object on its own, so touching
    objects never erode into or grow into each other: protrusions and
    bridges thinner than about `2 * radius + 1` voxels are cut, and an
    object thinner than that everywhere disappears. **Not for thin
    structures** -- on cilia or filaments this removes the objects
    themselves; use it for blob-like cells and nuclei.

    Parameters
    ----------
    fn : Callable[[np.ndarray], np.ndarray]
        Any segmentation function with the `tile_process` contract.
    radius : int or sequence of int, optional
        Structuring-element radius in voxels (a `2r+1` box), either one
        scalar or one per axis. Scalar `<= 0` or all-zero returns *fn*
        unwrapped.
    per_plane : bool, optional
        When True and *radius* is a scalar on a 3-D tile, open each plane
        independently (`(0, r, r)`) instead of eroding across z (default
        False).

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Picklable function ready for `tile_process`/`stage_tile`.
    """
    if isinstance(radius, (int, np.integer)):
        r_scalar = int(radius)
        if r_scalar <= 0:
            return fn
        rad: int | tuple[int, ...] = r_scalar
    else:
        radii = tuple(int(r) for r in radius)
        if any(r < 0 for r in radii):
            raise ValueError(f"radius must be non-negative, got {radii}")
        if not any(radii):
            return fn
        rad = radii
    return partial(_run_open, fn=fn, radius=rad, per_plane=per_plane)


def _run_open(
    block: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    radius: int | tuple[int, ...],
    per_plane: bool = False,
) -> np.ndarray:
    """Run *fn* on a tile, then open each object on its own.

    Parameters
    ----------
    block : np.ndarray
        The tile.
    fn : callable
        The segmentation function.
    radius : int or tuple of int
        The opening's radius in voxels: protrusions thinner than about
        twice that are cut off. A one-voxel-thick axis gets none.
    per_plane : bool, optional
        When True and *radius* is an int on a 3-D label tile, zero the
        first axis's radius so planes open independently.

    Returns
    -------
    np.ndarray
        The opened labels, with the same ids.
    """
    from scipy import ndimage as ndi

    labels = np.asarray(fn(block))
    if isinstance(radius, int):
        rad = (
            (0, radius, radius)
            if per_plane and labels.ndim == 3
            else (radius,) * labels.ndim
        )
    else:
        if len(radius) != labels.ndim:
            raise ValueError(
                f"radius has {len(radius)} entries but labels are {labels.ndim}-D"
            )
        rad = radius
    # No extent along a one-voxel-thick axis: a 2-D tile stored as
    # (1, y, x) would otherwise be eroded away entirely through z.
    rad = tuple(0 if n == 1 else r for r, n in zip(rad, labels.shape))
    if not any(rad):
        return labels
    footprint = np.ones(tuple(2 * r + 1 for r in rad), bool)
    out = np.zeros_like(labels)
    for i, box in enumerate(ndi.find_objects(labels), start=1):
        if box is None:
            continue
        # Pad the box so the opening sees background around the object.
        padded = tuple(
            slice(max(0, s.start - r), min(n, s.stop + r))
            for s, r, n in zip(box, rad, labels.shape)
        )
        mask = labels[padded] == i
        kept = ndi.binary_opening(mask, structure=footprint) & mask
        region = out[padded]
        region[kept] = i
    return out


def typical_volume(labels: np.ndarray) -> float:
    """The volume of the object a typical labelled voxel belongs to.

    A voxel-weighted median: many small fragments barely move it, unlike
    the plain median object size, so it stays the size of a whole object.

    Parameters
    ----------
    labels : np.ndarray
        A label image of non-negative ids.

    Returns
    -------
    float
        The volume in voxels; 0 without objects.
    """
    sizes = np.bincount(np.asarray(labels).ravel())[1:]
    sizes = np.sort(sizes[sizes > 0])
    if sizes.size == 0:
        return 0.0
    weight = np.cumsum(sizes)
    return float(sizes[np.searchsorted(weight, weight[-1] / 2)])


def _contacts(labels: np.ndarray) -> np.ndarray:
    """Which labels touch, and over how many voxel faces.

    Parameters
    ----------
    labels : np.ndarray
        A label image.

    Returns
    -------
    np.ndarray
        `(a, b, n)` rows: labels a != b, both non-zero, sharing n faces;
        each pair appears both ways round.
    """
    pairs = []
    for ax in range(labels.ndim):
        lo = [slice(None)] * labels.ndim
        hi = [slice(None)] * labels.ndim
        lo[ax], hi[ax] = slice(None, -1), slice(1, None)
        a, b = labels[tuple(lo)], labels[tuple(hi)]
        touch = (a != b) & (a > 0) & (b > 0)
        if touch.any():
            a, b = a[touch].astype(np.int64), b[touch].astype(np.int64)
            pairs.append(np.stack([a, b], 1))
            pairs.append(np.stack([b, a], 1))
    if not pairs:
        return np.empty((0, 3), np.int64)
    uniq, n = np.unique(np.vstack(pairs), axis=0, return_counts=True)
    return np.column_stack([uniq, n])


def absorb_fragments(
    labels: np.ndarray,
    min_voxels: float | None = None,
    *,
    fraction: float = 0.1,
    rounds: int = 3,
) -> np.ndarray:
    """Merge small fragments into the object they touch most; drop the rest.

    3-D segmentation often breaks a cell into one large piece and slivers
    beside it, or leaves specks in dim regions. A small object joins the
    neighbour it shares the most surface with (a larger one when it has
    any), so the cell keeps its full volume; one touching nothing is
    removed. Objects touching the array's border are left alone: they may
    be cells cut by the tile edge, whose size is unknown here.

    Parameters
    ----------
    labels : np.ndarray
        A label image (one tile).
    min_voxels : float, optional
        Objects smaller than this are fragments. Default: *fraction* of
        :func:`typical_volume`.
    fraction : float, optional
        The fragment size as a fraction of the typical object's, when
        *min_voxels* is not given (default 0.1).
    rounds : int, optional
        How many times to merge, for fragments touching only other
        fragments (default 3); any small object left after that is removed.

    Returns
    -------
    np.ndarray
        The labels, fragments merged or removed.

    Examples
    --------
    A sliver (2) beside cell 1, a speck (4) between it and cell 3, one
    alone (5), and a small object on the border (6), which is kept:

    >>> lab = np.zeros((8, 14), int)
    >>> lab[1:7, 1:5] = 1; lab[1:7, 5] = 2; lab[1:7, 7:10] = 3
    >>> lab[1, 6] = 4; lab[4, 12] = 5; lab[7, 12] = 6
    >>> out = absorb_fragments(lab, 7)
    >>> out[1].tolist(), out[4].tolist(), out[7].tolist()[12]
    ([0, 1, 1, 1, 1, 1, 3, 3, 3, 3, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1, 0, 3, 3, 3, 0, 0, 0, 0], 6)
    """
    labels = np.asarray(labels)
    if min_voxels is None:
        min_voxels = fraction * typical_volume(labels)
    if min_voxels <= 1:
        return labels
    out = labels.copy()
    if out.size == 0:
        return out
    edge = np.zeros(int(out.max()) + 1, bool)
    for ax in range(out.ndim):
        if out.shape[ax] > 1:  # a single plane is not an edge
            edge[np.take(out, [0, -1], axis=ax).ravel()] = True
    edge[0] = False
    for _ in range(rounds):
        sizes = np.bincount(out.ravel(), minlength=edge.size)
        small = (sizes > 0) & (sizes < min_voxels) & ~edge
        small[0] = False
        if not small.any():
            break
        contacts = _contacts(out)
        contacts = contacts[small[contacts[:, 0]]]
        if contacts.size == 0:
            break
        # Prefer a neighbour that is itself whole, then the longest contact.
        whole = ~small[contacts[:, 1]]
        order = np.lexsort((-contacts[:, 2], ~whole, contacts[:, 0]))
        contacts = contacts[order]
        first = np.unique(contacts[:, 0], return_index=True)[1]
        src, dst = contacts[first, 0], contacts[first, 1]
        # A fragment pair choosing each other merges one way only.
        keep = ~(small[dst] & (dst < src))
        lut = np.arange(sizes.size, dtype=out.dtype)
        lut[src[keep]] = dst[keep]
        # Follow chains a -> b -> c.
        for _ in range(rounds):
            lut = lut[lut]
        out = lut[out]
    sizes = np.bincount(out.ravel(), minlength=edge.size)
    small = (sizes > 0) & (sizes < min_voxels) & ~edge
    small[0] = False
    if small.any():
        out[small[out]] = 0
    return out


def join_planes(masks: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """Join objects segmented plane by plane into 3-D ones.

    Two objects of neighbouring planes become one when they overlap by at
    least *threshold* (intersection over union), each with at most one
    object of the next plane, the best overlap first. An object missing
    from a plane is not followed across it.

    Cellpose's own `stitch_threshold` uses the same rule, but numbers the
    objects from 1 again after an empty plane, so cells far apart came out
    as one (checked with Cellpose 4.3).

    Parameters
    ----------
    masks : np.ndarray
        Integer labels `(z, y, x)`; ids need only be unique within a plane.
    threshold : float, optional
        The overlap needed, above 0 and up to 1. Lower joins objects whose
        outline moves or changes size quickly from plane to plane; higher
        keeps stacked objects apart.

    Returns
    -------
    np.ndarray
        int32 labels of the same shape, numbered from 1.

    Raises
    ------
    ValueError
        When *masks* is not 3-D or *threshold* is out of range.

    Examples
    --------
    >>> m = np.zeros((3, 1, 4), int)
    >>> m[0, 0, :3] = 5
    >>> m[1, 0, :2] = 7
    >>> join_planes(m)[:, 0].tolist()
    [[1, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    """
    masks = np.asarray(masks)
    if masks.ndim != 3:
        raise ValueError(
            f"join_planes needs (z, y, x) labels; got {masks.ndim}-D"
        )
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1]; got {threshold!r}")
    out = np.zeros(masks.shape, dtype=np.int32)
    n_ids = 0
    before = np.zeros(masks.shape[1:], dtype=np.int64)  # the last plane's ids
    for z, plane in enumerate(masks):
        # Ids 1..n of this plane, whatever they were.
        found, compact = np.unique(plane, return_inverse=True)
        compact = compact.reshape(plane.shape) + (0 if 0 in found else 1)
        n = int(compact.max()) if compact.size else 0
        final = np.zeros(n + 1, dtype=np.int64)
        both = (before > 0) & (compact > 0)
        if both.any():
            pairs, shared = np.unique(
                before[both] * (n + 1) + compact[both], return_counts=True
            )
            old, new = np.divmod(pairs, n + 1)
            old_ids, old_sizes = np.unique(before, return_counts=True)
            union = (
                old_sizes[np.searchsorted(old_ids, old)]
                + np.bincount(compact.ravel(), minlength=n + 1)[new]
                - shared
            )
            iou = shared / union
            taken = set()
            for i in np.argsort(-iou, kind="stable"):
                if iou[i] < threshold:
                    break
                if final[new[i]] == 0 and old[i] not in taken:
                    final[new[i]] = old[i]
                    taken.add(old[i])
        fresh = np.flatnonzero(final[1:] == 0) + 1
        final[fresh] = np.arange(n_ids + 1, n_ids + 1 + len(fresh))
        n_ids += len(fresh)
        before = final[compact]
        out[z] = before
    return out


def fill_enclosed_holes(labels: np.ndarray) -> np.ndarray:
    """Fill background enclosed by objects, from the nearest object.

    In 3-D and then plane by plane: holes a voxel-wise mask punched into
    cells. Background reaching the array's edge stays.

    Parameters
    ----------
    labels : np.ndarray
        A label image, 2-D or 3-D.

    Returns
    -------
    np.ndarray
        The filled labels.

    Examples
    --------
    >>> lab = np.ones((5, 5), int); lab[2, 2] = 0
    >>> int(fill_enclosed_holes(lab)[2, 2])
    1
    """
    out = _fill_label_holes(np.asarray(labels))
    if out.ndim == 3:
        out = np.stack([_fill_label_holes(plane) for plane in out])
    return out
