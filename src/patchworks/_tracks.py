"""Follow objects through time: `patchworks track`.

Every timepoint is segmented as an image of its own; this links the objects
of successive ones by their centroids, read from the object tables with the
review's decisions applied. No pixel is read.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _match(
    before: np.ndarray, after: np.ndarray, max_distance: float
) -> list[tuple[int, int]]:
    """The pairs of points that are the same object, over all points at once.

    Parameters
    ----------
    before : np.ndarray
        Points `(n, axes)`.
    after : np.ndarray
        Points `(m, axes)`.
    max_distance : float
        Farther apart they are never paired.

    Returns
    -------
    list of tuple of int
        `(index in before, index in after)`, each used once, the total
        distance the smallest with not pairing a point costing
        *max_distance*.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    from scipy.spatial import KDTree

    n, m = len(before), len(after)
    if not n or not m:
        return []
    near = KDTree(before).sparse_distance_matrix(
        KDTree(after), max_distance, output_type="coo_matrix"
    )
    # A column of its own for each point left unpaired; +1 everywhere since
    # a stored zero is no edge.
    alone = np.arange(n)
    cost = coo_matrix(
        (
            np.concatenate([near.data, np.full(n, max_distance)]) + 1.0,
            (
                np.concatenate([near.row, alone]),
                np.concatenate([near.col, m + alone]),
            ),
        ),
        shape=(n, m + n),
    ).tocsr()
    rows, cols = min_weight_full_bipartite_matching(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if j < m]


def track_objects(
    frames: "Sequence[pd.DataFrame]",
    max_distance: "float | None" = None,
    gap: int = 1,
) -> "pd.DataFrame":
    """Link the objects of successive timepoints into tracks.

    Parameters
    ----------
    frames : sequence of pandas.DataFrame
        One per timepoint, in order: the coordinates `z`, `y`, `x` (or `y`,
        `x`) and `volume`, indexed by object id, all in one unit.
    max_distance : float, optional
        Farthest an object moves between two timepoints. Default: the
        median diameter of the objects; one moving farther than its own
        size cannot be told from its neighbours by its position.
    gap : int, optional
        Timepoints an object may be missing from and still be followed
        (default 1).

    Returns
    -------
    pandas.DataFrame
        One row per object and timepoint: `track_id`, `timepoint`, `label`,
        its coordinates, `volume`, and `parent_track`: 0, or for a track
        starting next to a larger object that goes on, that object's track,
        a likely division (the mother's track goes on as the other
        daughter).
    """
    import pandas as pd

    axes = [a for a in "zyx" if any(a in f for f in frames)] or ["y", "x"]
    if max_distance is None:
        sizes = np.concatenate(
            [f["volume"].to_numpy(dtype=float) for f in frames] or [np.empty(0)]
        )
        sizes = sizes[np.isfinite(sizes) & (sizes > 0)]
        typical = float(np.median(sizes)) if sizes.size else 1.0
        max_distance = float(
            2 * (3 * typical / (4 * np.pi)) ** (1 / 3)
            if len(axes) == 3
            else 2 * (typical / np.pi) ** 0.5
        )
        logger.info("objects are followed over up to %.3g", max_distance)
    if not max_distance > 0:
        raise ValueError(f"max_distance must be above 0; got {max_distance}")

    parts = []
    next_id = 1
    # The tracks that can go on: id, last timepoint, position, volume.
    ids = np.empty(0, int)
    last = np.empty(0, int)
    where = np.empty((0, len(axes)))
    size = np.empty(0)
    for t, frame in enumerate(frames):
        points = frame[axes].to_numpy(dtype=float) if len(frame) else where[:0]
        volume = (
            frame["volume"].to_numpy(dtype=float) if len(frame) else np.empty(0)
        )
        track = np.zeros(len(frame), int)
        parent = np.zeros(len(frame), int)
        pairs = _match(where, points, max_distance)
        # Which object each track went on as.
        went = {i: j for i, j in pairs}
        for i, j in pairs:
            track[j] = ids[i]
        new = np.flatnonzero(track == 0)
        track[new] = np.arange(next_id, next_id + new.size)
        next_id += new.size
        # A division: beside where a track was one timepoint ago, two
        # smaller objects now.
        divided = set()
        for j in new if len(where) else []:
            away = np.linalg.norm(where - points[j], axis=1)
            for i in np.argsort(away):
                if away[i] > max_distance:
                    break
                k = went.get(int(i))
                if (
                    k is not None
                    and i not in divided
                    and last[i] == t - 1
                    and volume[j] < size[i]
                    and volume[k] < size[i]
                ):
                    parent[j] = ids[i]
                    divided.add(i)
                    break
        columns = {
            "track_id": track,
            "timepoint": t,
            "label": frame.index.to_numpy() if len(frame) else track,
            **{a: points[:, i] for i, a in enumerate(axes)},
            "volume": volume,
            "parent_track": parent,
        }
        parts.append(pd.DataFrame(columns))
        keep = np.array(
            [i not in went and t - last[i] <= gap for i in range(len(ids))],
            bool,
        )
        ids = np.concatenate([ids[keep], track])
        last = np.concatenate([last[keep], np.full(len(track), t)])
        where = np.concatenate([where[keep], points])
        size = np.concatenate([size[keep], volume])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["track_id", "timepoint"], ignore_index=True)


def track(
    stores: Sequence[Union[str, Path]],
    name: str,
    *,
    max_distance: "float | None" = None,
    gap: int = 1,
) -> "pd.DataFrame":
    """Follow the objects of a label image through a time series.

    Parameters
    ----------
    stores : sequence of str or Path
        The OME-Zarr image of every timepoint, in order, each with its
        object table.
    name : str
        The label image, e.g. `"cells"`.
    max_distance : float, optional
        As :func:`track_objects`'s, in micrometers (voxels for images
        without a voxel size).
    gap : int, optional
        As :func:`track_objects`'s.

    Returns
    -------
    pandas.DataFrame
        As :func:`track_objects`'s; napari's Tracks layer takes its
        `track_id`, `timepoint` and coordinate columns.
    """
    import pandas as pd

    from ._review import Review

    frames = []
    calibrated = set()
    for store in stores:
        review = Review(store)
        if name not in review.names:
            raise KeyError(
                f"{store} has no object table of {name!r} (it has "
                f"{', '.join(map(str, review.names)) or 'none'}); write it "
                "with `patchworks tables`"
            )
        table = review.effective(name)
        um = "centroid_y_um" in table
        calibrated.add(um)
        end = "_um" if um else ""
        size = next(
            c for c in ("area_um3", "area_um2", "area_voxels") if c in table
        )
        frames.append(
            pd.DataFrame(
                {
                    **{
                        a: table[f"centroid_{a}{end}"]
                        for a in "zyx"
                        if f"centroid_{a}{end}" in table
                    },
                    "volume": table[size if um else "area_voxels"],
                }
            )
        )
    if len(calibrated) > 1:
        raise ValueError("some timepoints have a voxel size and some do not")
    return track_objects(frames, max_distance, gap)
