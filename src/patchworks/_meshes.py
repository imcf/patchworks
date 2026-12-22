"""Label images' objects as 3-D surfaces, for Neuroglancer.

Made one object at a time, when the viewer asks for it: the object table
says where the object is, so only its box is read. Nothing is computed
beforehand or written to the store.
"""

from __future__ import annotations

import json
import logging
import struct
import threading
from pathlib import Path
from typing import Any, Union

import numpy as np

logger = logging.getLogger(__name__)

#: Voxels of an object's box a surface is made from: the finest pyramid
#: level with no more is read. A cell takes a fraction of a second.
MAX_VOXELS = 4_000_000

#: Surfaces made at a time: each holds its box in memory.
AT_ONCE = 4


def can_mesh(store: Union[str, Path], name: str) -> bool:
    """Whether the objects of label image *name* can be shown in 3-D.

    That takes a volume of several planes with a voxel size on each axis
    (Neuroglancer places surfaces in nanometres), a current object table,
    and scikit-image.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image.

    Returns
    -------
    bool
    """
    from importlib.util import find_spec

    from ._io import open_group_any
    from ._serve import has_properties
    from .plugins.ome_zarr import read_ngff_attr, read_pixel_size

    if find_spec("skimage") is None or not has_properties(store, name):
        return False
    path = f"{str(store).rstrip('/')}/labels/{name}"
    try:
        group = open_group_any(path)
        ms = read_ngff_attr(group.attrs, "multiscales")[0]
        axes = "".join(a["name"] for a in ms["axes"])
        planes = group[ms["datasets"][0]["path"]].shape[0]
        size = read_pixel_size(path) or read_pixel_size(store)
    except Exception as exc:  # noqa: BLE001 - shown without surfaces
        logger.warning("no 3-D surfaces of %s: %s", name, exc)
        return False
    return axes == "zyx" and planes > 1 and set("zyx") <= set(size)


def surface(mask: np.ndarray, rounds: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed surface of a mask.

    Marching cubes, then Taubin smoothing: alternate small steps in and out,
    which take off the voxels' staircase without shrinking the object. (A
    blur of the mask would, and a cilium two voxels wide would vanish.)

    Parameters
    ----------
    mask : np.ndarray
        3-D, bool; must hold at least one voxel.
    rounds : int, optional
        Smoothing rounds (default 8).

    Returns
    -------
    tuple of np.ndarray
        `(vertices, faces)`: positions in voxel indices of *mask* (a voxel's
        centre at its index), and three vertex numbers per triangle.

    Examples
    --------
    >>> import numpy as np
    >>> v, f = surface(np.ones((3, 4, 5), bool))
    >>> v.mean(axis=0).round(2).tolist(), f.shape[1]
    ([1.0, 1.5, 2.0], 3)
    """
    from scipy.sparse import coo_matrix, diags
    from skimage.measure import marching_cubes

    verts, faces, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), 0.5)
    verts = verts.astype(np.float64) - 1
    n = len(verts)
    a, b = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    near = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    near = ((near + near.T) > 0).astype(np.float64)
    mean = diags(1 / np.maximum(np.asarray(near.sum(axis=1)).ravel(), 1)) @ near
    for _ in range(rounds):
        for step in (0.5, -0.53):
            verts = verts + step * (mean @ verts - verts)
    return verts, faces


class Meshes:
    """The surfaces of a store's label images, made on request.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    """

    def __init__(self, store: Union[str, Path]) -> None:
        self.store = str(store).rstrip("/")
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(AT_ONCE)
        self._images: dict[str, dict[str, Any] | None] = {}

    def _image(self, name: str) -> dict[str, Any] | None:
        """What is needed of label image *name*, read once.

        Parameters
        ----------
        name : str
            The label image.

        Returns
        -------
        dict or None
            `levels` (each its array, voxel size and offset in µm, zyx),
            `row` (an object's row in the table), `lo` and `hi` (the boxes,
            inclusive); None when it cannot be shown in 3-D.
        """
        from ._io import open_group_any
        from ._tables import read_columns
        from .plugins.napari import _inner_label_names
        from .plugins.ome_zarr import (
            read_ngff_attr,
            read_pixel_size,
            read_translation,
        )

        with self._lock:
            if name in self._images:
                return self._images[name]
            # A name from a URL: only the store's own label images.
            if name not in _inner_label_names(self.store):
                return None
            found = None
            if can_mesh(self.store, name):
                path = f"{self.store}/labels/{name}"
                group = open_group_any(path)
                ms = read_ngff_attr(group.attrs, "multiscales")[0]
                base = read_pixel_size(path) or read_pixel_size(self.store)
                levels = []
                for i, ds in enumerate(ms["datasets"]):
                    size = read_pixel_size(path, i) or (base if i == 0 else {})
                    if not set("zyx") <= set(size):
                        continue
                    offset = read_translation(path, i)
                    levels.append(
                        (
                            group[ds["path"]],
                            np.array([size[a] for a in "zyx"]),
                            np.array([offset.get(a, 0.0) for a in "zyx"]),
                        )
                    )
                cols = read_columns(path)
                found = {
                    "levels": levels,
                    "row": {int(k): i for i, k in enumerate(cols["label"])},
                    "lo": np.stack([cols[f"bbox_min_{a}"] for a in "zyx"], 1),
                    "hi": np.stack([cols[f"bbox_max_{a}"] for a in "zyx"], 1),
                }
            self._images[name] = found
            return found

    def mesh(self, name: str, label: int) -> bytes | None:
        """The surface of one object, in Neuroglancer's mesh format.

        Parameters
        ----------
        name : str
            The label image.
        label : int
            The object.

        Returns
        -------
        bytes or None
            The number of vertices (uint32), their x, y, z in nanometres
            (float32), three vertex numbers per triangle (uint32), all
            little-endian; None for an object that is not there.
        """
        image = self._image(name)
        if image is None or label not in image["row"]:
            return None
        row = image["row"][label]
        lo, hi = image["lo"][row], image["hi"][row] + 1
        full = np.array(image["levels"][0][0].shape)
        boxes = []
        for arr, size, offset in image["levels"]:
            factor = full / np.array(arr.shape)
            a = np.maximum(np.floor(lo / factor).astype(int) - 1, 0)
            b = np.minimum(np.ceil(hi / factor).astype(int) + 1, arr.shape)
            boxes.append((arr, size, offset, a, b))
        fits = [
            i
            for i, box in enumerate(boxes)
            if np.prod((box[4] - box[3]).astype(float)) <= MAX_VOXELS
        ]
        start = fits[0] if fits else len(boxes) - 1
        with self._slots:
            # A thin object can be gone from a coarse level: then a finer one.
            for arr, size, offset, a, b in reversed(boxes[: start + 1]):
                if np.prod((b - a).astype(float)) > 16 * MAX_VOXELS:
                    return None
                box = tuple(slice(int(i), int(j)) for i, j in zip(a, b))
                mask = np.asarray(arr[box]) == label
                if mask.any():
                    break
            else:
                return None
            verts, faces = surface(mask)
        nm = ((verts + a) * size + offset)[:, ::-1] * 1000
        return (
            struct.pack("<I", len(nm))
            + nm.astype("<f4").tobytes()
            + faces.astype("<u4").tobytes()
        )

    def answer(self, path: str) -> tuple[bytes, str] | None:
        """The file *path* of the meshes' `precomputed://` source.

        Parameters
        ----------
        path : str
            `<label image>/info`, `<label image>/<id>:0` (which files an
            object is in) or `<label image>/<id>.mesh`.

        Returns
        -------
        tuple or None
            `(content, content type)`; None for anything else.
        """
        name, _, what = path.partition("/")
        if what == "info":
            if self._image(name) is None:
                return None
            info = {"@type": "neuroglancer_legacy_mesh"}
            return json.dumps(info).encode(), "application/json"
        label, _, end = what.partition(":")
        if end == "0" and label.isdecimal():
            return (
                json.dumps({"fragments": [f"{int(label)}.mesh"]}).encode(),
                "application/json",
            )
        label = what.removesuffix(".mesh")
        if label == what or not label.isdecimal():
            return None
        body = self.mesh(name, int(label))
        return None if body is None else (body, "application/octet-stream")
