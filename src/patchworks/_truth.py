"""How right a segmentation is, against objects corrected by hand.

`patchworks crops` writes small pieces of the image and of its labels, with
the review's decisions applied; they are corrected by hand (napari, the
Cellpose GUI, Fiji) and are then both the truth `patchworks score` compares
a segmentation with, and what Cellpose is trained on.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from ._review import Review

logger = logging.getLogger(__name__)

#: The file of a crops folder saying where each crop comes from.
CROPS_FILE = "crops.json"

#: What can be wrong with a true object, in the order they are reported.
ERRORS = ("missed", "split", "merged", "outline")


def score_labels(
    truth: np.ndarray, labels: np.ndarray, iou: float = 0.5
) -> dict[str, Any]:
    """What a segmentation got right, and how it got the rest wrong.

    Every true object is one of:

    - `matched`: one object overlaps it with an IoU above *iou*;
    - `split`: two or more objects lie mostly inside it, and together cover
      most of it;
    - `merged`: the object covering most of it also covers most of another;
    - `missed`: nothing covers half of it;
    - `outline`: found, but with too different an outline.

    An object matching no true one and lying mostly on background is
    `invented`.

    Parameters
    ----------
    truth : np.ndarray
        The true objects' labels (0: background).
    labels : np.ndarray
        The segmentation's, of the same shape.
    iou : float, optional
        The IoU a match must exceed (default 0.5; below it an object could
        match two).

    Returns
    -------
    dict
        `objects` (true ones), `found` (the segmentation's), the counts
        above, `precision`, `recall`, `f1`, and `mean_iou` over the matches
        (None without any).

    Examples
    --------
    >>> truth = np.array([[1, 1, 1, 1, 0, 2, 2, 0, 3, 3]])
    >>> found = np.array([[4, 4, 5, 5, 0, 6, 6, 0, 0, 0]])
    >>> r = score_labels(truth, found)
    >>> r["matched"], r["split"], r["missed"], r["invented"]
    (1, 1, 1, 0)
    """
    from ._merge import _pair_stats

    truth, labels = np.asarray(truth), np.asarray(labels)
    if truth.shape != labels.shape:
        raise ValueError(
            f"the truth is {truth.shape} and the labels {labels.shape}"
        )
    if iou < 0.5:
        raise ValueError(f"iou must be at least 0.5, got {iou:g}")
    pairs, inter, t_area, l_area = _pair_stats(truth, labels)
    matched_t: set[int] = set()
    matched_l: set[int] = set()
    ious = []
    covers: dict[int, dict[int, int]] = {t: {} for t in t_area}  # truth -> its
    on_truth = dict.fromkeys(l_area, 0)
    for (t, k), n in zip(pairs.tolist(), inter.tolist()):
        covers[t][k] = n
        on_truth[k] += n
        value = n / (t_area[t] + l_area[k] - n)
        if value > iou:
            matched_t.add(t)
            matched_l.add(k)
            ious.append(value)
    # The true objects each one covers most of: two or more are merged.
    holds: dict[int, int] = {}
    for t, by in covers.items():
        for k, n in by.items():
            if n > 0.5 * t_area[t]:
                holds[k] = holds.get(k, 0) + 1
    counts = dict.fromkeys(ERRORS, 0)
    for t, by in covers.items():
        if t in matched_t:
            continue
        inside = [k for k, n in by.items() if n > 0.5 * l_area[k]]
        most = max(by, key=lambda k: by[k], default=0)
        if len(inside) > 1 and sum(by[k] for k in inside) > 0.5 * t_area[t]:
            counts["split"] += 1
        elif by and by[most] > 0.5 * t_area[t]:
            counts["merged" if holds[most] > 1 else "outline"] += 1
        elif sum(by.values()) > 0.5 * t_area[t]:
            counts["outline"] += 1
        else:
            counts["missed"] += 1
    invented = sum(
        k not in matched_l and on_truth[k] <= 0.5 * n for k, n in l_area.items()
    )
    return _rates(
        {
            "objects": len(t_area),
            "found": len(l_area),
            "matched": len(matched_t),
            **counts,
            "invented": invented,
            "iou_sum": float(sum(ious)),
        }
    )


def _rates(counts: dict[str, Any]) -> dict[str, Any]:
    """Counts with the rates that follow from them.

    Parameters
    ----------
    counts : dict
        `objects`, `found`, `matched`, `iou_sum` and the errors.

    Returns
    -------
    dict
        The same, with `precision`, `recall`, `f1` and `mean_iou` for
        `iou_sum`.
    """
    out = {k: v for k, v in counts.items() if k != "iou_sum"}
    n, found, hit = out["objects"], out["found"], out["matched"]
    out["precision"] = hit / found if found else float(not n)
    out["recall"] = hit / n if n else float(not found)
    out["f1"] = 2 * hit / (n + found) if n + found else 1.0
    out["mean_iou"] = counts["iou_sum"] / hit if hit else None
    return out


def add_scores(scores: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Several crops' scores as one: the objects of all of them together.

    Parameters
    ----------
    scores : iterable of dict
        From :func:`score_labels`.

    Returns
    -------
    dict
        In the same form.
    """
    keys = ("objects", "found", "matched", *ERRORS, "invented")
    total: dict[str, Any] = {**dict.fromkeys(keys, 0), "iou_sum": 0.0}
    for s in scores:
        for k in keys:
            total[k] += s[k]
        total["iou_sum"] += (s["mean_iou"] or 0.0) * s["matched"]
    return _rates(total)


def format_scores(scores: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """Scores as a table for the terminal.

    Parameters
    ----------
    scores : sequence of tuple
        `(name, score)` rows.

    Returns
    -------
    str
    """
    cols = ("objects", "matched", *ERRORS, "invented")
    wide = max([len(n) for n, _ in scores] + [4])
    head = " ".join([" " * wide, *(f"{c:>8}" for c in (*cols, "F1", "IoU"))])
    rows = [head]
    for name, s in scores:
        shown = "-" if s["mean_iou"] is None else f"{s['mean_iou']:.2f}"
        rows.append(
            " ".join(
                [
                    f"{name:<{wide}}",
                    *(f"{s[c]:>8}" for c in cols),
                    f"{s['f1']:>8.2f}",
                    f"{shown:>8}",
                ]
            )
        )
    return "\n".join(rows)


def _label_levels(store: str, name: str) -> tuple[Any, list[Any], str]:
    """The full-resolution labels, and the image at the same resolution.

    Parameters
    ----------
    store : str
        The OME-Zarr image.
    name : str
        The label image.

    Returns
    -------
    tuple
        `(labels, images, axes)`: the label array, the image levels of its
        size (one, or none), and the image's axes.
    """
    from ._io import open_group_any
    from .plugins.ome_zarr import read_ngff_attr

    root = open_group_any(store)
    group = open_group_any(f"{store}/labels/{name}")
    ms = read_ngff_attr(root.attrs, "multiscales")[0]
    axes = "".join(a["name"] for a in ms["axes"])
    first = read_ngff_attr(group.attrs, "multiscales")[0]["datasets"][0]
    labels = group[first["path"]]
    n = labels.ndim
    levels = [root[d["path"]] for d in ms["datasets"]]
    return labels, [a for a in levels if a.shape[-n:] == labels.shape], axes


def _centres(
    review: "Review", name: str, shape: Sequence[int], rng: np.random.Generator
) -> list[tuple[int, ...]]:
    """Where to look: by turns an object found wrong or flagged, and any.

    Parameters
    ----------
    review : Review
        The store's tables.
    name : str
        The label image.
    shape : sequence of int
        The label image's shape, for its number of axes.
    rng : np.random.Generator
        Draws the order.

    Returns
    -------
    list of tuple of int
        Voxel positions, one per object at most.
    """
    table = review.tables[name]
    axes = "zyx"[-len(shape) :]
    where = table[[f"centroid_{a}" for a in axes]].to_numpy()
    row = {int(k): i for i, k in enumerate(table.index)}
    decided = [
        k
        for k, d in review.decisions[name].items()
        if d["action"] in ("wrong", "merge")
    ]
    flagged = [int(k) for k in review.flag_table(name).index]
    seen: set[int] = set()
    hard = []
    for group in (decided, flagged):
        for k in rng.permutation(group) if len(group) else []:
            if int(k) in row and int(k) not in seen:
                seen.add(int(k))
                hard.append(row[int(k)])
    anywhere = rng.permutation(len(where)).tolist()
    order: list[int] = []
    for i in range(max(len(hard), len(anywhere))):
        order += hard[i : i + 1] + anywhere[i : i + 1]
    return [tuple(int(v) for v in where[i]) for i in dict.fromkeys(order)]


def write_crops(
    store: Union[str, Path],
    name: str,
    out: Union[str, Path],
    *,
    n: int = 8,
    size: int = 512,
    depth: int = 1,
    channels: Sequence[int] | None = None,
    seed: int = 0,
) -> list[Path]:
    """Write pieces of the image and of its labels, to correct by hand.

    Half the crops are around objects the review rejected or joined, or that
    are flagged; half around any object, so easy places are not forgotten.
    They do not overlap. The labels have the review's decisions applied:
    rejected objects gone, joined ones joined.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image; it needs its object table.
    out : str or Path
        The folder: `crop_000.tif`, its labels `crop_000_masks.tif` (the
        names Cellpose trains from) and `crops.json`, where each is from.
        Crops already there are never overwritten.
    n : int, optional
        How many (default 8); fewer when no more fit without overlapping.
    size : int, optional
        Their height and width in pixels (default 512).
    depth : int, optional
        Their planes (default 1: 2-D, for training Cellpose).
    channels : sequence of int, optional
        The channels to keep; default the ones the labels were made from.
    seed : int, optional
        Draws other crops when changed (default 0).

    Returns
    -------
    list of Path
        The images written.
    """
    import tifffile

    from ._io import open_group_any
    from ._provenance import PROVENANCE_KEY
    from ._relabel import relabel_sequential_array
    from ._review import Review, _remap

    store = str(store).rstrip("/")
    out = Path(out)
    if (out / CROPS_FILE).exists():
        raise FileExistsError(
            f"{out} already holds crops, perhaps corrected: choose another "
            "folder"
        )
    labels, images, axes = _label_levels(store, name)
    if not images:
        raise ValueError(f"no level of {store} has the size of labels/{name}")
    image = images[0]
    if channels is None:
        attrs = dict(open_group_any(f"{store}/labels/{name}").attrs)
        made = (attrs.get(PROVENANCE_KEY) or {}).get("settings") or {}
        channels = [
            c
            for c in (made.get("channel"), made.get("nuclei_channel"))
            if isinstance(c, int)
        ]
    review = Review(store)
    if name not in review.names:
        raise ValueError(
            f"labels/{name} has no current object table: run patchworks "
            f"tables {store}"
        )
    want = (depth, size, size)[-labels.ndim :]
    crops: list[tuple[slice, ...]] = []
    for centre in _centres(
        review, name, labels.shape, np.random.default_rng(seed)
    ):
        if len(crops) >= n:
            break
        start = [
            max(0, min(c - w // 2, s - w))
            for c, w, s in zip(centre, want, labels.shape)
        ]
        crop = tuple(
            slice(a, min(a + w, s))
            for a, w, s in zip(start, want, labels.shape)
        )
        if not any(
            all(a.start < b.stop and b.start < a.stop for a, b in zip(crop, c))
            for c in crops
        ):
            crops.append(crop)
    out.mkdir(parents=True, exist_ok=True)
    roots = review.roots(name)
    written, listed = [], []
    for i, crop in enumerate(crops):
        lead: list[Any] = []
        for a, length in zip(axes, image.shape[: image.ndim - labels.ndim]):
            if a == "c":
                lead.append([c for c in channels if c < length] or [0])
            else:
                lead.append(0)
        picture = np.asarray(
            image.oindex[tuple(lead) + crop] if lead else image[crop]
        )
        found = np.asarray(labels[crop])
        if roots:
            found = _remap(found, roots)
        # Small ids: a 16-bit file every program opens.
        found = relabel_sequential_array(found)
        picture = np.squeeze(picture)
        path = out / f"crop_{i:03d}.tif"
        tifffile.imwrite(path, picture)
        tifffile.imwrite(
            out / f"crop_{i:03d}_masks.tif",
            np.squeeze(found).astype(
                np.uint16 if found.max() < 65536 else np.uint32
            ),
        )
        written.append(path)
        listed.append(
            {
                "file": path.name,
                "start": [s.start for s in crop],
                "stop": [s.stop for s in crop],
            }
        )
    (out / CROPS_FILE).write_text(
        json.dumps(
            {
                "store": str(Path(store).resolve()),
                "labels": name,
                "channels": list(channels),
                "crops": listed,
            },
            indent=2,
        )
    )
    return written


def read_crops(folder: Union[str, Path]) -> dict[str, Any]:
    """The record of a crops folder, with each crop's corrected labels.

    Parameters
    ----------
    folder : str or Path
        Written by :func:`write_crops`.

    Returns
    -------
    dict
        `store`, `labels`, `channels`, and `crops`: each its `name`, `box`
        (a tuple of slices into the labels) and `truth` (an array of the
        box's shape). A crop whose masks were deleted is left out.
    """
    import tifffile

    folder = Path(folder)
    try:
        record = json.loads((folder / CROPS_FILE).read_text())
    except OSError as exc:
        raise FileNotFoundError(
            f"{folder} has no {CROPS_FILE}: make it with patchworks crops"
        ) from exc
    crops = []
    for c in record["crops"]:
        path = folder / c["file"]
        masks = path.with_name(f"{path.stem}_masks.tif")
        if not masks.exists():
            continue
        box = tuple(slice(a, b) for a, b in zip(c["start"], c["stop"]))
        truth = np.asarray(tifffile.imread(masks))
        shape = tuple(s.stop - s.start for s in box)
        if truth.size != np.prod(shape):
            raise ValueError(
                f"{masks.name} is {truth.shape}, not the {shape} it was "
                "written as: a crop's size must not change"
            )
        crops.append(
            {"name": path.stem, "box": box, "truth": truth.reshape(shape)}
        )
    return {**record, "crops": crops}


def score_crops(
    folder: Union[str, Path],
    store: Union[str, Path, None] = None,
    name: str | None = None,
    iou: float = 0.5,
) -> list[tuple[str, dict[str, Any]]]:
    """Compare a segmentation with crops corrected by hand.

    Parameters
    ----------
    folder : str or Path
        The crops, corrected.
    store : str or Path, optional
        The segmented image; default the one they were cut from. Another run
        of the same image works: a crop is a place in it.
    name : str, optional
        The label image; default the one they were cut from.
    iou : float, optional
        As :func:`score_labels`'s.

    Returns
    -------
    list of tuple
        `(name, score)` per crop, then `("all", score)`.
    """
    record = read_crops(folder)
    store = str(store or record["store"]).rstrip("/")
    name = name or record["labels"]
    labels = _label_levels(store, name)[0]
    rows = []
    for crop in record["crops"]:
        if (
            any(s.stop > n for s, n in zip(crop["box"], labels.shape))
            or len(crop["box"]) != labels.ndim
        ):
            raise ValueError(
                f"{crop['name']} lies outside labels/{name} {labels.shape}: "
                "these crops are of another image"
            )
        rows.append(
            (
                crop["name"],
                score_labels(
                    crop["truth"], np.asarray(labels[crop["box"]]), iou
                ),
            )
        )
    return [*rows, ("all", add_scores(s for _, s in rows))]
