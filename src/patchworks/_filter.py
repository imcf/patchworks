"""Object sizes from the table, and a label image without the objects
outside a size range -- after the run, without segmenting again."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Union

import numpy as np

logger = logging.getLogger(__name__)


def _group(store: Union[str, Path], name: str) -> str:
    """The path of label image *name* in *store*.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image (`image.zarr`, or a path into a bundle).
    name : str
        The label image's name.

    Returns
    -------
    str
        `<store>/labels/<name>`.
    """
    return f"{str(store).rstrip('/')}/labels/{name}"


def _volumes(cols: dict[str, np.ndarray]) -> tuple[np.ndarray, str]:
    """Each object's volume and its unit: µm³ when calibrated, else voxels.

    Parameters
    ----------
    cols : dict of str to np.ndarray
        The object table's columns (:func:`patchworks._tables.read_columns`).

    Returns
    -------
    tuple
        `(volumes, unit)`: float volumes in table order, and `"µm³"`,
        `"µm²"` (a 2-D image) or `"voxels"`.
    """
    for key, unit in (("area_um3", "µm³"), ("area_um2", "µm²")):
        if key in cols:
            return np.asarray(cols[key], dtype=float), unit
    return np.asarray(cols["area_voxels"], dtype=float), "voxels"


def _lengths_and_unit(
    store: Union[str, Path], name: str, cols: dict
) -> tuple[np.ndarray, str]:
    """Each object's length along its main axis and its unit (`"µm"` or `"voxels"`).

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image the table belongs to (its axes and pixel size).
    cols : dict
        Its object table's columns.

    Returns
    -------
    tuple of (np.ndarray, str)
        The lengths in table order (`NaN` when the table records no spread)
        and their unit (`"µm"` when calibrated, else `"voxels"`).
    """
    import pandas as pd

    from ._io import open_group_any
    from ._tables import _level0, _spatial_axes, shape_columns
    from .plugins.ome_zarr import read_pixel_size

    path = _group(store, name)
    group = open_group_any(path)
    axes = _spatial_axes(group, _level0(group).ndim)
    px = read_pixel_size(path)
    shape = shape_columns(pd.DataFrame(cols), axes, px)
    for key, unit in (("length_um", "µm"), ("length_voxels", "voxels")):
        if key in shape:
            return np.asarray(shape[key], dtype=float), unit
    return np.full(len(cols["label"]), np.nan), ("µm" if px else "voxels")


def _lengths(store: Union[str, Path], name: str, cols: dict) -> np.ndarray:
    """Each object's length along its main axis, from the spread its table
    records.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image the table belongs to (its axes and pixel size).
    cols : dict
        Its object table's columns.

    Returns
    -------
    np.ndarray
        The lengths in table order, µm when calibrated, else voxels; NaN
        when the table records no spread.
    """
    lengths, _ = _lengths_and_unit(store, name, cols)
    return lengths


def two_humps(volumes: np.ndarray, cut: float) -> bool:
    """Whether the volumes fall in two groups with a dip at *cut*.

    The histogram of the log volumes at *cut* must be under half the lower
    of the two peaks either side.

    Parameters
    ----------
    volumes : np.ndarray
        The objects' volumes; zeros are left out.
    cut : float
        The volume to check for a dip, e.g. :func:`suggest_min_volume`'s.

    Returns
    -------
    bool
    """
    pos = volumes[volumes > 0]
    if pos.size < 2 or cut <= 0 or pos.min() == pos.max():
        return False
    v = np.log10(pos)
    counts, edges = np.histogram(v, 16)
    at = int(np.clip(np.searchsorted(edges, np.log10(cut)) - 1, 0, 15))
    below, above = counts[:at], counts[at + 1 :]
    if not below.size or not above.size:
        return False
    return bool(counts[at] < 0.5 * min(below.max(), above.max()))


def suggest_min_volume(volumes: np.ndarray) -> float:
    """The cut between small specks and the objects.

    Otsu's threshold on the log of the volumes, where specks and real
    objects form two humps.

    Parameters
    ----------
    volumes : np.ndarray
        The objects' volumes, in any unit; zeros are left out.

    Returns
    -------
    float
        The cut, in the volumes' unit.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> specks = 10 ** rng.normal(-2.0, 0.2, 9000)
    >>> cilia = 10 ** rng.normal(0.0, 0.2, 1000)
    >>> 0.02 < suggest_min_volume(np.r_[specks, cilia]) < 0.5
    True
    """
    from skimage.filters import threshold_otsu

    logv = np.log10(volumes[volumes > 0])
    if logv.size < 2 or logv.min() == logv.max():
        return float(volumes.min()) if volumes.size else 0.0
    t = threshold_otsu(logv)
    # Otsu's threshold is the top of the lower hump: the middle of the gap
    # above it (on the log scale) leaves room either side.
    below, above = logv[logv <= t], logv[logv > t]
    if below.size and above.size:
        t = (below.max() + above.min()) / 2
    return float(10**t)


def _histogram(volumes: np.ndarray, unit: str, cut: float) -> list[str]:
    """A text histogram of the volumes on a log scale, the cut marked.

    Parameters
    ----------
    volumes : np.ndarray
        The objects' volumes; zeros are left out.
    unit : str
        Their unit, printed on each line.
    cut : float
        The volume to mark with `<- cut`.

    Returns
    -------
    list of str
        One line per bin, 16 bins (1 line when constant, empty when none).
    """
    v = volumes[volumes > 0]
    if v.size == 0:
        return []
    if v.min() == v.max():
        val = float(v[0])
        mark = (
            "  <- cut" if abs(cut - val) <= 1e-12 * max(1.0, abs(val)) else ""
        )
        return [
            f"  {val:10.4g} - {val:<10.4g} {unit} {v.size:>10,} "
            f"{'#' * 40}{mark}"
        ]
    edges = np.logspace(np.log10(v.min()), np.log10(v.max()), 17)
    counts, _ = np.histogram(v, edges)
    width = max(counts.max(), 1)
    lines = []
    for lo, hi, n in zip(edges[:-1], edges[1:], counts):
        mark = "  <- cut" if lo <= cut < hi else ""
        bar = "#" * int(round(40 * n / width))
        lines.append(f"  {lo:10.4g} - {hi:<10.4g} {unit} {n:>10,} {bar}{mark}")
    return lines


def size_report(store: Union[str, Path], name: str) -> dict[str, Any]:
    """The sizes of *name*'s objects, and what a minimum volume would keep.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image, with its object table.

    Returns
    -------
    dict
        `unit`, `length_unit`, `n`, `quantiles` ({percent: volume}),
        `suggested` (the cut from :func:`suggest_min_volume`), `histogram`
        (lines), `two_humps`, `cuts`: for the suggestion and round values
        around it, the objects kept and, when the table relates them to a
        parent, kept per parent; `length_quantiles` and `by_length`, the
        same for lengths along the main axis.
    """
    from ._tables import read_columns

    cols = read_columns(_group(store, name))
    volumes, unit = _volumes(cols)
    suggested = suggest_min_volume(volumes)
    lengths, length_unit = _lengths_and_unit(store, name, cols)
    if volumes.size == 0:
        return {
            "unit": unit,
            "length_unit": length_unit,
            "n": 0,
            "quantiles": {},
            "suggested": 0.0,
            "histogram": [],
            "two_humps": False,
            "cuts": [],
            "length_quantiles": {},
            "by_length": [],
        }

    parents = {}
    for key in cols:
        if key.endswith("_id"):
            parent = key[: -len("_id")]
            try:
                from ._io import open_group_any

                n = open_group_any(_group(store, parent)).attrs.get("n_objects")
            except Exception:  # noqa: BLE001 - no such label image
                n = None
            parents[parent] = (np.asarray(cols[key]), n)
    # The suggestion, and round values (1-2-5) from a quarter to 4x it.
    decades = np.floor(np.log10(max(suggested, 1e-12))) + np.arange(-1, 2)
    nice = [m * 10**d for d in decades for m in (1, 2, 5)]
    candidates = sorted(
        {suggested}
        | {float(c) for c in nice if suggested / 4 <= c <= suggested * 4}
    )

    def row_for(keep, **what):
        """One row of the report: what a cut keeps.

        Parameters
        ----------
        keep : np.ndarray of bool
            Which objects the cut keeps.
        **what
            The cut, e.g. `min_volume=0.5`, stored as is.

        Returns
        -------
        dict
            *what*, `kept`, and per parent label image the kept objects per
            parent and the fraction of parents with one or more.
        """
        row = {**what, "kept": int(keep.sum())}
        for parent, (ids, n_parents) in parents.items():
            inside = keep & (ids > 0)
            row[f"per {parent}"] = (
                int(inside.sum()) / n_parents if n_parents else None
            )
            row[f"{parent} with one or more"] = (
                len(np.unique(ids[inside])) / n_parents if n_parents else None
            )
        return row

    cuts = [row_for(volumes >= cut, min_volume=cut) for cut in candidates]
    by_length = (
        []
        if np.isnan(lengths).all()
        else [
            row_for(lengths >= cut, min_length=cut)
            for cut in (0.5, 1.0, 1.5, 2.0, 3.0)
        ]
    )
    return {
        "unit": unit,
        "length_unit": length_unit,
        "n": int(volumes.size),
        "quantiles": {
            q: float(np.percentile(volumes, q))
            for q in (1, 5, 25, 50, 75, 95, 99)
        },
        "suggested": suggested,
        "histogram": _histogram(volumes, unit, suggested),
        "two_humps": two_humps(volumes, suggested),
        "cuts": cuts,
        "length_quantiles": (
            {}
            if np.isnan(lengths).all()
            else {
                q: float(np.nanpercentile(lengths, q))
                for q in (5, 25, 50, 75, 95)
            }
        ),
        "by_length": by_length,
    }


def format_size_report(name: str, report: dict[str, Any]) -> str:
    """The report from :func:`size_report` as text for the terminal.

    Parameters
    ----------
    name : str
        The label image, named on the first line.
    report : dict
        What :func:`size_report` returned.

    Returns
    -------
    str
    """
    unit = report["unit"]
    lines = [f"{name}: {report['n']:,} objects, volume in {unit}"]
    if report["n"] == 0:
        return "\n".join(lines)
    if report.get("quantiles"):
        lines.append(
            "  percentiles: "
            + ", ".join(
                f"{q}%: {v:.4g}" for q, v in report["quantiles"].items()
            )
        )
    if report.get("histogram"):
        lines.append("  histogram (log scale):")
        lines += report["histogram"]
    if report.get("two_humps", True):
        lines.append(
            f"  suggested min_volume: {report['suggested']:.3g} {unit} (the "
            "gap between the two humps; check a few objects either side of it)"
        )
    else:
        lines.append(
            "  one hump, no gap: volume alone does not separate two kinds of "
            "objects (any min_volume is a guess); see the lengths below"
        )

    def table(title, key, rows, fmt):
        """Append a table of cuts to the lines.

        Parameters
        ----------
        title : str
            The table's first line.
        key : str
            The cut's key in each row (`"min_volume"`, `"min_length"`).
        rows : list of dict
            The rows, from :func:`size_report`.
        fmt : callable
            Formats a cut's value.
        """
        lines.append(title)
        for row in rows:
            extra = "".join(
                f", {v:.2f} {k}" if v is not None else ""
                for k, v in row.items()
                if k not in (key, "kept")
            )
            lines.append(
                f"    {fmt(row[key]):<10} {row['kept']:>12,} objects{extra}"
            )

    if report.get("cuts"):
        table(
            "  what a min_volume keeps:",
            "min_volume",
            report["cuts"],
            lambda v: f"{v:.3g}",
        )
    if report.get("length_quantiles"):
        lunit = report.get("length_unit", "µm")
        lines.append(
            f"  length along the main axis ({lunit}): "
            + ", ".join(
                f"{q}%: {v:.3g}" for q, v in report["length_quantiles"].items()
            )
        )
        title = (
            "  what a min_length (µm) keeps -- a cilium is a rod >~1 µm, a "
            "speck as short as the optics allow (~0.3-0.5 µm):"
            if lunit == "µm"
            else f"  what a min_length ({lunit}) keeps:"
        )
        table(
            title,
            "min_length",
            report["by_length"],
            lambda v: f"{v:g}",
        )
    return "\n".join(lines)


def filter_labels(
    store: Union[str, Path],
    name: str,
    *,
    min_volume: float | None = None,
    max_volume: float | None = None,
    min_length: float | None = None,
    out: str | None = None,
) -> tuple[str, int, int]:
    """Write *name* without the objects outside a size range.

    The result, `labels/<out>`, is numbered 1..N and has its own table;
    *name* is left as it is.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image to filter, with its object table.
    min_volume : float, optional
        Drop objects smaller than this (µm³ when calibrated, else voxels).
    max_volume : float, optional
        Drop objects larger than this, in the same unit.
    min_length : float, optional
        Drop objects shorter than this along their main axis (µm when
        calibrated, else voxels).
    out : str, optional
        The new label image's name (default `<name>_filtered`); one of
        that name is overwritten. It cannot be *name* itself.

    Returns
    -------
    tuple
        `(out, kept, dropped)`.

    Raises
    ------
    ValueError
        If *out* is *name*: the result is computed lazily from `labels/<name>`
        while writing it replaces that group, so the source would be deleted
        before it is read. Nothing is written.
    StaleTableError
        If the label array changed since its object table was written.
    """

    from ._io import open_group_any
    from ._provenance import PROVENANCE_KEY
    from ._tables import (
        StaleTableError,
        _level0,
        is_stale,
        read_columns,
        table_meta,
        write_table,
    )
    from .plugins.ome_zarr import write_labels

    out = out or f"{name}_filtered"
    # write_labels deletes labels/<out> before the lazy filter reads
    # labels/<name>; with the same name that erases the source.
    if out == name:
        raise ValueError(
            f"out is the label image being filtered ({name!r}): writing it "
            "would delete the source before it is read; give another name"
        )
    group_path = _group(store, name)
    if is_stale(group_path):
        raise StaleTableError(
            f"object table for {name!r} is out of date; recompute it before filtering"
        )
    cols = read_columns(group_path)
    volumes, unit = _volumes(cols)
    keep = np.ones(volumes.size, bool)
    if min_volume is not None:
        keep &= volumes >= float(min_volume)
    if max_volume is not None:
        keep &= volumes <= float(max_volume)
    if min_length is not None:
        keep &= _lengths(store, name, cols) >= float(min_length)
    labels = np.asarray(cols["label"], dtype=np.int64)
    group = open_group_any(group_path)
    from ._chunks import dask_from_zarr

    level0 = dask_from_zarr(_level0(group))
    lut = np.zeros(int(labels.max(initial=0)) + 1, dtype=level0.dtype)
    lut[labels[keep]] = np.arange(1, int(keep.sum()) + 1, dtype=lut.dtype)
    filtered = level0.map_blocks(lambda b: lut[b], dtype=level0.dtype)

    prov = dict(dict(group.attrs).get(PROVENANCE_KEY) or {})
    settings = prov.get("settings") or {}
    prov["filter"] = {
        "from": name,
        "min_volume": min_volume,
        "max_volume": max_volume,
        "min_length": min_length,
        "unit": unit,
        "kept": int(keep.sum()),
        "dropped": int((~keep).sum()),
    }
    logger.info(
        "writing labels/%s: %d of %d objects of %s",
        out,
        keep.sum(),
        keep.size,
        name,
    )
    write_labels(
        str(store),
        filtered,
        name=out,
        overwrite=True,
        level=int(settings.get("level") or 0),
        n_objects=int(keep.sum()),
        progress=True,
        provenance=prov,
    )
    table = {k: np.asarray(v)[keep] for k, v in cols.items()}
    table["label"] = np.arange(1, int(keep.sum()) + 1, dtype=np.int64)
    meta = {
        k: v
        for k, v in table_meta(group_path).items()
        if k not in ("labels", "columns", "version")
    }
    write_table(
        _group(store, out), table, attrs={**meta, "filtered_from": name}
    )
    return out, int(keep.sum()), int((~keep).sum())
