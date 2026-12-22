"""Several images side by side: `patchworks compare`.

One row per image and label image (`compare.csv`), and a page with a chart
per measure, the images grouped by condition. The image is the unit: a
condition is as many points as it has images, however many objects each
holds, because objects of one image are not independent samples.
"""

from __future__ import annotations

import csv
import html
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

#: The folder of one timepoint in a series' folder, `t0012`.
_TIMEPOINT = re.compile(r"t(\d{4,})")
#: Columns saying which image a row is, before the measures.
KEYS = ("image", "group", "timepoint", "labels")


def find_runs(paths: Iterable[Union[str, Path]]) -> list[dict[str, Any]]:
    """The runs under some folders.

    Parameters
    ----------
    paths : iterable of str or Path
        Each an OME-Zarr image, a run's work_dir (holding `image.zarr`), or
        a folder of them such as a batch's output. `group=path` names the
        condition of its images.

    Returns
    -------
    list of dict
        `image`, `group` (empty without one), `timepoint` (None but for a
        time series) and `store` of each.

    Raises
    ------
    FileNotFoundError
        For a path without any image.
    """
    runs = []
    for given in paths:
        text, group = str(given), ""
        if "=" in text and not Path(text).exists():
            group, _, text = text.partition("=")
        path = Path(text)
        if path.suffix == ".zarr" and path.is_dir():
            stores = [path]
        elif (path / "image.zarr").is_dir():
            stores = [path / "image.zarr"]
        else:
            stores = sorted(
                [*path.glob("*/image.zarr"), *path.glob("*/t*/image.zarr")]
            )
        if not stores:
            raise FileNotFoundError(f"no image.zarr in {path}")
        for store in stores:
            work = store.absolute().parent
            time = _TIMEPOINT.fullmatch(work.name)
            named = store.name == "image.zarr"
            runs.append(
                {
                    "image": work.parent.name
                    if time
                    else work.name
                    if named
                    else store.stem,
                    "group": group,
                    "timepoint": int(time[1]) if time else None,
                    "store": str(store),
                }
            )
    return runs


def measure(store: Union[str, Path]) -> dict[str, dict[str, float]]:
    """What is compared of one image, per label image.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image, with its object tables.

    Returns
    -------
    dict
        For each label image, its measures by name: the objects, their
        median volume and length, how many of each child they hold on
        average, the share of them in each parent, and the error rate of
        the review when it has one. The review's decisions are applied.
    """
    from ._review import Review

    review = Review(store)
    out: dict[str, dict[str, float]] = {}
    for name in review.names:
        table = review.effective(name)
        row: dict[str, float] = {"objects": len(table)}
        for what, columns in (
            ("volume", ("area_um3", "area_um2", "area_voxels")),
            ("length", ("length_um", "length_voxels")),
        ):
            col = next((c for c in columns if c in table), None)
            if col is None:
                continue
            values = table[col].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                unit = col.rsplit("_", 1)[1]
                what = "area" if unit == "um2" else what
                row[f"median_{what}_{unit}"] = float(np.median(values))
        if len(table):
            for child in review.children[name]:
                row[f"{child}_per_object"] = float(table[f"n_{child}"].mean())
            for parent in review.parents[name]:
                ids = table[f"{parent}_id"].fillna(0).to_numpy()
                row[f"share_in_{parent}"] = float(np.mean(ids != 0))
        rate = review.summary(name)["error_rate"]
        if rate is not None:
            row["error_rate"] = float(rate)
        out[str(name)] = row
    return out


def dots(groups: Sequence[tuple[str, list[tuple[str, float]]]]) -> str:
    """One dot per image, in a column per condition, as SVG.

    Parameters
    ----------
    groups : sequence of tuple
        `(condition, [(image, value), ...])`.

    Returns
    -------
    str
        The chart: each image's name and value on hover, a line at each
        condition's median.
    """
    from ._report import _esc, _num

    width, base, top, left = 420, 150, 14, 46
    values = [v for _, points in groups for _, v in points]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.08 or abs(hi) * 0.1 or 1.0
    lo, hi = (max(0.0, lo - pad) if lo >= 0 else lo - pad), hi + pad

    def at(value: float) -> float:
        """The height of a value in the chart.

        Parameters
        ----------
        value : float
            The value.

        Returns
        -------
        float
        """
        return base - (base - top) * (value - lo) / (hi - lo)

    out = [f'<svg viewBox="0 0 {width} {base + 24}" role="img">']
    for value in (lo, (lo + hi) / 2, hi):
        out.append(
            f'<line class="grid-line" x1="{left}" x2="{width}" '
            f'y1="{at(value):.1f}" y2="{at(value):.1f}"/>'
            f'<text x="{left - 6}" y="{at(value) + 4:.1f}" '
            f'text-anchor="end">{_esc(_num(value))}</text>'
        )
    slot = (width - left) / len(groups)
    chars = max(3, int(slot / 6.2))
    for i, (group, points) in enumerate(groups):
        mid = left + (i + 0.5) * slot
        half = min(34.0, slot * 0.35)
        median = float(np.median([v for _, v in points]))
        out.append(
            f'<line class="median" x1="{mid - half:.1f}" x2="{mid + half:.1f}"'
            f' y1="{at(median):.1f}" y2="{at(median):.1f}"/>'
        )
        # Spread sideways so that near-equal images do not hide each other.
        for k, (image, value) in enumerate(sorted(points, key=lambda p: p[1])):
            n = min(len(points), 5)
            x = mid + (k % n - (n - 1) / 2) * half * 0.36
            out.append(
                f'<g class="hit"><title>{_esc(image)}: {_num(value)}</title>'
                f'<circle cx="{x:.1f}" cy="{at(value):.1f}" r="11" '
                'fill="transparent"/>'
                f'<circle class="dot" cx="{x:.1f}" cy="{at(value):.1f}" '
                'r="4.5"/></g>'
            )
        short = group if len(group) <= chars else group[: chars - 1] + "…"
        out.append(
            f'<text x="{mid:.1f}" y="{base + 18}" text-anchor="middle">'
            f"<title>{_esc(group)}</title>{_esc(short)}</text>"
        )
    return "".join(out) + "</svg>"


def _title(name: str) -> str:
    """A measure's column name as a chart title.

    Parameters
    ----------
    name : str
        The column.

    Returns
    -------
    str

    Examples
    --------
    >>> _title("median_volume_um3"), _title("nuclei_per_object")
    ('Median volume (µm³)', 'Nuclei per object')
    """
    for end, unit in (
        ("_um3", " (µm³)"),
        ("_um2", " (µm²)"),
        ("_um", " (µm)"),
        ("_voxels", " (voxels)"),
    ):
        if name.endswith(end):
            name = name[: -len(end)] + unit
            break
    name = name.replace("_", " ")
    return name[:1].upper() + name[1:]


def compare_runs(
    runs: Sequence[dict[str, Any]], out: Union[str, Path]
) -> tuple[Path, list[dict[str, Any]]]:
    """Write `compare.csv` and `compare.html` of several images.

    Parameters
    ----------
    runs : sequence of dict
        As :func:`find_runs` returns them.
    out : str or Path
        The folder to write in.

    Returns
    -------
    tuple
        The page, and the rows of the table. An image whose object tables
        cannot be read is left out, with a warning, and named on the page.
    """
    from ._report import _CSS, _esc, _num

    rows: list[dict[str, Any]] = []
    missing = []
    for run in runs:
        try:
            found = measure(run["store"])
            if not found:
                raise ValueError("no object table (patchworks tables)")
        except Exception as exc:  # noqa: BLE001 - the other images stand
            logger.warning("%s is left out: %s", run["store"], exc)
            missing.append(f"{run['image']}: {exc}")
            continue
        for name, values in found.items():
            rows.append(
                {
                    **{k: run.get(k) for k in KEYS[:3]},
                    "labels": name,
                    **values,
                }
            )
    columns = list(dict.fromkeys(c for r in rows for c in r if c not in KEYS))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"compare.csv.{os.getpid()}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, [*KEYS, *columns])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "compare.csv")

    sections = []
    for name in dict.fromkeys(r["labels"] for r in rows):
        mine = [r for r in rows if r["labels"] == name]
        shown = [c for c in columns if any(c in r for r in mine)]
        series = any(r["timepoint"] is not None for r in mine)
        charts = []
        for col in shown:
            # A series is one image: the mean over its timepoints.
            images: dict[tuple[str, str], list[float]] = {}
            for r in mine:
                if col in r:
                    key = (r["group"] or "", r["image"])
                    images.setdefault(key, []).append(r[col])
            groups: dict[str, list[tuple[str, float]]] = {}
            for (group, image), values in images.items():
                groups.setdefault(group or "all images", []).append(
                    (image, float(np.mean(values)))
                )
            charts.append(
                f"<div><h3>{_esc(_title(col))}</h3>"
                f"{dots(list(groups.items()))}</div>"
            )
        head = "".join(
            f'<th class="n">{html.escape(_title(c))}</th>' for c in shown
        )
        body = "".join(
            f"<tr><td>{_esc(r['image'])}</td><td>{_esc(r['group'] or '')}</td>"
            + (f'<td class="n">{r["timepoint"]}</td>' if series else "")
            + "".join(
                f'<td class="n">{_num(r[c]) if c in r else ""}</td>'
                for c in shown
            )
            + "</tr>"
            for r in mine
        )
        sections.append(
            f'<section><h2>{_esc(name)}</h2><div class="grid">'
            f"{''.join(charts)}</div><details><summary>Every image</summary>"
            '<div class="scroll"><table><tr><th>image</th><th>condition</th>'
            + ('<th class="n">timepoint</th>' if series else "")
            + f"{head}</tr>{body}</table></div></details></section>"
        )
    if missing:
        items = "".join(f"<li>{_esc(m)}</li>" for m in missing)
        sections.append(
            f'<section><h2>Left out</h2><ul class="bad">{items}</ul></section>'
        )
    style = (
        "svg .dot{fill:var(--bar);stroke:var(--card);stroke-width:1.5}"
        "svg g.hit:hover .dot{stroke:var(--ink)}"
        "svg .grid-line{stroke:var(--line)}"
        "svg .median{stroke:var(--ink);stroke-width:2}"
    )
    n = len({(r["group"], r["image"]) for r in rows})
    page = out / "compare.html"
    tmp = out / f"compare.html.{os.getpid()}.tmp"
    tmp.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_esc(out.resolve().name)}: images compared</title>"
        f"<style>{_CSS}{style}</style></head><body><main>"
        f"<h1>{_esc(out.resolve().name)}</h1>"
        f'<p class="soft">{n} images. Each dot is an image'
        + (
            " (a time series: the mean of its timepoints)"
            if any(r["timepoint"] is not None for r in rows)
            else ""
        )
        + ", the line the median of the condition. Values in compare.csv.</p>"
        + "".join(sections)
        + "</main></body></html>",
        encoding="utf-8",
    )
    tmp.replace(page)
    return page, rows
