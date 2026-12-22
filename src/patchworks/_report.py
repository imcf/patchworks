"""A run's results on one page: `patchworks report`.

One HTML file with nothing outside it (pictures and charts inline), to
open, mail or print: the image, and for each label image its objects, how
it was made, their volumes and lengths, whether the tiling shows, what
sits in what, the review, and a picture of its outlines over the image.
Numbers come from the object tables with the review's decisions, so
nothing is measured again; only a coarse plane is read for the pictures.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import logging
import os
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from ._review import Review

logger = logging.getLogger(__name__)

#: Longest side of a label image's picture, in pixels.
PICTURE_SIDE = 900
#: Bars of a histogram.
BINS = 24
#: Colour of the outlines drawn over the grey image (orange, on any grey).
_OUTLINE = (244, 114, 48)

_CSS = """
:root{--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--line:#e7e7e7;
--axis:#c2c2c2;--bar:#257de0;--good:#006c10;--bad:#dc3c3d}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;
--ink:#efefef;--soft:#9c9c9c;--line:#303030;--axis:#474747;--bar:#338ced;
--good:#53c556;--bad:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--page);
color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 16px 60px}
h1{font-size:24px;margin:0}h2{font-size:19px;margin:0}
h3{font-size:14px;margin:0 0 6px;font-weight:600}
.soft{color:var(--soft);font-size:13px;margin:2px 0 0;overflow-wrap:anywhere}
section{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:18px;margin-top:18px}
.tiles{display:flex;flex-wrap:wrap;gap:8px 30px;margin:14px 0}
.tiles b{display:block;font-size:22px;font-weight:600}
.tiles span{color:var(--soft);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));
gap:22px;align-items:start}.grid>*{min-width:0}
svg{width:100%;height:auto;display:block}
svg text{fill:var(--soft);font-size:11px}svg .bar{fill:var(--bar)}
svg g.hit:hover .bar{opacity:.7}svg .axis{stroke:var(--axis)}
img{width:100%;height:auto;border-radius:6px;display:block;background:#000}
table{border-collapse:collapse;width:100%;font-size:13px}
td,th{text-align:left;padding:4px 8px 4px 0;border-top:1px solid var(--line);
vertical-align:top}th{color:var(--soft);font-weight:500}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}details{margin-top:8px;font-size:13px}
summary{cursor:pointer;color:var(--soft)}
.good{color:var(--good)}.bad{color:var(--bad)}ul{margin:6px 0;padding-left:20px}
@media print{section{break-inside:avoid}}
"""


def _esc(value: Any) -> str:
    """*value* as text safe inside HTML.

    Parameters
    ----------
    value : Any
        Anything; its string form is used.

    Returns
    -------
    str
    """
    return html.escape(str(value), quote=True)


def _num(value: float) -> str:
    """A measured number, three significant digits, thousands separated.

    Parameters
    ----------
    value : float
        The number.

    Returns
    -------
    str

    Examples
    --------
    >>> _num(0.012345), _num(1234.5), _num(12.3)
    ('0.0123', '1,234', '12.3')
    """
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def png(rgb: np.ndarray) -> bytes:
    """An 8-bit RGB picture as a PNG file.

    Parameters
    ----------
    rgb : np.ndarray
        `(height, width, 3)`, uint8.

    Returns
    -------
    bytes
    """
    height, width = rgb.shape[:2]

    def part(kind: bytes, data: bytes) -> bytes:
        """One PNG chunk.

        Parameters
        ----------
        kind : bytes
            Its four-letter type.
        data : bytes
            Its content.

        Returns
        -------
        bytes
        """
        crc = zlib.crc32(kind + data)
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)
        )

    rows = np.zeros((height, 1 + 3 * width), np.uint8)
    rows[:, 1:] = rgb.reshape(height, -1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + part(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + part(b"IEND", b"")
    )


def picture(
    store: Union[str, Path], name: str, channel: int = 0
) -> "np.ndarray | None":
    """The outlines of label image *name* over the image, in one plane.

    The plane holding the most labelled voxels among a few, at the finest
    pyramid level no larger than :data:`PICTURE_SIDE` (else the coarsest,
    thinned).

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    name : str
        The label image.
    channel : int, optional
        The image channel behind the outlines (default 0).

    Returns
    -------
    np.ndarray or None
        `(height, width, 3)`, uint8; None when the levels do not match.
    """
    from ._io import open_group_any
    from .plugins.ome_zarr import read_ngff_attr

    root = open_group_any(store)
    group = open_group_any(f"{store}/labels/{name}")
    image_ms = read_ngff_attr(root.attrs, "multiscales")[0]
    label_ms = read_ngff_attr(group.attrs, "multiscales")[0]
    image_axes = [a["name"] for a in image_ms["axes"]]
    images = [root[d["path"]] for d in image_ms["datasets"]]
    for ds in label_ms["datasets"]:
        labels = group[ds["path"]]
        if max(labels.shape[-2:]) <= PICTURE_SIDE:
            break
    # The image level of the same size: labels made at a coarser level have
    # their own pyramid, starting there.
    match = [a for a in images if a.shape[-2:] == labels.shape[-2:]]
    if not match:
        return None
    step = -(-max(labels.shape[-2:]) // PICTURE_SIDE)
    thin = (slice(None, None, step),) * 2
    planes: list[tuple[int, ...]] = [()]
    if labels.ndim == 3:
        n = labels.shape[0]
        planes = [(z,) for z in sorted({n * k // 6 for k in range(1, 6)})]
    found = [np.asarray(labels[p + thin]) for p in planes]
    k = int(np.argmax([np.count_nonzero(a) for a in found]))
    best, plane = found[k], planes[k]
    key: list[Any] = []
    for a, size in zip(image_axes[:-2], match[0].shape):
        key.append(
            min(channel, size - 1)
            if a == "c"
            else (plane[0] if a == "z" and plane else 0)
        )
    grey = np.asarray(match[0][tuple(key) + thin], dtype=np.float32)
    seen = grey[grey != 0]
    lo, hi = np.percentile(seen, [1, 99.7]) if seen.size else (0.0, 1.0)
    grey = np.clip((grey - lo) / max(float(hi - lo), 1e-6), 0, 1) ** 0.8
    rgb = np.repeat((grey * 235).astype(np.uint8)[..., None], 3, axis=2)
    edge = np.zeros(best.shape, bool)
    edge[:, 1:] |= best[:, 1:] != best[:, :-1]
    edge[1:] |= best[1:] != best[:-1]
    rgb[edge] = _OUTLINE
    return rgb


def bars(
    labels: Sequence[str],
    values: Sequence[int],
    ticks: Sequence[str],
    what: str,
) -> str:
    """A bar chart as SVG: one series, its values on hover.

    Parameters
    ----------
    labels : sequence of str
        What each bar is, for its hover text.
    values : sequence of int
        The counts.
    ticks : sequence of str
        Text under the axis, spread from its left end to its right (as many
        as bars: one under each).
    what : str
        What is counted, for screen readers.

    Returns
    -------
    str
    """
    width, height, base = 420, 150, 124
    top = max([*values, 1])
    slot = width / max(len(values), 1)
    gap = 2 if len(values) > 8 else min(14, slot * 0.3)
    out = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(what)}">'
    ]
    for i, (label, value) in enumerate(zip(labels, values)):
        tall = 0 if not value else max(2.0, (base - 20) * value / top)
        x, w = i * slot + gap / 2, slot - gap
        r = min(4.0, tall, w / 2)
        out.append(
            f'<g class="hit"><title>{_esc(label)}: {value:,}</title>'
            f'<rect x="{i * slot:.1f}" y="0" width="{slot:.1f}" '
            f'height="{base}" fill="transparent"/>'
        )
        if tall:
            y = base - tall
            out.append(
                f'<path class="bar" d="M{x:.1f} {base}V{y + r:.1f}'
                f"Q{x:.1f} {y:.1f} {x + r:.1f} {y:.1f}H{x + w - r:.1f}"
                f'Q{x + w:.1f} {y:.1f} {x + w:.1f} {y + r:.1f}V{base}Z"/>'
            )
        if len(values) <= 8:
            out.append(
                f'<text x="{x + w / 2:.1f}" y="{base - tall - 5:.1f}" '
                f'text-anchor="middle">{value:,}</text>'
            )
        out.append("</g>")
    out.append(
        f'<line class="axis" x1="0" x2="{width}" y1="{base}" y2="{base}"/>'
    )
    under_bars = len(ticks) == len(values) and len(values) <= 8
    for i, tick in enumerate(ticks):
        if under_bars:
            x, anchor = (i + 0.5) * slot, "middle"
        else:
            x = width * i / max(len(ticks) - 1, 1)
            anchor = ("start", "middle", "end")[
                0 if i == 0 else 2 if i == len(ticks) - 1 else 1
            ]
        out.append(
            f'<text x="{x:.1f}" y="{base + 17}" '
            f'text-anchor="{anchor}">{_esc(tick)}</text>'
        )
    return "".join(out) + "</svg>"


def histogram(values: np.ndarray, title: str, unit: str) -> str:
    """How a measure is spread over the objects, on a log scale.

    Parameters
    ----------
    values : np.ndarray
        The measure; what is not a positive number is left out.
    title : str
        The chart's title, e.g. `"Volume"`.
    unit : str
        The measure's unit.

    Returns
    -------
    str
        Title, chart and its percentiles as a table; empty without values.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return ""
    qs = [1, 10, 25, 50, 75, 90, 99]
    rows = "".join(
        f'<tr><td>{q}%</td><td class="n">{_num(float(x))}</td></tr>'
        for q, x in zip(qs, np.percentile(v, qs))
    )
    chart = ""
    lo, hi = float(v.min()), float(v.max())
    if hi > lo:
        edges = np.geomspace(lo, hi, BINS + 1)
        edges[0], edges[-1] = lo, hi
        counts, _ = np.histogram(v, edges)
        chart = bars(
            [
                f"{_num(a)} to {_num(b)} {unit}"
                for a, b in zip(edges[:-1], edges[1:])
            ],
            counts.tolist(),
            [_num(lo), _num(float(np.sqrt(lo * hi))), _num(hi)],
            f"{title}: {v.size:,} objects",
        )
    return (
        f"<div><h3>{_esc(title)} ({_esc(unit)}, log scale)</h3>{chart}"
        f"<details><summary>Percentiles</summary><table><tr><th>objects below"
        f'</th><th class="n">{_esc(unit)}</th></tr>{rows}</table></details></div>'
    )


def _tile(value: str, what: str) -> str:
    """One headline number.

    Parameters
    ----------
    value : str
        The number, formatted.
    what : str
        What it is.

    Returns
    -------
    str
    """
    return f"<div><b>{_esc(value)}</b><span>{_esc(what)}</span></div>"


def _seams(record: "dict | None") -> str:
    """Whether the tiling shows in the labels, from their record.

    Parameters
    ----------
    record : dict or None
        The label image's provenance record, with its `seams`.

    Returns
    -------
    str
        A table, one row per tiled axis; empty without a seam report.
    """
    rows = []
    for ax, row in ((record or {}).get("seams") or {}).items():
        seam, inside = row.get("seam_rate"), row.get("interior_rate")
        if seam is None:
            continue
        # The threshold seam_report itself warns at.
        shows = inside is not None and seam > 2 * inside and seam > 0.02
        verdict = (
            "nothing to compare with"
            if inside is None
            else '<span class="bad">&#9888; the tiling shows</span>'
            if shows
            else '<span class="good">&#10003; no visible seam</span>'
        )
        name = "zyx"[int(ax)] if str(ax) in "012" else str(ax)
        rows.append(
            f'<tr><td>{_esc(name)}</td><td class="n">{seam:.1%}</td>'
            f'<td class="n">{"" if inside is None else f"{inside:.1%}"}</td>'
            f"<td>{verdict}</td></tr>"
        )
    if not rows:
        return ""
    return (
        "<div><h3>Objects ending at a tile seam</h3><table><tr><th>axis</th>"
        '<th class="n">at seams</th><th class="n">inside tiles</th><th></th>'
        f"</tr>{''.join(rows)}</table></div>"
    )


def _relations(review: "Review", name: str) -> str:
    """What the objects of *name* hold and sit in.

    Parameters
    ----------
    review : Review
        The store's tables.
    name : str
        The label image.

    Returns
    -------
    str
        Charts: children per object, how many have a parent, positions.
    """
    eff = review.effective(name)
    out = []
    for child in review.children[name]:
        n = eff[f"n_{child}"].to_numpy()
        top = 4
        counts = [int(np.sum(n == k)) for k in range(top)]
        counts.append(int(np.sum(n >= top)))
        ticks = [str(k) for k in range(top)] + [f"{top}+"]
        out.append(
            f"<div><h3>{_esc(child)} per object</h3>"
            + bars(ticks, counts, ticks, f"{child} per object of {name}")
            + "</div>"
        )
    for parent in review.parents[name]:
        ids = eff[f"{parent}_id"].fillna(0).to_numpy()
        inside = int(np.count_nonzero(ids))
        share = f" ({inside / len(ids):.0%})" if len(ids) else ""
        out.append(
            f"<div><h3>In {_esc(parent)}</h3><p>{inside:,} of {len(ids):,} "
            f"objects{share} have one.</p></div>"
        )
    if "position" in eff:
        counts = eff["position"].value_counts()
        ticks = [str(k) for k in counts.index]
        out.append(
            "<div><h3>Position in the parent</h3>"
            + bars(ticks, [int(c) for c in counts], ticks, "positions")
            + "</div>"
        )
    return "".join(out)


def _label_section(
    store: str, name: str, attrs: dict, review: "Review | None", pictures: bool
) -> str:
    """The section of one label image.

    Parameters
    ----------
    store : str
        The OME-Zarr image.
    name : str
        The label image.
    attrs : dict
        Its attributes.
    review : Review or None
        The store's tables; None when there are none.
    pictures : bool
        Whether to draw its outlines over the image.

    Returns
    -------
    str
    """
    from ._provenance import PROVENANCE_KEY, summarize

    record = attrs.get(PROVENANCE_KEY)
    settings = (record or {}).get("settings") or {}
    parts: list[str] = []
    tiles: list[str] = []
    if review is not None and name in review.names:
        eff = review.effective(name)
        info = review.summary(name)
        tiles.append(_tile(f"{len(eff):,}", "objects"))
        for cols, title in (
            (("area_um3", "area_um2", "area_voxels"), "Volume"),
            (("length_um", "length_voxels"), "Length"),
        ):
            col = next((c for c in cols if c in eff), None)
            if col is None:
                continue
            unit = {"um3": "µm³", "um2": "µm²", "um": "µm"}.get(
                col.rsplit("_", 1)[-1], "voxels"
            )
            values = eff[col].to_numpy(dtype=float)
            if col == "area_um2":
                title = "Area"
            good = values[np.isfinite(values)]
            if good.size:
                tiles.append(
                    _tile(
                        f"{_num(float(np.median(good)))} {unit}",
                        f"median {title.lower()}",
                    )
                )
            parts.append(histogram(values, title, unit))
        if info["reviewed"]:
            tiles.append(_tile(f"{info['reviewed']:,}", "reviewed"))
        if info["flagged_open"]:
            tiles.append(
                _tile(f"{info['flagged_open']:,}", "flagged, not reviewed")
            )
        if info["error_rate"] is not None:
            lo, hi = info["error_ci"]
            tiles.append(
                _tile(
                    f"{info['error_rate']:.0%}",
                    f"wrong in {info['sample']} drawn at random "
                    f"({lo:.0%} to {hi:.0%})",
                )
            )
        parts.append(_relations(review, name))
    elif attrs.get("n_objects") is not None:
        tiles.append(_tile(f"{int(attrs['n_objects']):,}", "objects"))
        parts.append(
            '<p class="soft">No current object table (patchworks tables).</p>'
        )
    parts.append(_seams(record))
    shot = ""
    if pictures:
        try:
            channel = settings.get("channel")
            rgb = picture(
                store, name, channel if isinstance(channel, int) else 0
            )
            if rgb is not None:
                data = base64.b64encode(png(rgb)).decode()
                shot = (
                    f'<div><img alt="Outlines of {_esc(name)} over the image" '
                    f'src="data:image/png;base64,{data}">'
                    '<p class="soft">Outlines over the image, one plane</p></div>'
                )
        except Exception as exc:  # noqa: BLE001 - a report without a picture
            logger.warning("no picture of %s: %s", name, exc)
    made = summarize(record)
    return (
        f"<section><h2>{_esc(name)}</h2>"
        + (f'<p class="soft">{_esc(made)}</p>' if made else "")
        + f'<div class="tiles">{"".join(tiles)}</div>'
        + f'<div class="grid">{shot}{"".join(parts)}</div></section>'
    )


def run_report(
    store: Union[str, Path],
    out: Union[str, Path, None] = None,
    *,
    pictures: bool = True,
) -> Path:
    """Write the results of *store* on one HTML page.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image, with its label images.
    out : str or Path, optional
        The file to write; default `report.html` beside the store.
    pictures : bool, optional
        Draw each label image's outlines over the image (default True).

    Returns
    -------
    Path
        The file written.
    """
    from ._io import open_group_any
    from ._validate import validate
    from .plugins.napari import _inner_label_names
    from .plugins.ome_zarr import channel_names, read_ngff_attr, read_pixel_size

    store = str(store).rstrip("/")
    out = Path(out) if out else Path(store).parent / "report.html"
    root = open_group_any(store)
    ms = read_ngff_attr(root.attrs, "multiscales")[0]
    shape = root[ms["datasets"][0]["path"]].shape
    axes = "".join(a["name"] for a in ms["axes"])
    size = read_pixel_size(store)
    facts = [
        " × ".join(f"{n:,}" for n in shape) + f" ({axes})",
        "voxel "
        + " × ".join(f"{size.get(a, 1.0):.4g}" for a in axes if a in "zyx")
        + " µm (zyx)"
        if size
        else "no voxel size: sizes are in voxels",
    ]
    channels = channel_names(store)
    if channels:
        facts.append("channels: " + ", ".join(channels))
    review = None
    try:
        from ._review import Review

        review = Review(store)
    except Exception as exc:  # noqa: BLE001 - no tables, or no pandas
        logger.warning("the report has no object tables: %s", exc)
    sections = []
    for name in _inner_label_names(store):
        attrs = dict(open_group_any(f"{store}/labels/{name}").attrs)
        sections.append(_label_section(store, name, attrs, review, pictures))
    try:
        findings, _, checked = validate(store)
        items = "".join(
            f'<li class="{"bad" if f.error else ""}">{_esc(f)}</li>'
            for f in findings
        )
        check = (
            f"<ul>{items}</ul>"
            if findings
            else '<p class="good">&#10003; Valid'
            + (
                " OME-Zarr.</p>"
                if checked
                else " as patchworks writes it (the spec was not checked: "
                "patchworks[validate]).</p>"
            )
        )
    except Exception as exc:  # noqa: BLE001 - reported, the rest stands
        check = f'<p class="bad">Could not be checked: {_esc(exc)}</p>'
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_esc(Path(store).parent.name or store)}: patchworks</title>"
        f"<style>{_CSS}</style></head><body><main>"
        f"<h1>{_esc(Path(store).parent.name or Path(store).name)}</h1>"
        f'<p class="soft">{_esc(store)}<br>{_esc(" · ".join(facts))}<br>'
        f"written {now}</p>"
        + "".join(sections)
        + f"<section><h2>The store</h2>{check}</section></main></body></html>"
    )
    # Its own name: two runs of one work_dir may end together.
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(out)
    return out
