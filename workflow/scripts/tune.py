"""Compare settings side by side on one real tile, before a run.

    pixi run tune my_run.yaml --set threshold=0.03,0.05,0.08
    pixi run tune my_run.yaml --set diameter=20,30 --set flow_threshold=0.4,0.8
    pixi run tune my_run.yaml --set threshold=0.03,0.05 --truth truth/

Every combination segments the tile with the most signal, as the run would;
`tune.html` shows them beside each other with their object counts and times.
With `--truth`, a folder of crops corrected by hand (`patchworks crops`),
each is scored against them too and the best comes first. Run it where the
segmentation runs: on a GPU for Cellpose. The image must be converted.
"""

from __future__ import annotations

import argparse
import base64
import copy
import html
import itertools
import json
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pw import (  # noqa: E402
    DEFAULTS,
    PREPARED_KEYS,
    measured_fn,
    open_image,
    plan_run,
    resolve_overlap,
    validate_config,
)
from check import load  # noqa: E402
from run_multi import _config_bases, _resolve  # noqa: E402

#: Combinations tried at most: each loads the model and segments a tile.
MAX_TRIES = 64


def parse_set(text: str) -> tuple[str, list]:
    """A `--set` flag: a setting and the values to try.

    Parameters
    ----------
    text : str
        `name=value,value`; a list value in brackets, `overlap=[4,8,8],30`.

    Returns
    -------
    tuple
        `(name, values)`, the values as YAML reads them.

    Raises
    ------
    ValueError
        Without a name or a value.

    Examples
    --------
    >>> parse_set("threshold=0.03,0.05")
    ('threshold', [0.03, 0.05])
    >>> parse_set("overlap=[4,8,8],30")
    ('overlap', [[4, 8, 8], 30])
    """
    name, _, values = text.partition("=")
    found = yaml.safe_load(f"[{values}]") if values.strip() else []
    if not name.strip() or not found:
        raise ValueError(f"--set needs name=value,value; got {text!r}")
    return name.strip(), found


def setting_path(cfg: dict, name: str) -> list[str]:
    """Where a setting is in the config.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    name : str
        A dotted path (`custom.kwargs.threshold`), or its last part: a
        setting of the config, else one of the method's own.

    Returns
    -------
    list of str
        The keys leading to it.

    Raises
    ------
    ValueError
        For a setting that changes nothing on a tile (`min_volume` acts in
        the merge).

    Examples
    --------
    >>> setting_path({"method": "custom"}, "threshold")
    ['custom', 'kwargs', 'threshold']
    """
    keys = name.split(".")
    known = {*DEFAULTS, *PREPARED_KEYS, "input", "work_dir"}
    if len(keys) == 1 and name not in known:
        method = cfg.get("method", "cellpose")
        keys = (
            ["cellpose", name]
            if method == "cellpose"
            else ["custom", "kwargs", name]
        )
    if keys[0] not in PREPARED_KEYS:
        raise ValueError(
            f"{name} does not change how a tile is segmented (it acts later, "
            "or on the whole run), so there is nothing to compare"
        )
    return keys


def combinations(cfg: dict, sets: list[tuple[str, list]]) -> list[tuple]:
    """Every combination of the values to try.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    sets : list of tuple
        `(name, values)` as :func:`parse_set` returns them.

    Returns
    -------
    list of tuple
        `(settings, config)`: the values tried, by name, and the config with
        them.
    """
    out = []
    names = [n for n, _ in sets]
    paths = [setting_path(cfg, n) for n in names]
    for values in itertools.product(*(v for _, v in sets)):
        new = copy.deepcopy(cfg)
        for keys, value in zip(paths, values):
            at = new
            for key in keys[:-1]:
                if not isinstance(at.get(key), dict):
                    at[key] = {}
                at = at[key]
            at[keys[-1]] = value
        out.append((dict(zip(names, values)), new))
    if len(out) > MAX_TRIES:
        raise ValueError(
            f"{len(out)} combinations: at most {MAX_TRIES}, try fewer values"
        )
    return out


def score_settings(cfg: dict, truth: dict) -> dict:
    """Segment the corrected crops with *cfg*, and score the result.

    Each crop is segmented with what surrounds it: the overlap on each side,
    and in z as many planes as a tile has.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    truth : dict
        From `patchworks._truth.read_crops`.

    Returns
    -------
    dict
        As `patchworks.score_labels`'s, over all the crops.
    """
    import numpy as np
    from patchworks import normalize_overlap, score_labels
    from patchworks._truth import add_scores

    from _pw import resolve_tile_shape

    work = cfg["work_dir"]
    image = open_image(work, cfg["channel"], cfg["level"])
    stacked = open_image(
        work,
        cfg["channel"],
        cfg["level"],
        cfg.get("nuclei_channel"),
        cfg.get("seed_labels"),
    )
    lead = (slice(None),) if stacked.ndim > image.ndim else ()
    tile = resolve_tile_shape(cfg, image, work)
    overlap = normalize_overlap(
        resolve_overlap(cfg, len(tile), tile)[0], len(tile), tile_shape=tile
    )
    fn = measured_fn(cfg, str(Path(work) / "image.zarr"))
    scores = []
    for crop in truth["crops"]:
        box = crop["box"]
        if len(box) != image.ndim or any(
            s.stop > n for s, n in zip(box, image.shape)
        ):
            raise ValueError(
                f"{crop['name']} is outside this image {image.shape}: the "
                "crops are of another one, or of another pyramid level"
            )
        read = []
        for ax, (s, n, h, t) in enumerate(zip(box, image.shape, overlap, tile)):
            more = h
            if len(box) == 3 and ax == 0:
                more += max(0, t - (s.stop - s.start) + 1) // 2
            read.append(slice(max(0, s.start - more), min(n, s.stop + more)))
        labels = np.asarray(fn(np.asarray(stacked[lead + tuple(read)])))
        inner = tuple(
            slice(s.start - r.start, s.stop - r.start)
            for s, r in zip(box, read)
        )
        scores.append(score_labels(crop["truth"], labels[inner]))
    return add_scores(scores)


def tune(cfg: dict, sets: list[tuple[str, list]], truth=None) -> list[dict]:
    """Try every combination on the fullest tile.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    sets : list of tuple
        `(name, values)` as :func:`parse_set` returns them.
    truth : str or Path, optional
        A folder of corrected crops to score against.

    Returns
    -------
    list of dict
        `settings`, and `objects`, `seconds`, `picture` (PNG bytes) and
        `score` (None without *truth*), or the `error` it ended with. With
        *truth*, the best first.
    """
    crops = None
    if truth is not None:
        from patchworks._truth import read_crops

        crops = read_crops(truth)
        if not crops["crops"]:
            raise ValueError(f"{truth} holds no crop with its masks")
    tries = []
    combos = combinations(cfg, sets)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (settings, new) in enumerate(combos, 1):
            shown = ", ".join(f"{k}={v}" for k, v in settings.items())
            print(f"[tune] {i}/{len(combos)}: {shown}", file=sys.stderr)
            row: dict = {"settings": settings, "score": None}
            try:
                validate_config(new)
                png = Path(tmp) / f"{i}.png"
                plan = plan_run(new, sample=1, preview=str(png), remember=False)
                row.update(
                    objects=plan["preview_objects"],
                    seconds=plan["seconds_per_tile"],
                    tile=plan["preview_tile"],
                    picture=png.read_bytes(),
                )
                if crops is not None:
                    row["score"] = score_settings(new, crops)
            except Exception as exc:  # noqa: BLE001 - the others go on
                row["error"] = f"{type(exc).__name__}: {exc}"
            tries.append(row)
    if crops is not None:
        # The same objects found: the better outlines first.
        tries.sort(
            key=lambda t: (
                (t["score"]["f1"], t["score"]["mean_iou"] or 0.0)
                if t["score"]
                else (-1.0, 0.0)
            ),
            reverse=True,
        )
    return tries


def write_page(tries: list[dict], label: str, out: Path) -> None:
    """The tries on one page: a table, then their pictures.

    Parameters
    ----------
    tries : list of dict
        From :func:`tune`.
    label : str
        The segmentation's name.
    out : Path
        The HTML file.
    """
    from patchworks._report import _CSS
    from patchworks._truth import ERRORS

    esc = html.escape
    scored = any(t["score"] for t in tries)
    names = list(tries[0]["settings"])
    cols = [*names, "objects", "s per tile"]
    if scored:
        cols += ["F1", "IoU", "matched", *ERRORS, "invented"]
    rows, cards = [], []
    for t in tries:
        title = ", ".join(f"{k} = {v}" for k, v in t["settings"].items())
        cells = [str(v) for v in t["settings"].values()]
        if "error" in t:
            cells += ["failed", *[""] * (len(cols) - len(names) - 1)]
            body = f'<p class="bad">{esc(t["error"])}</p>'
        else:
            cells += [f"{t['objects']:,}", f"{t['seconds']:.1f}"]
            s = t["score"]
            if s:
                cells += [
                    f"{s['f1']:.2f}",
                    "" if s["mean_iou"] is None else f"{s['mean_iou']:.2f}",
                    f"{s['matched']} of {s['objects']}",
                    *(str(s[e]) for e in ERRORS),
                    str(s["invented"]),
                ]
            data = base64.b64encode(t["picture"]).decode()
            body = (
                f'<img alt="Tile with {t["objects"]} objects outlined" '
                f'src="data:image/png;base64,{data}">'
            )
        rows.append(
            "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in cells) + "</tr>"
        )
        cards.append(f"<section><h3>{esc(title)}</h3>{body}</section>")
    head = "".join(f"<th>{esc(c)}</th>" for c in cols)
    tile = next((t["tile"] for t in tries if "tile" in t), None)
    note = (
        f"Tile {tile}, the one with the most signal: the image, and the "
        "objects outlined."
        if tile is not None
        else ""
    )
    if scored:
        note += " Scored on the corrected crops, the best first."
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(label)}: settings compared</title><style>{_CSS}"
        "main{max-width:1500px}.tries{display:grid;gap:0 18px;"
        "grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr))}"
        "</style>"
        f"</head><body><main><h1>{esc(label)}</h1>"
        f'<p class="soft">{esc(note)}</p><section class="scroll"><table>'
        f"<tr>{head}</tr>{''.join(rows)}</table></section>"
        f'<div class="tries">{"".join(cards)}</div></main></body></html>',
        encoding="utf-8",
    )


def main() -> int:
    """Compare settings from the command line (see `--help`).

    Returns
    -------
    int
        1 when no combination could be segmented.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="a run config, or a multi config")
    parser.add_argument(
        "--set",
        dest="sets",
        action="append",
        required=True,
        metavar="NAME=V1,V2",
        help="a setting and its values; again for another setting (every "
        "combination is tried)",
    )
    parser.add_argument(
        "--only", metavar="LABEL", help="which one of a multi config"
    )
    parser.add_argument(
        "--truth", metavar="FOLDER", help="corrected crops to score against"
    )
    parser.add_argument(
        "--out",
        metavar="FILE",
        help="default: <work_dir>/<label_name>/tune.html",
    )
    args = parser.parse_args()
    path = _resolve(
        args.config, *_config_bases(Path(__file__).resolve().parent.parent)
    )
    if not path.is_file():
        sys.exit(f"[tune] ERROR: {args.config} not found")
    cfgs = {c["label_name"]: c for c in load(path)[1]}
    if args.only:
        cfgs = {k: v for k, v in cfgs.items() if k == args.only}
    if len(cfgs) != 1:
        sys.exit(
            "[tune] ERROR: name one segmentation with --only"
            + (f": {', '.join(cfgs)}" if cfgs else f" ({args.only} is not one)")
        )
    label, cfg = next(iter(cfgs.items()))
    try:
        tries = tune(cfg, [parse_set(s) for s in args.sets], args.truth)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"[tune] ERROR: {exc}")
    out = Path(args.out or Path(cfg["work_dir"]) / label / "tune.html")
    write_page(tries, label, out)
    for t in tries:
        print(
            json.dumps({k: v for k, v in t.items() if k != "picture"}),
            flush=True,
        )
    print(f"[tune] {out}")
    return 1 if all("error" in t for t in tries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
