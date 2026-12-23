"""Compare settings, or methods, side by side on one real tile, before a run.

    pixi run tune my_run.yaml --set threshold=0.03,0.05,0.08
    pixi run tune my_run.yaml --set diameter=20,30 --set flow_threshold=0.4,0.8
    pixi run tune my_run.yaml --set threshold=0.03,0.05 --truth truth/
    pixi run tune cellpose.yaml dog.yaml --truth truth/

Methods in different environments go on one page with `--add`:

    pixi run -e cellpose4 tune cellpose.yaml --truth truth/ --add nuclei.html
    pixi run -e stardist tune stardist.yaml --truth truth/ --add nuclei.html

Every combination segments the tile with the most signal, as the run would;
`tune.html` shows them beside each other with their object counts and times.
With `--truth`, a folder of crops corrected by hand (`patchworks crops`),
each is scored against them too and the best comes first. Methods are
compared on the same place, even where their tiles differ. Run it where the
segmentation runs: on a GPU for Cellpose. The image must be converted.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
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
    environment_problems,
    measured_fn,
    open_image,
    plan_run,
    resolve_overlap,
    resolve_tile_shape,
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


def method_name(cfg: dict) -> str:
    """What a config segments with, for the page.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    str
        The method, and its model if it has one.

    Examples
    --------
    >>> method_name({"method": "cellpose", "cellpose": {"model": "cpsam"}})
    'cellpose cpsam'
    >>> method_name({"method": "custom", "custom": {"module": "my.own"}})
    'own'
    """
    method = cfg.get("method", "cellpose")
    if method == "custom":
        spec = cfg.get("custom") or {}
        method = str(spec.get("module", "custom")).rpartition(".")[2]
        model = (spec.get("kwargs") or {}).get("model")
    else:
        model = (cfg.get(method) or {}).get("model")
    return f"{method} {Path(str(model)).name}" if model else method


def jobs_for(
    named: dict[str, dict], sets: list[tuple[str, list]]
) -> list[dict]:
    """Every combination to try, of every segmentation.

    Parameters
    ----------
    named : dict of str to dict
        The segmentations' configs, defaults applied, by the name to show.
    sets : list of tuple
        `(name, values)` as :func:`parse_set` returns them. A name such as
        `nuclei:diameter` is for the segmentation `nuclei` alone.

    Returns
    -------
    list of dict
        `label`, `method`, `settings` and `cfg` for each.

    Raises
    ------
    ValueError
        When a name is for a segmentation not among them, or there are too
        many combinations.
    """
    labels = list(named)
    out = []
    split = []
    for name, values in sets:
        label, _, setting = name.rpartition(":")
        if label and label not in labels:
            raise ValueError(
                f"--set {name}: no segmentation {label!r} here "
                f"({', '.join(labels)})"
            )
        split.append((label, setting, values))
    for label, cfg in named.items():
        mine = [(n, v) for to, n, v in split if to in ("", label)]
        out += [
            {
                "label": label,
                "method": method_name(new),
                "settings": settings,
                "cfg": new,
            }
            for settings, new in combinations(cfg, mine)
        ]
    if len(out) > MAX_TRIES:
        raise ValueError(
            f"{len(out)} combinations: at most {MAX_TRIES}, try fewer values"
        )
    return out


def common_place(cfgs: list[dict]) -> list[int]:
    """The tile every segmentation can take: the smallest on each axis.

    Parameters
    ----------
    cfgs : list of dict
        The segmentations' configs, defaults applied.

    Returns
    -------
    list of int
        Its shape.

    Raises
    ------
    ValueError
        When they are not of the same image and pyramid level.
    """
    tiles, images = [], []
    for cfg in cfgs:
        image = open_image(cfg["work_dir"], cfg["channel"], cfg["level"])
        images.append([int(n) for n in image.shape])
        tiles.append(resolve_tile_shape(cfg, image, cfg["work_dir"]))
    if any(shape != images[0] for shape in images):
        raise ValueError(
            "these segment images of different sizes, so there is no common "
            f"place to compare them on: {images}"
        )
    return [int(min(axis)) for axis in zip(*tiles)]


def tune(
    jobs: list[dict],
    crops: dict | None = None,
    box=None,
    plane: int | None = None,
) -> list[dict]:
    """Try every combination on one tile.

    Parameters
    ----------
    jobs : list of dict
        From :func:`jobs_for`.
    crops : dict, optional
        Corrected crops to score against, from `patchworks._truth.read_crops`.
    plane : int, optional
        The plane of a 3-D tile to draw. Default: where the first try finds
        the most objects, for every try on the same place.
    box : list of list of int, optional
        `[start, stop]` per axis, the place to segment. Default: the first
        try's tile with the most signal, for every try (each its own when
        `tile_shape` is what is compared).

    Returns
    -------
    list of dict
        `label`, `method`, `settings`, and `objects`, `seconds`, `box` and
        `plane` (where), `picture` (a PNG, base64) and `score` (None without
        *crops*), or the `error` it ended with.
    """
    tile = None
    if box is None and len({j["label"] for j in jobs}) > 1:
        firsts = {j["label"]: j["cfg"] for j in reversed(jobs)}
        tile = common_place(list(firsts.values()))
    shared = not any("tile_shape" in j["settings"] for j in jobs)
    tries = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, job in enumerate(jobs, 1):
            shown = ", ".join(f"{k}={v}" for k, v in job["settings"].items())
            print(
                f"[tune] {i}/{len(jobs)}: {job['label']} ({job['method']}) "
                f"{shown}",
                file=sys.stderr,
            )
            new = job["cfg"]
            row: dict = {k: job[k] for k in ("label", "method", "settings")}
            row["score"] = None
            try:
                missing = environment_problems(new)
                if missing:
                    raise RuntimeError(
                        " ".join(missing) + " Compare it from there with --add."
                    )
                validate_config(new)
                png = Path(tmp) / f"{i}.png"
                plan = plan_run(
                    {**new, "tile_shape": tile} if tile and not box else new,
                    sample=1,
                    preview=str(png),
                    remember=False,
                    region=box,
                    plane=plane,
                )
                if shared:
                    box, plane = plan["preview_box"], plan["preview_plane"]
                row.update(
                    objects=plan["preview_objects"],
                    seconds=plan["seconds_per_tile"],
                    box=plan["preview_box"],
                    plane=plan["preview_plane"],
                    picture=base64.b64encode(png.read_bytes()).decode(),
                )
                if crops is not None:
                    row["score"] = score_settings(new, crops)
            except Exception as exc:  # noqa: BLE001 - the others go on
                row["error"] = f"{type(exc).__name__}: {exc}"
            tries.append(row)
    return tries


def best_first(tries: list[dict]) -> list[dict]:
    """The tries in order of their score.

    Parameters
    ----------
    tries : list of dict
        From :func:`tune`.

    Returns
    -------
    list of dict
        The most objects found first, then the better outlines; those
        without a score last. Unchanged when none has one.
    """
    return sorted(
        tries,
        key=lambda t: (
            (t["score"]["f1"], t["score"]["mean_iou"] or 0.0)
            if t["score"]
            else (-1.0, 0.0)
        ),
        reverse=True,
    )


def truth_id(crops: dict | None) -> str | None:
    """A fingerprint of the corrected crops, to add only comparable scores.

    Parameters
    ----------
    crops : dict or None
        From `patchworks._truth.read_crops`.

    Returns
    -------
    str or None
        It changes when a mask is corrected further; None without crops.
    """
    if crops is None:
        return None
    import numpy as np

    digest = hashlib.sha256()
    for crop in crops["crops"]:
        digest.update(str(crop["box"]).encode())
        digest.update(np.ascontiguousarray(crop["truth"], "<i8").tobytes())
    return digest.hexdigest()


def earlier(page: Path, image: list[int], truth: str | None) -> dict:
    """What an earlier call compared, to add to.

    Parameters
    ----------
    page : Path
        The HTML page; its tries are in the `.json` beside it.
    image : list of int
        The shape of the image compared on now.
    truth : str or None
        :func:`truth_id` of the crops given now.

    Returns
    -------
    dict
        `box`, `plane` and `tries`; None and empty for a new page.

    Raises
    ------
    ValueError
        When the page is of another image, or scored on other crops.
    """
    data = page.with_suffix(".json")
    if not data.is_file():
        return {"box": None, "plane": None, "tries": []}
    old = json.loads(data.read_text(encoding="utf-8"))
    if old["image"] != image:
        raise ValueError(
            f"{page} compares on an image of {old['image']}, not {image}"
        )
    if old["truth"] != truth:
        raise ValueError(
            f"{page} was not scored on these crops (none then or now, or "
            "corrected since): give the same --truth, or another page"
        )
    return old


def write_page(tries: list[dict], label: str, out: Path) -> None:
    """The tries on one page: a table, then their pictures.

    Parameters
    ----------
    tries : list of dict
        From :func:`tune`.
    label : str
        The page's title: the segmentation's name, or several.
    out : Path
        The HTML file.
    """
    from patchworks._report import _CSS
    from patchworks._truth import ERRORS

    esc = html.escape
    scored = any(t["score"] for t in tries)
    names = list(dict.fromkeys(n for t in tries for n in t["settings"]))
    several = len({(t["label"], t["method"]) for t in tries}) > 1
    lead = ["segmentation", "method"] if several else []
    cols = [*lead, *names, "objects", "s per tile"]
    if scored:
        cols += ["F1", "IoU", "matched", *ERRORS, "invented"]
    rows, cards = [], []
    for t in tries:
        title = ", ".join(f"{k} = {v}" for k, v in t["settings"].items())
        cells = [
            "default"
            if t["settings"].get(n, "") is None
            else str(t["settings"].get(n, ""))
            for n in names
        ]
        if several:
            cells = [t["label"], t["method"], *cells]
            title = f"{t['label']}: {t['method']}" + (
                f", {title}" if title else ""
            )
        title = title or t["method"]
        if "error" in t:
            cells += ["failed", *[""] * (len(cols) - len(cells) - 1)]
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
            body = (
                f'<img alt="Tile with {t["objects"]} objects outlined" '
                f'src="data:image/png;base64,{t["picture"]}">'
            )
        rows.append(
            "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in cells) + "</tr>"
        )
        cards.append(f"<section><h3>{esc(title)}</h3>{body}</section>")
    head = "".join(f"<th>{esc(c)}</th>" for c in cols)
    shown = next((t for t in tries if "box" in t), {})
    box, plane = shown.get("box"), shown.get("plane")
    note = ""
    if box is not None:
        place = ", ".join(
            f"{a} {lo}-{hi}" for a, (lo, hi) in zip("zyx"[-len(box) :], box)
        )
        note = (
            f"The tile with the most signal ({place}): the image, and the "
            "objects outlined"
            + ("" if plane is None else f" in plane z {box[0][0] + plane}")
            + ". The first of each method also loads its model."
        )
    if scored:
        note += " Scored on the corrected crops, the best first."
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(label)}: compared</title><style>{_CSS}"
        "main{max-width:1500px}.tries{display:grid;gap:0 18px;"
        "grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr))}"
        "</style>"
        f"</head><body><main><h1>{esc(label)}</h1>"
        f'<p class="soft">{esc(note)}</p><section class="scroll"><table>'
        f"<tr>{head}</tr>{''.join(rows)}</table></section>"
        f'<div class="tries">{"".join(cards)}</div></main></body></html>',
        encoding="utf-8",
    )


def _configs(
    paths: list[str], only: list[str] | None, files: bool = False
) -> dict[str, dict]:
    """The segmentations named on the command line.

    Parameters
    ----------
    paths : list of str
        Run configs, or multi configs.
    only : list of str or None
        The segmentations to keep; a multi config of several needs it, as
        its segmentations are usually of different things.
    files : bool, optional
        Always put the config's file in the name; default only where two
        segmentations are called the same (two ways to make `nuclei`).

    Returns
    -------
    dict of str to dict
        Their configs, defaults applied, by the name to show.

    Raises
    ------
    ValueError
        When a file or a segmentation is missing, or a multi config does not
        say which.
    """
    bases = _config_bases(Path(__file__).resolve().parent.parent)
    out: list[tuple[str, dict]] = []
    for name in paths:
        path = _resolve(name, *bases)
        if not path.is_file():
            raise ValueError(f"{name} not found")
        found = load(path)[1]
        if only:
            found = [c for c in found if c["label_name"] in only]
        elif len(found) > 1:
            raise ValueError(
                f"{name}: name the segmentations to compare with --only: "
                + ", ".join(c["label_name"] for c in found)
            )
        out += [(path.stem, c) for c in found]
    labels = [c["label_name"] for _, c in out]
    missing = [name for name in only or [] if name not in labels]
    if missing or not out:
        raise ValueError(f"no segmentation named {', '.join(missing)}")
    named: dict[str, dict] = {}
    for stem, cfg in out:
        label = cfg["label_name"]
        if files or labels.count(label) > 1:
            label = f"{label} ({stem})"
        if label in named:
            raise ValueError(f"{label} is given twice")
        named[label] = cfg
    return named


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
    parser.add_argument(
        "config",
        nargs="+",
        help="a run config, or a multi config; several to compare methods",
    )
    parser.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="NAME=V1,V2",
        help="a setting and its values; again for another setting (every "
        "combination is tried). LABEL:NAME=V1,V2 for one segmentation only",
    )
    parser.add_argument(
        "--only",
        metavar="LABEL",
        action="append",
        help="which one of a multi config; again for several",
    )
    parser.add_argument(
        "--truth", metavar="FOLDER", help="corrected crops to score against"
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--out",
        metavar="FILE",
        help="default: <work_dir>/<label_name>/tune.html, or "
        "<work_dir>/methods.html for several segmentations",
    )
    where.add_argument(
        "--add",
        metavar="FILE",
        help="add to the page of an earlier call, on the same tile (created "
        "if it is not there): for methods in different environments",
    )
    args = parser.parse_args()
    try:
        named = _configs(args.config, args.only, files=bool(args.add))
        if len(named) == 1 and not args.sets and not args.add:
            raise ValueError(
                "nothing to compare: give values with --set, several "
                "configs, or a page with --add"
            )
        jobs = jobs_for(named, [parse_set(s) for s in args.sets])
        crops = None
        if args.truth:
            from patchworks._truth import read_crops

            crops = read_crops(args.truth)
            if not crops["crops"]:
                raise ValueError(f"{args.truth} holds no crop with its masks")
        first = next(iter(named.values()))
        name = (
            "methods.html"
            if len(named) > 1
            else f"{first['label_name']}/tune.html"
        )
        out = Path(args.add or args.out or Path(first["work_dir"]) / name)
        image = [
            int(n)
            for n in open_image(
                first["work_dir"], first["channel"], first["level"]
            ).shape
        ]
        truth = truth_id(crops)
        old = (
            earlier(out, image, truth)
            if args.add
            else {"box": None, "plane": None, "tries": []}
        )
        tries = tune(jobs, crops, old["box"], old["plane"])
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"[tune] ERROR: {exc}")

    def key(t: dict) -> str:
        """What makes a try the same as one of an earlier call.

        Parameters
        ----------
        t : dict
            A try.

        Returns
        -------
        str
        """
        return json.dumps([t["label"], t["method"], t["settings"]], default=str)

    again = {key(t) for t in tries}
    tries = [*(t for t in old["tries"] if key(t) not in again), *tries]
    if crops is not None:
        tries = best_first(tries)
    labels = dict.fromkeys(t["label"] for t in tries)
    write_page(tries, ", ".join(labels), out)
    shown = next((t for t in tries if "box" in t), {})
    box, plane = shown.get("box"), shown.get("plane")
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "image": image,
                "truth": truth,
                "box": box,
                "plane": plane,
                "tries": tries,
            },
            default=str,
        ),
        encoding="utf-8",
    )
    for t in tries:
        print(
            json.dumps(
                {k: v for k, v in t.items() if k != "picture"}, default=str
            ),
            flush=True,
        )
    print(f"[tune] {out}")
    return 1 if all("error" in t for t in tries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
