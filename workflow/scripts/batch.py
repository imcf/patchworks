"""Segment many images with the same settings, one after another.

    pixi run batch my_batch.yaml --profile profile/slurm
    pixi run batch my_batch.yaml --status

The batch file names the settings (a run config or a multi config, whose
`input` and `work_dir` are replaced for each image) and the images:

    config: my_multi.yaml
    output: /data/results        # a folder per image: its work_dir
    images:
    - /data/day3/*.czi
    - input: /data/day18/*.czi
      group: day 18              # the condition, for the comparison
    - input: /data/movie.nd2
      timepoints: all            # or a list: [0, 1, 2]

An image that fails does not stop the others. The same command again goes on
where it stopped: finished images are skipped, new ones added. At the end,
`compare.html` puts the images side by side, and the objects of each time
series are followed (`tracks_<labels>.csv`). See docs/guide/batch.md.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_multi import (  # noqa: E402
    DRIVER_FILE,
    _config_bases,
    _load_yaml,
    _resolve,
    claim_driver,
)
from status import run_status  # noqa: E402

#: In each image's folder: how its run is doing, and what it printed.
STATE_FILE = "batch.json"
LOG_FILE = "batch.log"
#: What a batch file may hold.
KEYS = {"config", "output", "images", "at_once", "track"}
IMAGE_KEYS = {"input", "name", "group", "timepoints"}
#: Endings dropped from a file name to name its folder.
_ENDINGS = (".ome.tiff", ".ome.tif", ".ome.zarr")


class _Terminated(KeyboardInterrupt):
    """A `kill` of this process alone; Ctrl-C reaches the runs by itself."""


def image_name(source: str) -> str:
    """The folder name of an image.

    Parameters
    ----------
    source : str
        Its path; for a glob over planes, the folder holding them.

    Returns
    -------
    str
        The file name without its ending, what is not a letter, digit,
        `-`, `_` or `.` replaced by `-`.

    Examples
    --------
    >>> image_name("/data/ZT18 left.ome.tif"), image_name("/data/m4/*.tif")
    ('ZT18-left', 'm4')
    """
    path = Path(source)
    if glob.has_magic(path.name):
        path = path.parent
        name = path.name
    else:
        end = next(
            (e for e in _ENDINGS if path.name.lower().endswith(e)), path.suffix
        )
        name = path.name[: len(path.name) - len(end)] or path.name
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in name)


def timepoint_count(source: str, pattern: str | None, folder: Path) -> int:
    """How many timepoints an image has, asked of the file only once.

    Parameters
    ----------
    source : str
        The image.
    pattern : str or None
        The config's `sequence_pattern`.
    folder : Path
        The series' folder in the output, where the answer is kept.

    Returns
    -------
    int
    """
    kept = folder / "timepoints.json"
    try:
        found = json.loads(kept.read_text())
        if found["input"] == source:
            return int(found["timepoints"])
    except (OSError, ValueError, KeyError):
        pass
    from patchworks.plugins.ome_zarr import count_timepoints

    n = count_timepoints(source, pattern)
    folder.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps({"input": source, "timepoints": n}))
    return n


def list_images(batch: dict, base: Path, cfg: dict) -> list[dict]:
    """Every image to segment, a time series as one entry per timepoint.

    Parameters
    ----------
    batch : dict
        The batch file's content.
    base : Path
        Its folder, which relative paths start from.
    cfg : dict
        The settings of the first segmentation, for `sequence_pattern`: the
        images are then folders of planes.

    Returns
    -------
    list of dict
        `name`, `image` (the series' name for a timepoint), `input`,
        `group`, `timepoint` (None but in a series) and `work_dir`.

    Raises
    ------
    ValueError
        For an entry that finds nothing, a setting that does not exist, or
        two images of one name.
    """
    output = Path(batch["output"])
    pattern = cfg.get("sequence_pattern")
    planes = Path(str(cfg.get("input") or "")).name
    planes = planes if glob.has_magic(planes) else "*.tif"
    out: list[dict] = []
    names: dict[str, str] = {}
    for entry in batch["images"]:
        entry = {"input": entry} if isinstance(entry, str) else dict(entry)
        unknown = set(entry) - IMAGE_KEYS
        if unknown or not entry.get("input"):
            raise ValueError(
                f"an image has an `input` and maybe {sorted(IMAGE_KEYS)}; "
                f"got {entry}"
            )
        source = str(base / Path(str(entry["input"])).expanduser())
        found = sorted(glob.glob(source, recursive=True))
        if not found:
            raise ValueError(f"no image matches {source}")
        if pattern:
            if all(Path(f).is_dir() for f in found):
                found = [str(Path(f) / planes) for f in found]
            else:
                found = [source]
        for path in found:
            folder = Path(path).parent
            if glob.has_magic(Path(path).name):
                folder = folder.parent
            name = image_name(path)
            if entry.get("name"):
                name = image_name(
                    str(entry["name"]).format(name=name, folder=folder.name)
                    + ".x"
                )
            if name in names:
                raise ValueError(
                    f"{names[name]} and {path} would both be named {name!r}: "
                    "give the entry a `name`, e.g. name: '{folder}_{name}'"
                )
            names[name] = path
            image = {
                "name": name,
                "image": name,
                "input": path,
                "group": str(entry.get("group") or ""),
                "timepoint": None,
                "work_dir": str(output / name),
            }
            times = entry.get("timepoints")
            if times is None:
                out.append(image)
                continue
            if times == "all":
                times = range(timepoint_count(path, pattern, output / name))
            for t in times:
                part = f"t{int(t):04d}"
                out.append(
                    {
                        **image,
                        "name": f"{name}/{part}",
                        "timepoint": int(t),
                        "work_dir": str(output / name / part),
                    }
                )
    return out


def load_batch(path: Path) -> tuple[dict, dict, list[dict]]:
    """A batch file, with the settings it names.

    Parameters
    ----------
    path : Path
        The batch file.

    Returns
    -------
    tuple
        `(batch, multi, configs)`: the batch with its paths absolute, the
        multi config (for a single run config, one that lists only it), and
        each segmentation's settings, the shared ones included.

    Raises
    ------
    ValueError
        When something is missing or unknown.
    """
    base = path.resolve().parent
    batch = _load_yaml(path) or {}
    unknown = set(batch) - KEYS
    if unknown:
        raise ValueError(
            f"{path.name}: unknown {sorted(unknown)}; a batch file has "
            f"{sorted(KEYS)}"
        )
    for key in ("config", "output", "images"):
        if not batch.get(key):
            raise ValueError(f"{path.name}: `{key}` is missing")
    if not isinstance(batch["images"], list):
        raise ValueError(f"{path.name}: `images` must be a list")
    batch["output"] = str(base / Path(str(batch["output"])).expanduser())
    workflow_dir = Path(__file__).resolve().parent.parent
    config = _resolve(str(batch["config"]), base, workflow_dir)
    if not config.is_file():
        raise ValueError(f"{path.name}: config {config} not found")
    batch["config"] = str(config)
    cfg = _load_yaml(config)
    if "segmentations" not in cfg:
        return batch, {"relations": [], "bundle": False}, [cfg]
    inner = (config.parent, workflow_dir)
    common = cfg.pop("common", None)
    shared = _load_yaml(_resolve(common, *inner)) if common else {}
    cfgs = [
        {**shared, **_load_yaml(_resolve(p, *inner))}
        for p in cfg.pop("segmentations")
    ]
    return batch, cfg, cfgs


def image_files(image: dict, multi: dict, cfgs: list[dict]) -> dict[str, dict]:
    """The configs of one image's run.

    Parameters
    ----------
    image : dict
        One of :func:`list_images`'.
    multi : dict
        The multi config, from :func:`load_batch`.
    cfgs : list of dict
        The segmentations' settings.

    Returns
    -------
    dict
        Each file's content by its path, `multi.yaml` last.
    """
    folder = Path(image["work_dir"]) / "config"
    files, paths = {}, []
    for i, cfg in enumerate(cfgs):
        new = {**cfg, "input": image["input"], "work_dir": image["work_dir"]}
        if image["timepoint"] is not None:
            new["timepoint"] = image["timepoint"]
        paths.append(str(folder / f"{i}_{image_name(_label(cfg) + '.x')}.yaml"))
        files[paths[-1]] = new
    run = copy.deepcopy(multi)
    bundle = run.get("bundle")
    if image["timepoint"] is not None:
        run["bundle"] = False  # not a zip per timepoint
    elif isinstance(bundle, dict):
        bundle.pop("output", None)  # one file for all the images
    files[str(folder / "multi.yaml")] = {"segmentations": paths, **run}
    return files


def _label(cfg: dict) -> str:
    """A segmentation's label image name.

    Parameters
    ----------
    cfg : dict
        Its settings.

    Returns
    -------
    str
    """
    return str(cfg.get("label_name") or "labels")


def write_files(files: dict[str, dict]) -> bool:
    """Write the configs that are not already there as they should be.

    Parameters
    ----------
    files : dict
        From :func:`image_files`.

    Returns
    -------
    bool
        Whether any changed.
    """
    changed = False
    for name, content in files.items():
        path = Path(name)
        try:
            if _load_yaml(path) == content:
                continue
        except (OSError, yaml.YAMLError):
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# Written by batch.py for this image: edit the batch's config.\n"
            + yaml.safe_dump(content, sort_keys=False)
        )
        changed = True
    return changed


def _state(work: Path) -> dict:
    """What the batch recorded of one image.

    Parameters
    ----------
    work : Path
        Its work_dir.

    Returns
    -------
    dict
        Empty before its first run.
    """
    try:
        return json.loads((work / STATE_FILE).read_text())
    except (OSError, ValueError):
        return {}


def _set_state(work: Path, **fields) -> None:
    """Record how one image is doing.

    Parameters
    ----------
    work : Path
        Its work_dir.
    **fields
        `state` (running, ok, failed) and times.
    """
    tmp = work / f"{STATE_FILE}.tmp"
    tmp.write_text(json.dumps(fields))
    tmp.replace(work / STATE_FILE)


def _last_error(log: Path) -> str:
    """The line of a run's output that says why it failed.

    Parameters
    ----------
    log : Path
        Its output.

    Returns
    -------
    str
        The last line with an error in it, else the last one.
    """
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = [x for x in lines if "ERROR" in x or "Error:" in x]
    return ([*lines[-1:], *errors] or [""])[-1][:300]


def image_status(
    image: dict, multi: dict, cfgs: list[dict], active: bool
) -> dict:
    """Where one image stands.

    Parameters
    ----------
    image : dict
        One of :func:`list_images`'.
    multi : dict
        The multi config.
    cfgs : list of dict
        The segmentations' settings.
    active : bool
        Whether a batch is running: an image left as running by one that
        died is then told apart.

    Returns
    -------
    dict
        *image* with its `state` (`waiting`, `running`, `stopped`, `failed`
        or `done`), `stage`, `objects` by label image, and `error`.
    """
    work = Path(image["work_dir"])
    here = [{**c, "work_dir": str(work), "label_name": _label(c)} for c in cfgs]
    status = run_status(here, multi)
    segs = status["segmentations"]
    recorded = _state(work).get("state")
    state = {"ok": "done", "failed": "failed"}.get(recorded, "waiting")
    if recorded == "running":
        state = "running" if active else "stopped"
    if state == "done" and not all(s["merged"] for s in segs):
        state = "waiting"  # its labels were deleted, to be made again
    done, total = (
        sum(s[k] or 0 for s in segs) for k in ("tiles_done", "tiles")
    )
    stages = [s["stage"] for s in segs]
    stage = next(
        (
            x
            for x in ("segmenting", "merging", "converted", "not started")
            if x in stages
        ),
        "done",
    )
    if stage == "not started" and state == "running":
        stage = "converting"
    if stage == "segmenting" and total:
        stage += f" {done}/{total} tiles"
    error = ""
    if state == "failed":
        found = [f for s in segs for f in s["failures"]] + status["failures"]
        error = (
            f"{found[0]['step']}: {found[0]['error']}"
            if found
            else _last_error(work / LOG_FILE)
        )
    return {
        **image,
        "state": state,
        "stage": stage,
        "objects": {s["label_name"]: s["objects"] for s in segs},
        "error": error,
    }


def batch_status(
    batch: dict, multi: dict, cfgs: list[dict], images: list[dict]
) -> dict:
    """Where every image stands.

    Parameters
    ----------
    batch : dict
        From :func:`load_batch`.
    multi : dict
        The multi config.
    cfgs : list of dict
        The segmentations' settings.
    images : list of dict
        From :func:`list_images`.

    Returns
    -------
    dict
        `output`, `images` (see :func:`image_status`) and `compare`, the
        comparison page once written.
    """
    output = Path(batch["output"])
    active = (output / DRIVER_FILE).exists()
    page = output / "compare.html"
    return {
        "output": str(output),
        "images": [image_status(i, multi, cfgs, active) for i in images],
        "compare": str(page) if page.exists() else None,
    }


def format_batch(status: dict) -> str:
    """The status as text, a line per image.

    Parameters
    ----------
    status : dict
        From :func:`batch_status`.

    Returns
    -------
    str
    """
    images = status["images"]
    wide = max((len(i["name"]) for i in images), default=0)
    counts: dict[str, int] = {}
    lines = []
    for i in images:
        counts[i["state"]] = counts.get(i["state"], 0) + 1
        text = i["error"]
        if not text and i["state"] == "done":
            text = ", ".join(
                f"{n:,} {label}"
                for label, n in i["objects"].items()
                if n is not None
            )
        elif not text:
            text = i["stage"]
        lines.append(f"  {i['name']:<{wide}}  {i['state']:<8} {text}".rstrip())
    total = ", ".join(f"{n} {state}" for state, n in counts.items())
    lines.insert(0, f"{status['output']}: {len(images)} images, {total}")
    if status["compare"]:
        lines.append(f"  comparison: {status['compare']}")
    return "\n".join(lines)


def run_images(
    images: list[dict],
    multi: dict,
    cfgs: list[dict],
    *,
    at_once: int = 1,
    flags: list[str] | None = None,
) -> list[str]:
    """Run every image, a few at once, going on after a failure.

    Parameters
    ----------
    images : list of dict
        The ones to run.
    multi : dict
        The multi config.
    cfgs : list of dict
        The segmentations' settings.
    at_once : int, optional
        How many run at the same time (default 1).
    flags : list of str, optional
        Passed to `run_multi.py`.

    Returns
    -------
    list of str
        The names of the images that failed.
    """
    script = Path(__file__).with_name("run_multi.py")
    waiting, running, failed = list(images), {}, []
    n = 0
    try:
        while waiting or running:
            while waiting and len(running) < at_once:
                image = waiting.pop(0)
                n += 1
                work = Path(image["work_dir"])
                files = image_files(image, multi, cfgs)
                write_files(files)
                started = time.time()
                _set_state(work, state="running", started=started)
                log = open(work / LOG_FILE, "wb")
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(script),
                        "--config",
                        list(files)[-1],
                        *(flags or []),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
                running[image["name"]] = (image, proc, log, started)
                print(
                    f"[batch] {n}/{len(images)} {image['name']}: started "
                    f"({work / LOG_FILE})",
                    flush=True,
                )
            for name, (image, proc, log, started) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                del running[name]
                work = Path(image["work_dir"])
                _set_state(
                    work,
                    state="ok" if code == 0 else "failed",
                    started=started,
                    ended=time.time(),
                    exit=code,
                )
                took = f"{(time.time() - started) / 60:.1f} min"
                if code:
                    failed.append(name)
                    why = _last_error(work / LOG_FILE)
                    print(
                        f"[batch] {name}: FAILED after {took}: {why}",
                        flush=True,
                    )
                else:
                    print(f"[batch] {name}: done in {took}", flush=True)
            if running:
                time.sleep(0.5)
    except KeyboardInterrupt as exc:
        # Each cancels its own jobs before it ends. Not told twice: a second
        # Ctrl-C would cut that short.
        for _, proc, _, _ in running.values():
            if isinstance(exc, _Terminated) and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for _, proc, log, _ in running.values():
            proc.wait()
            log.close()
        raise
    return failed


def finish(batch: dict, cfgs: list[dict], images: list[dict]) -> None:
    """Compare the finished images, and follow each series' objects.

    Parameters
    ----------
    batch : dict
        From :func:`load_batch`.
    cfgs : list of dict
        The segmentations' settings.
    images : list of dict
        The finished images.
    """
    if not images:
        return
    runs = [{**i, "store": f"{i['work_dir']}/image.zarr"} for i in images]
    series: dict[str, list[dict]] = {}
    for run in runs:
        if run["timepoint"] is not None:
            series.setdefault(run["image"], []).append(run)
    how = batch.get("track")
    if how is not False:
        from patchworks import track

        for name, frames in series.items():
            frames.sort(key=lambda r: r["timepoint"])
            for label in map(_label, cfgs):
                out = Path(batch["output"]) / name / f"tracks_{label}.csv"
                try:
                    tracks = track(
                        [f["store"] for f in frames], label, **(how or {})
                    )
                except Exception as exc:  # noqa: BLE001 - the rest stands
                    print(f"[batch] {name}: {label} not followed: {exc}")
                    continue
                # Their own numbers, when only some timepoints were asked.
                times = [f["timepoint"] for f in frames]
                tracks["timepoint"] = [times[t] for t in tracks["timepoint"]]
                tracks.to_csv(out, index=False)
                print(
                    f"[batch] {name}: {tracks['track_id'].nunique():,} "
                    f"tracks of {label}: {out}",
                    flush=True,
                )
    from patchworks import compare_runs

    page, _ = compare_runs(runs, batch["output"])
    print(f"[batch] comparison: {page}", flush=True)


def main() -> int:
    """Run a batch from the command line (see `--help`).

    Returns
    -------
    int
        1 when an image failed.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("batch", help="the batch file")
    parser.add_argument(
        "--profile", help="Snakemake profile, e.g. profile/slurm"
    )
    parser.add_argument(
        "--cores", type=int, default=8, help="without --profile (default 8)"
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="list the images, and show what the first one would run",
    )
    parser.add_argument(
        "--only", metavar="NAME", help="these images only; * matches any"
    )
    parser.add_argument(
        "--again",
        action="store_true",
        help="go through finished images too, e.g. for their workbooks after "
        "a review (what is up to date is not redone)",
    )
    parser.add_argument(
        "--status", action="store_true", help="where each image stands"
    )
    parser.add_argument("--json", action="store_true", help="--status as JSON")
    args = parser.parse_args()
    path = _resolve(
        args.batch, *_config_bases(Path(__file__).resolve().parent.parent)
    )
    if not path.is_file():
        sys.exit(f"[batch] ERROR: {args.batch} not found")
    try:
        batch, multi, cfgs = load_batch(path)
        images = list_images(batch, path.resolve().parent, cfgs[0])
        at_once = int(batch.get("at_once") or 1)
        if at_once < 1:
            raise ValueError("at_once must be at least 1")
    except (ValueError, KeyError) as exc:
        sys.exit(f"[batch] ERROR: {exc}")
    chosen = [i for i in images if fnmatch.fnmatch(i["name"], args.only or "*")]
    if not chosen:
        sys.exit(f"[batch] ERROR: no image is named {args.only}")
    if args.status:
        status = batch_status(batch, multi, cfgs, chosen)
        print(json.dumps(status) if args.json else format_batch(status))
        return 0

    todo = []
    for image in chosen:
        files = image_files(image, multi, cfgs)
        same = all(
            Path(p).is_file() and _load_yaml(Path(p)) == c
            for p, c in files.items()
        )
        done = image_status(image, multi, cfgs, False)["state"] == "done"
        if args.again or not (same and done):
            todo.append(image)
    print(
        f"[batch] {len(chosen)} images, {len(chosen) - len(todo)} already "
        f"finished, {at_once} at once",
        flush=True,
    )
    if args.dry_run:
        for image in todo:
            print(f"[batch] {image['name']}: {image['input']}")
        if not todo:
            return 0
        files = image_files(todo[0], multi, cfgs)
        write_files(files)
        print(f"[batch] {todo[0]['name']} would run:", flush=True)
        return subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_multi.py")),
                "--config",
                list(files)[-1],
                "-n",
            ]
        ).returncode

    Path(batch["output"]).mkdir(parents=True, exist_ok=True)
    claim_driver(batch["output"], path)
    flags = (
        ["--profile", args.profile]
        if args.profile
        else ["--cores", str(max(1, args.cores // at_once))]
    )

    def _stop(signum, frame):
        """Stop the runs on a `kill` as on Ctrl-C.

        Parameters
        ----------
        signum : int
            The signal.
        frame : FrameType
            Where it interrupted.
        """
        raise _Terminated

    signal.signal(signal.SIGTERM, _stop)
    # Started in the background (`&`) SIGINT is ignored, by the runs too:
    # they could then not be stopped.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        failed = run_images(todo, multi, cfgs, at_once=at_once, flags=flags)
    except KeyboardInterrupt:
        print("[batch] stopped; the same command goes on from here")
        return 130
    status = batch_status(batch, multi, cfgs, images)
    finish(batch, cfgs, [i for i in status["images"] if i["state"] == "done"])
    status = batch_status(batch, multi, cfgs, chosen)
    print(format_batch(status), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
