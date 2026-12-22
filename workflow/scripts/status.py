"""How far a run has got: converted, tiles segmented, merged, related.

    pixi run status config/config.yaml        # one segmentation
    pixi run status my_multi.yaml             # several (a multi config)
    pixi run status my_multi.yaml --json      # for the web launcher

Reads only the markers the workflow leaves in work_dir (no Snakemake, no
image data), so it answers at once, while a run is going and after it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_multi import (  # noqa: E402
    RUN_STATE,
    SNAKEMAKE_OUT,
    _config_bases,
    _load_yaml,
    _resolve,
)


def _configs(path: Path) -> tuple[list[dict], dict | None]:
    """The segmentation configs of *path*, and the multi config if it is one.

    Parameters
    ----------
    path : Path
        A run config, or a multi config.

    Returns
    -------
    tuple
        `(configs, multi)`; *multi* is None for a run config.
    """
    cfg = _load_yaml(path)
    if "segmentations" not in cfg:
        return [cfg], None
    inner = (path.parent, Path(__file__).resolve().parent.parent)
    common = cfg.get("common")
    common_cfg = _load_yaml(_resolve(common, *inner)) if common else {}
    return [
        {**common_cfg, **_load_yaml(_resolve(p, *inner))}
        for p in cfg["segmentations"]
    ], cfg


def _attrs(path: Path) -> dict:
    """Attributes of a zarr group or array (v3 zarr.json, or v2 .zattrs).

    Parameters
    ----------
    path : Path
        The group or array directory.

    Returns
    -------
    dict
        Empty when neither file can be read.
    """
    for name, inner in (("zarr.json", "attributes"), (".zattrs", None)):
        try:
            data = json.loads((path / name).read_text())
        except (OSError, ValueError):
            continue
        return data.get(inner, {}) if inner else data
    return {}


def converted(store: Path) -> bool:
    """Whether the conversion into *store* finished.

    Not just its root `zarr.json` (or `.zgroup`): that is written when
    the conversion starts; the `multiscales` metadata only at its end.

    Parameters
    ----------
    store : Path
        The run's `image.zarr`.

    Returns
    -------
    bool
    """
    attrs = _attrs(store)
    return bool(
        attrs.get("multiscales") or (attrs.get("ome") or {}).get("multiscales")
    )


# What a failed step's log says, and what to do about it. First match wins.
HINTS = (
    (
        r"CUDA out of memory|OutOfMemoryError|cudaErrorMemoryAllocation",
        "the GPU ran out of memory: smaller tiles (a tile_shape, or a lower "
        "gpu_memory_gb)",
    ),
    (
        r"oom[_-]kill|OUT_OF_MEMORY|MemoryError|\bKilled\b",
        "the job ran out of memory: more memory for this step (mem_mb in "
        "the profile, Cluster resources in the launcher)",
    ),
    (
        r"DUE TO TIME LIMIT|TIMEOUT",
        "the job hit its time limit: a longer runtime for this step, or "
        "fewer tiles_per_job",
    ),
    (
        r"No module named|ModuleNotFoundError|which this environment does "
        r"not have",
        "a package is missing: run from the pixi environment that has it "
        "(the launcher's Environment)",
    ),
    (
        r"HTTPError|URLError|urlopen|Name or service not known|Temporary "
        r"failure in name resolution|Connection (refused|reset)",
        "a download failed, likely on an offline node: pixi run fetch "
        "<config> on the login node first",
    ),
    (
        r"No space left on device|Disk quota exceeded",
        "the disk is full: free space in work_dir, or ask for more quota",
    ),
    (
        r"cannot be locked|LockException",
        "a killed run left its lock: unlock (--unlock, or Unlock in the "
        "launcher), then start again",
    ),
)
# What only a step that failed writes: a traceback, an exception line
# ("ValueError: ..."), a tool's "error:", or SLURM ending the job. Not any
# "error" -- PyTorch warns on every Cellpose run that "Memory errors (e.g.
# SEGFAULT) will occur ...", which marked every running job failed.
_ERROR = re.compile(
    r"Traceback \(most recent call last\)|^\S*(Error|Exception)\b:?"
    r"|\b\w+(Error|Exception): |^error:|\bKilled\b|CANCELLED"
    r"|oom[_-]kill|OUT_OF_MEMORY|DUE TO TIME LIMIT",
    re.M,
)


def _without_warnings(text: str) -> str:
    """*text* without Python warnings.

    The warning line and the source line Python prints under it.

    Parameters
    ----------
    text : str
        A log's text.

    Returns
    -------
    str
    """
    out, skip = [], False
    for line in text.splitlines():
        if re.search(r"\b\w*Warning: ", line):
            skip = True
            continue
        if skip and line.startswith((" ", "\t")):
            continue
        skip = False
        out.append(line)
    return "\n".join(out)


def explain(text: str) -> tuple[str, str | None]:
    """The line of a log that says what went wrong, and a fix if known.

    Parameters
    ----------
    text : str
        The log's text.

    Returns
    -------
    tuple
        `(line, hint)`: the line matching a known error (`HINTS`), else
        the last error-looking line, else the last line; *hint* None when
        the error is not a known one.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for pattern, hint in HINTS:
        for line in reversed(lines):
            if re.search(pattern, line):
                return line[:300], hint
    errors = [
        line for line in lines if re.search(r"Error|Exception|error:", line)
    ]
    return (errors or lines or [""])[-1][:300], None


def _since() -> float:
    """Logs last written before this (seconds since the epoch) are not
    this run's: an earlier run's failures, whose steps have not run again
    yet. Set by the launcher for the run it shows; 0 counts every log."""
    import os

    try:
        return float(os.environ.get("PATCHWORKS_STATUS_SINCE") or 0)
    except ValueError:
        return 0.0


def _failure(step: str, log: Path) -> dict | None:
    """A failure record for *log*, if it says something went wrong.

    Parameters
    ----------
    step : str
        The step the log belongs to, e.g. `"merge"`.
    log : Path
        The log file; one older than this run is ignored.

    Returns
    -------
    dict or None
        `{"step", "log", "error", "hint"}`.
    """
    try:
        if log.stat().st_mtime < _since():
            return None
        text = log.read_text(errors="replace")[-200_000:]
    except OSError:
        return None
    text = _without_warnings(text)
    if not _ERROR.search(text):
        return None
    error, hint = explain(text)
    return {"step": step, "log": str(log), "error": error, "hint": hint}


def _slurm_logs(dirs: list[Path]) -> list[Path]:
    """The SLURM executor's job logs (`.snakemake/slurm_logs`) there.

    Parameters
    ----------
    dirs : list of Path
        The folders Snakemake ran in.

    Returns
    -------
    list of Path
        Oldest first.
    """
    logs = []
    for d in dirs:
        root = d / ".snakemake" / "slurm_logs"
        if root.is_dir():
            logs += sorted(root.rglob("*.log"), key=lambda p: p.stat().st_mtime)
    return logs


def _killed(log: Path) -> bool:
    """A SLURM log of a job SLURM itself ended (time, memory).

    Parameters
    ----------
    log : Path
        The SLURM job log.

    Returns
    -------
    bool
    """
    try:
        text = log.read_text(errors="replace")[-20_000:]
    except OSError:
        return False
    return bool(
        re.search(
            r"DUE TO TIME LIMIT|oom[_-]kill|OUT_OF_MEMORY|CANCELLED", text
        )
    )


def failures(cfg: dict, workflow_dir: Path | None = None) -> list[dict]:
    """The steps of one segmentation that failed and are not done since.

    From each step's own log (a traceback), and the SLURM executor's job
    logs (a job SLURM ended: time limit, out of memory), with what to do.

    Parameters
    ----------
    cfg : dict
        One segmentation's config (`work_dir`, `label_name`...).
    workflow_dir : Path, optional
        Where a single run's Snakemake ran, for its SLURM logs (a multi
        run's Snakemake runs in the segmentation's own folder).

    Returns
    -------
    list of dict
        As :func:`_failure` makes them.
    """
    work = Path(cfg["work_dir"])
    label = cfg.get("label_name", "labels")
    run = work / label
    found = []
    steps = [("prepare", run / "logs" / "prepare.log", run / "tiles.json")]
    seg_logs = run / "logs" / "segment"
    if seg_logs.is_dir():
        for log in sorted(seg_logs.glob("*.log")):
            steps.append(
                (
                    f"segment job {log.stem}",
                    log,
                    run / "seg" / f"{log.stem}.done",
                )
            )
    steps.append(("merge", run / "logs" / "merge.log", run / "labels.done"))
    for step, log, done in steps:
        if log.exists() and not done.exists():
            failure = _failure(step, log)
            if failure:
                found.append(failure)
    # The state directories a run's Snakemake works in: the workflow folder
    # (pixi run slurm), or run_multi's per segmentation.
    dirs = [run / ".snakemake"]
    if workflow_dir is not None:
        dirs.append(workflow_dir)
    for log in _slurm_logs(dirs):
        # slurm_logs/rule_<rule>/<wildcards>/<job id>.log
        rule = next(
            (
                p.removeprefix("rule_")
                for p in log.parts
                if p.startswith("rule_")
            ),
            "",
        )
        batch = re.search(r"batch[_=]?(\d+)", str(log))
        if rule == "segment" and batch:
            if (run / "seg" / f"{batch.group(1)}.done").exists():
                continue
            step = f"segment job {batch.group(1)}"
        elif rule == "merge" and (run / "labels.done").exists():
            continue
        elif rule == "prepare" and (run / "tiles.json").exists():
            continue
        elif rule not in ("segment", "merge", "prepare"):
            continue
        else:
            step = rule
        if _killed(log) and not any(f["step"] == step for f in found):
            failure = _failure(f"{step} (SLURM)", log)
            if failure:
                found.append(failure)
    return found


def shared_failures(cfg: dict) -> list[dict]:
    """The conversion steps that failed, shared by every segmentation of a
    work_dir.

    Parameters
    ----------
    cfg : dict
        One segmentation's config (`work_dir`, `label_name`...).

    Returns
    -------
    list of dict
    """
    work = Path(cfg["work_dir"])
    level = int(cfg.get("level", 0))
    store = work / "image.zarr"
    found = []
    for step, log, done in (
        ("convert", work / "logs" / "convert.log", None),
        (
            "occupancy",
            work / "logs" / "occupancy.log",
            [work / "image.occupancy.zarr" / str(level) / "zarr.json"],
        ),
    ):
        finished = (
            converted(store) if done is None else any(d.exists() for d in done)
        )
        if log.exists() and not finished:
            failure = _failure(step, log)
            if failure:
                found.append(failure)
    return found


def _tiles_done(manifest: dict, seg: Path) -> tuple[int, int]:
    """Tiles in all, and segmented so far.

    Every tile of a finished batch, and of a running one those in its
    checkpoint (segment_tile.py writes it after each tile, whatever the
    method).

    Parameters
    ----------
    manifest : dict
        The segmentation's `tiles.json`.
    seg : Path
        The folder of its batches' `.done` markers.

    Returns
    -------
    tuple of int
        `(total, done)`.
    """
    batches = manifest.get("batches") or []
    total = sum(len(b) for b in batches)
    done = 0
    for i, indices in enumerate(batches):
        if (seg / f"{i}.done").exists():
            done += len(indices)
            continue
        checkpoint = (
            Path(manifest.get("target_path", ""))
            / f".patchworks_segment_{i}.json"
        )
        try:
            saved = json.loads(checkpoint.read_text())
        except (OSError, ValueError):
            continue
        if saved.get("indices") == list(indices):
            done += len(saved.get("counts") or {})
    return total, done


def _last_lines(path: Path, n: int = 5) -> list[str]:
    """The last *n* non-blank lines of *path*, read from its end only.

    Parameters
    ----------
    path : Path
        A text file.
    n : int, optional
        How many lines (default 5).

    Returns
    -------
    list of str
        Empty when it cannot be read.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16_384))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    return [line for line in text.splitlines() if line.strip()][-n:]


_SIGNALS = {9: "SIGKILL", 15: "SIGTERM", 2: "SIGINT", 1: "SIGHUP", 6: "SIGABRT"}


def snakemake_state(run: Path) -> dict | None:
    """How a multi run's Snakemake for *run* is doing, as run_multi recorded
    it.

    Parameters
    ----------
    run : Path
        The segmentation's folder in work_dir.

    Returns
    -------
    dict or None
        `state` (running, ok, failed), `exit`, its last output lines,
        and for a killed one `error` and `hint`. None when there is no
        record, or it is from before this run.
    """
    try:
        state = json.loads((run / RUN_STATE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or state.get("updated", 0) < _since():
        return None
    state["last"] = _last_lines(run / SNAKEMAKE_OUT)
    code = state.get("exit")
    if state.get("state") == "failed" and isinstance(code, int) and code < 0:
        # Killed: its own output ends wherever it was, with no error.
        # Named here, not by the signal module: Windows lacks most of them.
        name = _SIGNALS.get(-code, f"signal {-code}")
        state["error"] = f"killed by {name}"
        state["hint"] = (
            "most likely the controller job ran out of memory (a multi run's "
            "Snakemakes all share it): give the controller more memory, then "
            "Relaunch"
            if name == "SIGKILL"
            else None
        )
    elif state.get("state") == "failed":
        tail = "\n".join(_last_lines(run / SNAKEMAKE_OUT, 40))
        state["error"], state["hint"] = explain(tail)
    return state


def segmentation_status(cfg: dict) -> dict:
    """Where one segmentation stands, from its markers in work_dir.

    Parameters
    ----------
    cfg : dict
        One segmentation's config (`work_dir`, `label_name`...).

    Returns
    -------
    dict
        `label_name`, `converted`, `batches`, `batches_done`,
        `tiles`, `tiles_done`, `merged`, `objects`, `seams`,
        `snakemake` and its `stage`.
    """
    work = Path(cfg["work_dir"])
    label = cfg.get("label_name", "labels")
    run = work / label
    store = work / "image.zarr"
    out: dict = {
        "label_name": label,
        "converted": converted(store),
        "batches": None,
        "batches_done": 0,
        "tiles": None,
        "tiles_done": 0,
        "merged": (run / "labels.done").exists(),
        "objects": None,
        "seams": None,
        "snakemake": snakemake_state(run),
    }
    manifest = None
    try:
        manifest = json.loads((run / "tiles.json").read_text())
        out["batches"] = len(manifest["batches"])
    except (OSError, ValueError, KeyError):
        manifest = None
    seg = run / "seg"
    if seg.is_dir():
        out["batches_done"] = sum(1 for _ in seg.glob("*.done"))
    if manifest is not None:
        out["tiles"], out["tiles_done"] = _tiles_done(manifest, seg)
    if out["merged"]:
        # The group's count is the final one (after the size filter); the
        # merge's own record on level 0 only when that is all there is.
        group = _attrs(store / "labels" / label)
        out["objects"] = group.get(
            "n_objects", group.get("ome", {}).get("n_objects")
        )
        if out["objects"] is None:
            out["objects"] = _attrs(store / "labels" / label / "0").get(
                "patchworks_n_objects"
            )
        try:
            report = json.loads((run / "seams.json").read_text())
            # The report keys axes by index into the (z, y, x) labels.
            out["seams"] = {
                "zyx"[int(ax)] if str(ax) in "012" else str(ax): {
                    k: row.get(k) for k in ("seam_rate", "interior_rate")
                }
                for ax, row in report["axes"].items()
            }
        except (OSError, ValueError, KeyError):
            pass
    # Grown from another segmentation's labels: run_multi starts it only
    # once those are merged -- say so, rather than only "converted".
    seed = cfg.get("seed_labels")
    if seed and not out["merged"] and out["batches"] is None:
        attrs = _attrs(store / "labels" / str(seed))
        if not (
            attrs.get("multiscales")
            or (attrs.get("ome") or {}).get("multiscales")
        ):
            out["waits_for"] = str(seed)
    if out["merged"]:
        out["stage"] = "done"
    elif out["batches"] is not None and out["batches_done"] >= out["batches"]:
        out["stage"] = "merging"
    elif out["batches"] is not None:
        out["stage"] = "segmenting"
    elif out["converted"]:
        out["stage"] = "converted"
    else:
        out["stage"] = "not started"
    return out


def run_status(cfgs: list[dict], multi: dict | None) -> dict:
    """Every segmentation, and for a multi run its relations and bundle.

    Parameters
    ----------
    cfgs : list of dict
        The segmentation configs.
    multi : dict or None
        The multi config, or None for a single run.

    Returns
    -------
    dict
    """
    workflow_dir = Path(__file__).resolve().parent.parent
    status = {
        "work_dir": str(cfgs[0]["work_dir"]),
        "segmentations": [segmentation_status(c) for c in cfgs],
        "failures": shared_failures(cfgs[0]),
    }
    # The shared steps before the segmentations: convert, then occupancy.
    work, level = Path(cfgs[0]["work_dir"]), int(cfgs[0].get("level", 0))
    store = work / "image.zarr"
    status["converted"] = converted(store)
    status["occupancy"] = (
        work / "image.occupancy.zarr" / str(level) / "zarr.json"
    ).exists()
    for seg, cfg in zip(status["segmentations"], cfgs):
        # A single run's Snakemake works in the workflow folder.
        seg["failures"] = failures(cfg, workflow_dir if multi is None else None)
    if multi is None:
        return status
    work = Path(cfgs[0]["work_dir"])

    def merged_at(name):
        """When segmentation *name* was merged.

        Parameters
        ----------
        name : str
            The label image.

        Returns
        -------
        float or None
            Its `labels.done` marker's mtime; None when not merged.
        """
        marker = work / name / "labels.done"
        return marker.stat().st_mtime if marker.exists() else None

    relations = []
    for rel in multi.get("relations") or []:
        out = work / rel.get("output", f"{rel['a']}_to_{rel['b']}.xlsx")
        # A sheet too long for Excel is written as two csv files instead.
        csvs = [
            out.with_name(f"{out.stem}_{n}.csv") for n in (rel["a"], rel["b"])
        ]
        files = [out] if out.exists() else [p for p in csvs if p.exists()]
        # Current: written after both label images were last merged (the
        # rule relate.py itself skips by). Files of an earlier run are not.
        merged = [merged_at(rel["a"]), merged_at(rel["b"])]
        current = (
            bool(files)
            and None not in merged
            and min(p.stat().st_mtime for p in files) >= max(merged)
        )
        relations.append(
            {
                "a": rel["a"],
                "b": rel["b"],
                "files": [str(p) for p in files],
                "current": current,
            }
        )
    status["relations"] = relations
    report = work / "report.html"
    status["report"] = str(report) if report.exists() else None
    bundle = multi.get("bundle", {})
    if bundle is not False:
        fmt = (bundle or {}).get("format") or "zip"
        path = Path((bundle or {}).get("output") or f"{work}/image.zarr.{fmt}")
        status["bundle"] = str(path) if path.exists() else None
        status["bundle_path"] = str(path)
        # Current: packed after every label image and relation was written.
        newest = [merged_at(c.get("label_name", "labels")) for c in cfgs] + [
            Path(f).stat().st_mtime for r in relations for f in r["files"]
        ]
        status["bundle_current"] = (
            path.exists()
            and None not in newest
            and path.stat().st_mtime >= max(newest, default=0)
        )
    return status


def format_status(status: dict) -> str:
    """The status from :func:`run_status` as text for the terminal.

    Parameters
    ----------
    status : dict
        What :func:`run_status` returned.

    Returns
    -------
    str
    """
    lines = [f"work_dir: {status['work_dir']}"]
    for s in status["segmentations"]:
        if s["batches"] is not None:
            tiles = f"{s['batches_done']}/{s['batches']} batches"
            if s.get("tiles"):
                tiles += f" ({s['tiles_done']}/{s['tiles']} tiles)"
        else:
            tiles = "not prepared"
        line = f"  {s['label_name']:<24} {s['stage']:<12} {tiles}"
        if s["objects"] is not None:
            line += f", {s['objects']:,} objects"
        lines.append(line)
        sm = s.get("snakemake") or {}
        if sm.get("state") == "failed" and not s["merged"]:
            lines.append(
                f"    its Snakemake stopped (exit {sm.get('exit')}): "
                f"{sm.get('error') or ''}"
            )
        for ax, row in (s["seams"] or {}).items():
            inner = row["interior_rate"]
            lines.append(
                f"    seams {ax}: {100 * row['seam_rate']:.1f}% of objects end "
                "on a seam vs "
                f"{'n/a' if inner is None else f'{100 * inner:.1f}%'} inside"
            )
    for f in status.get("failures", []) + [
        dict(f, step=f"{s['label_name']}: {f['step']}")
        for s in status["segmentations"]
        for f in s.get("failures", [])
    ]:
        lines.append(f"  FAILED {f['step']}: {f['error']}")
        if f["hint"]:
            lines.append(f"    -> {f['hint']}")
        lines.append(f"    log: {f['log']}")
    for rel in status.get("relations", []):
        files = ", ".join(rel["files"]) or "not yet"
        if rel["files"] and not rel.get("current", True):
            files += " (from before the labels changed: to redo)"
        lines.append(f"  relation {rel['a']} -> {rel['b']}: {files}")
    if status.get("report"):
        lines.append(f"  report: {status['report']}")
    if "bundle" in status:
        bundle = status["bundle"] or "not yet"
        if status["bundle"] and not status.get("bundle_current", True):
            bundle += " (older than the results: to redo)"
        lines.append(f"  bundle: {bundle}")
    return "\n".join(lines)


def main() -> None:
    """Print a run's status (see `--help`)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="a run config, or a multi config")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args()
    workflow_dir = Path(__file__).resolve().parent.parent
    path = _resolve(args.config, *_config_bases(workflow_dir))
    if not path.is_file():
        sys.exit(f"[status] ERROR: {args.config} not found")
    status = run_status(*_configs(path))
    print(json.dumps(status) if args.json else format_status(status))


if __name__ == "__main__":
    main()
