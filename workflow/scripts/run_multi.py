"""Run several segmentation configs, then relate their labels by overlap.

Usage:
    python scripts/run_multi.py --config config/multi.yaml
    python scripts/run_multi.py --config config/multi.yaml --profile profile/slurm
    python scripts/run_multi.py --config config/multi.yaml -n   # dry-run only

See config/multi.yaml and docs/guide/snakemake.md "Running two segmentations"
for the config format.

The conversion runs once up front, then every segmentation config runs
**concurrently** as its own `snakemake --configfile ...` invocation. They
namespace their paths under work_dir/<label_name>/ and so touch disjoint
files; running them together keeps the GPU partition busy instead of idling
through each config's prepare and multi-hour merge in turn. Each gets its own
`--directory` because Snakemake's lock lives in the working directory, not in
the config. A config that fails does not abort its siblings.

Once all segmentations succeed, each configured relation pair is computed via
patchworks.label_relations and written as an Excel workbook in work_dir,
with two sheets: one row per a-object (unmatched ones included, with an
empty b-id and zeros) and one row per b-object (a-object count + total
overlap, including b-objects with zero matches). Under --profile, this runs
as a submitted SLURM job (see scripts/relate.py) rather than in-process here
-- same reasoning as the occupancy-map fix: it streams entire label volumes,
which is real work, not orchestration, and does not belong on the login node.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _src import use_clone_src  # noqa: E402

# Its Snakemakes inherit this: see scripts/_src.py.
use_clone_src()


def _load_yaml(path: Path) -> dict:
    """A YAML file's content.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    dict
    """
    return yaml.safe_load(path.read_text())


def _snakemake_cmd(
    configfile: Path,
    *,
    workflow_dir: Path,
    profile: str | None,
    cores: int,
    dry_run: bool,
    state_dir: Path | None = None,
    targets: list[str] | None = None,
    extra: list[str] | None = None,
    jobname_prefix: str | None = None,
    common: Path | None = None,
    extra_configfiles: list[Path] | None = None,
) -> list[str]:
    """Build one snakemake invocation.

    Every path is absolutised because `--directory` moves the working
    directory: each config needs its own `.snakemake` state directory, or
    concurrent runs would contend for the same `.snakemake/locks/`.

    Parameters
    ----------
    configfile : Path
        The segmentation's config.
    workflow_dir : Path
        The workflow folder (the Snakefile's).
    profile : str or None
        Snakemake's `--workflow-profile` (e.g. `profile/slurm`); None runs
        locally with *cores*.
    cores : int
        Cores for a local run.
    dry_run : bool
        Only print what would run (`-n -p`).
    state_dir : Path, optional
        Snakemake's `--directory`, holding this run's `.snakemake`.
    targets : list of str, optional
        What to make (default: the labels).
    extra : list of str, optional
        More Snakemake arguments, passed as they are.
    jobname_prefix : str, optional
        The SLURM job names' prefix, with a profile (see
        :func:`slurm_jobname_prefix`).
    common : Path, optional
        Passed as the first of two `--configfile` values. Snakemake merges
        them in order with the later winning, so the settings every config
        shares -- the input, the work_dir, everything `convert` reads --
        live in one file and the per-config file carries only what actually
        differs.
    extra_configfiles : list of Path, optional
        Appended after *configfile* and so win over both it and *common* --
        used to pin a driver-computed value (e.g. a resolved `tile_shape`)
        across every config without editing any config file on disk.

    Returns
    -------
    list of str
    """
    configfiles = [str(configfile.resolve())]
    if common is not None:
        configfiles.insert(0, str(common.resolve()))
    if extra_configfiles:
        configfiles += [str(p.resolve()) for p in extra_configfiles]
    cmd = [
        "snakemake",
        "-s",
        str(workflow_dir / "Snakefile"),
        "--configfile",
        *configfiles,
    ]
    if state_dir is not None:
        state_dir.mkdir(parents=True, exist_ok=True)
        cmd += ["--directory", str(state_dir.resolve())]
    if profile:
        cmd += ["--workflow-profile", str((workflow_dir / profile).resolve())]
        if jobname_prefix:
            # A SLURM-executor setting, so only valid alongside the profile.
            cmd += ["--slurm-jobname-prefix", jobname_prefix]
    else:
        cmd += ["--cores", str(cores), "--rerun-triggers", "mtime"]
    if dry_run:
        cmd += ["-n", "-p"]
    if extra:
        cmd += extra
    if targets:
        # "--" ends the options: --rerun-triggers would swallow the target.
        cmd += ["--", *targets]
    return cmd


def slurm_jobname_prefix(label: str) -> str:
    """Sanitise *label* into a SLURM job-name prefix the executor accepts.

    The SLURM executor names every job after its run UUID and refuses a
    `--job-name` in `slurm_extra`, so a prefix is the only way to get
    something recognisable into `squeue`. It becomes `<prefix>_<uuid>`,
    which puts the readable part first -- the part that survives truncation
    in a queue listing. The executor requires alphanumerics, underscores and
    hyphens only, at most 50 characters, and rejects the whole run
    otherwise.

    Parameters
    ----------
    label : str
        The segmentation's label name.

    Returns
    -------
    str
        `pw-<label>`, sanitised and truncated.

    Examples
    --------
    >>> slurm_jobname_prefix("nuclei_labels")
    'pw-nuclei_labels'
    >>> slurm_jobname_prefix("cilia/v2 (test)")
    'pw-cilia-v2--test-'
    """
    safe = re.sub(r"[^A-Za-z0-9_-]", "-", label)
    return f"pw-{safe}"[:50]


def _safe_filename(name: str) -> str:
    """Sanitise a label name for use as (part of) a log filename.

    Parameters
    ----------
    name : str
        The label name.

    Returns
    -------
    str
        Letters, digits, `_` and `-` only.
    """
    return re.sub(r"[^A-Za-z0-9_-]", "-", name)


def _test_email(cfg: dict) -> int:
    """Send one test notification and report the outcome.

    "No email arrived" has two very different causes that look identical from
    the outside: the address never made it into the merged config, or it did
    and the message was dropped somewhere downstream. This distinguishes them
    without waiting for a multi-hour step to finish.

    Parameters
    ----------
    cfg : dict
        The merged config: `notify_email`, `notify_events`.

    Returns
    -------
    int
        The exit code.
    """
    from patchworks._notify import send, slurm_mail_extra

    email = cfg.get("notify_email") or ""
    events = cfg.get("notify_events") or ["finish", "error"]
    if not email:
        print(
            "[run_multi] notify_email is empty in the merged config, so no "
            "mail is sent by design.\n"
            "  Set it in the file `common:` points at (the per-config files "
            "no longer carry it), then re-run this check.",
            file=sys.stderr,
        )
        return 1

    print(f"[run_multi] notify_email  : {email}")
    print(f"[run_multi] notify_events : {events}")
    print(
        f"[run_multi] SLURM per-job : sbatch {slurm_mail_extra(email, events)}"
    )
    print(
        "[run_multi] NOTE: convert, occupancy and merge send per-job mail; "
        "segment does not (one job per tile batch would mean hundreds)."
    )
    ok = send(
        email,
        "[patchworks] test notification",
        "This is a patchworks test message.\n\n"
        "If you received it, the workflow's own success/failure mail will "
        "reach you too.\n\n"
        "Per-job start/finish mail is sent by SLURM itself, not by this "
        "path, so it can still be blocked separately -- verify with:\n"
        "    scontrol show job <jobid> | grep -i mail\n",
    )
    if ok:
        print(
            "[run_multi] handed to a local mail transport. If nothing "
            "arrives, the message was accepted and then dropped further "
            "along -- ask the cluster admins about outbound mail."
        )
        return 0
    print(
        "[run_multi] no local mail transport accepted the message (see the "
        "warning above). SLURM's own per-job mail may still work, since the "
        "controller sends that, not this host.",
        file=sys.stderr,
    )
    return 1


# Relate jobs' SLURM settings when neither a flag nor `relate:` sets them.
RELATE_DEFAULTS = {
    "partition": "scicore",
    "mem": "32G",
    "cpus": 8,
    "time": 180,
    "qos": None,
}


def _relate_settings(multi_cfg: dict, args) -> dict:
    """Resolve the relate step's SLURM settings.

    Precedence is flag > config > default. Putting them in the config file
    matters because the shipped `pixi run multi-slurm` task is a fixed
    command: a cluster whose default QOS caps the wall time below
    `time` has no way to say so without either editing that task or
    abandoning it for a hand-written command line.

    Parameters
    ----------
    multi_cfg : dict
        The parsed multi-segmentation config, whose optional `relate:`
        block may carry any of `partition`, `mem`, `cpus`, `time`,
        `qos`.
    args : argparse.Namespace
        Parsed CLI arguments; each `relate_*` is None when not passed.

    Returns
    -------
    dict
        One value per key of :data:`RELATE_DEFAULTS`.

    Raises
    ------
    ValueError
        If `relate:` is not a mapping, or carries an unknown key -- a
        typo there would otherwise be silently ignored and the job would
        run with the default that the user thought they had replaced.
    """
    block = multi_cfg.get("relate", {}) or {}
    if not isinstance(block, dict):
        raise ValueError(
            f"`relate:` in the multi config must be a mapping of "
            f"{'/'.join(RELATE_DEFAULTS)}; got {type(block).__name__}"
        )
    unknown = set(block) - set(RELATE_DEFAULTS)
    if unknown:
        raise ValueError(
            f"unknown key(s) in `relate:`: {', '.join(sorted(unknown))}; "
            f"expected any of {', '.join(sorted(RELATE_DEFAULTS))}"
        )
    resolved = {}
    for key, fallback in RELATE_DEFAULTS.items():
        flag = getattr(args, f"relate_{key}", None)
        resolved[key] = flag if flag is not None else block.get(key, fallback)
    return resolved


# Packing the finished store into one file: a zip by default, the one file
# to copy off the cluster. `bundle: false` (or --bundle none) skips it.
BUNDLE_DEFAULTS = {
    "format": "zip",  # "zip", "iso", or None = don't bundle
    "output": None,  # None = <store>.<format> beside it
    "partition": "scicore",
    "mem": "8G",
    "cpus": 2,
    "time": 720,  # 360 with no QOS set: a default QOS may allow only 6 h
    "qos": None,
}


def _bundle_settings(multi_cfg: dict, args) -> dict:
    """Resolve the final packing step's settings.

    Same precedence as :func:`_relate_settings` -- flag > config > default
    -- so `pixi run multi-slurm`, a fixed command, can still produce a
    bundle by way of the config alone. The partition and QOS fall back to
    the relate jobs'.

    Parameters
    ----------
    multi_cfg : dict
        The multi config, with its `bundle:` block (or `bundle: none`).
    args : argparse.Namespace
        The command line's `--bundle-*` flags (and `--relate-*`).

    Returns
    -------
    dict
        `format` (`"zip"`, `"iso"` or None), and the job's settings.

    Raises
    ------
    ValueError
        For an unknown key or an unsupported format, rather than silently
        not bundling after a run that took hours.
    """
    block = multi_cfg.get("bundle", {})
    if block is False or block in ("none", "off"):
        block = {"format": None}
    block = block or {}
    if not isinstance(block, dict):
        raise ValueError(
            "`bundle:` in the multi config must be a mapping of "
            f"{'/'.join(BUNDLE_DEFAULTS)}; got {type(block).__name__}"
        )
    unknown = set(block) - set(BUNDLE_DEFAULTS)
    if unknown:
        raise ValueError(
            f"unknown key(s) in `bundle:`: {', '.join(sorted(unknown))}; "
            f"expected any of {', '.join(sorted(BUNDLE_DEFAULTS))}"
        )
    # Fall back to the relate jobs' partition and QOS: the default QOS may be too short.
    relate = _relate_settings(multi_cfg, args)
    resolved = {}
    for key, fallback in BUNDLE_DEFAULTS.items():
        flag = getattr(args, f"bundle_{key}", None)
        if key in ("partition", "qos"):
            fallback = relate[key] or fallback
        resolved[key] = flag if flag is not None else block.get(key, fallback)
    if not resolved["qos"] and "time" not in block:
        resolved["time"] = 360
    if resolved["format"] in ("none", False):
        resolved["format"] = None
    if resolved["format"] not in (None, "zip", "iso"):
        raise ValueError(
            f'bundle format must be "zip" or "iso"; got {resolved["format"]!r}'
        )
    return resolved


def _bundle_cmd(
    image_store: str, workflow_dir: Path, bundle: dict, profile: bool
) -> list[str]:
    """Build the invocation that packs the finished store into one file.

    Under `--profile` this is an `srun`, for the same reason the
    occupancy and relate steps are: it reads every file the run produced,
    which a login node kills without a message.

    Parameters
    ----------
    image_store : str
        The finished `image.zarr`.
    workflow_dir : Path
        The workflow folder.
    bundle : dict
        The packing settings, from :func:`_bundle_settings`.
    profile : bool
        Whether the run uses a SLURM profile: then the packing is a job.

    Returns
    -------
    list of str
    """
    script = str(workflow_dir / "scripts" / "export_iso.py")
    # Absolute: the command runs from the workflow directory.
    inner = [
        sys.executable,
        script,
        "--store",
        str(Path(image_store).resolve()),
        "--format",
        bundle["format"],
        "--overwrite",
        # A re-run that changed nothing must not spend hours re-packing.
        "--skip-unchanged",
    ]
    if bundle["output"]:
        inner += ["--output", str(Path(bundle["output"]).resolve())]
    if not profile:
        return inner
    cmd = ["srun", "--partition", bundle["partition"]]
    if bundle["qos"]:
        cmd += ["--qos", bundle["qos"]]
    cmd += [
        "--mem",
        bundle["mem"],
        "--cpus-per-task",
        str(bundle["cpus"]),
        "--time",
        str(bundle["time"]),
        "--job-name",
        slurm_jobname_prefix(f"bundle-{bundle['format']}"),
    ]
    return cmd + inner


def _finish_cmd(
    work_dir: str, image_store: str, workflow_dir: Path, relate: dict | None
) -> list[str]:
    """The command running `finish.py` on the finished store.

    Parameters
    ----------
    work_dir : str
        The run's work_dir.
    image_store : str
        Its `image.zarr`.
    workflow_dir : Path
        The workflow folder.
    relate : dict or None
        The relate jobs' settings, for the partition, QOS and memory of a job
        of its own; None to run it here.

    Returns
    -------
    list of str
    """
    inner = [
        sys.executable,
        str(workflow_dir / "scripts" / "finish.py"),
        "--work-dir",
        str(Path(work_dir).resolve()),
        "--image-store",
        str(Path(image_store).resolve()),
    ]
    if relate is None:
        return inner
    cmd = ["srun", "--partition", relate["partition"]]
    if relate["qos"]:
        cmd += ["--qos", relate["qos"]]
    return [
        *cmd,
        "--mem",
        relate["mem"],
        "--cpus-per-task",
        "2",
        "--time",
        str(min(60, int(relate["time"]))),
        "--job-name",
        slurm_jobname_prefix("report"),
        *inner,
    ]


def _run_finish(
    work_dir: str, image_store: str, workflow_dir: Path, relate: dict | None
) -> None:
    """Write the objects' values, check the store and write the report.

    Never fails the run: its results are all on disk by then.

    Parameters
    ----------
    work_dir : str
        The run's work_dir.
    image_store : str
        Its `image.zarr`.
    workflow_dir : Path
        The workflow folder.
    relate : dict or None
        As :func:`_finish_cmd`'s.
    """
    cmd = _finish_cmd(work_dir, image_store, workflow_dir, relate)
    print(f"[run_multi] $ {' '.join(cmd)}", flush=True)
    code = subprocess.run(cmd, cwd=workflow_dir).returncode
    print(
        "[run_multi] report: "
        + (
            f"ok, {Path(work_dir) / 'report.html'}"
            if not code
            else f"see {Path(work_dir) / 'logs' / 'finish.log'} (exit {code}); "
            "the results themselves are complete"
        ),
        flush=True,
    )


def _run_bundle(
    image_store: str, workflow_dir: Path, bundle: dict, profile: bool
) -> int:
    """Pack the store.

    Parameters
    ----------
    image_store : str
        The finished `image.zarr`.
    workflow_dir : Path
        The workflow folder.
    bundle : dict
        The packing settings, from :func:`_bundle_settings`.
    profile : bool
        Whether the run uses a SLURM profile.

    Returns
    -------
    int
        The exit code (0 when not configured).
    """
    if not bundle["format"]:
        return 0
    cmd = _bundle_cmd(image_store, workflow_dir, bundle, profile)
    print(f"[run_multi] $ {' '.join(cmd)}", flush=True)
    code = subprocess.run(cmd, cwd=workflow_dir).returncode
    if code:
        print(
            f"[run_multi] ERROR: bundling failed (exit {code}). Everything "
            "the run produced is already on disk -- the store is complete, "
            "only the single-file copy is missing. Re-run "
            "`pixi run zip --store <image.zarr>` to retry just this step.",
            file=sys.stderr,
        )
    else:
        print("[run_multi] bundle: ok", flush=True)
    return code


def _relate_cmd(
    rel: "dict | list[dict]",
    *,
    work_dir: str,
    image_store: str,
    workflow_dir: Path,
    relate_partition: str,
    relate_mem: str,
    relate_cpus: int,
    relate_time: int,
    relate_qos: str | None,
) -> list[str]:
    """Build one `srun` invocation of `relate.py` for the relations of one
    parent (a single pair, or several children of the same parent).

    One job per parent, not one for the whole `relations:` list: a single
    shared `srun` time budget let a slow pair starve the others out of a
    fixed `--relate-time`, and a kill that way lost everything not yet
    written. Not one per pair either: the children of one parent are
    related in a single pass that reads the parent once. Jobs of different
    parents run concurrently, and `relate.py` skips a pair whose workbook
    is already up to date, so a retry only redoes what actually failed.

    Parameters
    ----------
    rel : dict or list of dict
        The relation(s): `{a, b, output}`, all with the same parent `b`.
    work_dir : str
        The run's work_dir.
    image_store : str
        The `image.zarr`.
    workflow_dir : Path
        The workflow folder.
    relate_partition : str
        The job's SLURM partition.
    relate_mem : str
        Its memory, e.g. `"64G"`.
    relate_cpus : int
        Its CPUs.
    relate_time : int
        Its time limit, minutes.
    relate_qos : str or None
        Its QOS; None for the default.

    Returns
    -------
    list of str
    """
    rels = [rel] if isinstance(rel, dict) else list(rel)
    b_name = rels[0]["b"]
    if any(r["b"] != b_name for r in rels):
        raise ValueError("one relate job relates children of one parent")
    a_name = rels[0]["a"] if len(rels) == 1 else None
    cmd = [
        "srun",
        "--partition",
        relate_partition,
    ]
    if relate_qos:
        cmd += ["--qos", relate_qos]
    cmd += [
        "--mem",
        relate_mem,
        "--cpus-per-task",
        str(relate_cpus),
        "--time",
        str(relate_time),
        "--job-name",
        slurm_jobname_prefix(
            f"relate-{a_name}-to-{b_name}" if a_name else f"relate-to-{b_name}"
        ),
        sys.executable,
        str(workflow_dir / "scripts" / "relate.py"),
        "--work-dir",
        work_dir,
        "--image-store",
        image_store,
        "--relations",
        json.dumps(rels),
        # One log per job.
        "--log",
        str(
            Path(work_dir)
            / "logs"
            / "relate"
            / (
                f"{_safe_filename(a_name)}_to_{_safe_filename(b_name)}.log"
                if a_name
                else f"to_{_safe_filename(b_name)}.log"
            )
        ),
    ]
    return cmd


def _run(cmd: list[str], workflow_dir: Path, checked: bool = False) -> int:
    """Run *cmd* in the workflow folder, echoing it first.

    Parameters
    ----------
    cmd : list of str
        The command.
    workflow_dir : Path
        Where to run it.
    checked : bool, optional
        Tell its Snakefile the configs are checked, and their runs' tiles
        too (`PATCHWORKS_CONFIG_CHECKED`): run_multi did both itself.

    Returns
    -------
    int
        Its exit code.
    """
    print(f"[run_multi] $ {' '.join(cmd)}", flush=True)
    env = {**os.environ, "PATCHWORKS_CONFIG_CHECKED": "1"} if checked else None
    return subprocess.run(cmd, cwd=workflow_dir, env=env).returncode


# The keys convert reads: the image is converted once, so every config must agree.
_CONVERT_KEYS = (
    "input",
    "sequence_pattern",
    "timepoint",
    "convert_chunks",
    "shard",
    "chunk_layout",
    "reuse_pyramid",
    "ngff_version",
)


# Prefix used by every path placeholder in the shipped config templates.
_PLACEHOLDER_PREFIX = "/path/to"


def _review_rules(multi_cfg: dict, label_names: list[str]) -> dict:
    """The `review:` block of the multi config, checked.

    `expect` maps a parent label image to the number of each child it
    should hold (`1` or `[min, max]`); `min_overlap` is the fraction
    of a child that must be inside its parent (a number, or per
    `{child: {parent: value}}`); `position` classifies children by where
    they sit in their parent (apical, basal, lateral, central). `patchworks
    review` flags whatever breaks them. Relations may also carry
    `max_distance_um` (the nearest parent for a child touching none).

    Parameters
    ----------
    multi_cfg : dict
        The multi config.
    label_names : list of str
        The run's label images, which the rules must name.

    Returns
    -------
    dict
        The rules; exits naming what is wrong.
    """
    block = multi_cfg.get("review") or {}
    if not isinstance(block, dict):
        sys.exit("[run_multi] ERROR: `review:` must be a mapping")
    problems = []
    unknown = set(block) - {"expect", "min_overlap", "position"}
    if unknown:
        problems.append(
            f"unknown key(s) in `review:`: {', '.join(sorted(unknown))}; "
            "expected expect, min_overlap, position"
        )
    for parent, children in (block.get("expect") or {}).items():
        for name in [parent, *(children or {})]:
            if name not in label_names:
                problems.append(
                    f"`review: expect:` names {name!r}, which is not a "
                    f"segmentation's label_name ({', '.join(label_names)})"
                )
        for child, rng in (children or {}).items():
            ok = isinstance(rng, int) or (
                isinstance(rng, list)
                and len(rng) == 2
                and all(isinstance(v, int) for v in rng)
                and rng[0] <= rng[1]
            )
            if not ok:
                problems.append(
                    f"`review: expect: {parent}: {child}:` must be a count "
                    f"or [min, max]; got {rng!r}"
                )
    overlap = block.get("min_overlap")
    if overlap is not None and not isinstance(overlap, (int, float, dict)):
        problems.append("`review: min_overlap:` must be a number or a mapping")
    pairs = {(r.get("a"), r.get("b")) for r in multi_cfg.get("relations") or []}
    for rel in multi_cfg.get("relations") or []:
        dist = rel.get("max_distance_um")
        if dist is not None and (
            isinstance(dist, bool)
            or not isinstance(dist, (int, float))
            or dist <= 0
        ):
            problems.append(
                f"relation {rel.get('a')} -> {rel.get('b')}: max_distance_um "
                f"must be a positive number of micrometres; got {dist!r}"
            )
    for child, rule in (block.get("position") or {}).items():
        rule = rule or {}
        parent = rule.get("parent")
        apical = str(rule.get("apical", ""))
        ref = apical.removeprefix("towards:")
        if child not in label_names or parent not in label_names:
            problems.append(
                f"`review: position: {child}:` needs a segmentation's "
                f"label_name and a `parent:` one ({', '.join(label_names)})"
            )
            continue
        if (child, parent) not in pairs:
            problems.append(
                f"`review: position: {child}:` needs the relation "
                f"{child} -> {parent} under `relations:`"
            )
        directions = {f"{s}{a}" for s in "+-" for a in "zyx"}
        if apical not in directions:
            if ref not in label_names:
                problems.append(
                    f"`review: position: {child}: apical:` must be a "
                    f"direction like +z, or a label_name (away from its "
                    f"objects, e.g. the nuclei); got {apical!r}"
                )
            elif (ref, parent) not in pairs:
                problems.append(
                    f"`review: position: {child}: apical: {apical}` needs "
                    f"the relation {ref} -> {parent} under `relations:`"
                )
        unknown = set(rule) - {"parent", "apical", "central_depth"}
        if unknown:
            problems.append(
                f"`review: position: {child}:` unknown key(s) "
                f"{', '.join(sorted(unknown))}"
            )
    if problems:
        for p in problems:
            print(f"[run_multi] ERROR: {p}", file=sys.stderr)
        sys.exit(1)
    return block


def _tile_channels(cfg: dict) -> int:
    """Channels a segment tile carries (as `_pw.tile_channels`).

    The nuclei channel or the seed labels are stacked onto the image.

    Parameters
    ----------
    cfg : dict
        A segmentation config.

    Returns
    -------
    int
    """
    two = cfg.get("nuclei_channel") is not None or bool(cfg.get("seed_labels"))
    return 2 if two else 1


def seed_dependencies(cfgs: list[dict]) -> dict[int, int]:
    """Which config each `seed_labels` config grows from.

    A config with `seed_labels: <name>` reads that label image in every
    tile, so the config producing `<name>` must have finished first.
    Labels no listed config produces are taken from the store as they are
    (an earlier run); `prepare` checks they exist.

    Parameters
    ----------
    cfgs : list of dict
        The segmentation configs, in the multi config's order.

    Returns
    -------
    dict of int to int
        `{config index: index of the config whose labels it grows from}`.
    """
    by_name = {cfg.get("label_name"): i for i, cfg in enumerate(cfgs)}
    return {
        i: by_name[cfg["seed_labels"]]
        for i, cfg in enumerate(cfgs)
        if cfg.get("seed_labels") and cfg["seed_labels"] in by_name
    }


def seed_plan(cfgs: list[dict], image_store: str) -> list[str]:
    """What each `seed_labels` config will grow from, said up front.

    A name no listed config produces is taken from the store as it is --
    typically left by an earlier run under that name, so the cells would
    grow from old seeds while the current nuclei are re-segmented next to
    them, with nothing to show for it. Say so loudly, and name the configs'
    own label images, since a near-miss (`nuclei_labels` for
    `nuclei_labels_cpsam`) is the usual cause.

    Parameters
    ----------
    cfgs : list of dict
        The segmentation configs, in the multi config's order.
    image_store : str
        The `image.zarr`, where seeds from an earlier run would be.

    Returns
    -------
    list of str
        One line per `seed_labels` config.
    """
    names = [cfg.get("label_name") for cfg in cfgs]
    lines = []
    for cfg in cfgs:
        seed = cfg.get("seed_labels")
        if not seed:
            continue
        me = cfg.get("label_name")
        if seed in names:
            lines.append(f"{me} grows from {seed}: starts once {seed} is done")
            continue
        here = Path(image_store, "labels", seed).exists()
        lines.append(
            f"WARNING: {me} grows from seed_labels {seed!r}, which no config "
            "in this run produces -- "
            + (
                f"using the {seed} already in the store, NOT re-made by "
                "this run"
                if here
                else f"and {seed} is not in the store either (prepare will "
                "stop)"
            )
            + f". This run's label images: {', '.join(map(str, names))}"
        )
    return lines


def label_ready(image_store: str | Path, name: str) -> bool:
    """Whether `labels/<name>` in *image_store* is a finished label image.

    Finished, not merely there: segmenting in place writes tiles into a bare
    group, and only the end of the merge registers it (multiscales).

    Parameters
    ----------
    image_store : str or Path
        The `image.zarr`.
    name : str
        The label image.

    Returns
    -------
    bool
    """
    group = Path(image_store) / "labels" / str(name)
    for meta in ("zarr.json", ".zattrs"):
        try:
            attrs = json.loads((group / meta).read_text())
        except (OSError, ValueError):
            continue
        attrs = attrs.get("attributes", attrs)
        if "multiscales" in attrs or "multiscales" in attrs.get("ome", {}):
            return True
    return False


def relation_problems(
    relations: list[dict], cfgs: list[dict], image_store: str | Path
) -> list[str]:
    """Relations naming a label image this run neither makes nor finds.

    Caught before the segmentations, not as a zarr ArrayNotFoundError from
    the relate job hours later.

    Parameters
    ----------
    relations : list of dict
        The multi config's `relations:`, `{a, b, ...}` each.
    cfgs : list of dict
        The segmentation configs, in the multi config's order.
    image_store : str or Path
        The `image.zarr`, where finished label images are found.

    Returns
    -------
    list of str
        The problems found.
    """
    names = [str(cfg.get("label_name")) for cfg in cfgs]
    problems = []
    for rel in relations:
        for side in ("a", "b"):
            name = rel.get(side)
            if name in names or label_ready(image_store, name):
                continue
            problems.append(
                f"relation {rel.get('a')} -> {rel.get('b')}: {side}: {name!r} "
                f"is not a label_name of this run ({', '.join(names)}) and "
                f"not a finished label image in {image_store}"
            )
    return problems


def stale_runs(cfgs: list[dict], image_store: str | Path) -> list[Path]:
    """Run directories that say done while their labels are gone.

    A run is done for Snakemake once `<work_dir>/<label_name>/labels.done`
    exists; the labels themselves live in `image.zarr/labels/<label_name>`.
    Deleting the label group is how a segmentation is redone, but with the
    marker still there nothing would re-make it: the run would report ok and
    only the relations fail, on labels that are not there. The caller clears
    these directories (everything in them is made again by the run).

    Parameters
    ----------
    cfgs : list of dict
        The segmentation configs, in the multi config's order.
    image_store : str or Path
        The `image.zarr`.

    Returns
    -------
    list of Path
    """
    stale = []
    for cfg in cfgs:
        name = str(cfg.get("label_name"))
        run = Path(str(cfg.get("work_dir"))) / name
        if (run / "labels.done").exists() and not label_ready(
            image_store, name
        ):
            stale.append(run)
    return stale


def zarr_root_file(cfg: dict) -> str:
    """The store's root metadata file, as rules/common.smk names it.

    Parameters
    ----------
    cfg : dict
        A segmentation config: its `ngff_version`.

    Returns
    -------
    str
        `".zgroup"` for NGFF 0.4, else `"zarr.json"`.
    """
    return (
        ".zgroup"
        if str(cfg.get("ngff_version", "auto")) == "0.4"
        else "zarr.json"
    )


def _validate_configs(paths: list[Path], cfgs: list[dict]) -> str:
    """Check the cross-config invariants, or exit naming what is wrong.

    Parameters
    ----------
    paths : list of Path
        The configs' files.
    cfgs : list of dict
        The segmentation configs, in the multi config's order.

    Returns
    -------
    str
        The shared `work_dir`.
    """
    problems = config_set_problems(paths, cfgs)
    if problems:
        for p in problems:
            print(f"[run_multi] ERROR: {p}", file=sys.stderr)
        sys.exit(1)
    return cfgs[0].get("work_dir")


def config_set_problems(paths: list[Path], cfgs: list[dict]) -> list[str]:
    """What is wrong across the configs of a multi run, checked before
    anything is submitted.

    These used to surface hours later -- as a shape mismatch from
    label_relations, or not at all when two configs quietly overwrote each
    other's label group. Only `work_dir` was checked, and only when
    relations were configured and it was not a dry run.

    Parameters
    ----------
    paths : list of Path
        The configs' files, named in the messages.
    cfgs : list of dict
        The segmentation configs, in the multi config's order.

    Returns
    -------
    list of str
        The problems found.
    """
    problems = []

    def _spread(key):
        """Each config's value of *key*, by file name, for a message.

        Parameters
        ----------
        key : str
            A config key.

        Returns
        -------
        dict
        """
        return {p.name: cfg.get(key) for p, cfg in zip(paths, cfgs)}

    work_dirs = {cfg.get("work_dir") for cfg in cfgs}
    if len(work_dirs) != 1:
        problems.append(
            f"configs must share one work_dir (label_relations compares "
            f"against a single image.zarr); got {_spread('work_dir')}"
        )

    # The shipped configs are templates: say which setting still holds a placeholder.
    for key in ("work_dir", "input"):
        for path, cfg in zip(paths, cfgs):
            value = str(cfg.get(key, ""))
            if value.startswith(_PLACEHOLDER_PREFIX):
                problems.append(
                    f"{path.name} still has the template's placeholder "
                    f"{key}: {value!r}. The files under workflow/config/ are "
                    "examples -- point `--config` at your own copies, or "
                    "edit them for this dataset."
                )

    work_dir = next(iter(work_dirs), None) if len(work_dirs) == 1 else None
    if work_dir and not str(work_dir).startswith(_PLACEHOLDER_PREFIX):
        target = Path(work_dir)
        existing = target
        while not existing.exists() and existing != existing.parent:
            existing = existing.parent
        if not existing.exists():
            problems.append(f"work_dir {work_dir} has no reachable parent")
        elif not os.access(existing, os.W_OK):
            problems.append(
                f"work_dir {work_dir} is not creatable: no write permission "
                f"on {existing}"
            )

    for key in ("tile_shape", "level"):
        values = {repr(cfg.get(key)) for cfg in cfgs}
        if len(values) != 1:
            problems.append(
                f"{key} must be identical across configs so the label arrays "
                f"share a chunk layout; got {_spread(key)}"
            )

    # convert reads only the first config: a conversion setting must be the same in all.
    for key in _CONVERT_KEYS:
        values = {repr(cfg.get(key)) for cfg in cfgs}
        if len(values) != 1:
            problems.append(
                f"{key} affects `convert`, which runs once from the first "
                f"config, so the other values would be silently ignored; got "
                f"{_spread(key)}. Put the settings every config shares in one "
                f"file and point `common:` in multi.yaml at it."
            )

    for path, cfg in zip(paths, cfgs):
        source = str(cfg.get("input", ""))
        if any(ch in source for ch in "*?[") and not cfg.get(
            "sequence_pattern"
        ):
            problems.append(
                f"{path.name}: input {source!r} is a glob over several files "
                "but sequence_pattern is unset, so nothing says which part of "
                "each filename is Z/C/T. Set e.g. "
                r"sequence_pattern: '_Z(?P<Z>\d+)_C(?P<C>\d+)_V\d+'"
            )

    deps = seed_dependencies(cfgs)
    for i, j in deps.items():
        if deps.get(j) == i or i == j:
            problems.append(
                f"{paths[i].name} and {paths[j].name} take their seed_labels "
                "from each other; one of them has to come first"
            )

    names = [cfg.get("label_name") for cfg in cfgs]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        problems.append(
            f"label_name must be unique per config -- duplicates silently "
            f"overwrite each other's work_dir/<label_name>/ and "
            f"image.zarr/labels/<name>/; repeated: {sorted(duplicates)}"
        )

    return problems


def _resolve_shared_tile_shape(
    seg_cfgs: list[dict], image_store: str, work_dir: str
) -> Path:
    """Auto-size `tile_shape` once, shared across every config.

    `tile_shape: "auto"` resolves differently per config when
    `nuclei_channel` differs -- the sizer charges per channel, so a
    two-channel config gets a smaller tile. Left alone, the label groups
    would end up with different chunk layouts and `label_relations` would
    raise, after every segmentation had already run.

    Computes what each config's own settings (channel count, `do_3D`,
    `diameter`, GPU budget) would actually produce, then pins every config
    to the *smallest* of them by voxel count -- the most memory-constrained
    case, and safe for every config since a smaller tile only ever asks for
    less memory than that config's own budget allows, never more.

    Only called once the converted image exists (the sizer needs its real
    shape/dtype), so this runs from `main()` after phase A, not from
    `_validate_configs()`.

    Parameters
    ----------
    seg_cfgs : list of dict
        The segmentation configs.
    image_store : str
        The converted `image.zarr`.
    work_dir : str
        The run's work_dir, where the YAML file is written.

    Returns
    -------
    Path
        A generated one-key YAML file (`tile_shape: [...]`), meant to be
        passed as an `extra_configfiles` entry to `_snakemake_cmd` so it
        overrides every config's own (or common's) `tile_shape` value.
    """
    from functools import partial

    import numpy as np
    from patchworks import (
        auto_tile_shape,
        auto_tile_shape_cellpose,
        load_ome_zarr,
    )

    candidates = []
    for cfg in seg_cfgs:
        image = load_ome_zarr(
            image_store, channel=cfg["channel"], level=int(cfg.get("level", 0))
        )
        gpu_gb = cfg.get("gpu_memory_gb")
        gpu_bytes = int(gpu_gb * 1024**3) if gpu_gb else None
        n_channels = _tile_channels(cfg)
        method = cfg.get("method", "cellpose")
        if method == "cellpose":
            cp = cfg["cellpose"]
            sizer = partial(
                auto_tile_shape_cellpose,
                do_3D=cp.get("do_3D", False),
                use_gpu=cp.get("gpu", True),
                diameter=cp.get("diameter"),
                gpu_memory=gpu_bytes,
                n_channels=n_channels,
                stitch_threshold=cp.get("stitch_threshold"),
            )
        else:
            sizer = partial(
                auto_tile_shape,
                use_gpu=gpu_bytes is not None,
                gpu_memory=gpu_bytes,
                n_channels=n_channels,
            )
        candidates.append(
            tuple(int(x) for x in sizer(image.shape, image.dtype))
        )

    tile_shape = min(candidates, key=lambda t: int(np.prod(t)))
    print(
        f'[run_multi] tile_shape: "auto" resolves differently across '
        f"configs (nuclei_channel differs); pinning every config to the "
        f"smallest computed tile {list(tile_shape)} so the label arrays "
        f"share a chunk layout. Candidates were {[list(c) for c in candidates]}.",
        flush=True,
    )

    override_path = Path(work_dir) / ".multi_tile_shape.generated.yaml"
    override_path.write_text(
        "# Generated by run_multi.py -- pins tile_shape across configs so\n"
        "# label_relations sees matching chunk layouts. Safe to delete; it\n"
        "# is regenerated on the next multi-config run.\n"
        f"tile_shape: {list(tile_shape)}\n"
    )
    return override_path


def run_after(
    names: list[str],
    deps: dict[int, int],
    launch,
    poll_seconds: float = 5.0,
    *,
    skip_after_failure: bool = True,
    ready=None,
    on_exit=None,
) -> list[tuple[str, str]]:
    """Run every job, each as soon as the one it depends on has succeeded.

    Jobs without a dependency start at once, side by side. One whose
    dependency failed is not started (`"skipped"`) unless
    *skip_after_failure* is False; a failure does not stop the others, which
    are independent and may hold hours of finished GPU work.

    Parameters
    ----------
    names : list of str
        The jobs' names, for the results.
    deps : dict of int to int
        `{i: j}`: job *i* starts after job *j*.
    launch : callable
        `launch(i)` starts job *i* and returns its `Popen`.
    poll_seconds : float, optional
        How often to check the jobs (default 5).
    skip_after_failure : bool, optional
        Skip a job whose dependency failed (default True).
    ready : callable, optional
        `ready(j)` says job *j* has already made what the jobs depending
        on it need, before it ends: they start then. (A seeded segmentation
        needs its seeds' labels, not their object table, which can take
        hours more.)
    on_exit : callable, optional
        `on_exit(i, returncode)` is called as each job ends.

    Returns
    -------
    list of (str, str)
        `(name, "ok" | "FAILED" | "skipped (<dependency> failed)")`, in
        *names* order.
    """
    import time

    status: dict[int, str] = {}
    running: dict[int, subprocess.Popen] = {}
    pending = list(range(len(names)))
    while pending or running:
        for i in list(pending):
            dep = deps.get(i)
            if (
                dep is None
                or status.get(dep) == "ok"
                or (dep in status and not skip_after_failure)
                or (dep not in status and ready is not None and ready(dep))
            ):
                running[i] = launch(i)
                pending.remove(i)
            elif dep in status:
                status[i] = f"skipped ({names[dep]} failed)"
                pending.remove(i)
        finished = [i for i, p in running.items() if p.poll() is not None]
        for i in finished:
            code = running.pop(i).returncode
            status[i] = "ok" if code == 0 else "FAILED"
            if on_exit is not None:
                on_exit(i, code)
        if running and not finished:
            time.sleep(poll_seconds)
    return [(names[i], status[i]) for i in range(len(names))]


# In <work_dir>/<label_name>/: the segmentation's Snakemake output, and how
# that Snakemake is doing, for status.py (and so the launcher) to show.
SNAKEMAKE_OUT = "snakemake.out"
RUN_STATE = "run_multi_state.json"


def write_run_state(run: Path, **fields) -> None:
    """Record how *run*'s Snakemake is doing (`state`, `exit`, times).

    Parameters
    ----------
    run : Path
        The segmentation's folder in work_dir.
    **fields
        What to record, e.g. `state="running", pid=...`. With `started`
        the record starts afresh; otherwise it is updated.
    """
    import time

    path = run / RUN_STATE
    try:
        state = json.loads(path.read_text()) if "started" not in fields else {}
    except (OSError, ValueError):
        state = {}
    state.update(fields, updated=time.time())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)


def tee_output(proc: subprocess.Popen, path: Path):
    """Copy *proc*'s output to this process's stdout and to *path*.

    The segmentations' Snakemakes all write into the one controller log,
    where nothing says which line is whose: a Snakemake that stopped or hung
    before its first job left no trace anyone could attribute. Its own copy
    keeps that.

    Parameters
    ----------
    proc : subprocess.Popen
        The process, its stdout a pipe.
    path : Path
        The file to copy it to.

    Returns
    -------
    threading.Thread
        The copying thread, started.
    """
    import threading

    def _copy():
        """Copy every line until the process closes its output."""
        sink = getattr(sys.stdout, "buffer", None)
        with open(path, "wb") as out:
            for line in iter(proc.stdout.readline, b""):
                out.write(line)
                out.flush()
                if sink is not None:
                    sink.write(line)
                    sink.flush()
                else:
                    sys.stdout.write(line.decode(errors="replace"))
                    sys.stdout.flush()

    thread = threading.Thread(target=_copy, daemon=True)
    thread.start()
    return thread


def relation_dependencies(
    relations: list[dict], review_rules: dict | None
) -> dict[int, int]:
    """Relations to wait for: `{i: j}`, relation *i* after relation *j*.

    A position rule orienting the cells by their nuclei (`cilia_labels:
    {parent: cells, apical: nuclei}`) classifies the cilia in the cilia ->
    cells workbook from the nuclei -> cells relation; run side by side, the
    cilia job could finish first and find no nuclei related yet.

    Parameters
    ----------
    relations : list of dict
        The relation jobs, `{a, b, ...}` each.
    review_rules : dict or None
        The `review:` rules, with their `position` rules.

    Returns
    -------
    dict of int to int
    """
    rules = (review_rules or {}).get("position") or {}
    index = {(r.get("a"), r.get("b")): j for j, r in enumerate(relations)}
    deps = {}
    for i, rel in enumerate(relations):
        rule = rules.get(rel.get("a")) or {}
        if rule.get("parent") != rel.get("b"):
            continue
        ref = str(rule.get("apical", "")).removeprefix("towards:")
        j = index.get((ref, rel.get("b")))
        if j is not None and j != i:
            deps[i] = j
    return deps


def order_relations(relations: list[dict], deps: dict[int, int]) -> list[dict]:
    """Order *relations* topologically so every dependency runs first.

    Preserves the input order among relations whose prerequisites have
    already been scheduled, supporting multi-hop chains (`a -> b -> c`).

    Parameters
    ----------
    relations : list of dict
        Relation entries.
    deps : dict of int to int
        `{i: j}` meaning relation *i* depends on relation *j*.

    Returns
    -------
    list of dict
        Reordered relation entries.

    Raises
    ------
    ValueError
        If *deps* contains a cycle.
    """
    n = len(relations)
    ordered: list[dict] = []
    done: set[int] = set()
    remaining = list(range(n))
    while remaining:
        progressed = False
        next_remaining: list[int] = []
        for i in remaining:
            dep = deps.get(i)
            if dep is None or dep in done:
                ordered.append(relations[i])
                done.add(i)
                progressed = True
            else:
                next_remaining.append(i)
        if not progressed:
            raise ValueError(f"cyclic relation dependencies: {deps}")
        remaining = next_remaining
    return ordered


#: Marks the run_multi driving a work_dir: {"host", "pid", "started",
#: "config"}, and "slurm_job" when it runs in one (the launcher's controller).
DRIVER_FILE = ".run_multi.pid"


def _slurm_job_running(job_id: str) -> bool | None:
    """Whether SLURM job *job_id* (yours) is still queued or running.

    All your jobs, not `squeue -j`: that errors out for an id SLURM has
    already forgotten -- a finished job.

    Parameters
    ----------
    job_id : str
        The job's id.

    Returns
    -------
    bool or None
        None when SLURM cannot be asked.
    """
    try:
        out = subprocess.run(
            ["squeue", "--me", "-h", "-o", "%i"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode == 0:
            return str(job_id) in {
                line.strip() for line in out.stdout.splitlines()
            }
        # squeue refused (e.g. an old one without --me): ask for the job.
        out = subprocess.run(
            ["scontrol", "show", "job", str(job_id)],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if "Invalid job id" in out.stderr + out.stdout:
        return False  # forgotten by SLURM: long finished
    state = re.search(r"JobState=(\w+)", out.stdout)
    if out.returncode != 0 or not state:
        return None
    return state.group(1) in ("PENDING", "RUNNING", "CONFIGURING", "SUSPENDED")


def _process_args(pid: int) -> list[str] | None:
    """The command line of *pid*.

    /proc on Linux, `ps` elsewhere (macOS).

    Parameters
    ----------
    pid : int
        The process.

    Returns
    -------
    list of str or None
        [] if there is no such process, None if it cannot be read.
    """
    cmdline = Path(f"/proc/{pid}/cmdline")
    if Path("/proc/self/cmdline").exists():
        try:
            raw = cmdline.read_bytes()
        except FileNotFoundError:
            return []
        except OSError:
            return None
        return [a.decode(errors="replace") for a in raw.split(b"\0") if a]
    try:
        out = subprocess.run(
            ["ps", "-o", "args=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.split()


def _own_job() -> str | None:
    """The SLURM job this run_multi runs in: the launcher's controller
    clears SLURM_* for what it starts, and keeps the id under its own name."""
    return (
        os.environ.get("PATCHWORKS_CONTROLLER_JOB")
        or os.environ.get("SLURM_JOB_ID")
        or None
    )


def _remote_driver_alive(host: str, pid: int) -> bool | None:
    """Whether *pid* on login node *host* is a live run_multi, asked over ssh.

    Parameters
    ----------
    host : str
        The login node.
    pid : int
        The process.

    Returns
    -------
    bool or None
        None when ssh cannot get there without a password.
    """
    try:
        out = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                # A node of the same cluster seen for the first time
                "-o",
                "StrictHostKeyChecking=accept-new",
                host,
                "ps",
                "-o",
                "args=",
                "-p",
                str(pid),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if "no active jobs on this node" in out.stderr:
        # pam_slurm_adopt: a compute node lets you in only while you have a
        # job on it, so nothing of yours runs there.
        return False
    if out.returncode == 255:  # ssh itself failed
        return None
    if not out.stdout.strip():
        return False  # no such process
    return any(Path(a).name == "run_multi.py" for a in out.stdout.split())


def _driver_alive(pid: int) -> bool:
    """Whether *pid* is a live run_multi on this machine.

    Parameters
    ----------
    pid : int
        The process.

    Returns
    -------
    bool
        True also for a live process whose command line cannot be read;
        always False on Windows, where it cannot be checked.
    """
    if os.name == "nt":
        return False  # os.kill(pid, 0) sends Ctrl-C there; no check
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # alive, someone else's
    args = _process_args(pid)
    if args is None:
        return True  # alive, command line unreadable
    # A recycled pid is some other program
    return any(Path(a).name == "run_multi.py" for a in args)


def _place_marker(marker: Path, payload: str) -> bool:
    """Create the driver's marker, whole, unless there is one.

    Written aside and hard-linked into place: the link fails when the marker
    exists, on NFS and GPFS too, and no other driver can ever read a marker
    that is there but not written yet (and take it for a dead driver's).

    Parameters
    ----------
    marker : Path
        The marker.
    payload : str
        Its content.

    Returns
    -------
    bool
        False when another driver's marker is there.
    """
    import uuid

    tmp = marker.with_name(f"{marker.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(payload)
    try:
        os.link(tmp, marker)
        return True
    except FileExistsError:
        return False
    except OSError:
        # A filesystem without hard links: exclusive creation, the best left
        try:
            with open(marker, "x") as handle:
                handle.write(payload)
            return True
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)


def _take_over_marker(marker: Path, dead: str, payload: str) -> bool:
    """Replace a dead driver's marker, unless another driver just did.

    One driver at a time may do it (a claim file beside the marker), and
    only while the marker is still the dead one: a rival that read the dead
    marker too finds the claim, or the winner's marker, and gives up. A
    claim older than a minute was left by a driver killed in between.

    Parameters
    ----------
    marker : Path
        The marker.
    dead : str
        The dead driver's content, as read when it was judged dead.
    payload : str
        This driver's.

    Returns
    -------
    bool
        False when another driver has the work_dir now.
    """
    import time

    claim = marker.with_name(f"{marker.name}.claim")
    try:
        if time.time() - claim.stat().st_mtime > 60:
            claim.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    if not _place_marker(claim, payload):
        return False
    try:
        try:
            now = marker.read_text()
        except FileNotFoundError:
            return _place_marker(marker, payload)
        if now != dead:
            return False
        tmp = marker.with_name(f"{marker.name}.{os.getpid()}.new")
        tmp.write_text(payload)
        os.replace(tmp, marker)
        return True
    finally:
        claim.unlink(missing_ok=True)


def claim_driver(work_dir: str | Path, config: Path) -> Path:
    """Make this the only run_multi driving *work_dir*, or exit saying who is.

    Two drivers of one work_dir run every config twice: two Snakemakes per
    config, each submitting its own jobs and merges into the same label
    group, one of them holding the lock the other then fails on. A driver
    left running from an earlier attempt did exactly that. The marker of a
    driver that died is taken over; it is removed at exit.

    Parameters
    ----------
    work_dir : str or Path
        The run's work_dir, where the marker goes.
    config : Path
        The multi config, recorded in the marker.

    Returns
    -------
    Path
        The marker.
    """
    import atexit
    import socket
    import time

    marker = Path(work_dir) / DRIVER_FILE
    host, me = socket.gethostname(), os.getpid()
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "host": host,
            "pid": me,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": str(config),
            **({"slurm_job": job} if (job := _own_job()) else {}),
        }
    )

    if not _place_marker(marker, payload):
        try:
            found = marker.read_text()
        except OSError:
            found = ""
        try:
            other = json.loads(found)
        except ValueError:
            other = {}
        pid, where = other.get("pid"), other.get("host")
        if pid and pid != me and where == host and _driver_alive(int(pid)):
            sys.exit(
                f"[run_multi] ERROR: another run_multi (pid {pid}, started "
                f"{other.get('started', '?')}, --config {other.get('config')}) "
                f"is already driving {work_dir}. Wait for it, or stop it "
                f"first: kill {pid}"
            )
        job = other.get("slurm_job")
        if pid and where and where != host and job:
            # Another node, but a SLURM job: SLURM says whether it still is.
            running = _slurm_job_running(job)
            if running:
                sys.exit(
                    f"[run_multi] ERROR: another run_multi (SLURM job {job} on "
                    f"{where}, started {other.get('started', '?')}) is "
                    f"already driving {work_dir}. Wait for it, or cancel it "
                    f"first: scancel {job}"
                )
            if running is False:
                print(
                    f"[run_multi] the run_multi of SLURM job {job} (on {where}) "
                    "has ended without removing its marker (it was killed): "
                    "taking over",
                    flush=True,
                )
                where = host  # taken over below
        if pid and where and where != host and not job:
            # Another login node, no SLURM job: ask that node over ssh.
            alive = _remote_driver_alive(where, int(pid))
            if alive:
                sys.exit(
                    f"[run_multi] ERROR: another run_multi (pid {pid} on "
                    f"{where}, started {other.get('started', '?')}) is "
                    f"already driving {work_dir}. Wait for it, or stop it "
                    f"first: ssh {where} kill {pid}"
                )
            if alive is False:
                print(
                    f"[run_multi] the run_multi of {where} (pid {pid}) has "
                    "ended without removing its marker (it was killed): "
                    "taking over",
                    flush=True,
                )
                where = host
        if pid and where and where != host:
            check = (
                f"squeue -j {job}"
                if job
                else f"ssh {where} ps -p {pid}, or squeue --me for a "
                "controller job on that node"
            )
            sys.exit(
                f"[run_multi] ERROR: a run_multi on {where} (pid {pid}"
                + (f", SLURM job {job}" if job else "")
                + f", started {other.get('started', '?')}) is driving "
                f"{work_dir}, and "
                + ("SLURM" if job else f"ssh to {where}")
                + " could not tell whether it still is. If it is still running"
                f" ({check}), wait for it or "
                "cancel it; if not, delete "
                f"{marker} and start again."
            )
        if not _take_over_marker(marker, found, payload):
            sys.exit(
                "[run_multi] ERROR: another run_multi started at the same "
                f"time and is now driving {work_dir}"
            )

    def _release():
        """Remove the marker at exit, if it is still this driver's."""
        try:
            data = json.loads(marker.read_text())
            if data.get("pid") == me and data.get("host") == host:
                marker.unlink()
        except (OSError, ValueError):
            pass

    atexit.register(_release)
    return marker


def held_locks(state_dir: Path) -> list[Path]:
    """Snakemake's lock files for a run whose --directory is *state_dir*.

    Parameters
    ----------
    state_dir : Path
        The run's Snakemake directory.

    Returns
    -------
    list of Path
    """
    locks = Path(state_dir) / ".snakemake" / "locks"
    return sorted(locks.glob("*")) if locks.is_dir() else []


def _still_working(state_dir: Path, label: str) -> str | None:
    """Why the Snakemake of *state_dir* may still be at work, or None.

    Its SLURM jobs (named `pw-<label>_<uuid>`) still queued or running, or
    a snakemake process on this machine working in *state_dir* -- one left
    running when its run_multi was killed. Also a reason when neither can
    be checked.

    Parameters
    ----------
    state_dir : Path
        The run's Snakemake directory.
    label : str
        The segmentation's label name (its jobs' name prefix).

    Returns
    -------
    str or None
    """
    prefix = slurm_jobname_prefix(label) + "_"
    try:
        out = subprocess.run(
            ["squeue", "--me", "-h", "-o", "%j"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode != 0:
            return "SLURM could not be asked for its jobs"
        if any(n.strip().startswith(prefix) for n in out.stdout.splitlines()):
            return f"SLURM still lists {prefix}* jobs"
    except FileNotFoundError:
        pass  # no SLURM here: only local processes
    except (OSError, subprocess.SubprocessError):
        return "SLURM could not be asked for its jobs"
    try:
        out = subprocess.run(
            ["pgrep", "-af", "snakemake"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "its processes could not be listed"
    if str(state_dir) in out.stdout:
        return "a snakemake is still working there"
    return None


def release_stale_locks(state_dirs: list[tuple[Path, str]]) -> None:
    """Release the Snakemake locks a killed run left, before starting.

    Called once this run_multi is the only driver of the work_dir
    (:func:`claim_driver`), so a lock in one of its state directories is
    left over from a run that was killed -- unless that run's Snakemake or
    its jobs outlived it, which :func:`_still_working` checks. Snakemake's
    `--unlock` does the same: it deletes these files.

    Parameters
    ----------
    state_dirs : list of tuple
        `(state_dir, label)` per segmentation.
    """
    for state_dir, label in state_dirs:
        locks = held_locks(state_dir)
        if not locks:
            continue
        busy = _still_working(state_dir, label)
        if busy:
            print(
                f"[run_multi] {label}: Snakemake's lock kept ({busy})",
                flush=True,
            )
            continue
        for lock in locks:
            lock.unlink(missing_ok=True)
        print(
            f"[run_multi] {label}: released the lock left by a killed run",
            flush=True,
        )


def _resolve(path_str: str, *bases: Path) -> Path:
    """*path_str* as given if absolute, else under the first of *bases*
    holding it.

    Parameters
    ----------
    path_str : str
        A path, `~` expanded.
    *bases : Path
        The folders to look in, in order.

    Returns
    -------
    Path
        Under the first base when none holds it, so the error names it.
    """
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    for base in bases:
        if (base / path).exists():
            return base / path
    return bases[0] / path


def _config_bases(workflow_dir: Path) -> list[Path]:
    """Where a relative `--config` is looked for, in order.

    pixi runs a task from the workspace root (`workflow/`) whatever
    directory it was called from, and says which in `INIT_CWD`: so
    `pixi run multi-slurm --config my_multi.yaml` from a project folder
    finds the file there, while the shipped `config/multi.yaml` still
    resolves against `workflow/`.

    Parameters
    ----------
    workflow_dir : Path
        The workflow folder, the last place looked.

    Returns
    -------
    list of Path
    """
    bases = []
    for base in (os.environ.get("INIT_CWD"), os.getcwd(), workflow_dir):
        if base and Path(base) not in bases:
            bases.append(Path(base))
    return bases


def main() -> None:
    """Run every segmentation of a multi config, then the relations and the
    bundle (see `--help`).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/multi.yaml",
        help="multi-segmentation config YAML (default: config/multi.yaml). "
        "A relative path is looked for in the directory pixi was run from, "
        "then in workflow/; the configs it lists, next to it, then in "
        "workflow/. E.g. pixi run multi-slurm --config my_multi.yaml",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Snakemake --workflow-profile (e.g. profile/slurm); omit to run locally",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=8,
        help="local run: --cores (ignored with --profile)",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="pass -n -p to every Snakemake run; skips relations",
    )
    parser.add_argument(
        "--unlock",
        action="store_true",
        help=(
            "release stale Snakemake locks in every state directory this "
            "script manages, then exit. Needed after a run was killed or "
            "died: the lock is only released on a clean exit."
        ),
    )
    parser.add_argument(
        "--test-email",
        action="store_true",
        help=(
            "send one test message to the configured notify_email and report "
            "what happened, then exit. Separates 'the address never reached "
            "the config' from 'the mail was rejected downstream', which "
            "otherwise look identical: no email either way."
        ),
    )
    # None, not the defaults: a `relate:` block fills what no flag sets.
    parser.add_argument(
        "--relate-partition",
        help=(
            "SLURM partition for the relate step under --profile "
            f"(default: {RELATE_DEFAULTS['partition']}). Overrides `relate:` "
            "in the multi config."
        ),
    )
    parser.add_argument(
        "--relate-mem",
        help=(
            "srun --mem for the relate step under --profile "
            f"(default: {RELATE_DEFAULTS['mem']}). Overrides `relate:` in "
            "the multi config."
        ),
    )
    parser.add_argument(
        "--relate-cpus",
        type=int,
        help=(
            "srun --cpus-per-task for the relate step under --profile "
            f"(default: {RELATE_DEFAULTS['cpus']}). Overrides `relate:` in "
            "the multi config."
        ),
    )
    parser.add_argument(
        "--relate-time",
        type=int,
        help=(
            "srun --time in minutes for the relate step under --profile "
            f"(default: {RELATE_DEFAULTS['time']}). Each relation pair is "
            "its own SLURM job, so this bounds one relation, not the whole "
            "relations: list. Overrides `relate:` in the multi config."
        ),
    )
    parser.add_argument(
        "--bundle",
        dest="bundle_format",
        choices=("zip", "iso", "none"),
        help=(
            "after everything succeeds, pack the finished store into one "
            "file (default zip; none to skip). Overrides `bundle:` in the "
            "multi config. iso needs xorriso/genisoimage/mkisofs and mounts "
            "as a drive."
        ),
    )
    parser.add_argument(
        "--relate-qos",
        help=(
            "srun --qos for the relate step under --profile. Omit to let "
            "SLURM pick your account's default QOS for the partition -- set "
            "this explicitly if that default's MaxWall is shorter than "
            "--relate-time (sacctmgr -p show assoc/qos shows what's "
            "available, e.g. '1day', '1week'). Overrides `relate:` in the "
            "multi config."
        ),
    )
    args = parser.parse_args()

    workflow_dir = Path(__file__).resolve().parent.parent
    bases = _config_bases(workflow_dir)
    multi_cfg_path = _resolve(args.config, *bases)
    if not multi_cfg_path.is_file():
        looked = ", ".join(str(b / args.config) for b in bases)
        sys.exit(
            f"[run_multi] ERROR: --config {args.config} not found (looked at {looked})"
        )
    multi_cfg_path = multi_cfg_path.resolve()
    multi_cfg = _load_yaml(multi_cfg_path)
    # Paths in the multi config: next to it first, then workflow/.
    inner = (multi_cfg_path.parent, workflow_dir)

    seg_config_paths = [_resolve(c, *inner) for c in multi_cfg["segmentations"]]
    # What Snakemake will see: common, then each segmentation's config, then defaults.
    common_path = multi_cfg.get("common")
    common_path = _resolve(common_path, *inner) if common_path else None
    common_cfg = _load_yaml(common_path) if common_path else {}
    from _pw import with_defaults

    seg_cfgs = [
        with_defaults({**common_cfg, **_load_yaml(p)}) for p in seg_config_paths
    ]
    if args.test_email:
        sys.exit(_test_email(seg_cfgs[0]))

    work_dir = _validate_configs(seg_config_paths, seg_cfgs)
    # Each config on its own (every package it needs included: the jobs run
    # from this environment), before converting rather than in prepare.
    from _pw import validate_config

    invalid = False
    for path, cfg in zip(seg_config_paths, seg_cfgs):
        try:
            validate_config(cfg)
        except ValueError as exc:
            print(f"[run_multi] ERROR: {path.name}: {exc}", file=sys.stderr)
            invalid = True
    if invalid:
        sys.exit(1)
    review_rules = _review_rules(
        multi_cfg, [str(c.get("label_name")) for c in seg_cfgs]
    )
    image_store = f"{work_dir}/image.zarr"
    _level = int(seg_cfgs[0].get("level", 0))
    occupancy_store = f"{work_dir}/image.occupancy.zarr/{_level}"

    # Each phase has its own Snakemake state directory (and lock).
    state_dirs = [Path(work_dir) / ".snakemake_convert"] + [
        Path(cfg["work_dir"]) / cfg["label_name"] / ".snakemake"
        for cfg in seg_cfgs
    ]
    # One driver per work_dir, --unlock included.
    if not args.dry_run:
        claim_driver(work_dir, multi_cfg_path)
        if not args.unlock:
            release_stale_locks(
                list(
                    zip(
                        state_dirs,
                        ["convert"] + [cfg["label_name"] for cfg in seg_cfgs],
                    )
                )
            )

    if args.unlock:
        for state_dir in state_dirs:
            if not state_dir.exists():
                continue
            _run(
                _snakemake_cmd(
                    seg_config_paths[0],
                    workflow_dir=workflow_dir,
                    profile=args.profile,
                    cores=args.cores,
                    dry_run=False,
                    state_dir=state_dir,
                    extra=["--unlock"],
                    common=common_path,
                ),
                workflow_dir,
            )
        print("[run_multi] unlocked; re-run without --unlock", flush=True)
        return

    # Phase A: convert once (and build the occupancy map) before the configs run concurrently.
    root_file = zarr_root_file(seg_cfgs[0])
    rc = _run(
        _snakemake_cmd(
            seg_config_paths[0],
            workflow_dir=workflow_dir,
            profile=args.profile,
            cores=args.cores,
            dry_run=args.dry_run,
            state_dir=Path(work_dir) / ".snakemake_convert",
            targets=[
                f"{image_store}/{root_file}",
                # Private, always zarr v3 (see rules/common.smk).
                f"{occupancy_store}/zarr.json",
            ],
            jobname_prefix=slurm_jobname_prefix("convert"),
            common=common_path,
        ),
        workflow_dir,
        checked=True,
    )
    if rc != 0:
        print(
            "[run_multi] ERROR: conversion failed.\n"
            "  If the log says the directory cannot be locked, a previous run "
            "was killed rather than exiting cleanly; release it with:\n"
            f"      {Path(sys.argv[0]).name} --config {multi_cfg_path} --unlock",
            file=sys.stderr,
        )
        sys.exit(rc)

    # tile_shape "auto" differs per config (channels): pin one for all, so the label arrays match.
    tile_override = None
    if not args.dry_run and all(
        cfg.get("tile_shape", "auto") == "auto" for cfg in seg_cfgs
    ):
        channel_counts = {_tile_channels(cfg) for cfg in seg_cfgs}
        if len(channel_counts) > 1:
            tile_override = _resolve_shared_tile_shape(
                seg_cfgs, image_store, work_dir
            )

    # Phase B: every segmentation at once, each with its own state directory.
    def _launch(cfg_path, cfg):
        """Start one segmentation's Snakemake.

        Parameters
        ----------
        cfg_path : Path
            Its config.
        cfg : dict
            The config, loaded.

        Returns
        -------
        subprocess.Popen
        """
        cmd = _snakemake_cmd(
            cfg_path,
            workflow_dir=workflow_dir,
            profile=args.profile,
            cores=args.cores,
            dry_run=args.dry_run,
            state_dir=Path(cfg["work_dir"]) / cfg["label_name"] / ".snakemake",
            # Names the config in squeue, so concurrent runs are tellable apart.
            jobname_prefix=slurm_jobname_prefix(cfg["label_name"]),
            common=common_path,
            extra_configfiles=[tile_override] if tile_override else None,
        )
        print(f"[run_multi] $ {' '.join(cmd)}", flush=True)
        if args.dry_run:
            return subprocess.Popen(
                cmd,
                cwd=workflow_dir,
                env={**os.environ, "PATCHWORKS_MULTI": "1"},
            )
        import time

        run = Path(cfg["work_dir"]) / cfg["label_name"]
        proc = subprocess.Popen(
            cmd,
            cwd=workflow_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # Into a pipe, Python's stdout is block-buffered: lines in order.
            # Checked above: the side-by-side Snakemakes skip it (Snakefile).
            env={
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "PATCHWORKS_CONFIG_CHECKED": "1",
                # One report at the end, not one per segmentation.
                "PATCHWORKS_MULTI": "1",
            },
        )
        write_run_state(run, state="running", pid=proc.pid, started=time.time())
        copiers.append(tee_output(proc, run / SNAKEMAKE_OUT))
        return proc

    def _ended(i, code):
        """Record how a segmentation's Snakemake ended.

        Parameters
        ----------
        i : int
            The segmentation.
        code : int
            Its exit code.
        """
        if args.dry_run:
            return
        import time

        cfg = seg_cfgs[i]
        write_run_state(
            Path(cfg["work_dir"]) / cfg["label_name"],
            state="ok" if code == 0 else "failed",
            exit=code,
            ended=time.time(),
        )

    copiers: list = []

    # Labels deleted from image.zarr: clear their run directory and segment them again.
    for run in stale_runs(seg_cfgs, image_store):
        if args.dry_run:
            print(
                f"[run_multi] {run.name}: labels missing from the store; a "
                f"real run removes {run} and segments them again",
                flush=True,
            )
        else:
            print(
                f"[run_multi] {run.name}: labels missing from the store; "
                f"removing {run} to segment them again",
                flush=True,
            )
            shutil.rmtree(run)
    from _pw import (
        clear_preparation,
        finished_with_other_settings,
        stale_preparation,
    )

    # Prepared with other settings (Snakemake does not prepare again when a
    # config changes): prepare again, or 2-D tiles get segmented in 3-D.
    pinned = (
        yaml.safe_load(Path(tile_override).read_text()) if tile_override else {}
    )
    for cfg in seg_cfgs:
        changed = stale_preparation({**cfg, **(pinned or {})})
        if not changed:
            continue
        what = "; ".join(changed)
        if args.dry_run:
            print(
                f"[run_multi] {cfg['label_name']}: prepared with other "
                f"settings ({what}); a real run prepares it again",
                flush=True,
            )
        else:
            print(
                f"[run_multi] {cfg['label_name']}: prepared with other "
                f"settings ({what}): preparing it again",
                flush=True,
            )
            clear_preparation(cfg)
    # A finished run is not redone when the config changed since: warn, on
    # every launch (dry runs too). Deleting the label group is enough: the
    # run directory of labels missing from the store is cleared above.
    for cfg in seg_cfgs:
        changed = finished_with_other_settings({**cfg, **(pinned or {})})
        if changed:
            run = Path(cfg["work_dir"]) / cfg["label_name"]
            print(
                f"[run_multi] {cfg['label_name']}: finished with other "
                f"settings ({'; '.join(changed)}); its labels were NOT "
                f"redone. To segment again, delete the label group "
                f"{Path(image_store) / 'labels' / cfg['label_name']} (the "
                f"next run then clears {run})",
                flush=True,
            )
    problems = relation_problems(
        multi_cfg.get("relations") or [], seg_cfgs, image_store
    )
    if problems:
        for p in problems:
            print(f"[run_multi] ERROR: {p}", file=sys.stderr)
        sys.exit(1)

    # A config seeded by another's labels waits for it; the rest start at once.
    deps = {} if args.dry_run else seed_dependencies(seg_cfgs)
    for line in seed_plan(seg_cfgs, image_store):
        print(f"[run_multi] {line}", flush=True)
    status = run_after(
        [p.name for p in seg_config_paths],
        deps,
        lambda i: _launch(seg_config_paths[i], seg_cfgs[i]),
        # Seeds are usable once their labels are registered, before the
        # seam report and the object table that end their merge.
        ready=lambda j: label_ready(image_store, seg_cfgs[j]["label_name"]),
        on_exit=_ended,
    )
    for thread in copiers:
        thread.join(timeout=30)
    failed = [name for name, st in status if st != "ok"]
    for name, st in status:
        print(f"[run_multi] {name}: {st}", flush=True)
    # The merges registered their labels into one store at the same time,
    # and two finishing together can lose a name from the `labels` list.
    # Rebuilt here, before the exit of a failed run, so the names of the
    # merges that did succeed are kept.
    if not args.dry_run and Path(image_store).exists():
        from patchworks.plugins.ome_zarr import rebuild_labels_list

        rebuild_labels_list(image_store)

    if failed:
        print(
            f"[run_multi] ERROR: {len(failed)} config(s) failed: "
            f"{', '.join(failed)}; skipping relations.",
            file=sys.stderr,
        )
        locked = [
            p.name
            for p, cfg in zip(seg_config_paths, seg_cfgs)
            if p.name in failed
            and held_locks(
                Path(cfg["work_dir"]) / cfg["label_name"] / ".snakemake"
            )
        ]
        if locked:
            print(
                f"[run_multi] {', '.join(locked)}: its Snakemake directory is "
                "locked. If no other run of these configs is still going "
                "(pgrep -af snakemake; squeue -u $USER), the lock is left over "
                "from an interrupted run; release it with the same command "
                "plus --unlock:\n"
                f"      {Path(sys.argv[0]).name} --config {multi_cfg_path} --unlock",
                file=sys.stderr,
            )
        sys.exit(1)

    relations = multi_cfg.get("relations", [])
    relate = _relate_settings(multi_cfg, args)
    bundle = _bundle_settings(multi_cfg, args)
    if args.dry_run:
        if bundle["format"]:
            print(
                f"[run_multi] would bundle the store as .{bundle['format']} "
                "once everything is done"
            )
        return
    if review_rules:
        from patchworks._review import write_rules

        write_rules(image_store, review_rules)
    # A relation on labels a config failed to make is skipped, the others run.
    skipped = [
        rel
        for rel in relations
        if not (
            label_ready(image_store, rel["a"])
            and label_ready(image_store, rel["b"])
        )
    ]
    for rel in skipped:
        missing = [
            rel[side]
            for side in ("a", "b")
            if not label_ready(image_store, rel[side])
        ]
        print(
            f"[run_multi] ERROR: skipping relation {rel['a']} -> {rel['b']}: "
            f"no finished label image {', '.join(missing)} in "
            f"{image_store}/labels.",
            file=sys.stderr,
        )
    relations = [rel for rel in relations if rel not in skipped]

    def _finish():
        """Pack the store and exit; exit failed without packing when relations
        were skipped.
        """
        # Not bundled with relations missing: it would look complete.
        if skipped:
            sys.exit(1)
        _run_finish(
            work_dir,
            image_store,
            workflow_dir,
            relate if args.profile else None,
        )
        sys.exit(_run_bundle(image_store, workflow_dir, bundle, args.profile))

    if not relations:
        _finish()

    if args.profile:
        # One relate job per parent label image, reading it once for all its children.
        groups: dict[str, list[dict]] = {}
        for rel in relations:
            groups.setdefault(rel["b"], []).append(rel)
        group_rels = list(groups.values())

        def _launch_relation(i):
            """Start the relate job of one parent's relations.

            Parameters
            ----------
            i : int
                The parent's group of relations.

            Returns
            -------
            subprocess.Popen
            """
            cmd = _relate_cmd(
                group_rels[i],
                work_dir=work_dir,
                image_store=image_store,
                workflow_dir=workflow_dir,
                relate_partition=relate["partition"],
                relate_mem=relate["mem"],
                relate_cpus=relate["cpus"],
                relate_time=relate["time"],
                relate_qos=relate["qos"],
            )
            print(f"[run_multi] $ {' '.join(cmd)}", flush=True)
            return subprocess.Popen(cmd, cwd=workflow_dir)

        names = [
            f"{', '.join(r['a'] for r in g)} -> {g[0]['b']}" for g in group_rels
        ]
        group_of = {id(r): k for k, g in enumerate(group_rels) for r in g}
        rel_deps = {
            group_of[id(relations[i])]: group_of[id(relations[j])]
            for i, j in relation_dependencies(relations, review_rules).items()
            if group_of[id(relations[i])] != group_of[id(relations[j])]
        }
        for i, j in rel_deps.items():
            print(
                f"[run_multi] relate {names[i]} starts after {names[j]} "
                "(its position rule needs it)",
                flush=True,
            )
        # A failed dependency still lets the other run: its relation is
        # hours of work, and only the positions would be unknown.
        procs = run_after(
            names, rel_deps, _launch_relation, skip_after_failure=False
        )

        failed = [name for name, st in procs if st != "ok"]
        for name, st in procs:
            print(f"[run_multi] relate {name}: {st}", flush=True)
        if failed:
            print(
                f"[run_multi] ERROR: {len(failed)} relation(s) failed: "
                f"{', '.join(failed)}. Segmentations already succeeded, and "
                "any relation that did finish is written -- re-run with the "
                "same --config to retry just the ones still missing (already "
                "up-to-date workbooks are skipped, not recomputed).",
                file=sys.stderr,
            )
            # A run with failed relations is not bundled: it would look complete.
            sys.exit(1)
        _finish()

    from relate import run_relations

    # One after another here: the ones a position rule depends on first.
    waiting = relation_dependencies(relations, review_rules)
    run_relations(
        work_dir,
        image_store,
        order_relations(relations, waiting),
    )
    _finish()


if __name__ == "__main__":
    main()
