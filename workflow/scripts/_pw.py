"""Config glue for the patchworks Snakemake workflow.

The heavy lifting lives in patchworks' public API
(`spatial_tiles`/`create_stage`/`stage_tile`/`merge_tile_labels`);
these helpers only turn the Snakemake config into the right arguments.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import partial
from pathlib import Path

from patchworks import load_ome_zarr

# Built-in methods; any other is method: "custom".
KNOWN_METHODS = ("cellpose", "threshold", "custom")

#: Every setting a config may leave out, with its default. Only `input`
#: and `work_dir` are required; the example configs set little else.
DEFAULTS = {
    # conversion
    "sequence_pattern": None,  # a TIFF glob: regex with named axes
    "timepoint": None,  # of a time series: the one to segment, from 0
    "reuse_pyramid": False,  # .ims: copy its own pyramid
    "convert_chunks": None,
    "shard": False,  # true: far fewer files
    # "auto": labels as the store's (viewer for a new one), the image as
    # tiles; "viewer": both in planes of 512 x 512 in shards; "tiles": as
    # before 3.6
    "chunk_layout": "auto",
    "ngff_version": "auto",  # or "0.4" for older readers
    "compression": "zstd",
    # tiling
    "channel": 0,
    "level": 0,
    "tile_shape": "auto",  # or [z, y, x]
    "gpu_memory_gb": None,  # for "auto": the GPU's memory (default 8)
    "overlap": 0,  # halo per axis, about one object
    "skip_empty": True,
    "empty_threshold": None,  # None: Otsu
    "tiles_per_job": 4,
    # segmentation
    "label_name": "labels",
    "method": "cellpose",  # or "threshold", "custom"
    "normalize": "image",  # Cellpose: one intensity range for every tile
    "nuclei_channel": None,
    "seed_labels": None,
    # after segmenting
    "fill_holes": False,
    "open_radius": 0,
    "dilate": 0,
    "dilate_gpu": False,
    "min_volume": None,  # µm³
    "max_volume": None,
    # merge
    "stitch": "touch",  # or "iou"
    "iou_threshold": 0.5,
    "sequential_labels": True,
    "pyramid_levels": 5,
    "pyramid_downscale": 2,
    "shard_labels": False,
    "object_table": True,
    "table_channels": [],
    "merge_workers": None,
    "seam_report": True,
    # email
    "notify_email": "",
    "notify_events": ["finish", "error"],
}


#: The settings that decide a run's tiles and what each tile's labels are:
#: a run prepared with other values of any of them must be prepared again
#: (its tiles, or tiles already segmented, belong to the old ones).
PREPARED_KEYS = (
    "channel",
    "level",
    "tile_shape",
    "gpu_memory_gb",
    "overlap",
    "skip_empty",
    "empty_threshold",
    "tiles_per_job",
    "method",
    "normalize",
    "nuclei_channel",
    "seed_labels",
    "fill_holes",
    "open_radius",
    "dilate",
    "stitch",
    "connectivity",
    "cellpose",
    "custom",
    "denoise",
)


def prepared_settings(cfg: dict) -> dict:
    """The settings of *cfg* that decide its tiles (:data:`PREPARED_KEYS`).

    Recorded in `tiles.json` by prepare, to tell later whether the run was
    prepared with the config it now has.

    Parameters
    ----------
    cfg : dict
        A segmentation config; defaults are applied.

    Returns
    -------
    dict
        JSON-safe: what a `tiles.json` round trip gives back.
    """
    full = with_defaults(cfg)
    picked = {k: full.get(k) for k in PREPARED_KEYS}
    return json.loads(json.dumps(picked, sort_keys=True, default=str))


def _changes(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Each setting that differs between two sets of settings, dotted.

    Parameters
    ----------
    old, new : dict
        The settings before and now; nested dicts (a `cellpose:` block)
        are compared key by key.
    prefix : str, optional
        Put before each key (the enclosing keys, dotted).

    Returns
    -------
    list of str
        `"key: old -> new"`, sorted by key.

    Examples
    --------
    >>> _changes({"a": 1, "c": {"x": 1, "y": 2}}, {"a": 1, "c": {"x": 1}})
    ['c.y: 2 -> None']
    """
    out = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            out += _changes(a, b, f"{prefix}{key}.")
        else:
            out.append(f"{prefix}{key}: {a!r} -> {b!r}")
    return out


def preparation_changes(manifest: dict, cfg: dict) -> list[str]:
    """How *cfg* differs from the settings its run was prepared with.

    Snakemake's `--rerun-triggers mtime` does not prepare a run again when
    its config changes: a run first prepared with `do_3D: false` kept its
    2-D tiles (one plane of a quarter of a slide each) once the config said
    3-D, and Cellpose then took one such plane for a volume -- hours of
    work, then an out-of-memory error.

    Parameters
    ----------
    manifest : dict
        The run's `tiles.json`.
    cfg : dict
        The config it is about to run with.

    Returns
    -------
    list of str
        One line per setting that changed, e.g.
        `"cellpose.do_3D: False -> True"`; empty when it was prepared with
        these settings. A `tiles.json` from before the settings were
        recorded is checked for what can still be told: an explicit
        `tile_shape` other than its own, and one-plane tiles under 3-D
        Cellpose.

    Examples
    --------
    >>> m = {"tile_shape": [1, 24000, 18000]}
    >>> preparation_changes(m, {"method": "cellpose", "cellpose": {"do_3D": True}})
    ['cellpose.do_3D: tiles of one plane (prepared for 2-D), now 3-D']
    >>> m = {"settings": prepared_settings({"cellpose": {"do_3D": False}})}
    >>> preparation_changes(m, {"cellpose": {"do_3D": True}})
    ['cellpose.do_3D: False -> True']
    """
    saved = manifest.get("settings")
    if saved is not None:
        return _changes(saved, prepared_settings(cfg))
    changes = []
    tile = list(manifest.get("tile_shape") or [])
    wanted = cfg.get("tile_shape", "auto")
    if wanted not in ("auto", None, "") and list(wanted) != tile:
        changes.append(f"tile_shape: {tile} -> {list(wanted)}")
    cellpose_3d = cfg.get("method", "cellpose") == "cellpose" and bool(
        (cfg.get("cellpose") or {}).get("do_3D")
    )
    if cellpose_3d and len(tile) >= 3 and tile[0] == 1:
        changes.append(
            "cellpose.do_3D: tiles of one plane (prepared for 2-D), now 3-D"
        )
    return changes


def stale_preparation(cfg: dict) -> list[str]:
    """How an unfinished run's tiles differ from what *cfg* asks for.

    Parameters
    ----------
    cfg : dict
        A segmentation config (`work_dir`, `label_name`, ...), as the run
        will see it.

    Returns
    -------
    list of str
        The changed settings (:func:`preparation_changes`); empty when the
        run is not prepared yet, is finished (its labels are made: deleting
        them is how a segmentation is redone), or matches *cfg*.
    """
    run = Path(cfg["work_dir"]) / cfg.get("label_name", "labels")
    if (run / "labels.done").exists():
        return []
    try:
        manifest = json.loads((run / "tiles.json").read_text())
    except (OSError, ValueError):
        return []
    return preparation_changes(manifest, cfg)


def finished_with_other_settings(cfg: dict) -> list[str]:
    """How a finished run's saved settings differ from what *cfg* asks for.

    A finished run is never redone on its own (`stale_preparation` leaves it
    alone: deleting its labels is how a segmentation is redone), so a config
    fixed after the run -- the wrong `channel`, say -- changed nothing and
    said nothing. The caller warns with this list instead. `finish()` keeps
    `tiles.json`, so the settings the run was prepared with are still there.
    Only the settings that drive preparation are compared (`PREPARED_KEYS`):
    merge-time ones such as `min_volume` or `sequential_labels` are not
    saved, and a change to them goes unseen.

    Parameters
    ----------
    cfg : dict
        A segmentation config (`work_dir`, `label_name`, ...), as the run
        will see it.

    Returns
    -------
    list of str
        The changed settings (:func:`preparation_changes`); empty when the
        run is not finished (`stale_preparation` handles it then), has no
        readable `tiles.json`, or was made with these settings. Settings
        the run did not record are not compared, nor is an automatic
        `tile_shape` (the sizer's choice, not a setting).
    """
    run = Path(cfg["work_dir"]) / cfg.get("label_name", "labels")
    if not (run / "labels.done").exists():
        return []
    try:
        manifest = json.loads((run / "tiles.json").read_text())
    except (OSError, ValueError):
        return []
    saved = manifest.get("settings")
    if saved is None:
        return preparation_changes(manifest, cfg)
    # Nor a setting a later version stopped recording: it would read as
    # changed to None on every launch.
    saved = {k: v for k, v in saved.items() if k in PREPARED_KEYS}
    now = _only_saved(saved, prepared_settings(cfg))
    if cfg.get("tile_shape", "auto") in ("auto", None, ""):
        # The sizer chose that shape (and may choose another next launch,
        # or in a dry run): it was not a setting.
        now["tile_shape"] = saved.get("tile_shape")
    return _changes(saved, now)


def _only_saved(saved: dict, now: dict) -> dict:
    """The part of *now* whose keys *saved* also has, nested ones too.

    A key an older run did not record cannot be told apart from a default
    added since, so it is not a change.

    Parameters
    ----------
    saved : dict
        The settings a run was prepared with.
    now : dict
        The settings of the config it is about to run with.

    Returns
    -------
    dict
        *now* without the keys missing from *saved*.
    """
    out = {}
    for key, value in now.items():
        if key not in saved:
            continue
        old = saved[key]
        if isinstance(old, dict) and isinstance(value, dict):
            value = _only_saved(old, value)
        out[key] = value
    return out


def clear_preparation(cfg: dict) -> None:
    """Make a run prepare again: its tiles, and the batches segmented from
    them, go (prepare recreates the stage store or label group itself).

    Parameters
    ----------
    cfg : dict
        The segmentation config whose run it is.
    """
    import shutil

    label_name = cfg.get("label_name", "labels")
    run = Path(cfg["work_dir"]) / label_name
    (run / "tiles.json").unlink(missing_ok=True)
    (run / "stage.zarr.done").unlink(missing_ok=True)
    shutil.rmtree(run / "seg", ignore_errors=True)
    shutil.rmtree(parts_path(cfg["work_dir"], label_name), ignore_errors=True)
    shutil.rmtree(halo_path(cfg["work_dir"], label_name), ignore_errors=True)


def with_defaults(cfg: dict) -> dict:
    """*cfg* with every setting it leaves out taken from :data:`DEFAULTS`.

    Parameters
    ----------
    cfg : dict
        A segmentation config, as loaded.

    Returns
    -------
    dict
        A new dict; the defaults are deep-copied.
    """
    import copy

    return {**copy.deepcopy(DEFAULTS), **cfg}


class _Tee:
    """Write to several streams at once (e.g. the SLURM log and a file)."""

    def __init__(self, *streams):
        """Parameters
        ----------
        *streams
            The streams to write to, each with `write` and `flush`.
        """
        self._streams = streams

    def write(self, data):
        """Write *data* to every stream.

        Parameters
        ----------
        data : str
            The text.
        """
        for stream in self._streams:
            stream.write(data)

    def flush(self):
        """Flush every stream."""
        for stream in self._streams:
            stream.flush()


def start_log(path, *, append=True):
    """Tee stdout/stderr (and logging) into `path`.

    Captures prints, tracebacks and library logging into a file in the work
    directory, independent of the (often empty) SLURM job log. Line-buffered,
    so output up to a crash or OOM kill is preserved.

    Parameters
    ----------
    path : str or Path
        Log file to write. Parent directories are created.
    append : bool, optional
        Append to an existing log (keep retry history) instead of truncating.
        Default True.

    Returns
    -------
    TextIO
        The open log file (kept open for the lifetime of the process).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a" if append else "w", buffering=1)
    # The SLURM log too: not a terminal, so Python block-buffered it and it
    # trailed the real progress by many minutes (a merge looked hung).
    for stream in (sys.__stdout__, sys.__stderr__):
        try:
            getattr(stream, "reconfigure")(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    sys.stdout = _Tee(sys.__stdout__, handle)
    sys.stderr = _Tee(sys.__stderr__, handle)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    return handle


def _visible_gpu_count() -> int | None:
    """GPUs this process can see (`nvidia-smi -L`), None if unknown."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20
        ).stdout
    except Exception:  # no nvidia-smi: cannot tell
        return None
    return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def pin_slurm_gpus(environ=None, visible=None) -> str | None:
    """Keep a SLURM job on the GPUs it was given, when nothing else does.

    With CUDA_VISIBLE_DEVICES unset and no cgroup hiding the other cards,
    every job on a node runs on GPU 0, whatever SLURM assigned it: a
    PlantSeg job found 5.7 of 25.3 GB free before loading anything, and
    less with every attempt. SLURM still names the job's GPUs
    (SLURM_STEP_GPUS / SLURM_JOB_GPUS, physical indices): restrict CUDA to
    them -- but only when this process can see more GPUs than it was given.
    Otherwise the node isolates GPUs already, its own showing as index 0,
    and pinning a physical index would hide it. Must run before anything
    initialises CUDA (it reads the variable once).

    Parameters
    ----------
    environ : mapping, optional
        The environment to read and set (default `os.environ`).
    visible : int, optional
        How many GPUs this process sees (default: asked of nvidia-smi).

    Returns
    -------
    str or None
        What CUDA_VISIBLE_DEVICES was set to, or None.
    """
    environ = os.environ if environ is None else environ
    if environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return None
    for key in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        gpus = environ.get(key, "").strip()
        if gpus and gpus.lower() not in ("none", "(null)"):
            break
    else:
        return None
    count = _visible_gpu_count() if visible is None else visible
    if count is None or count <= len(gpus.split(",")):
        return None
    environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # nvidia-smi's (SLURM's) order
    environ["CUDA_VISIBLE_DEVICES"] = gpus
    return (
        f"CUDA_VISIBLE_DEVICES was unset and {count} GPUs were visible; "
        f"pinned to this job's {key}={gpus}"
    )


def open_image(work_dir, channel, level, nuclei_channel=None, seed_labels=None):
    """Open the converted image for segmentation.

    Parameters
    ----------
    work_dir : str or Path
        Workflow output directory containing `image.zarr`.
    channel : int or None
        Channel to select.
    level : int
        Pyramid level to read.
    nuclei_channel : int or None, optional
        Second channel to stack in front of *channel*, giving a
        `(2, z, y, x)` array whose leading axis is `[channel,
        nuclei_channel]`. This is Cellpose's cyto+nucleus pair (see
        `config/config_cyto.yaml`). `None` (default) returns the plain
        `(z, y, x)` single-channel array.
    seed_labels : str or None, optional
        Name of a label image already in the store (`labels/<name>`),
        stacked in second place instead of an intensity channel:
        `[channel, labels]`. Its level 0 must cover the same voxels as the
        image at *level* -- true when it was segmented at that level, as
        :func:`check_seed_labels` verifies. Each tile then carries the
        objects of that label image, global ids and all, for a method to
        grow from (see `seeds: "labels"` in the watershed and PlantSeg
        plugins).

    Returns
    -------
    da.Array
        The (lazy) image array.
    """
    path = str(Path(work_dir) / "image.zarr")
    if nuclei_channel is not None and seed_labels:
        raise ValueError(
            "nuclei_channel and seed_labels both stack a second channel; "
            "set one of them"
        )
    image = load_ome_zarr(path, channel=channel, level=level)
    if image.ndim > 3:
        raise ValueError(
            f"the image is {tuple(image.shape)} without its channels: a time "
            "series is segmented one timepoint at a time. Set `timepoint: 0` "
            "(and convert again), or run them all with `timepoints: all` in "
            "a batch (docs/guide/batch.md)"
        )
    if nuclei_channel is None and not seed_labels:
        return image

    import dask.array as da

    if seed_labels:
        seeds = load_ome_zarr(
            f"{path}/labels/{seed_labels}", channel=None, level=0
        )
        if tuple(seeds.shape) != tuple(image.shape):
            raise ValueError(
                f"seed_labels {seed_labels!r} is {tuple(seeds.shape)} but the "
                f"image at level {level} is {tuple(image.shape)}; segment "
                "both at the same level"
            )
        # One dtype for both (da.stack promotes): uint16 + uint32 labels ->
        # uint32, float32 + labels -> float64; ids stay exact either way.
        return da.stack([image, seeds.rechunk(image.chunks)], axis=0)

    if nuclei_channel == channel:
        raise ValueError(
            f"nuclei_channel ({nuclei_channel}) is the same as channel "
            f"({channel}); Cellpose would get the same image twice. Channel "
            "indices are 0-based."
        )
    # Two lazy reads of the same spatial box, stacked. The tiling stays
    # spatial -- stage_tile carries this axis through rather than tiling it.
    return da.stack(
        [image, load_ome_zarr(path, channel=nuclei_channel, level=level)],
        axis=0,
    )


def tile_channels(cfg) -> int:
    """How many channels a segment tile carries.

    2 with `nuclei_channel` or `seed_labels` (stacked on a leading axis),
    else 1. The tile sizer charges per channel.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    int
    """
    two = cfg.get("nuclei_channel") is not None or bool(cfg.get("seed_labels"))
    return 2 if two else 1


def sized_for_fallback_gpu(cfg) -> bool:
    """Whether `tile_shape: "auto"` falls back to an 8 GB GPU.

    Cellpose on the GPU without `gpu_memory_gb` (prepare, on a CPU node,
    cannot ask the segment GPU). Other methods are sized to the host's
    memory.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    bool
    """
    return (
        cfg.get("tile_shape", "auto") == "auto"
        and not cfg.get("gpu_memory_gb")
        and cfg.get("method", "cellpose") == "cellpose"
        and bool((cfg.get("cellpose") or {}).get("gpu", True))
    )


def resolve_tile_shape(cfg, image, work_dir) -> tuple[int, ...]:
    """The tile shape a run uses: the config's, or sized for its GPU.

    `"auto"` sizes the tile to the segment GPU's memory (`gpu_memory_gb`,
    from the config: prepare runs on a CPU node), charging per channel, and
    for Cellpose 3-D for the tile it resizes by the anisotropy.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    image : dask.array.Array
        The image as it will be tiled (its shape and dtype).
    work_dir : str or Path
        The run's work_dir: its `image.zarr`'s calibration gives Cellpose's
        anisotropy.

    Returns
    -------
    tuple of int
    """
    from patchworks import auto_tile_shape, auto_tile_shape_cellpose

    ts = cfg.get("tile_shape", "auto")
    if ts != "auto":
        return tuple(ts)
    gpu_gb = cfg.get("gpu_memory_gb")
    gpu_bytes = int(gpu_gb * 1024**3) if gpu_gb else None
    if gpu_bytes is None and sized_for_fallback_gpu(cfg):
        # prepare runs on a CPU node: no GPU to ask, so the sizer assumes
        # 8 GB -- small tiles, many jobs, on a larger GPU.
        logging.getLogger(__name__).warning(
            'tile_shape "auto" without gpu_memory_gb: sized for an 8 GB '
            "GPU. Set gpu_memory_gb to the segment GPU's memory (24 for an "
            "RTX 4090) for tiles that use it."
        )
        print(
            '[patchworks] tile_shape "auto" sized for an 8 GB GPU: set '
            "gpu_memory_gb to the segment GPU's memory for larger tiles",
            flush=True,
        )
    # A second channel doubles a tile's bytes.
    n_channels = tile_channels(cfg)
    if cfg.get("method", "cellpose") == "cellpose":
        cp = cfg["cellpose"]
        # Cellpose resizes z by the anisotropy: budget for the resized tile.
        anisotropy = cp.get("anisotropy")
        if anisotropy is None and cp.get("do_3D", False):
            from patchworks.plugins.cellpose import cellpose_anisotropy
            from patchworks.plugins.ome_zarr import read_pixel_size

            anisotropy = cellpose_anisotropy(
                read_pixel_size(
                    str(Path(work_dir) / "image.zarr"),
                    level=int(cfg.get("level", 0)),
                )
            )
        sizer = partial(
            auto_tile_shape_cellpose,
            do_3D=cp.get("do_3D", False),
            use_gpu=cp.get("gpu", True),
            diameter=cp.get("diameter"),
            gpu_memory=gpu_bytes,
            n_channels=n_channels,
            anisotropy=anisotropy,
            stitch_threshold=cp.get("stitch_threshold"),
        )
    else:
        sizer = partial(
            auto_tile_shape,
            use_gpu=gpu_bytes is not None,
            gpu_memory=gpu_bytes,
            n_channels=n_channels,
        )
    return tuple(int(t) for t in sizer(image.shape, image.dtype))


# overlap: "auto" -- from the size of the objects themselves.
OVERLAP_FALLBACK = 30
EXTENTS_FILE = "object_extents.json"  # in <work_dir>/<label_name>/


def object_extents(labels):
    """Each object's extent per axis (its bounding box), `(n, ndim)`.

    Objects touching the array's edge are left out: cut by it, their size
    is not known.

    Parameters
    ----------
    labels : array-like
        A label image (one tile).

    Returns
    -------
    np.ndarray
        int64.
    """
    import numpy as np
    from scipy import ndimage

    labels = np.asarray(labels)
    out = [
        [s.stop - s.start for s in sl]
        for sl in ndimage.find_objects(labels)
        if sl is not None
        and not any(
            s.start == 0 or s.stop == n for s, n in zip(sl, labels.shape)
        )
    ]
    return np.asarray(out, dtype=np.int64).reshape(-1, labels.ndim)


def overlap_from_extents(extents) -> list[int]:
    """The overlap for objects of these extents.

    Per axis, the larger ones (90th percentile) and a 10% margin -- so an
    object across a seam is seen whole by one of the two tiles.

    Parameters
    ----------
    extents : array-like
        `(n, ndim)` object extents, from :func:`object_extents`.

    Returns
    -------
    list of int
    """
    import numpy as np

    extents = np.asarray(extents)
    return [
        max(1, int(np.ceil(1.1 * np.percentile(extents[:, ax], 90))))
        for ax in range(extents.shape[1])
    ]


def resolve_overlap(cfg, ndim: int, tile_shape=None) -> tuple:
    """`overlap` as given, or for `"auto"` (or none) from the objects.

    1. this segmentation's object table, from an earlier run (its objects);
    2. the objects of the tiles tried with `check --sample` (saved in
       `<work_dir>/<label_name>/object_extents.json`);
    3. else :data:`OVERLAP_FALLBACK` on every axis.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    ndim : int
        The image's spatial axes.
    tile_shape : tuple of int, optional
        When given, an automatic overlap is capped at half the tile per axis
        (a halo as wide as the tile is refused): the tiles are then smaller
        than the objects, which the source says.

    Returns
    -------
    tuple
        `(overlap, where it came from)`.
    """
    import numpy as np

    spec = cfg.get("overlap", 0)
    if spec not in ("auto", None, ""):
        return spec, "the config"
    overlap, source = _auto_overlap(cfg, ndim)
    if tile_shape is not None:
        per_axis = [overlap] * ndim if np.isscalar(overlap) else list(overlap)
        capped = [
            min(int(o), max(0, int(t) // 2))
            for o, t in zip(per_axis, tile_shape)
        ]
        if capped != [int(o) for o in per_axis]:
            source += (
                f", capped at half the tile ({capped}): tiles smaller than the "
                "objects -- larger tiles stitch them better"
            )
        overlap = capped
    return overlap, source


def _auto_overlap(cfg, ndim: int) -> tuple:
    """The automatic overlap, from the objects (see :func:`resolve_overlap`).

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    ndim : int
        The image's spatial axes.

    Returns
    -------
    tuple
        `(overlap, where it came from)`.
    """
    import numpy as np

    work = Path(cfg["work_dir"])
    label = cfg.get("label_name", "labels")
    axes = "zyx"[-ndim:] if ndim <= 3 else None
    try:
        from patchworks._tables import read_columns

        cols = read_columns(work / "image.zarr" / "labels" / label, check=False)
        if axes and len(cols.get("label", [])):
            # bbox_max is inclusive: an object's size is max - min + 1.
            extents = np.stack(
                [
                    cols[f"bbox_max_{a}"] - cols[f"bbox_min_{a}"] + 1
                    for a in axes
                ],
                1,
            )
            return (
                overlap_from_extents(extents),
                f"the {len(extents):,} objects of an earlier run's table",
            )
    except Exception:  # noqa: BLE001 - no table (yet): the next source
        pass
    try:
        saved = json.loads((work / label / EXTENTS_FILE).read_text())
        extents = np.asarray(saved["extents"])
        if extents.size and extents.shape[1] == ndim:
            return (
                overlap_from_extents(extents),
                f"the {len(extents):,} objects of {saved.get('tiles', '?')} "
                "tried tile(s)",
            )
    except (OSError, ValueError, KeyError):
        pass
    cp = cfg.get("cellpose") or {}
    if cfg.get("method", "cellpose") == "cellpose" and cp.get("diameter"):
        # One object across, in y and x; z shortened by the anisotropy.
        d = float(cp["diameter"])
        z = d / float(cp.get("anisotropy") or _anisotropy(cfg) or 1.0)
        per_axis = [d] * ndim if ndim < 3 else [z] + [d] * (ndim - 1)
        overlap = [max(1, int(np.ceil(1.1 * v))) for v in per_axis]
        return overlap, f"cellpose.diameter {d:g}"
    return OVERLAP_FALLBACK, (
        f"no measurement yet ({OVERLAP_FALLBACK}): try a few tiles (check "
        "--sample, the launcher's Try it on a GPU) to size it from the objects"
    )


def _anisotropy(cfg) -> float | None:
    """z step over pixel size, from the converted image's calibration.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    float or None
        None when there is no image yet, or no calibration.
    """
    try:
        from patchworks.plugins.cellpose import cellpose_anisotropy
        from patchworks.plugins.ome_zarr import read_pixel_size

        return cellpose_anisotropy(
            read_pixel_size(
                str(Path(cfg["work_dir"]) / "image.zarr"),
                level=int(cfg.get("level", 0)),
            )
        )
    except Exception:  # noqa: BLE001 - no image yet: no anisotropy
        return None


def _job_end_time() -> float | None:
    """When this SLURM job's time runs out (seconds since the epoch), or
    None outside SLURM. `SLURM_JOB_END_TIME` where SLURM sets it, else
    from `squeue`."""
    import os
    import subprocess

    end = os.environ.get("SLURM_JOB_END_TIME")
    if end and end.isdigit():
        return float(end)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%L"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    # %L: time left, [days-]hours:minutes:seconds (or minutes:seconds).
    import time as _time

    days, _, clock = out.rpartition("-")
    parts = [int(p) for p in clock.split(":") if p.isdigit()]
    if not parts:
        return None
    seconds = 0
    for p in parts:
        seconds = seconds * 60 + p
    return _time.time() + seconds + int(days or 0) * 86400


def _device() -> str:
    """What the method will run on: the GPU (its name) or the CPU -- a try
    on the CPU is many times slower, worth knowing at once."""
    try:
        import torch

        if torch.cuda.is_available():
            return f"the GPU ({torch.cuda.get_device_name(0)})"
    except Exception:  # noqa: BLE001 - no torch, or no CUDA: the CPU
        pass
    return "the CPU (no GPU visible to this job)"


def check_overlap(overlap, tile_shape) -> None:
    """Refuse a halo as wide as the tile: it re-segments the neighbours.

    Parameters
    ----------
    overlap : sequence of int
        The halo per axis.
    tile_shape : sequence of int
        The tile shape.

    Raises
    ------
    ValueError
        When an axis's overlap is at least its tile extent.
    """
    for axis, (ov, extent) in enumerate(zip(overlap, tile_shape)):
        if ov >= extent:
            raise ValueError(
                f"overlap[{axis}]={ov} >= tile_shape[{axis}]={extent}: each "
                "tile would read past its neighbours. Use a per-axis overlap, "
                f"e.g. overlap: {list(max(1, t // 4) for t in tile_shape)}"
            )


def measured_fn(cfg, store: str, regions=None):
    """The per-tile function with what `prepare` measures over the image.

    Without the image-wide range and thresholds a try shows per-tile
    contrast, or a DoG threshold in raw counts, and judges settings the run
    would not use.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    store : str
        The converted `image.zarr`.
    regions : list of tuple of slice, optional
        The tiles with signal, to measure in; None for the whole image.

    Returns
    -------
    callable
        `(ndarray) -> ndarray`, as :func:`build_fn`'s.
    """
    image_range = None
    if uses_image_range(cfg):
        from patchworks import intensity_range

        chans = [cfg["channel"]]
        if cfg.get("nuclei_channel") is not None:
            chans.append(cfg["nuclei_channel"])
        image_range = [
            list(r)
            for r in intensity_range(
                store, chans, level=cfg["level"], regions=regions
            )
        ]
    return build_fn(
        cfg,
        intensity_range=image_range,
        kwargs_overrides=image_wide_kwargs(cfg, store, regions),
    )


def plan_run(
    cfg,
    sample: int = 0,
    preview: str | None = None,
    *,
    remember: bool = True,
    region=None,
    plane: int | None = None,
) -> dict:
    """What a run will do, from its converted image, without running it.

    The tiles prepare would make (the same sizing), how many hold signal
    (when the occupancy map is built: `convert` builds it), the GPU jobs,
    and the size of the result.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    sample : int, optional
        Run the method on this many real tiles (the first only loads the
        model) for a time per tile: run it where the jobs would run, on a
        GPU for a GPU method. 0 (default) runs nothing.
    preview : str, optional
        With *sample*, a PNG path: the last tile tried is drawn there, its
        middle plane and the objects found on it outlined.
    region : sequence of tuple of int, optional
        With *sample*, segment this part of the image (`(start, stop)` per
        axis) instead of the fullest tiles, to compare methods whose tiles
        differ on the same place.
    plane : int, optional
        With *preview*, the plane of the tile to draw; default the one with
        the most objects.
    remember : bool, optional
        Keep the objects' sizes for the run's `overlap: "auto"` (default);
        False when only trying other settings.

    Returns
    -------
    dict
        `shape`, `tile_shape`, `overlap` and its source, `grid`,
        `tiles`, `tiles_with_signal`, `gpu_jobs`, `tiles_per_job`,
        the sizes, and with *sample* the times, `gpu_hours` and the
        objects' extents.
    """
    import time

    import numpy as np
    from patchworks import (
        auto_empty_threshold,
        normalize_overlap,
        spatial_tiles,
        tile_occupancy,
    )

    work_dir = cfg["work_dir"]
    store = str(Path(work_dir) / "image.zarr")
    image = open_image(work_dir, cfg["channel"], cfg["level"])
    tile_shape = resolve_tile_shape(cfg, image, work_dir)
    spec, overlap_source = resolve_overlap(cfg, len(tile_shape), tile_shape)
    overlap = normalize_overlap(spec, len(tile_shape), tile_shape=tile_shape)
    check_overlap(overlap, tile_shape)
    tiles = spatial_tiles(image.shape, tile_shape)
    occupied = None
    filled = None  # how full each tile is (the occupancy map), for the try
    if not cfg.get("skip_empty", True):
        occupied = list(range(len(tiles)))
    else:
        try:
            threshold = cfg.get("empty_threshold")
            if threshold is None:
                threshold = auto_empty_threshold(
                    image, cfg["channel"], cfg["level"]
                )
            info = tile_occupancy(
                store,
                tile_shape,
                channel=cfg["channel"],
                threshold=threshold,
                level=cfg["level"],
            )
            occupied = [int(i) for i in np.flatnonzero(info["occupancy"])]
            if "filled" in info:
                filled = np.asarray(info["filled"]).ravel()
        except (FileNotFoundError, KeyError, ValueError) as exc:
            # No occupancy map yet: the run builds it.
            logging.getLogger(__name__).info("occupancy unknown: %s", exc)
    per_job = max(1, int(cfg.get("tiles_per_job", 1)))
    read = [
        min(t + 2 * o, n) for t, o, n in zip(tile_shape, overlap, image.shape)
    ]
    plan = {
        "label_name": cfg.get("label_name", "labels"),
        "shape": [int(n) for n in image.shape],
        "tile_shape": list(tile_shape),
        "overlap": list(overlap),
        "overlap_source": overlap_source,
        "grid": [-(-n // t) for n, t in zip(image.shape, tile_shape)],
        "tiles": len(tiles),
        "tiles_with_signal": None if occupied is None else len(occupied),
        "gpu_jobs": None if occupied is None else -(-len(occupied) // per_job),
        "tiles_per_job": per_job,
        "gpu_fallback": sized_for_fallback_gpu(cfg),
        "tile_read_bytes": int(np.prod(read))
        * image.dtype.itemsize
        * tile_channels(cfg),
        "labels_bytes_uncompressed": int(np.prod(image.shape)) * 4,
        "seconds_per_tile": None,
    }
    if sample <= 0:
        return plan
    pool = occupied if occupied else list(range(len(tiles)))
    if filled is not None and len(filled) == len(tiles):
        # The fullest tiles in this channel: a try on a tile at the edge of
        # the tissue shows mostly background, which tells nothing.
        pick = sorted(pool, key=lambda i: -float(filled[i]))[:sample]
    else:
        pick = [
            pool[int(i)]
            for i in np.linspace(0, len(pool) - 1, min(sample, len(pool)))
        ]
    regions = None if occupied is None else [tiles[i] for i in occupied]
    if region is not None:
        pick = [len(tiles)]
        tiles = [*tiles, tuple(slice(*map(int, r)) for r in region)]
    # The tile exactly as segment hands it to the method: the halo, and the
    # nuclei channel or seeds stacked on a leading axis.
    stacked = open_image(
        work_dir,
        cfg["channel"],
        cfg["level"],
        cfg.get("nuclei_channel"),
        cfg.get("seed_labels"),
    )
    lead = (slice(None),) if stacked.ndim > image.ndim else ()
    import sys

    label = cfg.get("label_name", "labels")

    def say(text):  # the try's progress, to its log (stdout is the report)
        """Log the try's progress (stdout is the report).

        Parameters
        ----------
        text : str
            The line.
        """
        print(f"[check] {label}: {text}", file=sys.stderr, flush=True)

    say(
        f"trying {len(pick)} tile(s) of {list(tile_shape)} (+ overlap "
        f"{list(overlap)}) on {_device()}; the first also loads the model"
    )
    fn = measured_fn(cfg, store, regions)
    times = []
    labels = None
    extents = []
    deadline = _job_end_time()
    for n, index in enumerate(pick, 1):
        # Another tile would not finish before the job's time runs out:
        # report the tiles done rather than be killed with nothing.
        if deadline and times:
            slowest = max(times)
            if time.time() + 1.5 * slowest + 60 > deadline:
                say(
                    f"stopping after {len(times)} tile(s): another would not "
                    "finish in the job's time"
                )
                break
        sl = tuple(
            slice(max(0, s.start - h), min(n, s.stop + h))
            for s, n, h in zip(tiles[index], image.shape, overlap)
        )
        block = np.asarray(stacked[lead + sl])
        started = time.perf_counter()
        labels = fn(block)
        times.append(time.perf_counter() - started)
        # The objects' sizes, for overlap "auto" (the whole block read: an
        # object cut by the tile's own edge is whole in its halo).
        if n == 1:  # the fullest: the one drawn
            shown = (index, sl, labels)
        found = object_extents(labels)
        if found.shape[1] == len(tile_shape):
            extents.append(found)
        say(
            f"tile {n}/{len(pick)} (#{index}): "
            f"{len(np.unique(np.asarray(labels))) - 1} object(s) in "
            f"{times[-1]:.1f} s"
        )
    if preview and labels is not None:
        index, sl, labels = shown
        # The tile without its halo, as the run keeps it.
        inner = tuple(
            slice(t.start - r.start, t.stop - r.start)
            for t, r in zip(tiles[index], sl)
        )
        tile_labels = np.asarray(labels)[inner]
        plan["preview"] = str(preview)
        plan["preview_tile"] = int(index)
        plan["preview_box"] = [[s.start, s.stop] for s in tiles[index]]
        plan["preview_objects"] = int(len(np.unique(tile_labels)) - 1)
        plan["preview_plane"] = write_preview(
            np.asarray(image[tiles[index]]), tile_labels, preview, plane
        )
    if extents:
        measured = np.concatenate(extents)
        if len(measured):
            plan["object_extent_p90"] = [
                int(np.percentile(measured[:, a], 90))
                for a in range(measured.shape[1])
            ]
            plan["suggested_overlap"] = overlap_from_extents(measured)
            # Kept for overlap "auto" in the run itself.
            where = Path(work_dir) / cfg.get("label_name", "labels")
            try:
                if remember:
                    where.mkdir(parents=True, exist_ok=True)
                    (where / EXTENTS_FILE).write_text(
                        json.dumps(
                            {"tiles": len(pick), "extents": measured.tolist()}
                        )
                    )
            except OSError:
                pass
    steady = times[1:] if len(times) > 1 else times
    per_tile = float(np.mean(steady))
    plan["seconds_per_tile"] = per_tile
    plan["sampled_tiles"] = len(times)
    if occupied is not None:
        plan["gpu_hours"] = per_tile * len(occupied) / 3600
        plan["hours_per_job"] = per_tile * per_job / 3600
    return plan


def write_preview(image, labels, path, plane=None) -> int | None:
    """A PNG of one tile: the image, and beside it the objects outlined.

    The image is stretched between its 1st and 99th percentiles; each
    object gets a colour of its own.

    Parameters
    ----------
    image : np.ndarray
        The tile, 2-D or 3-D.
    labels : np.ndarray
        Its labels.
    path : str or Path
        The PNG to write.
    plane : int, optional
        The plane of a 3-D tile to show; default the one with the most
        objects.

    Returns
    -------
    int or None
        For a 3-D tile, the plane shown; None for 2-D.
    """
    from PIL import Image
    from skimage.segmentation import find_boundaries

    import numpy as np

    if image.ndim == 2:
        plane = None
    elif plane is None:
        # The plane with the most objects (else the brightest): the middle
        # one may miss the signal.
        counts = [len(np.unique(labels[z])) for z in range(labels.shape[0])]
        if max(counts) > 1:
            # Among the planes that tie, the middle one: not an object's edge.
            best = [z for z, c in enumerate(counts) if c == max(counts)]
            plane = best[len(best) // 2]
        else:
            plane = int(np.argmax(image.reshape(image.shape[0], -1).mean(1)))
    if plane is not None:
        image, labels = image[plane], labels[plane]
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, (1, 99))
    gray = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)
    gray = (gray * 255).astype(np.uint8)
    left = np.repeat(gray[..., None], 3, axis=2)
    right = left.copy()
    # Two pixels wide, to stay visible on a 1024-pixel tile shown smaller.
    edges = find_boundaries(labels, mode="thick") & (labels > 0)
    ids = labels[edges].astype(np.uint64)
    # Hues spread by the golden ratio: neighbours rarely look alike.
    hue = (ids * 0.618033988749895) % 1.0
    colors = np.stack(
        [
            np.clip(np.abs(hue * 6 - 3) - 1, 0, 1),
            np.clip(2 - np.abs(hue * 6 - 2), 0, 1),
            np.clip(2 - np.abs(hue * 6 - 4), 0, 1),
        ],
        axis=1,
    )
    right[edges] = (colors * 255).astype(np.uint8)
    gap = np.full((gray.shape[0], 8, 3), 255, dtype=np.uint8)
    picture = Image.fromarray(np.concatenate([left, gap, right], axis=1))
    if picture.width > 2400:
        scale = 2400 / picture.width
        picture = picture.resize(
            (2400, max(1, round(picture.height * scale))), Image.NEAREST
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    picture.save(path)
    return plane


def fetch_models(cfg) -> str:
    """Download the model a config segments with, now.

    On a node with internet access (the login node), not the offline GPU
    nodes. Cellpose's weights go to `~/.cellpose`, PlantSeg's zoo U-Nets
    to `$PLANTSEG_HOME`; both on the shared home, where the segment jobs
    read them.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    str
        What was done, for the log.
    """
    method = cfg.get("method", "cellpose")
    if method == "cellpose":
        # The weights file only: loading the model takes gigabytes, and
        # this runs in the small controller job, once per segmentation.
        from patchworks.plugins.cellpose import fetch_weights

        model = cfg["cellpose"]["model"]
        return f"cached Cellpose model {model}: {fetch_weights(model)}"
    custom = cfg.get("custom") or {}
    if (
        method == "custom"
        and custom.get("module") == "patchworks.plugins.plantseg"
    ):
        kwargs = custom.get("kwargs") or {}
        model = kwargs.get("model", "generic_confocal_3D_unet")
        if kwargs.get("model_id") or kwargs.get("config_path"):
            return "PlantSeg model given by id or path: nothing to fetch"
        from patchworks.plugins.plantseg import fetch_model

        fetch_model(model)
        return f"cached PlantSeg model {model}"
    if (
        method == "custom"
        and custom.get("module") == "patchworks.plugins.stardist"
    ):
        from patchworks.plugins.stardist import DEFAULT_MODEL, fetch_model

        model = (custom.get("kwargs") or {}).get("model", DEFAULT_MODEL)
        fetch_model(model)
        return f"cached StarDist model {model}"
    return f"method {method!r}: no model to fetch"


def check_seed_labels(work_dir, cfg) -> None:
    """Fail early when `seed_labels` names labels that are not there yet.

    Run from `prepare`: under `run_multi` the config producing them has
    finished by then; run alone, its labels must already be in the store.

    Parameters
    ----------
    work_dir : str or Path
        The run's work_dir.
    cfg : dict
        The segmentation's config, defaults applied.

    Raises
    ------
    ValueError
        When the seed labels are missing or not finished.
    """
    name = cfg.get("seed_labels")
    if not name:
        return
    group = Path(work_dir) / "image.zarr" / "labels" / name
    if not group.exists():
        raise ValueError(
            f"seed_labels: {name!r} -- {group} does not exist. Segment it "
            "first (list both configs in a multi.yaml: run_multi runs the "
            "seeds' config before this one)."
        )
    # Finished, not merely there: unmerged tiles carry per-tile ids.
    import zarr
    from patchworks.plugins.ome_zarr import read_ngff_attr

    attrs = zarr.open_group(str(group), mode="r").attrs
    if not read_ngff_attr(attrs, "multiscales"):
        raise ValueError(
            f"seed_labels: {name!r} is still being made ({group} has no "
            "label pyramid yet: its merge has not finished). Wait for it -- "
            "run_multi starts this config once the one producing "
            f"{name!r} is done."
        )
    open_image(work_dir, cfg["channel"], cfg["level"], seed_labels=name)


def stage_path(work_dir, label_name):
    """Path of the staged-labels store for one segmentation run.

    Namespaced under `<work_dir>/<label_name>/` so two segmentations
    (different `label_name`) can target the same `work_dir` without
    colliding — see docs/guide/snakemake.md "Running two segmentations".

    Parameters
    ----------
    work_dir : str or Path
        Workflow output directory.
    label_name : str
        This run's `label_name` (from config).

    Returns
    -------
    str
        `<work_dir>/<label_name>/stage.zarr`.
    """
    return str(Path(work_dir) / label_name / "stage.zarr")


def parts_path(work_dir, label_name):
    """Where segment jobs keep each tile's object sums for the merge.

    The merge builds the object table from them instead of reading the
    labels again.

    Parameters
    ----------
    work_dir : str or Path
        The run's work_dir.
    label_name : str
        The segmentation's label name.

    Returns
    -------
    str
    """
    return str(Path(work_dir) / label_name / "parts")


def halos_needed(cfg, in_place, target_attrs):
    """Tell whether the merge about to run reads the halo files.

    Not when the stitching is not IoU, nor when an in-place merge already
    finished (its state is `done`: the merge only returns its count). Such a
    rerun happens when a job was killed inside `finish()`, after the halos
    were removed.

    Parameters
    ----------
    cfg : dict
        The run's config (`stitch` is read).
    in_place : bool
        Whether the merge rewrites the segmented store itself.
    target_attrs : dict
        The attributes of the array the in-place merge writes to.

    Returns
    -------
    bool
    """
    if cfg.get("stitch", "touch") != "iou":
        return False
    return not (
        in_place and target_attrs.get("patchworks_merge_state") == "done"
    )


def check_halos(halo_dir, label_counts):
    """Refuse an IoU merge whose halo files are gone.

    `merge_tile_labels` reads a missing halo file as "no halo" and falls back
    to the IoU of the two boundary slices: a different, worse stitching than
    the one the segment jobs prepared, and no message. Every tile with labels
    wrote its file (tiles without any need none), so a missing one means the
    halos were removed after the segmentation.

    Parameters
    ----------
    halo_dir : str or Path
        The directory of `<index>.npz` halo files (see `halo_path`).
    label_counts : dict
        The number of labels of each tile, by tile index.

    Raises
    ------
    RuntimeError
        When a tile with labels has no halo file.
    """
    missing = sorted(
        int(i)
        for i, n in label_counts.items()
        if n > 0 and not (Path(halo_dir) / f"{int(i)}.npz").exists()
    )
    if missing:
        raise RuntimeError(
            f"stitch: iou needs the halo files the segment jobs wrote to "
            f"{halo_dir}, but {len(missing)} tile(s) with labels have none "
            f"(first: {missing[:5]}). They were removed or never written, and "
            "merging without them would stitch differently from the first "
            "attempt. Segment again to write them, or set `stitch: touch` to "
            "merge without halos."
        )


def halo_path(work_dir, label_name):
    """Where segment jobs keep halo strips for `stitch: iou`.

    Beside the label group, never inside it: the label group is what gets
    exported, and these are scratch for the merge.

    Parameters
    ----------
    work_dir : str or Path
        The run's work_dir.
    label_name : str
        The segmentation's label name.

    Returns
    -------
    str
    """
    return str(Path(work_dir) / label_name / "halo")


def stage_trash_path(stage):
    """Where a stage store goes while it is being deleted.

    Beside it, in the same folder, so moving it there is one atomic rename.

    Parameters
    ----------
    stage : str or Path
        The stage store (`stage_path`).

    Returns
    -------
    str
        `<stage>.deleting`.
    """
    return f"{stage}.deleting"


def remove_stage(stage):
    """Delete a stage store and its marker, so a rerun never sees half of it.

    Deleting the store takes minutes on a parallel filesystem. Stopped
    part-way, it would leave a store that still exists but lost chunks,
    which read as 0: a rerun would merge it again over finished labels,
    whole tiles missing. So the store is first renamed (atomic) out of the
    way, then its marker goes, and only then is it deleted: whenever this is
    stopped, the stage store is either whole with its marker, or gone. Gone
    with the marker still there, the rerun finds the labels finished and
    finishes (`finish()` calls this again). The other order would leave,
    for a moment, a whole store without its marker, which Snakemake could
    take for an unprepared run. The merge deletes a leftover trash folder
    when it starts.

    Parameters
    ----------
    stage : str or Path
        The stage store (`stage_path`).
    """
    import shutil

    trash = stage_trash_path(stage)
    if os.path.exists(stage):
        # An earlier removal's leftovers, or the rename would fail.
        shutil.rmtree(trash, ignore_errors=True)
        os.rename(stage, trash)
    # The marker goes with the store, or a rerun would segment into a store
    # that no longer exists.
    Path(f"{stage}.done").unlink(missing_ok=True)
    shutil.rmtree(trash, ignore_errors=True)


def segment_progress_path(target_path, batch):
    """Per-tile checkpoint of one segment batch, kept *inside* the target.

    Inside, so it lives and dies with the tiles it vouches for: `prepare`
    recreates the target (stage store or label group) from scratch, which
    removes the checkpoint too. One kept anywhere else could outlive a wiped
    store and have a retry skip tiles whose data no longer exists.

    Parameters
    ----------
    target_path : str or Path
        The stage store or label group the batch writes into.
    batch : int
        The batch.

    Returns
    -------
    Path
    """
    return Path(target_path) / f".patchworks_segment_{int(batch)}.json"


def load_segment_progress(path, indices, tile_shape):
    """Tile label counts already staged by an earlier attempt of this batch.

    Parameters
    ----------
    path : str or Path
        The checkpoint (:func:`segment_progress_path`).
    indices : sequence of int
        The batch's tiles.
    tile_shape : sequence of int
        The tile shape.

    Returns
    -------
    dict of int to int
        Empty unless the checkpoint describes this exact batch (same tiles,
        same tile shape): anything else is stale.
    """
    try:
        saved = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if saved.get("indices") != list(indices) or saved.get("tile_shape") != list(
        tile_shape
    ):
        return {}
    return {int(k): int(v) for k, v in saved.get("counts", {}).items()}


def save_segment_progress(path, indices, tile_shape, counts):
    """Atomically record the tiles finished so far (write, then rename).

    Parameters
    ----------
    path : str or Path
        The checkpoint (:func:`segment_progress_path`).
    indices : sequence of int
        The batch's tiles.
    tile_shape : sequence of int
        The tile shape.
    counts : dict of int to int
        The finished tiles' label counts.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(
            {
                "indices": list(indices),
                "tile_shape": list(tile_shape),
                "counts": {str(k): int(v) for k, v in counts.items()},
            }
        )
    )
    os.replace(tmp, path)


def load_tiles_json(path):
    """Load the tile manifest written by `prepare_tiles.py`.

    Parameters
    ----------
    path : str or Path
        Path to `tiles.json`.

    Returns
    -------
    dict
        The manifest (`tile_shape`, `overlap`, `occupied` indices, …).
    """
    return json.loads(Path(path).read_text())


def merge_connectivity(cfg) -> int:
    """The neighbourhood a config labels with, so the merge joins tiles the
    same way.

    `custom: kwargs: connectivity` (the DoG plugin), else the top-level
    `connectivity` (the threshold method), else 1 (faces).

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    int
    """
    kwargs = (cfg.get("custom") or {}).get("kwargs") or {}
    if cfg.get("method") == "custom" and "connectivity" in kwargs:
        return int(kwargs["connectivity"])
    return int(cfg.get("connectivity", 1))


def _with_voxel_size(fn, kwargs, cfg):
    """Pass the image's calibration to a function that asks for it.

    A method that needs physical units -- a deconvolution's voxel sizes, a
    diameter in micrometers -- should not have them retyped into the config
    where they can drift away from the image. Any custom function that
    declares a `voxel_size` parameter gets `{"z": .., "y": .., "x": ..}`
    from the store's own NGFF calibration, unless the config sets it.

    Parameters
    ----------
    fn : callable
        The custom function (or its `patchworks_kwargs_target`).
    kwargs : dict
        The config's `custom.kwargs`.
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    dict
        *kwargs*, with `voxel_size` added; unchanged when the function does
        not take it, the config already supplied it, or the store carries no
        calibration.
    """
    import inspect

    if "voxel_size" in kwargs:
        return kwargs
    # A **kwargs passthrough names its real target (see dog.segment).
    target = getattr(fn, "patchworks_kwargs_target", fn)
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return kwargs
    if "voxel_size" not in params:
        return kwargs

    from patchworks.plugins.ome_zarr import read_pixel_size

    store = str(Path(cfg["work_dir"]) / "image.zarr")
    # The tiles fn sees come from `level`, so their voxels are that level's.
    calibration = read_pixel_size(store, level=int(cfg.get("level", 0)))
    if not calibration:
        logging.getLogger(__name__).warning(
            "%s takes voxel_size but %s carries no calibration; set the "
            "physical sizes in the config instead.",
            getattr(target, "__name__", target),
            store,
        )
        return kwargs
    return {**kwargs, "voxel_size": calibration}


def _unknown_kwargs(fn, provided, *, skip=()) -> list[str]:
    """Keys in *provided* that *fn* would reject, ignoring *skip*.

    Parameters
    ----------
    fn : callable
        The function.
    provided : iterable of str
        The keyword arguments a config gives it.
    skip : iterable of str, optional
        Keys never reported (filled in elsewhere).

    Returns
    -------
    list of str
        Empty when the signature can't be introspected (C extensions,
        `**kwargs`-only wrappers) rather than guessing.
    """
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return []
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return []
    return sorted(set(provided) - set(params) - set(skip))


def validate_config(cfg) -> None:
    """Reject config mistakes before any expensive step runs.

    Everything here used to surface much later and much more expensively: a
    misspelled `cellpose:` key was swept into `extra` and forwarded blind
    to `model.eval()`, so it failed in the first GPU job -- after convert
    and prepare had already run. `gpu_memory_gb: "auto"` was truthy, so
    `"auto" * 1024**3` tried to build a ~4 GB string.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Raises
    ------
    ValueError
        With every problem found, not just the first.
    """
    problems = []

    gpu_gb = cfg.get("gpu_memory_gb")
    if gpu_gb is not None and (
        isinstance(gpu_gb, bool)
        or not isinstance(gpu_gb, (int, float))
        or gpu_gb <= 0
    ):
        problems.append(
            f"gpu_memory_gb must be null or a positive number of GB (e.g. 24 "
            f'for an RTX 4090); got {gpu_gb!r}. Only tile_shape accepts "auto".'
        )

    ts = cfg.get("tile_shape", "auto")
    if isinstance(ts, str):
        if ts != "auto":
            problems.append(
                f'tile_shape must be "auto" or a list like [16, 1024, 1024]; '
                f"got {ts!r} (a bare string would be read character by "
                "character)"
            )
    elif ts is not None and not all(isinstance(v, int) and v > 0 for v in ts):
        problems.append(f"tile_shape must be positive integers; got {ts!r}")

    t = cfg.get("timepoint")
    if t is not None and (
        isinstance(t, bool) or not isinstance(t, int) or t < 0
    ):
        problems.append(f"timepoint must be null or a number from 0; got {t!r}")

    chans = cfg.get("table_channels")
    if chans is not None and (
        not isinstance(chans, list)
        or not all(
            isinstance(c, int) and not isinstance(c, bool) and c >= 0
            for c in chans
        )
    ):
        problems.append(
            f"table_channels must be a list of channel indices like [0, 2]; "
            f"got {chans!r}"
        )

    nuc = cfg.get("nuclei_channel")
    if nuc is not None:
        if isinstance(nuc, bool) or not isinstance(nuc, int):
            problems.append(
                "nuclei_channel must be null or a 0-based channel index "
                f"(e.g. 1); got {nuc!r}"
            )
        elif nuc == cfg.get("channel"):
            problems.append(
                f"nuclei_channel ({nuc}) is the same as channel; Cellpose "
                "would get the same image twice. Indices are 0-based."
            )
        if cfg.get("method", "cellpose") == "threshold":
            problems.append(
                'nuclei_channel has no meaning for method: "threshold", '
                "which segments a single channel"
            )

    problems.extend(_seed_labels_problems(cfg))
    problems.extend(_stitch_problems(cfg))

    min_volume = cfg.get("min_volume")
    if min_volume is not None and (
        isinstance(min_volume, bool)
        or not isinstance(min_volume, (int, float))
        or min_volume <= 0
    ):
        problems.append(
            "min_volume must be null or a positive number of micrometers³ "
            f"(e.g. 5.0); got {min_volume!r}"
        )

    max_volume = cfg.get("max_volume")
    if max_volume is not None and (
        isinstance(max_volume, bool)
        or not isinstance(max_volume, (int, float))
        or max_volume <= 0
    ):
        problems.append(
            "max_volume must be null or a positive number of micrometers³ "
            f"(e.g. 500.0); got {max_volume!r}"
        )

    if (
        isinstance(min_volume, (int, float))
        and not isinstance(min_volume, bool)
        and isinstance(max_volume, (int, float))
        and not isinstance(max_volume, bool)
        and max_volume <= min_volume
    ):
        problems.append(
            f"max_volume ({max_volume}) must be greater than min_volume "
            f"({min_volume}), or nothing would ever survive the filter"
        )

    ngff = cfg.get("ngff_version", "auto")
    if ngff not in (None, "auto", "0.4", "0.5"):
        extra = ""
        if str(ngff) == "0.6":
            extra = (
                " NGFF 0.6 is released but replaces `axes` with "
                "`coordinateSystems` and requires input/output on every "
                "coordinate transformation (RFC-5); no reader supports it "
                "yet, ome-zarr-py and napari included."
            )
        problems.append(
            f'ngff_version must be "auto", "0.4" or "0.5"; got {ngff!r}.{extra}'
        )
    elif str(ngff) == "0.4" and cfg.get("shard"):
        problems.append(
            'ngff_version "0.4" is defined over zarr v2, which has no '
            "sharding codec, so shard/shard_labels cannot take effect. Set "
            'shard: false, or use ngff_version "auto".'
        )

    layout = cfg.get("chunk_layout", "auto")
    if layout not in ("auto", "viewer", "tiles"):
        problems.append(
            f'chunk_layout must be "auto", "viewer" or "tiles"; got {layout!r}'
        )
    elif layout == "viewer" and str(ngff) == "0.4":
        problems.append(
            'chunk_layout "viewer" needs shards, which ngff_version "0.4" '
            '(zarr v2) has not: use ngff_version "auto", or chunk_layout '
            '"tiles"'
        )
    for key in ("shard", "shard_labels"):
        value = cfg.get(key)
        if value is None or isinstance(value, bool):
            continue
        if not (
            isinstance(value, (list, tuple))
            and value
            and all(
                isinstance(v, int) and not isinstance(v, bool) and v > 0
                for v in value
            )
        ):
            problems.append(
                f"{key} must be true, false, or an explicit shard shape as a "
                f"list of positive integers (e.g. [16, 512, 512]); got "
                f"{value!r}"
            )

    try:
        from patchworks._io import parse_compression

        parse_compression(cfg.get("compression", "zstd"))
    except ValueError as exc:
        problems.append(str(exc))

    stitch = cfg.get("stitch", "touch")
    if stitch not in ("touch", "iou"):
        problems.append(f'stitch must be "touch" or "iou"; got {stitch!r}')
    # Labelling and merging must agree on it, so it has one value per config.
    conn_kwarg = ((cfg.get("custom") or {}).get("kwargs") or {}).get(
        "connectivity"
    )
    for where, value in (
        ("connectivity", cfg.get("connectivity")),
        ("custom: kwargs: connectivity", conn_kwarg),
    ):
        if value is not None and value not in (1, 2, 3):
            problems.append(f"{where} must be 1, 2 or 3; got {value!r}")
    if (
        cfg.get("connectivity") is not None
        and conn_kwarg is not None
        and cfg["connectivity"] != conn_kwarg
    ):
        problems.append(
            f"connectivity {cfg['connectivity']!r} and custom: kwargs: "
            f"connectivity {conn_kwarg!r} disagree; set one"
        )
    thr = cfg.get("iou_threshold", 0.5)
    if not isinstance(thr, (int, float)) or not 0 < thr <= 1:
        problems.append(f"iou_threshold must be in (0, 1]; got {thr!r}")

    method = cfg.get("method", "cellpose")
    if method not in KNOWN_METHODS:
        listed = ", ".join(f'"{m}"' for m in KNOWN_METHODS)
        problems.append(f"method must be one of {listed}; got {method!r}")

    if method == "cellpose":
        cp = cfg.get("cellpose")
        if not isinstance(cp, dict):
            problems.append('method: "cellpose" needs a cellpose: block')
        else:
            problems.extend(_cellpose_problems(cp))
            tile = cfg.get("tile_shape", "auto")
            if (
                cp.get("stitch_threshold")
                and isinstance(tile, (list, tuple))
                and len(tile) == 3
                and tile[0] == 1
            ):
                problems.append(
                    "cellpose.stitch_threshold joins the planes of a tile, "
                    f"but tile_shape {list(tile)} has one: give it more, or "
                    'tile_shape: "auto"'
                )
    elif method == "custom":
        problems.extend(_custom_problems(cfg.get("custom")))
        module = (cfg.get("custom") or {}).get("module")
        if (
            module == "patchworks.plugins.stardist"
            and cfg.get("nuclei_channel") is not None
        ):
            problems.append(
                "StarDist segments one channel: set channel to the nuclei, "
                "and leave nuclei_channel out"
            )

    if cfg.get("normalize", "image") not in ("image", "tile"):
        problems.append(
            f'normalize: {cfg.get("normalize")!r} must be "image" or "tile"'
        )
    if cfg.get("denoise") is not None:
        problems.extend(_denoise_problems(cfg["denoise"]))
    problems.extend(environment_problems(cfg))

    if problems:
        raise ValueError("invalid config:\n  - " + "\n  - ".join(problems))


def _stitch_problems(cfg) -> list[str]:
    """A method that fills space needs `stitch: "iou"`.

    A watershed (or PlantSeg's partitioning) gives every voxel to some cell,
    so at a seam neighbouring cells always touch -- and `"touch"`
    stitching joins every pair of labels touching across a seam: measured
    on a 3 x 4 grid of cells cut by six tiles, 12 cells came out as 5. The
    plugin says so with `patchworks_stitch = "iou"` on its function.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    list of str
        The problems found.
    """
    if cfg.get("method") != "custom" or cfg.get("stitch", "touch") == "iou":
        return []
    spec = cfg.get("custom") or {}
    try:
        import importlib

        fn = getattr(
            importlib.import_module(spec["module"]),
            spec.get("function", "segment"),
        )
    except Exception:
        return []  # _custom_problems reports it
    if getattr(fn, "patchworks_stitch", None) != "iou":
        return []
    return [
        f"{spec['module']} fills space (every voxel goes to a cell), so "
        'neighbouring cells touch at every tile seam and stitch: "touch" '
        'would join them; set stitch: "iou" in this config (it needs '
        "overlap > 0)"
    ]


def _seed_labels_problems(cfg) -> list[str]:
    """Check `seed_labels`: a label image name, for a method that can grow
    from it (a custom function taking `seeds`).

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    list of str
        The problems found.
    """
    name = cfg.get("seed_labels")
    if name is None:
        return []
    if not isinstance(name, str) or not name or "/" in name:
        return [f"seed_labels must be the name of a label image; got {name!r}"]
    problems = []
    if name == cfg.get("label_name"):
        problems.append(f"seed_labels {name!r} is this config's own label_name")
    if cfg.get("nuclei_channel") is not None:
        problems.append(
            "nuclei_channel and seed_labels both stack a second channel onto "
            "each tile; set one (seed_labels: the objects themselves, "
            "nuclei_channel: an intensity image to find them in)"
        )
    if cfg.get("method", "cellpose") != "custom":
        problems.append(
            'seed_labels needs method: "custom" with a function that takes '
            "seeds (patchworks.plugins.watershed or .plantseg)"
        )
        return problems
    spec = cfg.get("custom") or {}
    try:
        import importlib
        import inspect

        fn = getattr(
            importlib.import_module(spec["module"]),
            spec.get("function", "segment"),
        )
        target = getattr(fn, "patchworks_kwargs_target", fn)
        takes = "seeds" in inspect.signature(target).parameters
    except Exception:
        return problems  # _custom_problems reports an unimportable module
    if not takes:
        problems.append(
            f"seed_labels: {spec['module']} takes no `seeds` argument, so it "
            "would treat the label image as a second intensity channel"
        )
    elif (spec.get("kwargs") or {}).get("seeds", "labels") != "labels":
        problems.append(
            "seed_labels hands each tile labels, but custom.kwargs.seeds is "
            f'{spec["kwargs"]["seeds"]!r}; drop it (it is set to "labels")'
        )
    return problems


def has_module(name: str) -> bool:
    """Whether *name* is importable here, without importing it.

    Parameters
    ----------
    name : str
        A module, e.g. `"cupy"`.

    Returns
    -------
    bool
    """
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def environment_problems(cfg) -> list[str]:
    """Packages the config needs that this environment does not have.

    A custom function lists them in `patchworks_requires`: `{module:
    hint}`, or a function of its kwargs returning one (cupy only with
    `use_gpu`). `denoise:` needs CAREamics, `dilate_gpu` cupy. Only the
    import specs are looked up -- nothing is imported, so this is cheap
    enough for run_multi to check every config before converting, where a
    missing PlantSeg used to surface as an ImportError in the first GPU job.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    list of str
        One line per missing package, with how to install it.
    """
    import importlib

    needs: dict[str, str] = {}
    if cfg.get("method", "cellpose") == "cellpose":
        model = str((cfg.get("cellpose") or {}).get("model", ""))
        if model.startswith("cpdino"):
            needs["dinov3"] = (
                f"Cellpose's {model} is built on DINOv3, in its own "
                "environment: pixi run -e cellpose4-dino ..."
            )
    if cfg.get("method") == "custom":
        spec = cfg.get("custom") or {}
        try:
            fn = getattr(
                importlib.import_module(spec["module"]),
                spec.get("function", "segment"),
            )
            requires = getattr(fn, "patchworks_requires", None) or {}
            if callable(requires):
                requires = requires(dict(spec.get("kwargs") or {}))
            needs.update(requires)
        except Exception:
            pass  # _custom_problems reports an unimportable module
    if cfg.get("dilate_gpu"):
        needs["cupy"] = (
            "dilate_gpu: true needs cupy: pixi run -e cuda12 ... (or -e "
            "cuda13, -e plantseg)"
        )
    if cfg.get("denoise"):
        needs["careamics"] = (
            "CAREamics is in the careamics environment: pixi run -e "
            "careamics ... (-e plantseg-careamics with PlantSeg)"
        )
    problems = []
    for module, hint in needs.items():
        if not has_module(module):
            problems.append(
                f"{cfg.get('label_name', 'this config')} needs {module!r}, "
                f"which this environment does not have. {hint}"
            )
    return problems


#: Keys of the optional `denoise:` block (patchworks.plugins.careamics).
DENOISE_KEYS = (
    "model",
    "nuclei_model",
    "tile_size",
    "tile_overlap",
    "batch_size",
)


def _denoise_problems(spec) -> list[str]:
    """Check the `denoise:` block: known keys, model files that exist.

    Checked here, on the prepare node, so a typo'd path fails in seconds
    rather than on every GPU job. CAREamics itself is not imported: the
    prepare environment need not have PyTorch.

    Parameters
    ----------
    spec : dict
        The `denoise:` block.

    Returns
    -------
    list of str
        The problems found.
    """
    if not isinstance(spec, dict) or not spec.get("model"):
        return [
            "denoise: needs a model, e.g. denoise: {model: n2v.ckpt} "
            "(train one with `patchworks denoise-train`)"
        ]
    problems = []
    unknown = sorted(set(spec) - set(DENOISE_KEYS))
    if unknown:
        problems.append(
            f"unknown denoise keys {unknown}; known: {list(DENOISE_KEYS)}"
        )
    for key in ("model", "nuclei_model"):
        path = spec.get(key)
        if path and not Path(path).exists():
            problems.append(f"denoise.{key} {path!r} does not exist")
    for key in ("tile_size", "tile_overlap"):
        value = spec.get(key)
        if value is not None and not (
            isinstance(value, list)
            and value
            and all(isinstance(v, int) and v > 0 for v in value)
        ):
            problems.append(
                f"denoise.{key} must be a list of positive ints like "
                f"[16, 256, 256]; got {value!r}"
            )
    return problems


def _cellpose_problems(cp: dict) -> list[str]:
    """Unknown keys in the `cellpose:` block, checked against model.eval.

    Parameters
    ----------
    cp : dict
        The `cellpose:` block.

    Returns
    -------
    list of str
        The problems found; none when Cellpose or its weights are not here
        to check against.
    """
    problems = _cellpose_model_problems(cp)
    threshold = cp.get("stitch_threshold")
    if threshold:
        if cp.get("do_3D"):
            problems.append(
                "cellpose.stitch_threshold joins planes segmented one by one "
                "and do_3D segments in 3-D: set do_3D: false, or drop "
                "stitch_threshold"
            )
        if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
            problems.append(
                "cellpose.stitch_threshold must be above 0 and at most 1; "
                f"got {threshold!r}"
            )
    known = ("model", "diameter", "do_3D", "gpu")
    extra = {k: v for k, v in cp.items() if k not in known}
    if not extra:
        return problems
    try:
        from patchworks.plugins.cellpose import _get_model
    except ImportError:
        return problems
    try:
        model = _get_model({"model": cp.get("model", "cyto3"), "gpu": False})
    except Exception:
        # Weights unavailable here (fetch_model runs separately); skip rather
        # than fail a config that may be perfectly fine.
        return problems
    unknown = _unknown_kwargs(
        model.eval, extra, skip=("channels", "channel_axis", "fragments")
    )
    if unknown:
        problems.append(
            f"unknown cellpose: key(s) {unknown} -- these are forwarded to "
            "model.eval(), which does not accept them"
        )
    return problems


def _cellpose_model_problems(cp: dict) -> list[str]:
    """Reject a model name the installed Cellpose would silently substitute.

    Cellpose 4 renamed the pretrained models outright, and does not raise on
    an unknown name -- it logs and loads its default instead. A v3 name
    (`cyto3`) left in a config against a v4 install therefore segments
    every tile with the wrong model, silently. A path is left alone: that is
    a custom-trained model, which no name list can vouch for.

    Parameters
    ----------
    cp : dict
        The `cellpose:` block.

    Returns
    -------
    list of str
        The problems found.
    """
    name = cp.get("model", "cyto3")
    if not isinstance(name, str) or Path(name).exists():
        return []
    try:
        from patchworks.plugins.cellpose import available_models
    except ImportError:
        return []
    names = available_models()
    if not names or name in names:
        return []
    listed = ", ".join(f'"{n}"' for n in names)
    return [
        f"cellpose.model {name!r} is not available in the installed Cellpose "
        f"(it offers {listed}). Cellpose would fall back to its default "
        "model and log a warning rather than fail, so every tile would be "
        "segmented with a model you did not choose. Pick one of the above, "
        "give a path to a custom-trained model, or install the Cellpose "
        'major version that has it (the workflow ships "cellpose3" and '
        '"cellpose4" pixi environments).'
    ]


def _custom_problems(spec) -> list[str]:
    """Check a `custom:` spec resolves and its kwargs match the target.

    Parameters
    ----------
    spec : dict
        The `custom:` block: `module`, `function`, `kwargs`.

    Returns
    -------
    list of str
        The problems found.
    """
    if not isinstance(spec, dict) or "module" not in spec:
        return ['method: "custom" needs a custom: block with a module']
    import importlib

    try:
        module = importlib.import_module(spec["module"])
    except ImportError as exc:
        return [f"custom.module {spec['module']!r} is not importable: {exc}"]
    name = spec.get("function", "segment")
    fn = getattr(module, name, None)
    if fn is None:
        return [f"{spec['module']}.{name} does not exist"]
    # A `**kwargs` passthrough accepts anything, so check the function it
    # actually forwards to when the plugin names one.
    target = getattr(fn, "patchworks_kwargs_target", fn)
    unknown = _unknown_kwargs(target, spec.get("kwargs") or {})
    if unknown:
        return [f"unknown custom.kwargs {unknown} for {spec['module']}.{name}"]
    return []


def uses_image_range(cfg) -> bool:
    """Whether tiles are scaled with one image-wide intensity range.

    Cellpose otherwise stretches every tile from its own percentiles, so
    neighbouring tiles get different contrast and cells are cut at the
    seams. On by default for `method: "cellpose"`; `normalize: "tile"`
    (or an explicit `cellpose.normalize`) keeps Cellpose's own.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.

    Returns
    -------
    bool
    """
    if cfg.get("method", "cellpose") != "cellpose":
        return False
    if "normalize" in (cfg.get("cellpose") or {}):
        return False
    return cfg.get("normalize", "image") == "image"


#: Plugins whose per-tile values are measured once for the image instead.
IMAGE_WIDE_PLUGINS = (
    "patchworks.plugins.watershed",
    "patchworks.plugins.plantseg",
    "patchworks.plugins.dog",
    "patchworks.plugins.stardist",
)


def image_wide_kwargs(cfg, store, regions=None) -> dict:
    """Values the membrane plugins would decide per tile, measured once.

    Decided per tile, they change at every seam with the tile's content:
    `foreground: "otsu"` and an unset `nuclei_threshold` (Otsu of the
    tile), PlantSeg's standardization (the tile's mean and std), and the
    scale of the DoG threshold (the channel's intensity range). Each is
    measured on full-resolution crops of the tiles being segmented instead.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    store : str
        The converted image.
    regions : sequence of tuple of slice, optional
        The tiles being segmented, where the crops are taken; None places
        them at random.

    Returns
    -------
    dict
        `custom.kwargs` overrides, e.g. `{"foreground": 812.5,
        "intensity_stats": [640.2, 211.7]}`; empty when none apply.
    """
    import importlib
    import inspect

    import numpy as np

    from patchworks._intensity import (
        intensity_range,
        intensity_stats,
        otsu_threshold,
    )

    spec = cfg.get("custom") or {}
    if (
        cfg.get("method") != "custom"
        or spec.get("module") not in IMAGE_WIDE_PLUGINS
    ):
        return {}
    fn = getattr(
        importlib.import_module(spec["module"]), spec.get("function", "segment")
    )
    params = inspect.signature(
        getattr(fn, "patchworks_kwargs_target", fn)
    ).parameters
    given = spec.get("kwargs") or {}

    def value(name):
        """A keyword argument's value: the config's, else its default.

        Parameters
        ----------
        name : str
            The keyword argument.

        Returns
        -------
        object
            None when the function has no such parameter.
        """
        if name in given:
            return given[name]
        return params[name].default if name in params else None

    def sigma_px(name):
        """A sigma keyword argument in pixels (converted from µm when
        `sigma_units` is `"um"`).

        Parameters
        ----------
        name : str
            The keyword argument, e.g. `"foreground_sigma"`.

        Returns
        -------
        list of float or float
        """
        sigma = np.asarray(value(name) or 0.0, dtype=float)
        if value("sigma_units") == "um":
            from patchworks.plugins.ome_zarr import read_pixel_size

            cal = read_pixel_size(store, level=int(cfg.get("level", 0)))
            ndim = 3 if sigma.ndim == 0 else sigma.size
            sizes = np.array([cal.get(a, 1.0) for a in "zyx"[-ndim:]])
            sigma = sigma / sizes
        return sigma.tolist()

    sampling = {"level": int(cfg.get("level", 0)), "regions": regions}
    out = {}
    if value("foreground") == "otsu":
        out["foreground"] = otsu_threshold(
            store,
            cfg["channel"],
            sigma=sigma_px("foreground_sigma"),
            **sampling,
        )
    seeded_by_stain = cfg.get("nuclei_channel") is not None and not cfg.get(
        "seed_labels"
    )
    if (
        seeded_by_stain
        and "nuclei_threshold" in params
        and value("nuclei_threshold") is None
    ):
        out["nuclei_threshold"] = otsu_threshold(
            store,
            cfg["nuclei_channel"],
            sigma=sigma_px("nuclei_sigma"),
            **sampling,
        )
    if "intensity_stats" in params and value("intensity_stats") is None:
        out["intensity_stats"] = list(
            intensity_stats(store, cfg["channel"], **sampling)
        )
    if "intensity_range" in params and value("intensity_range") is None:
        out["intensity_range"] = list(
            intensity_range(
                store, cfg["channel"], percentiles=(1.0, 99.9), **sampling
            )[0]
        )
    return out


def build_fn(cfg, intensity_range=None, kwargs_overrides=None):
    """Build the per-tile segmentation function from the config.

    Parameters
    ----------
    cfg : dict
        Snakemake config. `method` selects `"cellpose"` (default), a simple
        `"threshold"` (testing / no-GPU), or `"custom"` to import your own
        function (`cfg["custom"] = {module, function, kwargs}`). Optional
        `cfg["dilate"]`: int, pixels to grow labels by after segmentation
        (via `patchworks.dilate_labels`), applied regardless of `method`.
        Omitted/0 disables dilation. `cfg["dilate_gpu"]`: bool, dilate via
        cupyx instead of scipy (default `False`); only takes effect when
        `dilate` is set, and needs a GPU allocated for the segment job
        (independent of whether `method` itself uses one). Optional
        `cfg["denoise"]`: `{model, nuclei_model, ...}`, denoise every
        tile with CAREamics before segmenting it
        (:func:`patchworks.plugins.careamics.denoise_fn`).

    intensity_range : list, optional
        One `(low, high)` per channel the tile carries, measured once over
        the image by `prepare` (:func:`uses_image_range`). Cellpose then
        scales every tile alike instead of from its own percentiles.
    kwargs_overrides : dict, optional
        `custom.kwargs` values resolved once by `prepare`
        (:func:`image_wide_kwargs`), e.g. a per-tile `"otsu"` replaced by
        the image's own Otsu threshold.

    Returns
    -------
    callable
        `(ndarray) -> ndarray` returning integer labels.
    """
    if kwargs_overrides:
        # Values prepare measured once for the image (image_wide_kwargs).
        custom = dict(cfg["custom"])
        custom["kwargs"] = {**(custom.get("kwargs") or {}), **kwargs_overrides}
        cfg = {**cfg, "custom": custom}
    fn = _build_method_fn(cfg, intensity_range)

    # Pre-processing: denoise each tile before the method sees it.
    if cfg.get("denoise"):
        from patchworks.plugins.careamics import denoise_fn

        spec = dict(cfg["denoise"])
        spec.setdefault(
            "two_channel",
            bool(
                cfg.get("nuclei_channel") is not None or cfg.get("seed_labels")
            ),
        )
        fn = denoise_fn(fn, spec.pop("model"), **spec)

    # Post-processing, in order: fill holes, cut spurs, then grow.
    holes = cfg.get("fill_holes")
    if holes:
        from patchworks import fill_holes

        fn = fill_holes(fn, per_plane=holes == "per_plane")
    if cfg.get("open_radius"):
        from patchworks import open_labels

        fn = open_labels(fn, radius=int(cfg["open_radius"]))

    dilate = cfg.get("dilate")
    if dilate:
        from patchworks import dilate_labels

        fn = dilate_labels(
            fn, iterations=dilate, use_gpu=cfg.get("dilate_gpu", False)
        )

    return fn


def _build_method_fn(cfg, intensity_range=None):
    """Build the per-tile segmentation function for `cfg["method"]`.

    Parameters
    ----------
    cfg : dict
        The segmentation's config, defaults applied.
    intensity_range : sequence of (float, float), optional
        The image-wide intensity range per channel, for Cellpose's
        normalisation (see :func:`uses_image_range`); None leaves Cellpose
        its own per-tile percentiles.

    Returns
    -------
    callable
        `(ndarray) -> ndarray` returning integer labels.
    """
    method = cfg.get("method", "cellpose")  # see KNOWN_METHODS
    if method == "custom":
        # A user's function: custom: {module, function, kwargs}, importable on
        # the compute nodes.
        import importlib

        spec = cfg["custom"]
        fn = getattr(
            importlib.import_module(spec["module"]),
            spec.get("function", "segment"),
        )
        kwargs = dict(spec.get("kwargs") or {})
        kwargs = _with_voxel_size(fn, kwargs, cfg)
        if cfg.get("connectivity") is not None and "connectivity" not in kwargs:
            import inspect

            target = getattr(fn, "patchworks_kwargs_target", fn)
            try:
                if "connectivity" in inspect.signature(target).parameters:
                    kwargs["connectivity"] = int(cfg["connectivity"])
            except (TypeError, ValueError):
                pass
        if cfg.get("seed_labels"):
            # The tile's second channel is a label image, not intensities.
            kwargs.setdefault("seeds", "labels")
        return partial(fn, **kwargs) if kwargs else fn

    if method == "threshold":
        conn = merge_connectivity(cfg)

        def fn(tile):
            """Otsu threshold, connected components: `method: "threshold"`.

            Parameters
            ----------
            tile : np.ndarray
                The tile.

            Returns
            -------
            np.ndarray
                int32 labels.
            """
            from scipy.ndimage import generate_binary_structure, label
            from skimage.filters import threshold_otsu

            thr = (
                threshold_otsu(tile)
                if tile.max() > tile.min()
                else float("inf")
            )
            # The same neighbourhood the merge joins tiles by: skimage's
            # default (corners) against the merge's faces split objects
            # crossing a tile boundary diagonally.
            structure = generate_binary_structure(
                tile.ndim, min(conn, tile.ndim)
            )
            return label(tile > thr, structure=structure)[0].astype("int32")

        return fn

    if method == "cellpose":
        from patchworks.plugins.cellpose import cellpose_fn

        cp = cfg["cellpose"]
        extra = {
            k: v
            for k, v in cp.items()
            if k not in ("model", "diameter", "do_3D", "gpu")
        }
        if cfg.get("nuclei_channel") is not None:
            # open_image stacks [channel, nuclei_channel] on axis 0; tell
            # Cellpose where they are. setdefault so an explicit
            # cellpose.channel_axis in the config still wins.
            extra.setdefault("channel_axis", 0)
        # do_3D needs the anisotropy: from the image's calibration unless set.
        extra = _with_voxel_size(cellpose_fn, extra, cfg)
        if intensity_range is not None:
            extra["intensity_range"] = intensity_range
        return cellpose_fn(
            cp.get("model", "cyto3"),
            gpu=cp.get("gpu", True),
            diameter=cp.get("diameter"),
            do_3D=cp.get("do_3D", False),
            **extra,
        )

    raise ValueError(f"unknown segmentation method: {method!r}")
