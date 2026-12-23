"""Cellpose plugin for patchworks.

Requires cellpose >= 3.0 (compatible with v3 and v4).

Usage
-----
>>> from patchworks.plugins.cellpose import cellpose_fn  # doctest: +SKIP
>>> from patchworks import tile_process  # doctest: +SKIP
>>>
>>> fn = cellpose_fn("cyto3", gpu=True, diameter=30)  # doctest: +SKIP
>>> result = tile_process("image.zarr", fn, tile_shape=(1, 2048, 2048),  # doctest: +SKIP
...                       overlap=20, write_to="labels.zarr", progress=True)
"""

from __future__ import annotations

import importlib.metadata
import logging
import re
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .._gpu import retry_on_oom
from ._cellpose_defaults import applied_defaults as _applied_defaults

logger = logging.getLogger(__name__)


def _parse_version(raw: str) -> tuple[int, ...]:
    """Leading numeric components of a version string.

    `int(x)` over the raw segments blows up on any suffixed release
    (`"4.0rc1"`, `"4.0.1.dev0"`) -- and at *import* time, where only
    ImportError was being caught, so the package became unimportable rather
    than degrading.

    Parameters
    ----------
    raw : str
        The version, e.g. `"4.0.1.dev0"`.

    Returns
    -------
    tuple of int
        The major and minor numbers, as far as they are numeric; `(0,)`
        when none are.
    """
    parts = []
    for segment in raw.split(".")[:2]:
        match = re.match(r"\d+", segment)
        if not match:
            break
        parts.append(int(match.group()))
    return tuple(parts) or (0,)


try:
    from cellpose import models as _cellpose_models

    _CELLPOSE_VERSION: tuple[int, ...] = _parse_version(
        importlib.metadata.version("cellpose")
    )
    _CELLPOSE_V4 = _CELLPOSE_VERSION[0] >= 4
except (ImportError, importlib.metadata.PackageNotFoundError):
    _cellpose_models = None
    _CELLPOSE_VERSION = (0, 0)
    _CELLPOSE_V4 = False

# Per-process model cache keyed by (model_type, gpu)
_model_cache: dict[tuple, Any] = {}


def _require_cellpose():
    """Raise an actionable ImportError if cellpose is not installed.

    Returns
    -------
    None
    """
    if _cellpose_models is None:
        raise ImportError(
            "cellpose is not installed. Install it with:\n"
            "    pip install cellpose\n"
            "or:\n"
            "    pip install patchworks[cellpose]"
        )


def cellpose_anisotropy(voxel_size: dict[str, float]) -> float | None:
    """Cellpose's `anisotropy` (z voxel size / lateral voxel size) from a calibration.

    `do_3D` assumes isotropic voxels unless told otherwise: without this,
    Cellpose builds its 3-D flow-field consensus across z-planes it thinks
    are spaced the same as the xy pixels, which for real data rarely holds
    and fragments or distorts objects across z. Getting this wrong does not
    fail loudly -- it just produces a subtly (or not so subtly) wrong
    segmentation, which is why deriving it beats retyping it.

    Parameters
    ----------
    voxel_size : dict
        Image calibration, e.g. from
        :func:`patchworks.plugins.ome_zarr.read_pixel_size`. Needs `z` and
        `x` (or `y`) for the lateral size.

    Returns
    -------
    float or None
        `z / lateral`, or None if the calibration lacks what is needed.

    Examples
    --------
    >>> cellpose_anisotropy({"z": 0.24, "y": 0.10833, "x": 0.10833})
    2.215452783162559
    """
    lateral = voxel_size.get("x") or voxel_size.get("y")
    z = voxel_size.get("z")
    if not lateral or not z:
        return None
    return z / lateral


def cellpose_fn(
    model: str = "cyto3",
    *,
    gpu: bool = False,
    diameter: float | None = None,
    do_3D: bool = False,
    stitch_threshold: float | None = None,
    channels: list[int] | None = None,
    channel_axis: int | None = None,
    voxel_size: dict[str, float] | None = None,
    intensity_range: "list | tuple | None" = None,
    fragments: "float | None | str" = "auto",
    **cellpose_kwargs: Any,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a ready-to-use Cellpose function for `tile_process`.

    One-liner convenience wrapper: combines model configuration and function
    creation into a single call.

    Parameters
    ----------
    model : str, optional
        Cellpose model type: `"cyto3"`, `"cyto2"`, `"nuclei"`, etc.
    gpu : bool, optional
        Use GPU for inference.
    diameter : float, optional
        Expected cell diameter in pixels. `None` → Cellpose auto-estimates.
    do_3D : bool, optional
        Run in 3-D mode. Each tile must contain the full z-stack — use
        `auto_tile_shape_cellpose(do_3D=True)` for appropriate tile shapes.
    stitch_threshold : float, optional
        The other way to 3-D objects: segment a stack plane by plane, then
        join the outlines of neighbouring planes overlapping by at least
        this much (intersection over union, above 0 and up to 1; 0.3 is a
        start), with :func:`patchworks.join_planes`. One view instead of
        three, so faster than *do_3D*, and it does not need planes that look
        as sharp in z. Needs `do_3D=False` and tiles of several planes
        (`auto_tile_shape_cellpose(stitch_threshold=...)`). `None` or 0
        (default): off.
    channels : list[int], optional
        *Cellpose 3 only.* `[cytoplasm_channel, nucleus_channel]` (1-based,
        0 = greyscale). `[0, 0]` → greyscale. `[1, 2]` → cyto=ch1, nuc=ch2.
    channel_axis : int, optional
        *Cellpose 4 only.* Index of the channel axis in the input array.
        `None` → greyscale input.
    voxel_size : dict[str, float], optional
        Physical voxel size as `{"z": .., "y": .., "x": ..}`. When
        `do_3D` or `stitch_threshold` is set and `anisotropy` is not already in
        `cellpose_kwargs`, it is derived from this via
        :func:`cellpose_anisotropy` -- an explicit `anisotropy=` always
        wins. The Snakemake workflow passes the image's own calibration
        automatically; from the API,
        :func:`patchworks.plugins.ome_zarr.read_pixel_size` reads it from a
        store.
    intensity_range : list or tuple, optional
        `(low, high)`, or one per channel, mapped to 0 and 1 in every
        tile before Cellpose sees it, with Cellpose's own per-input
        normalisation turned off. Without it, each tile is stretched from
        its own percentiles, so neighbouring tiles get different contrast
        and cells are cut at the seams. Measure it once with
        :func:`patchworks.intensity_range`; the workflow does by default.
    fragments : float or str, optional
        Merge objects smaller than this fraction of a cell of *diameter*
        (30 px if not given) into the neighbour they touch most, and drop
        those touching nothing
        (:func:`patchworks.absorb_fragments`), per tile before the halo is
        trimmed. 3-D Cellpose often splits a cell into a body and slivers,
        and leaves specks in dim regions. `"auto"` (default): 0.1 in 3-D
        when *diameter* is given (the size it is judged against), else off;
        `None` turns it off. 3-D runs also smooth
        the flows (`flow3D_smooth=1`) unless told otherwise, Cellpose's own
        remedy for fragmentation along z.
    **cellpose_kwargs
        Extra kwargs forwarded to `model.eval()`
        (e.g. `flow_threshold`, `cellprob_threshold`, `anisotropy`).

    Returns
    -------
    Callable[[ndarray], ndarray]
        Picklable function ready for `tile_process`.

    Examples
    --------
    Greyscale 2-D:

    >>> fn = cellpose_fn("cyto3", gpu=True, diameter=30)  # doctest: +SKIP
    >>> result = tile_process("image.zarr", fn, tile_shape=(1, 2048, 2048), overlap=20)  # doctest: +SKIP

    Nuclear segmentation:

    >>> fn = cellpose_fn("nuclei", diameter=15)  # doctest: +SKIP
    >>> result = tile_process("image.zarr", fn, channel=1)  # doctest: +SKIP

    3-D with an explicit anisotropy:

    >>> fn = cellpose_fn("cyto3", gpu=True, do_3D=True, anisotropy=3.0, diameter=20)  # doctest: +SKIP
    >>> from functools import partial  # doctest: +SKIP
    >>> from patchworks import auto_tile_shape_cellpose, tile_process  # doctest: +SKIP
    >>> tile_fn = partial(auto_tile_shape_cellpose, do_3D=True, use_gpu=True, diameter=20)  # doctest: +SKIP
    >>> result = tile_process("image.zarr", fn, tile_shape=tile_fn, overlap=10)  # doctest: +SKIP

    3-D with anisotropy derived from the image's own calibration:

    >>> fn = cellpose_fn("cyto3", gpu=True, do_3D=True, diameter=20,  # doctest: +SKIP
    ...                  voxel_size={"z": 0.24, "y": 0.10833, "x": 0.10833})
    """
    _require_cellpose()
    if stitch_threshold and do_3D:
        raise ValueError(
            "stitch_threshold joins planes segmented one by one: it needs "
            "do_3D=False"
        )
    if stitch_threshold and not 0 < stitch_threshold <= 1:
        raise ValueError(
            f"stitch_threshold must be in (0, 1]; got {stitch_threshold!r}"
        )
    volume = bool(do_3D or stitch_threshold)
    if volume and voxel_size and "anisotropy" not in cellpose_kwargs:
        anisotropy = cellpose_anisotropy(voxel_size)
        if anisotropy is not None:
            logger.info(
                "anisotropy derived from image calibration: %.4g "
                "(z=%.4g, lateral=%.4g)",
                anisotropy,
                voxel_size.get("z"),
                voxel_size.get("x") or voxel_size.get("y"),
            )
            cellpose_kwargs = {**cellpose_kwargs, "anisotropy": anisotropy}
    defaults = applied_defaults(
        do_3D,
        {
            **cellpose_kwargs,
            "fragments": fragments,
            "diameter": diameter,
            "stitch_threshold": stitch_threshold,
        },
    )
    fragments = defaults.pop("fragments", None)
    cellpose_kwargs = {**cellpose_kwargs, **defaults}
    if intensity_range is not None:
        if "normalize" in cellpose_kwargs:
            raise ValueError(
                "give either intensity_range or Cellpose's normalize, not both"
            )
        cellpose_kwargs = {**cellpose_kwargs, "normalize": False}
    cfg = _make_config(
        model, gpu, channels, channel_axis, diameter, do_3D, **cellpose_kwargs
    )
    if intensity_range is not None:
        ranges = np.asarray(intensity_range, dtype=float).reshape(-1, 2)
        cfg["intensity_range"] = ranges.tolist()
    cfg["fragments"] = fragments
    cfg["stitch_threshold"] = stitch_threshold or None
    return partial(_run, cellpose_dict=cfg)


def applied_defaults(do_3D: bool, settings: dict[str, Any]) -> dict[str, Any]:
    """What :func:`cellpose_fn` fills in that *settings* left open.

    See :func:`patchworks.plugins._cellpose_defaults.applied_defaults`,
    which the workflow uses to record it without importing Cellpose.

    Parameters
    ----------
    do_3D : bool
        Whether Cellpose runs in 3-D.
    settings : dict
        The Cellpose settings given.

    Returns
    -------
    dict
        The settings added.
    """
    return _applied_defaults(
        do_3D, settings, takes_smooth=_accepts("flow3D_smooth")
    )


def _accepts(name: str) -> bool:
    """Whether the installed Cellpose's `eval` takes *name*.

    Parameters
    ----------
    name : str
        A keyword argument, e.g. `"flow3D_smooth"`.

    Returns
    -------
    bool
    """
    import inspect

    cls = getattr(_cellpose_models, "CellposeModel", None)
    try:
        return (
            cls is not None and name in inspect.signature(cls.eval).parameters
        )
    except (TypeError, ValueError):
        return False


def _make_config(
    model: str = "cyto3",
    gpu: bool = False,
    channels: list[int] | None = None,
    channel_axis: int | None = None,
    diameter: float | None = None,
    do_3D: bool = False,
    **cellpose_kwargs: Any,
) -> dict[str, Any]:
    """Build a picklable Cellpose configuration dict.

    Parameters
    ----------
    model : str
        Cellpose model type.
    gpu : bool
        Run on the GPU.
    channels : list of int or None
        *Cellpose 3 only.* `[cyto, nucleus]`, 1-based into the channel axis
        (0 = grayscale). `None` resolves per tile: `[1, 2]` when the tile
        carries two channels, else `[0, 0]`. Cellpose 4 dropped this
        argument, so it is ignored there.
    channel_axis : int or None
        Axis of the tile holding channels, forwarded to `eval` for both
        Cellpose 3 and 4. `None` means single-channel tiles.
    diameter : float or None
        Expected cell diameter in pixels.
    do_3D : bool
        Segment in 3-D.
    **cellpose_kwargs : Any
        Extra arguments forwarded to `model.eval()`.

    Returns
    -------
    dict
        The configuration consumed by :func:`_get_model` and :func:`_run`.
    """
    return {
        "model": model,
        "gpu": gpu,
        # Left as None ("auto") rather than [0, 0]: _run only knows how many
        # channels a tile actually carries once it has one in hand.
        "channels": channels,
        "channel_axis": channel_axis,
        "diameter": diameter,
        "do_3D": do_3D,
        "cellpose_kwargs": cellpose_kwargs,
    }


def available_models() -> list[str]:
    """Pretrained model names the installed Cellpose actually accepts.

    The name set changed completely between major versions -- v3 ships
    `cyto3`/`nuclei`/… , v4 replaced them with `cpsam`-family names --
    and neither version raises on an unknown one. v4 falls back to its
    default model with only a log line, so a v3 name in a v4 environment
    segments everything with the wrong model and nothing fails. Checking the
    name against this list turns that into a config error instead.

    Returns
    -------
    list of str
        Model names, or an empty list when Cellpose isn't installed or
        doesn't publish them (in which case no name can be rejected).
    """
    names = getattr(_cellpose_models, "MODEL_NAMES", None)
    return list(names) if names else []


def _get_model(cellpose_dict: dict[str, Any]) -> Any:
    """Return a worker-local cached Cellpose model.

    Parameters
    ----------
    cellpose_dict : dict
        Configuration from :func:`_make_config`.

    Returns
    -------
    Any
        A Cellpose model instance (cached per `(model, gpu)` per process).
    """
    _require_cellpose()
    key = (cellpose_dict["model"], cellpose_dict.get("gpu", False))
    if key not in _model_cache:
        gpu = cellpose_dict.get("gpu", False)
        model_type = cellpose_dict["model"]
        if _CELLPOSE_V4:
            # v4 ignores model_type=: the name goes to pretrained_model.
            _model_cache[key] = _cellpose_models.CellposeModel(
                pretrained_model=model_type, gpu=gpu
            )
        else:
            _model_cache[key] = _cellpose_models.Cellpose(
                model_type=model_type, gpu=gpu
            )
    return _model_cache[key]


# Cellpose 3's built-in models that come with a size model.
_V3_SIZE_MODELS = ("cyto", "cyto2", "cyto3", "nuclei")


def fetch_weights(model: str) -> str:
    """Download *model*'s weights if they are not cached yet, without
    loading the model; return where they are.

    Loading Cellpose-SAM takes gigabytes of RAM: done by several
    segmentations at once inside a small controller job, that got one of
    them killed. Only the file is needed before the GPU jobs start.
    Cellpose 4.2 names the download `cache_model_path(name)`, 4.0-4.1
    `cache_CPSAM_model_path()`, Cellpose 3 `model_path(name)` (plus
    `size_model_path` for the classic models). A release with none of
    these, and user models by name, are loaded as before.

    Parameters
    ----------
    model : str
        A built-in model name (`"cpsam"`), or a path.

    Returns
    -------
    str
        The weights' path, or what was done.
    """
    if Path(str(model)).is_file():
        return str(model)
    models = _cellpose_models
    builtin = model in getattr(models, "MODEL_NAMES", ())
    if builtin and _CELLPOSE_V4:
        # 4.2 downloads any built-in model by name; 4.0-4.1 had cpsam alone.
        if hasattr(models, "cache_model_path"):
            return models.cache_model_path(model)
        if model == "cpsam" and hasattr(models, "cache_CPSAM_model_path"):
            return models.cache_CPSAM_model_path()
    elif builtin and hasattr(models, "model_path"):
        # Cellpose 3: the model, and the size model the classic ones have
        # (what Cellpose(model_type=...) downloads when built).
        path = models.model_path(model, 0)
        if model in _V3_SIZE_MODELS and hasattr(models, "size_model_path"):
            models.size_model_path(model)
        return path
    _get_model({"model": model, "gpu": False})  # checks cellpose is there
    return f"{model} (loaded)"


def _drop_cached_models() -> None:
    """Evict the per-process model cache so its VRAM can be reclaimed.

    Waiting out an OOM while still holding a loaded model pinned on the device
    is self-defeating: that memory is exactly what the contending job needs.
    The model is reloaded from the (already downloaded) weights on the next
    call, which costs seconds against a backoff measured in minutes.
    """
    if _model_cache:
        logger.info(
            "releasing %d cached Cellpose model(s) before backing off",
            len(_model_cache),
        )
        _model_cache.clear()


def _eval_with_oom_fallback(
    img: np.ndarray,
    kwargs: dict[str, Any],
    cellpose_dict: dict[str, Any],
) -> np.ndarray:
    """Run `model.eval`, surviving transient GPU contention.

    Cluster GPUs are often shared: another job's memory footprint can grow
    mid-run and push an otherwise-fine tile size over the edge. Staying on
    GPU matters — this tile can take well over an hour, so falling back to
    CPU would be far worse than waiting. See :func:`patchworks._gpu.retry_on_oom`.

    The model is fetched inside the retry, so an eviction during backoff is
    followed by a reload rather than a use-after-free of the cached handle.

    Parameters
    ----------
    img : np.ndarray
        Image to segment.
    kwargs : dict
        Keyword arguments for `model.eval`.
    cellpose_dict : dict
        Configuration from :func:`_make_config`.

    Returns
    -------
    np.ndarray
        Label array from `model.eval`.
    """
    return retry_on_oom(
        lambda: _get_model(cellpose_dict).eval(img, **kwargs)[0],
        enabled=bool(cellpose_dict.get("gpu", False)),
        on_release=_drop_cached_models,
    )


def _run(block: np.ndarray, cellpose_dict: dict[str, Any]) -> np.ndarray:
    """Segment one tile with a cached Cellpose model.

    Parameters
    ----------
    block : np.ndarray
        One image tile.
    cellpose_dict : dict
        Configuration from :func:`_make_config`.

    Returns
    -------
    np.ndarray
        Integer (`int32`) label array of the same spatial shape.
    """
    do_3D = cellpose_dict["do_3D"]
    channel_axis = cellpose_dict.get("channel_axis")
    n_channels = block.shape[channel_axis] if channel_axis is not None else 1
    if cellpose_dict.get("intensity_range") is not None:
        from .._intensity import scale_intensity

        block = scale_intensity(
            block, cellpose_dict["intensity_range"], channel_axis
        )

    kwargs: dict[str, Any] = dict(
        channel_axis=channel_axis,
        diameter=cellpose_dict["diameter"],
        do_3D=do_3D,
        **cellpose_dict.get("cellpose_kwargs", {}),
    )
    if not _CELLPOSE_V4:
        # Cellpose 4 (cpsam) dropped `channels` and reads whatever channels
        # the array carries; Cellpose 3 needs the cyto/nucleus pairing named.
        channels = cellpose_dict.get("channels")
        if channels is None:
            channels = [1, 2] if n_channels >= 2 else [0, 0]
        kwargs["channels"] = channels

    # Where z sits once the channel axis is accounted for.
    z_axis = 1 if channel_axis == 0 else 0

    if do_3D:
        kwargs["z_axis"] = z_axis
        masks = _eval_with_oom_fallback(block, kwargs, cellpose_dict)
        return _clean(masks.astype("int32"), cellpose_dict)
    else:
        # Squeeze singleton z so Cellpose gets a clean 2-D image
        spatial = list(block.shape)
        if channel_axis is not None:
            spatial.pop(channel_axis)
        squeeze = len(spatial) == 3 and spatial[0] == 1
        threshold = cellpose_dict.get("stitch_threshold")
        if threshold and len(spatial) == 3 and not squeeze:
            from .._postprocess import join_planes

            # stitch_threshold also tells Cellpose the planes are a stack,
            # not channels. Its own joining is redone: it reuses ids after
            # an empty plane (see join_planes).
            kwargs.update(z_axis=z_axis, stitch_threshold=threshold)
            masks = _eval_with_oom_fallback(block, kwargs, cellpose_dict)
            masks = join_planes(np.asarray(masks).reshape(spatial), threshold)
            return _clean(masks, cellpose_dict)
        if len(spatial) == 3 and not squeeze:
            raise ValueError(
                f"do_3D is False but this tile has {spatial[0]} z-planes. "
                "Cellpose would receive the stack with no z_axis and treat "
                "the leading axis as channels. Set do_3D: true, or "
                "stitch_threshold: 0.3 to segment plane by plane and join the "
                "planes, or tile with z=1."
            )
        if squeeze:
            img = block[(slice(None),) * z_axis + (0,)]
            # Dropping z shifts any channel axis that sat behind it.
            if channel_axis is not None and channel_axis > z_axis:
                kwargs["channel_axis"] = channel_axis - 1
        else:
            img = block
        masks = _eval_with_oom_fallback(img, kwargs, cellpose_dict)
        masks = _clean(masks.astype("int32"), cellpose_dict)
        return masks[np.newaxis] if squeeze else masks


def cell_voxels(cellpose_dict: dict[str, Any], ndim: int) -> float:
    """Voxels in one cell of the configured diameter.

    Cellpose's 30 px if none, z shortened by the anisotropy: the same for
    every tile.

    Parameters
    ----------
    cellpose_dict : dict
        The Cellpose settings (the workflow config's `cellpose` section):
        `diameter`, `fragments`, `cellpose_kwargs`...
    ndim : int
        2 for a disc, 3 for a ball.

    Returns
    -------
    float
    """
    diameter = float(cellpose_dict.get("diameter") or 30.0)
    if ndim < 3:
        return float(np.pi / 4 * diameter**2)
    anisotropy = cellpose_dict.get("cellpose_kwargs", {}).get("anisotropy")
    return float(np.pi / 6 * diameter**3 / float(anisotropy or 1.0))


def _clean(masks: np.ndarray, cellpose_dict: dict[str, Any]) -> np.ndarray:
    """Fold fragments into the cells they belong to (`fragments=`).

    The size limit comes from the diameter, not from what each tile holds:
    measured per tile, a tile of texture without cells kept all its
    fragments while its neighbours were cleaned.

    Parameters
    ----------
    masks : np.ndarray
        Cellpose's labels for one tile.
    cellpose_dict : dict
        The Cellpose settings (the workflow config's `cellpose` section):
        `diameter`, `fragments`, `cellpose_kwargs`...
        Without `fragments`, *masks* is returned as is.

    Returns
    -------
    np.ndarray
    """
    fraction = cellpose_dict.get("fragments")
    if not fraction:
        return masks
    from .._postprocess import absorb_fragments

    min_voxels = float(fraction) * cell_voxels(cellpose_dict, masks.ndim)
    return absorb_fragments(masks, min_voxels)


# Keep the lower-level names available for advanced users
make_cellpose_config = _make_config
get_cellpose_model = _get_model
run_cellpose = _run
