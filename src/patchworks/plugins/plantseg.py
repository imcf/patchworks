"""PlantSeg plugin for patchworks: boundary U-Net + graph partitioning.

PlantSeg (https://github.com/kreshuklab/plant-seg) segments cells from a
membrane (or cell-wall) stain in two steps: a 3-D U-Net predicts where the
cell boundaries are, then the boundary map is partitioned into cells --
over-segmented into supervoxels by a distance-transform watershed, which an
agglomeration (GASP, mutex watershed, multicut) merges back across the weak
boundaries. A boundary U-Net trained on membranes sees walls a generalist
model misses, and the partitioning closes a wall that is faint in places.

With a nuclear channel, the nuclei constrain the result too:

`"lifted_multicut"`
    PlantSeg's lifted multicut: supervoxels in the same nucleus are pulled
    together, supervoxels in different nuclei pushed apart.
`"nuclei_watershed"`
    The boundary map flooded from the nuclei, one cell per nucleus (the
    seeded flooding of :mod:`patchworks.plugins.watershed`, on the U-Net's
    boundaries rather than the raw stain).

PlantSeg is installed from conda-forge (`plant-seg`), not PyPI -- see the
`plantseg` environment of the workflow's pixi.toml. Its U-Nets download
from the PlantSeg model zoo on first use into `$PLANTSEG_HOME` (default
`~/.plantseg_models`): run :func:`fetch_model` once on a node with
internet access when the GPU nodes have none.

Usage
-----
>>> # method: "custom"
>>> # nuclei_channel: 1          # for lifted_multicut / nuclei_watershed
>>> # custom: {module: "patchworks.plugins.plantseg", function: "segment",
>>> #          kwargs: {model: "generic_confocal_3D_unet",
>>> #                   segmentation: "nuclei_watershed"}}

From the API:

>>> from patchworks.plugins.plantseg import plantseg_fn  # doctest: +SKIP
>>> fn = plantseg_fn("generic_confocal_3D_unet", segmentation="gasp",  # doctest: +SKIP
...                  voxel_size={"z": 0.5, "y": 0.2, "x": 0.2})
>>> tile_process("image.zarr", fn, tile_shape=(32, 512, 512), overlap=(4, 40, 40))  # doctest: +SKIP
"""

from __future__ import annotations

import contextlib
import logging
import threading
from functools import partial
from typing import Any, Callable

import numpy as np

from .._gpu import free_gpu_caches, is_oom, retry_on_oom
from .._postprocess import fill_enclosed_holes
from .watershed import (
    SEED_MODES,
    _sigma,
    foreground_mask,
    max_radius_px,
    missing_seeds_error,
    seeded_watershed,
    tile_seeds,
)

logger = logging.getLogger(__name__)

#: How the boundary map becomes cells.
SEGMENTATIONS = (
    "gasp",
    "mutex_ws",
    "multicut",
    "dt_watershed",
    "lifted_multicut",
    "nuclei_watershed",
)
#: The ones that need the nuclear channel (`nuclei_channel` in the config).
NEEDS_NUCLEI = ("lifted_multicut", "nuclei_watershed")
#: Rescaling closer than this to 1 on every axis is skipped.
_RESCALE_TOLERANCE = 0.1


def _require_plantseg():
    """Raise an actionable ImportError if PlantSeg is not installed."""
    try:
        import plantseg.functionals.prediction  # noqa: F401
        import plantseg.functionals.segmentation  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "PlantSeg is not installed. It is on conda-forge, not PyPI:\n"
            "    pixi install -e plantseg      (workflow/pixi.toml)\n"
            "or\n"
            "    conda install -c conda-forge plant-seg"
        ) from exc


def available_models() -> list[str]:
    """Names in PlantSeg's model zoo (empty without PlantSeg)."""
    try:
        from plantseg.core.zoo import model_zoo
    except ImportError:
        return []
    return list(model_zoo.get_model_names())


def model_resolution(model: str) -> tuple[float, ...] | None:
    """The voxel size (z, y, x) in micrometres a zoo model was trained at.

    Parameters
    ----------
    model : str
        A PlantSeg zoo model's name.

    Returns
    -------
    tuple of float or None
        None when PlantSeg or the zoo does not know it.
    """
    try:
        from plantseg.core.zoo import model_zoo

        res = model_zoo.get_model_resolution(model)
    except Exception:
        return None
    return tuple(float(r) for r in res) if res else None


def model_patch_size(model: str | None) -> tuple[int, ...] | None:
    """The patch shape (z, y, x) PlantSeg's zoo recommends for *model*.

    Parameters
    ----------
    model : str or None
        A PlantSeg zoo model's name; None for none.

    Returns
    -------
    tuple of int or None
    """
    if not model:
        return None
    try:
        from plantseg.core.zoo import model_zoo

        patch = model_zoo.get_model_patch_size(model)
    except Exception:
        return None
    return tuple(int(p) for p in patch) if patch else None


#: PlantSeg's slice builder refuses patches under 64 pixels in y or x.
MIN_PATCH_YX = 64
#: Patch when neither the config nor the zoo names one.
DEFAULT_PATCH = (80, 160, 160)

# Per process: the largest patch that fitted the GPU, per model and device,
# so the batch's next tiles start there instead of failing their way down.
_fitting_patch: dict[tuple, tuple[int, int, int]] = {}


def _is_gpu_oom(exc: BaseException) -> bool:
    """A GPU out-of-memory, as torch raises it or as PlantSeg predicts it.

    PlantSeg runs one forward pass before predicting and, when that fails,
    raises its own "OOM error will happen. Please reduce the patch
    size/halo." -- which says nothing torch-like about memory.

    Parameters
    ----------
    exc : BaseException
        The error caught.

    Returns
    -------
    bool
    """
    text = str(exc)
    return (
        is_oom(exc)
        or "OOM error will happen" in text
        or "feasible batch size" in text
    )


def gpu_report() -> str:
    """Who is on this job's GPU: CUDA_VISIBLE_DEVICES, the device, its free
    memory, and every compute process nvidia-smi lists, ours marked.

    On the cluster a PlantSeg job found 5.7 of 25.3 GB free before loading
    anything, falling to 0.8 GB while it released all it held between
    attempts: another process was on the GPU. This says which.
    """
    import os
    import subprocess

    lines = [
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}",
    ]
    try:
        import torch

        if torch.cuda.is_available():
            lines.append(
                f"device: {torch.cuda.get_device_name()} "
                f"({_gpu_memory() or 'memory unknown'})"
            )
    except Exception:  # no torch / no CUDA: nothing more to say
        pass
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception:  # nvidia-smi missing or hanging
        out = ""
    me = str(os.getpid())
    for row in out.splitlines() or [
        "(nvidia-smi: no compute processes listed)"
    ]:
        pid = row.split(",", 1)[0].strip()
        lines.append(("  * " if pid == me else "    ") + row)
    return "\n".join(lines)


_reported: set[str] = set()


def _gpu_memory() -> str:
    """'x.x of y.y GB free' on the current CUDA device, or '' if unknown."""
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
    except Exception:  # no torch, no CUDA: nothing to say
        return ""
    return f"{free / 1e9:.1f} of {total / 1e9:.1f} GB free"


def start_patch(
    shape: tuple[int, ...], patch: tuple[int, ...] | None, model: str | None
) -> tuple[int, int, int]:
    """The (z, y, x) patch to predict a (possibly padded) tile of *shape* with.

    The configured one, else the zoo's recommendation for *model*, no
    larger than the tile. PlantSeg's own search for the largest patch the
    GPU holds is not used: it probes cubes up to 416 voxels a side, and on a
    cluster GPU it came down to 24, under its own 64-pixel minimum, and
    failed the tile.

    Parameters
    ----------
    shape : tuple of int
        The tile's shape, 2-D or 3-D.
    patch : tuple of int or None
        The configured patch; None for the zoo's.
    model : str or None
        The zoo model, for its recommendation; :data:`DEFAULT_PATCH` without.

    Returns
    -------
    tuple of int

    Examples
    --------
    >>> start_patch((129, 430, 430), None, None)
    (80, 160, 160)
    >>> start_patch((40, 100, 70), (80, 160, 160), None)
    (40, 100, 70)
    >>> start_patch((300, 70), None, None)
    (1, 160, 70)
    """
    base = tuple(patch) if patch else (model_patch_size(model) or DEFAULT_PATCH)
    base = tuple(int(b) for b in base)[-3:]
    if len(shape) == 2:
        shape = (1, *shape)
        base = (1, *base[-2:])
    return tuple(max(1, min(b, s)) for b, s in zip(base, shape))


def smaller_patch(patch: tuple[int, int, int]) -> tuple[int, int, int] | None:
    """The next patch to try after a GPU out-of-memory.

    y and x shrink by a quarter down to PlantSeg's 64-pixel minimum, then z.

    Parameters
    ----------
    patch : tuple of int
        The (z, y, x) patch that ran out of memory.

    Returns
    -------
    tuple of int or None
        None when nothing can shrink any more.

    Examples
    --------
    >>> smaller_patch((80, 160, 160))
    (80, 120, 120)
    >>> smaller_patch((80, 64, 64))
    (60, 64, 64)
    >>> smaller_patch((8, 64, 64)) is None
    True
    """
    z, y, x = patch
    if max(y, x) > MIN_PATCH_YX:
        return (
            z,
            max(MIN_PATCH_YX, y * 3 // 4),
            max(MIN_PATCH_YX, x * 3 // 4),
        )
    if z > 8:
        return (max(8, z * 3 // 4), y, x)
    return None


def fetch_model(model: str = "generic_confocal_3D_unet") -> None:
    """Download a zoo model into `$PLANTSEG_HOME` now, not on a GPU node.

    Compute nodes often have no internet access; the segment jobs then load
    the copy fetched here.

    Parameters
    ----------
    model : str, optional
        The zoo model's name (default `"generic_confocal_3D_unet"`).
    """
    _require_plantseg()
    from plantseg.core.zoo import model_zoo

    model_zoo.get_model_by_name(model)


def rescale_factors(
    voxel_size: dict[str, float] | None,
    resolution: tuple[float, ...] | None,
    ndim: int,
) -> tuple[float, ...] | None:
    """Zoom per axis taking the image to the model's training resolution.

    Parameters
    ----------
    voxel_size : dict of str to float or None
        The image's µm per voxel by axis.
    resolution : tuple of float or None
        The model's training voxel size, (z, y, x) µm.
    ndim : int
        The tile's spatial axes.

    Returns
    -------
    tuple of float or None
        None when either is unknown or every factor is within 10 % of 1.

    Examples
    --------
    >>> rescale_factors({"z": 0.47, "y": 0.3, "x": 0.3}, (0.235, 0.15, 0.15), 3)
    (2.0, 2.0, 2.0)
    >>> rescale_factors({"z": 0.24, "y": 0.15, "x": 0.15}, (0.235, 0.15, 0.15), 3)
    """
    if not voxel_size or not resolution:
        return None
    axes = "zyx"[-ndim:]
    res = tuple(resolution)[-ndim:]
    factors = []
    for axis, r in zip(axes, res):
        v = voxel_size.get(axis)
        factors.append(float(v) / float(r) if v and r else 1.0)
    if all(abs(f - 1.0) <= _RESCALE_TOLERANCE for f in factors):
        return None
    return tuple(round(f, 6) for f in factors)


def plantseg_fn(
    model: str | None = "generic_confocal_3D_unet",
    *,
    model_id: str | None = None,
    config_path: str | None = None,
    weights_path: str | None = None,
    segmentation: str = "gasp",
    beta: float = 0.6,
    post_minsize: int = 100,
    ws_threshold: float = 0.5,
    ws_sigma_seeds: float = 2.0,
    ws_min_size: int = 50,
    ws_stacked: bool = False,
    nuclei_sigma: Any = 1.0,
    nuclei_threshold: float | None = None,
    nuclei_min_size: int = 50,
    foreground: str | float | None = None,
    foreground_sigma: Any = 2.0,
    max_radius_um: float | None = None,
    boundary_channel: int = 0,
    rescale: bool = True,
    patch: tuple[int, ...] | None = None,
    device: str = "cuda",
    n_threads: int | None = None,
    seeds: str = "channel",
    voxel_size: dict[str, float] | None = None,
    intensity_stats: "tuple[float, float] | None" = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a PlantSeg segmentation for `tile_process`.

    Parameters
    ----------
    model : str, optional
        PlantSeg zoo model (`available_models()`), e.g.
        `"generic_confocal_3D_unet"` or `"generic_light_sheet_3D_unet"`.
    model_id : str, optional
        Or a BioImage.IO model zoo id instead of *model*.
    config_path, weights_path : str, optional
        Or your own trained U-Net (PlantSeg's training config and weights).
    segmentation : str, optional
        One of :data:`SEGMENTATIONS`. `"gasp"` (default), `"mutex_ws"`
        and `"multicut"` agglomerate watershed supervoxels;
        `"dt_watershed"` stops at the supervoxels; `"lifted_multicut"`
        and `"nuclei_watershed"` also use the nuclear channel.
    beta : float, optional
        Agglomeration bias: lower merges more (under-segments), higher
        splits more. PlantSeg's GUI default is 0.6.
    post_minsize : int, optional
        Cells smaller than this many voxels are merged into a neighbour.
    ws_threshold : float, optional
        The supervoxel watershed's (PlantSeg's `dt_watershed`) boundary
        threshold on the prediction.
    ws_sigma_seeds : float, optional
        Its smoothing of the distance transform before seeding.
    ws_min_size : int, optional
        Its smallest supervoxel, in voxels.
    ws_stacked : bool, optional
        Run it plane by plane, for a coarse z.
    nuclei_sigma : float or sequence of float, optional
        Smoothing of the nuclear channel before finding nuclei (see
        :func:`patchworks.plugins.watershed.nuclei_seeds`).
    nuclei_threshold : float, optional
        Intensity of the nuclear channel that counts as nucleus; None picks
        it by Otsu.
    nuclei_min_size : int, optional
        Smallest nucleus, in voxels.
    foreground : str or float, optional
        Background masking (see
        :func:`patchworks.plugins.watershed.foreground_mask`): a boundary
        U-Net puts cells everywhere, empty space included. `"otsu"`, an
        intensity, or None for no mask.
    foreground_sigma : float or sequence of float, optional
        Smoothing before the foreground threshold.
    max_radius_um : float, optional
        Furthest a cell reaches from its nucleus, in micrometres (needs
        *voxel_size*); None: no limit.
    boundary_channel : int, optional
        Output channel holding the boundaries (0 for the boundary models).
    rescale : bool, optional
        Resample each tile to the model's training voxel size before
        predicting (and the prediction back), from *voxel_size*. The single
        biggest factor in a pretrained U-Net's quality.
    patch : tuple of int, optional
        U-Net patch shape (z, y, x). `None`: the zoo's recommendation for
        *model* (80, 160, 160 for the generic ones), no larger than the
        tile; it shrinks by itself on a GPU out-of-memory, down to
        PlantSeg's 64-pixel minimum in y and x.
    device : str, optional
        `"cuda"` or `"cpu"`.
    n_threads : int, optional
        Threads for the watershed and agglomeration.
    seeds : str, optional
        For the modes using nuclei: `"channel"` (default) finds them in
        the tile's nuclear channel (`nuclei_*` options); `"labels"`
        takes them as given, one object per seed -- the workflow's
        `seed_labels`, e.g. Cellpose's nuclei, which sets this itself.
    voxel_size : dict of str to float, optional
        `{"z": .., "y": .., "x": ..}` in micrometres; the workflow passes
        the image's own calibration.
    intensity_stats : tuple of float, optional
        `(mean, std)` of the membrane channel over the whole image, used
        to standardize every tile. PlantSeg otherwise standardizes each input
        with its own mean and std, so every tile gets its own contrast and
        neighbouring tiles disagree at the seams. The workflow measures it
        (:func:`patchworks._intensity.intensity_stats`).

    Returns
    -------
    Callable[[ndarray], ndarray]
        Picklable labeller: `([2,] [z,] y, x) -> ([z,] y, x)`.
    """
    if segmentation not in SEGMENTATIONS:
        raise ValueError(
            f"segmentation must be one of {SEGMENTATIONS}, got {segmentation!r}"
        )
    if model is None and model_id is None and config_path is None:
        raise ValueError("give a zoo model, a model_id or a config_path")
    if seeds not in SEED_MODES:
        raise ValueError(f"seeds must be one of {SEED_MODES}, got {seeds!r}")
    if seeds == "labels" and segmentation not in NEEDS_NUCLEI:
        raise ValueError(
            f'seeds: "labels" (seed_labels) is only used by segmentation '
            f'{NEEDS_NUCLEI}; "{segmentation}" would ignore them'
        )
    if max_radius_um is not None and not voxel_size:
        raise ValueError(
            "max_radius_um needs voxel_size (the image calibration)"
        )
    if max_radius_um is not None and segmentation not in NEEDS_NUCLEI:
        raise ValueError(
            "max_radius_um measures from the nuclei: use it with "
            f"segmentation {NEEDS_NUCLEI}"
        )
    _require_plantseg()
    factors = None
    if rescale and model and not (model_id or config_path):
        resolution = model_resolution(model)
        if voxel_size and resolution:
            factors = rescale_factors(voxel_size, resolution, len(resolution))
            if factors:
                logger.info(
                    "PlantSeg: resampling tiles by %s (z, y, x) to the "
                    "training voxel size of %s (%s um)",
                    factors,
                    model,
                    resolution,
                )
    cfg = dict(
        model=model,
        model_id=model_id,
        config_path=config_path,
        weights_path=weights_path,
        segmentation=segmentation,
        beta=beta,
        post_minsize=post_minsize,
        ws_threshold=ws_threshold,
        ws_sigma_seeds=ws_sigma_seeds,
        ws_min_size=ws_min_size,
        ws_stacked=ws_stacked,
        nuclei_sigma=nuclei_sigma,
        nuclei_threshold=nuclei_threshold,
        nuclei_min_size=nuclei_min_size,
        foreground=foreground,
        foreground_sigma=foreground_sigma,
        max_radius_um=max_radius_um,
        boundary_channel=boundary_channel,
        rescale=factors,
        patch=tuple(patch) if patch else None,
        device=device,
        n_threads=n_threads,
        seeds=seeds,
        voxel_size=voxel_size,
        intensity_stats=(
            tuple(float(v) for v in intensity_stats)
            if intensity_stats
            else None
        ),
    )
    return partial(_run, cfg=cfg)


_standardization_lock = threading.Lock()


@contextlib.contextmanager
def _fixed_standardization(stats):
    """Make PlantSeg standardize with *stats* instead of each input's own.

    Per tile, each tile's own mean and std give neighbouring tiles different
    contrast.

    Parameters
    ----------
    stats : tuple of float or None
        The image-wide `(mean, std)`; None leaves PlantSeg's own.
    """
    if stats is None:
        yield
        return
    from plantseg.functionals.prediction import prediction
    from plantseg.functionals.training.augs import (
        Compose,
        Standardize,
        ToTensor,
    )

    mean, std = stats
    with _standardization_lock:
        original = prediction.get_test_augmentations
        prediction.get_test_augmentations = lambda raw, expand_dims=True: (
            Compose(
                [
                    Standardize(mean=mean, std=std),
                    ToTensor(expand_dims=expand_dims),
                ]
            )
        )
        try:
            yield
        finally:
            prediction.get_test_augmentations = original


def _zoom_to(img: np.ndarray, shape: tuple[int, ...], order: int = 1):
    """Resample *img* to exactly *shape*.

    Parameters
    ----------
    img : np.ndarray
        The image.
    shape : tuple of int
        The shape wanted.
    order : int, optional
        The spline order (default 1: linear; 0 for labels).

    Returns
    -------
    np.ndarray
    """
    from scipy import ndimage as ndi

    if img.shape == tuple(shape):
        return img
    factors = [s / d for s, d in zip(shape, img.shape)]
    out = ndi.zoom(img, factors, order=order, grid_mode=True, mode="nearest")
    # zoom rounds the output shape; crop/pad the odd voxel back.
    crop = tuple(slice(0, s) for s in shape)
    out = out[crop]
    pad = [(0, s - o) for s, o in zip(shape, out.shape)]
    if any(p for _, p in pad):
        out = np.pad(out, pad, mode="edge")
    return out


def predict_boundaries(membrane: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """The U-Net's boundary probability map for *membrane*, same shape.

    Rescaled to the model's resolution and padded to PlantSeg's minimum
    first, and back after; on a GPU out-of-memory the patch shrinks and the
    prediction is retried.

    Parameters
    ----------
    membrane : np.ndarray
        The membrane channel.
    cfg : dict
        The settings :func:`plantseg_fn` built.

    Returns
    -------
    np.ndarray
        float32 boundary probabilities.
    """
    import gc

    from plantseg.functionals.prediction import unet_prediction

    shape = membrane.shape
    img = np.asarray(membrane, "float32")
    if cfg["rescale"]:
        target = tuple(
            max(1, int(round(s * f))) for s, f in zip(shape, cfg["rescale"])
        )
        img = _zoom_to(img, target)
    # PlantSeg needs at least 64 pixels in y and x: pad an edge tile that
    # is thinner (mirrored, as PlantSeg pads its own halo), crop back after.
    unpadded = img.shape
    pad = [(0, 0)] * (img.ndim - 2) + [
        (0, max(0, MIN_PATCH_YX - s)) for s in img.shape[-2:]
    ]
    if any(after for _, after in pad):
        img = np.pad(
            img, pad, mode="reflect" if min(img.shape[-2:]) > 1 else "edge"
        )
    layout = "ZYX" if img.ndim == 3 else "YX"
    on_gpu = str(cfg["device"]).startswith("cuda")
    patch = start_patch(img.shape, cfg["patch"], cfg["model"])
    if on_gpu and cfg["device"] not in _reported:
        # Once per process: what the GPU looks like before PlantSeg loads.
        _reported.add(cfg["device"])
        logger.info("PlantSeg GPU, before loading the model:\n%s", gpu_report())
    fit_key = (cfg["model"], cfg["model_id"], cfg["config_path"], cfg["device"])
    if fit_key in _fitting_patch:
        patch = tuple(min(p, f) for p, f in zip(patch, _fitting_patch[fit_key]))
    # Kept across the outer retries: once every size ran out of memory, a
    # retry waits for a co-tenant to leave and tries the smallest again,
    # rather than walking down all the sizes after each wait.
    trying = {"patch": patch}

    def _predict():
        """Predict, shrinking the patch after each GPU out-of-memory.

        Returns
        -------
        np.ndarray
            The prediction.
        """
        cur_patch = trying["patch"]
        while True:
            oom = None
            try:
                with _fixed_standardization(cfg.get("intensity_stats")):
                    result = unet_prediction(
                        img,
                        input_layout=layout,
                        model_name=cfg["model"],
                        model_id=cfg["model_id"],
                        patch=cur_patch,
                        device=cfg["device"],
                        disable_tqdm=True,
                        config_path=cfg["config_path"],
                        model_weights_path=cfg["weights_path"],
                    )
                if on_gpu:
                    _fitting_patch[fit_key] = cur_patch
                return result
            except Exception as exc:  # torch's OOM is a RuntimeError subclass
                if not (on_gpu and _is_gpu_oom(exc)):
                    raise
                oom = str(exc).split("\n", 1)[0]
            # Outside the except: the traceback would keep the failed
            # attempt's tensors alive through the next one.
            gc.collect()
            free_gpu_caches()
            smaller = smaller_patch(cur_patch)
            memory = _gpu_memory()
            if smaller is None:
                raise RuntimeError(
                    f"PlantSeg GPU out of memory even at patch {cur_patch} "
                    f"({oom}; GPU: {memory or 'unknown'}). The smallest patch "
                    "needs ~3.5 GB; if this GPU has that much in total, "
                    "another process holds it -- the processes on it (ours "
                    "marked *):\n" + gpu_report()
                )
            logger.warning(
                "PlantSeg: out of GPU memory at patch %s (GPU: %s), retrying "
                "at %s",
                cur_patch,
                memory or "unknown",
                smaller,
            )
            cur_patch = trying["patch"] = smaller

    try:
        # The patch loop handles a GPU too small for the patch; this outer
        # retry, a co-tenant briefly holding the memory.
        pmaps = retry_on_oom(
            _predict, enabled=on_gpu, on_release=free_gpu_caches
        )
    finally:
        # One model per tile, and PlantSeg keeps nothing across calls: give
        # its memory back before the batch's next tile, or each one starts
        # with less (a later tile of a batch hit OOM at every patch size).
        gc.collect()
        free_gpu_caches()
    pmaps = np.asarray(pmaps)
    if pmaps.ndim > img.ndim:
        pmaps = pmaps[cfg["boundary_channel"]]
    pmaps = pmaps.reshape(img.shape).astype("float32")
    pmaps = pmaps[tuple(slice(0, s) for s in unpadded)]
    if pmaps.shape != shape:
        pmaps = _zoom_to(pmaps, shape)
    return np.clip(pmaps, 0.0, 1.0)


def _pixel_pitch(voxel_size, ndim: int):
    """Relative voxel spacing for the distance transform, or None.

    Parameters
    ----------
    voxel_size : dict or None
        µm per voxel by axis.
    ndim : int
        The tile's spatial axes.

    Returns
    -------
    tuple of float or None
        Spacing relative to the smallest; None when isotropic or unknown.
    """
    if not voxel_size:
        return None
    axes = "zyx"[-ndim:]
    sizes = [float(voxel_size.get(a) or 0) for a in axes]
    if not all(sizes):
        return None
    smallest = min(sizes)
    pitch = tuple(s / smallest for s in sizes)
    return None if all(abs(p - 1) < 1e-6 for p in pitch) else pitch


def partition(
    pmaps: np.ndarray,
    cfg: dict[str, Any],
    seeds: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Cells from a boundary map, by the configured `segmentation`.

    Parameters
    ----------
    pmaps : np.ndarray
        The boundary probabilities.
    cfg : dict
        The settings :func:`plantseg_fn` built.
    seeds : np.ndarray, optional
        Seed labels, for `"nuclei_watershed"`.
    mask : np.ndarray of bool, optional
        Where cells may be: bounds the flooding of `"nuclei_watershed"`;
        the other modes cover the whole tile and are masked afterwards.

    Returns
    -------
    np.ndarray
        int32 cells.
    """
    mode = cfg["segmentation"]
    if mode == "nuclei_watershed":
        return seeded_watershed(pmaps, seeds, mask=mask)

    from plantseg.functionals import segmentation as ps

    supervoxels = ps.dt_watershed(
        pmaps,
        threshold=cfg["ws_threshold"],
        sigma_seeds=cfg["ws_sigma_seeds"],
        stacked=cfg["ws_stacked"],
        min_size=cfg["ws_min_size"],
        # Distances in physical units on an anisotropic stack: the map is
        # back at the image's own sampling, whatever the U-Net saw.
        pixel_pitch=(
            None
            if cfg["ws_stacked"]
            else _pixel_pitch(cfg["voxel_size"], pmaps.ndim)
        ),
        n_threads=cfg["n_threads"],
    )
    if mode == "dt_watershed":
        return supervoxels
    threads = cfg["n_threads"] or 6
    if mode == "gasp":
        return ps.gasp(
            pmaps,
            supervoxels,
            beta=cfg["beta"],
            post_minsize=cfg["post_minsize"],
            n_threads=threads,
        )
    if mode == "mutex_ws":
        return ps.mutex_ws(
            pmaps,
            supervoxels,
            beta=cfg["beta"],
            post_minsize=cfg["post_minsize"],
            n_threads=threads,
        )
    if mode == "multicut":
        return ps.multicut(
            pmaps,
            supervoxels,
            beta=cfg["beta"],
            post_minsize=cfg["post_minsize"],
        )
    if mode == "lifted_multicut":
        return ps.lifted_multicut_from_nuclei_segmentation(
            pmaps,
            seeds,
            supervoxels,
            beta=cfg["beta"],
            post_minsize=cfg["post_minsize"],
        )
    raise ValueError(f"unknown segmentation {mode!r}")  # pragma: no cover


def _split(tile: np.ndarray, cfg: dict[str, Any]):
    """`(membrane, nuclei or None)`, from what the mode expects.

    A (2, y, x) tile is a [membrane, nuclei] pair only for a mode that uses
    nuclei; otherwise it is a 3-D tile two planes deep (the last z-tile of a
    stack can be), which split_channels' shape rule took for a pair.

    Parameters
    ----------
    tile : np.ndarray
        The tile.
    cfg : dict
        The settings :func:`plantseg_fn` built.

    Returns
    -------
    tuple
    """
    tile = np.asarray(tile)
    if tile.ndim == 4:
        return tile[0], tile[1]
    if (
        tile.ndim == 3
        and tile.shape[0] == 2
        and cfg["segmentation"] in NEEDS_NUCLEI
    ):
        return tile[0], tile[1]
    return tile, None


#: Fewest z-planes a 3-D tile is processed with: PlantSeg reads a stack of
#: 1-2 planes as a 2-D image, and the supervoxel watershed's smoothing
#: (vigra) needs ~8 planes for its kernel. Thinner tiles -- the last z-tile
#: of a stack -- are extended to this depth (last plane repeated) and
#: cropped back.
MIN_DEPTH = 16


def _run(tile: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Predict boundaries, then partition them, for one tile.

    A tile shallower than :data:`MIN_DEPTH` is padded in z first and cut
    back after.

    Parameters
    ----------
    tile : np.ndarray
        The tile, with a nuclear channel for the seeded modes.
    cfg : dict
        The settings :func:`plantseg_fn` built.

    Returns
    -------
    np.ndarray
        int32 cells.

    Raises
    ------
    ValueError
        When a seeded mode gets no second channel.
    """
    membrane, nuclei = _split(tile, cfg)
    if membrane.ndim == 3 and membrane.shape[0] < MIN_DEPTH:
        depth = membrane.shape[0]
        pad = [(0, MIN_DEPTH - depth), (0, 0), (0, 0)]
        if nuclei is not None:
            pad = [(0, 0), *pad]
        # "edge", not a mirror: a mirrored nucleus is a second, separate
        # seed, whose cell then competes for the real planes; a repeated
        # last plane only prolongs what touches it (the same seed).
        deeper = np.pad(np.asarray(tile), pad, mode="edge")
        return _run(deeper, cfg)[:depth]
    mode = cfg["segmentation"]
    if mode in NEEDS_NUCLEI and nuclei is None:
        raise missing_seeds_error(tile.shape)
    ndim = membrane.ndim
    cal = cfg["voxel_size"]
    seeds = None
    if mode in NEEDS_NUCLEI:
        seeds = tile_seeds(nuclei, cfg, ndim)
        if not seeds.any():
            return np.zeros(membrane.shape, "int32")

    mask = None
    if cfg["foreground"] is not None or cfg["max_radius_um"] is not None:
        radius = (
            max_radius_px(cfg["max_radius_um"], ndim, cal)
            if cfg["max_radius_um"] is not None
            else None
        )
        mask = foreground_mask(
            membrane,
            seeds if seeds is not None else np.zeros(membrane.shape, "int32"),
            foreground=cfg["foreground"],
            sigma=_sigma(cfg["foreground_sigma"], ndim, cal, "px"),
            max_radius=radius,
        )

    pmaps = predict_boundaries(membrane, cfg)
    labels = np.asarray(partition(pmaps, cfg, seeds, mask)).astype("int32")
    if mask is not None:
        labels[~mask] = 0
        # Holes the mask punched into cells go back to them.
        labels = fill_enclosed_holes(labels)
    return labels


def segment(tile: np.ndarray, **kwargs: Any) -> np.ndarray:
    """:func:`plantseg_fn` as a direct call, for the workflow's
    `method: "custom"` (`function: "segment"`).

    Parameters
    ----------
    tile : np.ndarray
        The tile.
    **kwargs
        :func:`plantseg_fn`'s keyword arguments.

    Returns
    -------
    np.ndarray
        int32 cells.
    """
    return plantseg_fn(**kwargs)(tile)


setattr(segment, "patchworks_kwargs_target", plantseg_fn)
# Every voxel goes to some cell, so neighbours touch at every tile seam:
# the workflow requires IoU stitching (stitch: "iou") with this function.
setattr(segment, "patchworks_stitch", "iou")
# Checked by the workflow before anything runs (an import spec lookup, no
# import): run from the default environment, the first GPU job failed.
setattr(
    segment,
    "patchworks_requires",
    {
        "plantseg": "PlantSeg is in the plantseg environment: pixi run -e plantseg ..."
    },
)
