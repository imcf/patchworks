"""Optional denoising before segmentation, with CAREamics (Noise2Void).

A noisy membrane is where segmentations break: a wall lost in the noise
merges two cells, noise inside a cell splits it. Noise2Void learns to remove
the noise from the image itself -- no clean ground truth, no annotation --
so a model trained once on a few crops of the store denoises every tile
before the segmentation sees it, whatever the method (Cellpose, PlantSeg,
the nuclei-seeded watershed, a custom function).

Two steps:

1. Train, once, on a GPU node::

       patchworks denoise-train image.zarr --channel 0 --out n2v_membrane.ckpt

   (:func:`train_n2v`; with `nuclei_channel`, train a second model on
   that channel.)

2. Denoise before segmenting -- in the workflow config::

       denoise:
         model: "/path/to/n2v_membrane.ckpt"
         nuclei_model: "/path/to/n2v_nuclei.ckpt"   # optional

   or from the API, :func:`denoise_fn` wraps any per-tile function.

Needs `careamics>=0.3` (`pip install patchworks[careamics]`), which
brings PyTorch. Any CAREamics model works: a checkpoint (`.ckpt`) or a
BioImage.IO archive (`.zip`), Noise2Void, CARE or Noise2Noise.
"""

from __future__ import annotations

import atexit
import logging
import math
import shutil
import tempfile
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .._gpu import free_gpu_caches, retry_on_oom
from .watershed import split_channels

logger = logging.getLogger(__name__)

#: Spatial tile CAREamics predicts at a time, per tile dimensionality: a
#: whole 3-D patchworks tile through a U-Net at once does not fit in VRAM.
DEFAULT_TILE = {3: (16, 256, 256), 2: (512, 512)}


def default_overlap(tile: Sequence[int]) -> tuple[int, ...]:
    """A quarter of each tile side, even, at least 2.

    Parameters
    ----------
    tile : sequence of int
        CAREamics' tile shape.

    Returns
    -------
    tuple of int
        The overlap per axis.

    Examples
    --------
    >>> default_overlap((16, 256, 256))
    (4, 64, 64)
    """
    return tuple(max(2, (int(t) // 4) // 2 * 2) for t in tile)


# Per process: one CAREamist per model file, loaded on first use.
_models: dict[str, Any] = {}
_work_dirs: list[str] = []
_work_cleanup_registered = False


def _cleanup_work_dirs() -> None:
    """Remove temporary CAREamics working directories created in this process."""
    for d in _work_dirs:
        shutil.rmtree(d, ignore_errors=True)
    _work_dirs.clear()


def _require_careamics():
    """Raise a helpful ImportError when CAREamics is not installed.

    Raises
    ------
    ImportError
        Naming the extra and the pixi environment to install.
    """
    try:
        import careamics  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "CAREamics is not installed. Install it with:\n"
            "    pip install patchworks[careamics]\n"
            "or use the workflow's careamics environment:\n"
            "    pixi install -e careamics"
        ) from exc


def _load(path: str) -> Any:
    """The CAREamist for *path*, cached per process.

    Parameters
    ----------
    path : str
        A checkpoint (`.ckpt`) or a BioImage.IO `.zip`.

    Returns
    -------
    careamics.CAREamist

    Raises
    ------
    FileNotFoundError
        When *path* does not exist.
    """
    global _work_cleanup_registered
    if path not in _models:
        from careamics import CAREamist

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"denoising model not found: {path}")
        # Lightning logs and checkpoints go to work_dir: keep them out of
        # the workflow directory.
        work_dir = tempfile.mkdtemp(prefix="pw_careamics_")
        _work_dirs.append(work_dir)
        if not _work_cleanup_registered:
            atexit.register(_cleanup_work_dirs)
            _work_cleanup_registered = True
        source = (
            {"bmz_path": p} if p.suffix == ".zip" else {"checkpoint_path": p}
        )
        _models[path] = CAREamist(
            **source, work_dir=work_dir, enable_progress_bar=False
        )
    return _models[path]


def _release() -> None:
    """Forget the loaded models and clean temporary work dirs (OOM / exit)."""
    _models.clear()
    _cleanup_work_dirs()
    free_gpu_caches()


def denoise_image(
    img: np.ndarray,
    model: str,
    *,
    tile_size: Sequence[int] | None = None,
    tile_overlap: Sequence[int] | None = None,
    batch_size: int = 1,
) -> np.ndarray:
    """Denoise one single-channel `(z, y, x)` or `(y, x)` image.

    Parameters
    ----------
    img : np.ndarray
        The image.
    model : str
        The CAREamics model: a checkpoint or a BioImage.IO `.zip`.
    tile_size : sequence of int, optional
        CAREamics' own tiling (VRAM); default :data:`DEFAULT_TILE`. An image
        that fits one tile is predicted whole.
    tile_overlap : sequence of int, optional
        The overlap of those tiles; default :func:`default_overlap`.
    batch_size : int, optional
        Tiles per forward pass (default 1).

    Returns
    -------
    np.ndarray
        float32, of the same shape.
    """
    img = np.asarray(img, dtype="float32")
    ndim = img.ndim
    axes = "ZYX" if ndim == 3 else "YX"
    tile = tuple(tile_size) if tile_size else DEFAULT_TILE.get(ndim)
    overlap = (
        tuple(tile_overlap)
        if tile_overlap
        else (default_overlap(tile) if tile else None)
    )
    if tile is not None and all(s <= t for s, t in zip(img.shape, tile)):
        tile = overlap = None  # fits in one piece

    def _predict():
        """Run the model on the image.

        Returns
        -------
        np.ndarray
            The prediction.
        """
        preds, _ = _load(str(model)).predict(
            pred_data=img,
            data_type="array",
            axes=axes,
            tile_size=tile,
            tile_overlap=overlap if tile else None,
            batch_size=batch_size,
        )
        return preds[0]

    out = retry_on_oom(_predict, enabled=True, on_release=_release)
    out = np.asarray(out, dtype="float32")
    if out.size != img.size:
        raise ValueError(
            f"denoising returned {out.shape} for an image of {img.shape}; "
            "is the model 2-D while the tiles are 3-D (or the reverse)?"
        )
    return out.reshape(img.shape)


def denoise_tile(tile: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Denoise a tile: `[membrane, nuclei]` each with its own model.

    Parameters
    ----------
    tile : np.ndarray
        One channel, or the segmented channel and a nuclear one stacked on
        the first axis.
    cfg : dict
        `model` for the first channel, `nuclei_model` for the nuclear one
        (which stays as it is without one), optional `two_channel` /
        `spatial_ndim` hints, and `tile_size`, `tile_overlap`, `batch_size`
        as :func:`denoise_image` takes them.

    Returns
    -------
    np.ndarray
        float32, of the same shape.
    """
    kw = dict(
        tile_size=cfg.get("tile_size"),
        tile_overlap=cfg.get("tile_overlap"),
        batch_size=cfg.get("batch_size", 1),
    )
    arr = np.asarray(tile)
    two_ch = cfg.get("two_channel")
    if two_ch is False:
        first, nuclei = arr, None
    elif two_ch is True:
        if arr.ndim < 3 or arr.shape[0] != 2:
            raise ValueError(
                f"two_channel=True expects a (2, ...) tile, got {arr.shape}"
            )
        first, nuclei = arr[0], arr[1]
    else:
        s_ndim = cfg.get("spatial_ndim")
        if s_ndim is None and cfg.get("tile_size"):
            s_ndim = len(cfg["tile_size"])
        if (
            s_ndim is None
            and arr.ndim == 3
            and arr.shape[0] == 2
            and not cfg.get("nuclei_model")
        ):
            model_obj = _load(str(cfg["model"]))
            axes = getattr(
                getattr(getattr(model_obj, "cfg", None), "data_config", None),
                "axes",
                None,
            )
            if isinstance(axes, str) and "z" in axes.lower():
                s_ndim = 3
        first, nuclei = split_channels(arr, spatial_ndim=s_ndim)
    first = denoise_image(first, cfg["model"], **kw)
    if nuclei is None:
        return first
    if cfg.get("nuclei_model"):
        nuclei = denoise_image(nuclei, cfg["nuclei_model"], **kw)
    return np.stack([first, np.asarray(nuclei, "float32")])


def denoise_fn(
    fn: Callable[[np.ndarray], np.ndarray],
    model: str,
    *,
    nuclei_model: str | None = None,
    tile_size: Sequence[int] | None = None,
    tile_overlap: Sequence[int] | None = None,
    batch_size: int = 1,
    spatial_ndim: int | None = None,
    two_channel: bool | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap *fn* so every tile is denoised before *fn* segments it.

    Parameters
    ----------
    fn : callable
        Any per-tile segmentation function.
    model : str
        CAREamics model for the segmented channel: a checkpoint (`.ckpt`,
        e.g. from :func:`train_n2v`) or a BioImage.IO `.zip`.
    nuclei_model : str, optional
        Model for the nuclear channel (`nuclei_channel`), which keeps its
        raw intensities without one.
    tile_size, tile_overlap : sequence of int, optional
        CAREamics' own tiling inside a patchworks tile (VRAM). Defaults:
        :data:`DEFAULT_TILE`, overlapping by :func:`default_overlap`. Each tile side must
        be divisible by 2**depth of the U-Net (4 for the default N2V).
    batch_size : int, optional
        CAREamics tiles per forward pass.
    spatial_ndim : int, optional
        Tile spatial dimensionality (e.g. `3` prevents a thin `(2, y, x)`
        3-D edge tile from being split as two channels).
    two_channel : bool, optional
        Explicitly mark whether incoming tiles stack `[membrane, nuclei]`
        along axis 0; `False` never splits tiles.

    Returns
    -------
    Callable[[ndarray], ndarray]
        Picklable `tile -> labels`.
    """
    _require_careamics()
    for path in (model, nuclei_model):
        if path and not Path(path).exists():
            raise FileNotFoundError(f"denoising model not found: {path}")
    cfg = dict(
        model=str(model),
        nuclei_model=str(nuclei_model) if nuclei_model else None,
        tile_size=tuple(tile_size) if tile_size else None,
        tile_overlap=tuple(tile_overlap) if tile_overlap else None,
        batch_size=int(batch_size),
        spatial_ndim=int(spatial_ndim) if spatial_ndim is not None else None,
        two_channel=two_channel,
    )
    return partial(_denoised, fn=fn, cfg=cfg)


def _denoised(
    tile: np.ndarray, fn: Callable, cfg: dict[str, Any]
) -> np.ndarray:
    """Segment the denoised tile.

    Parameters
    ----------
    tile : np.ndarray
        The raw tile.
    fn : callable
        The segmentation function.
    cfg : dict
        The denoising settings, as :func:`denoise_tile` takes them.

    Returns
    -------
    np.ndarray
        *fn*'s labels.
    """
    return fn(denoise_tile(tile, cfg))


def denoise(tile: np.ndarray, **kwargs: Any) -> np.ndarray:
    """Just the denoised tile, e.g. to look at it before segmenting with it.

    Parameters
    ----------
    tile : np.ndarray
        The raw tile.
    **kwargs
        :func:`denoise_fn`'s keyword arguments, `model` included.

    Returns
    -------
    np.ndarray
        float32.
    """
    _require_careamics()
    model = kwargs.pop("model")
    cfg = dict(model=str(model), **kwargs)
    return denoise_tile(tile, cfg)


# --------------------------------------------------------------- training


def training_crops(
    store: str | Path,
    *,
    channel: int = 0,
    level: int = 0,
    crop_shape: Sequence[int] = (32, 512, 512),
    n_crops: int = 4,
) -> list[np.ndarray]:
    """The *n_crops* brightest crops of a channel, to train a denoiser on.

    Ranked on the store's coarsest pyramid level, so picking them reads
    almost nothing; empty background (nothing to learn the noise of
    *structure* from) is skipped that way too.

    Parameters
    ----------
    store : str or Path
        The OME-Zarr image.
    channel : int, optional
        The channel (default 0).
    level : int, optional
        The pyramid level the crops are read at (default 0).
    crop_shape : sequence of int, optional
        Each crop's shape (default `(32, 512, 512)`), cut to the image.
    n_crops : int, optional
        How many crops (default 4).

    Returns
    -------
    list of np.ndarray
        float32 crops.
    """
    from .._io import load_ome_zarr
    from .ome_zarr import _multiscale_meta

    full = load_ome_zarr(str(store), channel=channel, level=level)
    meta = _multiscale_meta(str(store)) or {}
    n_levels = len(meta.get("datasets") or [None])
    coarse = np.asarray(
        load_ome_zarr(str(store), channel=channel, level=n_levels - 1)
    ).astype("float32")
    shape = tuple(full.shape)
    crop = tuple(
        min(int(c), s) for c, s in zip(tuple(crop_shape)[-len(shape) :], shape)
    )
    starts = [
        np.unique(np.linspace(0, s - c, max(1, math.ceil(s / c))).astype(int))
        for s, c in zip(shape, crop)
    ]
    scale = [cs / s for cs, s in zip(coarse.shape, shape)]
    scored = []
    for corner in np.stack(np.meshgrid(*starts, indexing="ij"), -1).reshape(
        -1, len(shape)
    ):
        box = tuple(
            slice(int(c * f), max(int(c * f) + 1, int(math.ceil((c + w) * f))))
            for c, w, f in zip(corner, crop, scale)
        )
        scored.append(
            (float(coarse[box].mean()), tuple(int(c) for c in corner))
        )
    scored.sort(reverse=True)
    out = []
    for _, corner in scored[: max(1, int(n_crops))]:
        sl = tuple(slice(c, c + w) for c, w in zip(corner, crop))
        out.append(np.asarray(full[sl], dtype="float32"))
    return out


def train_n2v(
    store: str | Path,
    out: str | Path,
    *,
    channel: int = 0,
    level: int = 0,
    crop_shape: Sequence[int] = (32, 512, 512),
    n_crops: int = 4,
    patch_size: Sequence[int] | None = None,
    batch_size: int = 8,
    epochs: int = 30,
    n2v2: bool = False,
    work_dir: str | Path | None = None,
) -> Path:
    """Train a Noise2Void model on crops of one channel of *store*.

    Parameters
    ----------
    store : str or Path
        OME-Zarr image (the workflow's `<work_dir>/image.zarr`).
    out : str or Path
        Where to write the trained checkpoint (`.ckpt`), which
        `denoise: {model: ...}` then loads.
    channel, level : int, optional
        Channel and pyramid level -- the ones the segmentation reads.
    crop_shape, n_crops : sequence of int, int, optional
        What to train on: the *n_crops* brightest crops of that shape
        (:func:`training_crops`). A few hundred million voxels is plenty;
        Noise2Void learns the noise, not the objects.
    patch_size : sequence of int, optional
        Training patch, `(z, y, x)` or `(y, x)`; each side a multiple of
        8 and at least 8. Default `(16, 64, 64)` / `(64, 64)`.
    batch_size, epochs : int, optional
        Training length. 30 epochs takes minutes to an hour on one GPU.
    n2v2 : bool, optional
        Noise2Void2 (fewer checkerboard artefacts on structured noise).
    work_dir : str or Path, optional
        Where CAREamics keeps its logs and intermediate checkpoints.

    Returns
    -------
    Path
        *out*.
    """
    _require_careamics()
    from careamics import CAREamist
    from careamics.config import create_n2v_config

    crops = training_crops(
        store,
        channel=channel,
        level=level,
        crop_shape=crop_shape,
        n_crops=n_crops,
    )
    ndim = crops[0].ndim
    axes = "ZYX" if ndim == 3 else "YX"
    if patch_size is None:
        patch_size = (16, 64, 64) if ndim == 3 else (64, 64)
    patch_size = tuple(
        _fit_patch(p, s) for p, s in zip(patch_size, crops[0].shape)
    )
    logger.info(
        "training Noise2Void on %d crop(s) of %s, patch %s",
        len(crops),
        crops[0].shape,
        patch_size,
    )
    # CAREamics holds back n_val_patches of the training patches for
    # validation (8 by default) and refuses when there are not more than
    # that: keep about a fifth for a small training set.
    n_patches = sum(
        math.prod(s // p for s, p in zip(c.shape, patch_size)) for c in crops
    )
    config = create_n2v_config(
        experiment_name="patchworks_n2v",
        data_type="array",
        axes=axes,
        patch_size=list(patch_size),
        batch_size=int(batch_size),
        num_epochs=int(epochs),
        use_n2v2=bool(n2v2),
        n_val_patches=max(1, min(8, n_patches // 5)),
    )
    work_dir = Path(work_dir or tempfile.mkdtemp(prefix="pw_n2v_"))
    careamist = CAREamist(config, work_dir=work_dir)
    careamist.train(train_data=crops if len(crops) > 1 else crops[0])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    careamist.trainer.save_checkpoint(out)
    logger.info("Noise2Void model written to %s", out)
    return out


def _floor8(n: int) -> int:
    """Largest multiple of 8 <= n (at least 8).

    Parameters
    ----------
    n : int
        A patch side.

    Returns
    -------
    int
    """
    return max(8, (int(n) // 8) * 8)


def _fit_patch(patch: int, side: int) -> int:
    """Clamp *patch* to fit within *side*, aligned to 8 when `side >= 8`.

    Parameters
    ----------
    patch : int
        Requested patch extent along one axis.
    side : int
        Crop extent along the same axis.

    Returns
    -------
    int
    """
    s = int(side)
    if s < 8:
        return min(int(patch), max(1, s))
    return min(int(patch), _floor8(s))
