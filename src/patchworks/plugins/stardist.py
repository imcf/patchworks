"""StarDist plugin for patchworks: round nuclei, also crowded ones.

StarDist (https://github.com/stardist/stardist) describes every object as a
star-convex shape, so touching nuclei come out as separate whole ones. It
suits nuclei and other round objects, not cells with long arms or cilia.

Its pretrained fluorescence model is 2-D: on a stack it segments each plane,
and the planes are joined (:func:`patchworks.join_planes`). The one
pretrained 3-D model, `"3D_demo"`, was trained on simulated nuclei; a 3-D
model trained on your own crops is given by its folder.

Usage
-----
>>> from patchworks import tile_process  # doctest: +SKIP
>>> from patchworks.plugins.stardist import stardist_fn  # doctest: +SKIP
>>> tile_process("image.zarr", stardist_fn(), channel=0,  # doctest: +SKIP
...              tile_shape=(32, 1024, 1024), overlap=(4, 48, 48),
...              write_to="nuclei.zarr")
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence, Union

import numpy as np

from .._postprocess import join_planes

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "2D_versatile_fluo"

_ENV_HINT = "StarDist is in the stardist environment: pixi run -e stardist ..."

# One model per process, by name or folder.
_model_cache: dict[str, Any] = {}


def _require_stardist() -> Any:
    """The `stardist.models` module.

    Returns
    -------
    module

    Raises
    ------
    ImportError
        When StarDist or TensorFlow is missing, with how to install them.
    """
    try:
        from stardist import models
    except ImportError as exc:
        raise ImportError(
            f"StarDist cannot be imported ({exc}). Install it with:\n"
            '    pip install "patchworks[stardist]"\n'
            "or, in the workflow, use its environment: pixi run -e stardist"
        ) from exc
    return models


def available_models() -> list[str]:
    """The pretrained models for one channel of fluorescence.

    Returns
    -------
    list of str
    """
    return ["2D_versatile_fluo", "2D_paper_dsb2018", "2D_demo", "3D_demo"]


def _share_gpu() -> None:
    """Let TensorFlow take GPU memory as it needs it, not all of it at once."""
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:  # TensorFlow already started
            logger.info("GPU memory growth not set: %s", exc)


def _get_model(model: str) -> Any:
    """Load a model, once per process.

    Parameters
    ----------
    model : str
        A pretrained model's name, or the folder of one trained yourself.

    Returns
    -------
    StarDist2D or StarDist3D

    Raises
    ------
    ValueError
        When it is neither, or takes more than one channel.
    """
    if model in _model_cache:
        return _model_cache[model]
    models = _require_stardist()
    _share_gpu()
    folder = Path(model).expanduser()
    if (folder / "config.json").is_file():
        import json

        n_dim = json.loads((folder / "config.json").read_text())["n_dim"]
        cls = models.StarDist3D if n_dim == 3 else models.StarDist2D
        folder = folder.resolve()
        loaded = cls(None, name=folder.name, basedir=str(folder.parent))
    elif model in available_models():
        cls = models.StarDist3D if model[0] == "3" else models.StarDist2D
        loaded = cls.from_pretrained(model)
    else:
        raise ValueError(
            f"StarDist model {model!r} is neither a pretrained one "
            f"({', '.join(available_models())}) nor the folder of a trained "
            "one (with its config.json)"
        )
    if loaded.config.n_channel_in != 1:
        raise ValueError(
            f"StarDist model {model!r} takes {loaded.config.n_channel_in} "
            "channels; only models of one channel are supported"
        )
    _model_cache[model] = loaded
    return loaded


def fetch_model(model: str = DEFAULT_MODEL) -> None:
    """Download a pretrained model now, not on a GPU node.

    Compute nodes often have no internet access; the segment jobs then load
    the copy fetched here, in `~/.keras`. A trained model's folder is only
    checked.

    Parameters
    ----------
    model : str, optional
        A pretrained model's name, or a trained model's folder.
    """
    _get_model(model)


def stardist_fn(
    model: str = DEFAULT_MODEL,
    *,
    prob_thresh: float | None = None,
    nms_thresh: float | None = None,
    scale: "float | Sequence[float] | None" = None,
    stitch_threshold: float = 0.3,
    n_tiles: "Sequence[int] | None" = None,
    intensity_range: "Sequence[float] | None" = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a StarDist segmentation for `tile_process`.

    Parameters
    ----------
    model : str, optional
        A pretrained model (:func:`available_models`), or the folder of one
        trained yourself. Default `"2D_versatile_fluo"`, for nuclei in
        fluorescence. A 2-D model segments a stack plane by plane, and the
        planes are joined.
    prob_thresh : float, optional
        How sure StarDist must be of an object, 0 to 1: lower finds more,
        and more false ones. Default: the value stored with the model.
    nms_thresh : float, optional
        How much two objects may overlap, 0 to 1, before only the surer is
        kept: higher keeps more of a crowded region. Default: the value
        stored with the model.
    scale : float or sequence of float, optional
        Zoom the image by this before StarDist sees it (the labels come back
        at the original size): one factor for every axis -- y and x only for
        a 2-D model -- or one per axis of the model. For nuclei much larger
        than those it was trained on, below 1; much smaller, above 1.
        Default: no zoom.
    stitch_threshold : float, optional
        For a 2-D model on a stack: how much (intersection over union) the
        outlines of neighbouring planes must overlap to be one nucleus
        (:func:`patchworks.join_planes`; default 0.3).
    n_tiles : sequence of int, optional
        Pieces StarDist cuts each tile into, per axis of the model, to fit
        the GPU's memory; they are put back together without seams.
        Default: from the patch size the model was trained with.
    intensity_range : sequence of float, optional
        `(low, high)` mapped to 0 and 1 in every tile. The workflow measures
        it once over the image; without it each tile is scaled by its own
        1 and 99.8 percentiles, and neighbouring tiles get different
        contrast.

    Returns
    -------
    callable
        `(tile) -> int32 labels`, picklable. The tile is `(y, x)` or
        `(z, y, x)`, one channel.

    Examples
    --------
    >>> fn = stardist_fn(prob_thresh=0.4)
    >>> fn = stardist_fn("models/my_nuclei_3d")  # trained on your own crops
    """
    if not 0 < stitch_threshold <= 1:
        raise ValueError(
            f"stitch_threshold must be in (0, 1]; got {stitch_threshold!r}"
        )
    cfg = {
        "model": str(model),
        "prob_thresh": prob_thresh,
        "nms_thresh": nms_thresh,
        "scale": scale,
        "stitch_threshold": stitch_threshold,
        "n_tiles": n_tiles,
        "intensity_range": intensity_range,
    }
    return partial(_run, cfg=cfg)


def _pieces(
    shape: Sequence[int], scale: Union[Sequence[float], None], config: Any
) -> tuple[int, ...]:
    """How many pieces to cut an image into for one prediction.

    As large as one training batch, which fitted the GPU it was trained on.

    Parameters
    ----------
    shape : sequence of int
        The image's shape.
    scale : sequence of float or None
        The zoom applied before the prediction, per axis.
    config : stardist Config2D or Config3D
        The model's: its patch and batch size.

    Returns
    -------
    tuple of int
        Per axis, at least 1.
    """
    zoom = scale or [1.0] * len(shape)
    batch = config.train_batch_size ** (1 / config.n_dim)
    return tuple(
        max(1, int(np.ceil(n * f / (p * batch))))
        for n, f, p in zip(shape, zoom, config.train_patch_size)
    )


def _run(tile: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Segment one tile.

    Parameters
    ----------
    tile : np.ndarray
        `(y, x)` or `(z, y, x)`, one channel.
    cfg : dict
        From :func:`stardist_fn`.

    Returns
    -------
    np.ndarray
        int32 labels of the tile's shape.
    """
    from .._intensity import scale_intensity

    tile = np.asarray(tile)
    if tile.ndim not in (2, 3):
        raise ValueError(
            f"StarDist segments one channel, (y, x) or (z, y, x); got a tile "
            f"of shape {tile.shape}"
        )
    limits = cfg["intensity_range"]
    if limits is None:
        limits = np.percentile(tile, (1, 99.8)).tolist()
    low, high = (float(v) for v in limits)
    if high <= low:  # one value throughout: nothing to find
        return np.zeros(tile.shape, dtype=np.int32)
    image = scale_intensity(tile, [(low, high)])
    model = _get_model(cfg["model"])
    n_dim = model.config.n_dim
    scale = cfg["scale"]
    if scale is not None:
        scale = [float(f) for f in np.broadcast_to(scale, n_dim)]

    def predict(img: np.ndarray) -> np.ndarray:
        """StarDist on one image of the model's own dimensions.

        Parameters
        ----------
        img : np.ndarray
            Scaled intensities.

        Returns
        -------
        np.ndarray
            int32 labels.
        """
        labels = model.predict_instances(
            img,
            prob_thresh=cfg["prob_thresh"],
            nms_thresh=cfg["nms_thresh"],
            scale=scale,
            n_tiles=cfg["n_tiles"] or _pieces(img.shape, scale, model.config),
            show_tile_progress=False,
        )[0]
        return np.asarray(labels, dtype=np.int32)

    if n_dim == tile.ndim:
        return predict(image)
    if n_dim == 3:
        raise ValueError(
            f"{cfg['model']} is a 3-D model and the image is 2-D: use "
            f'"{DEFAULT_MODEL}"'
        )
    planes = np.stack([predict(plane) for plane in image])
    return join_planes(planes, cfg["stitch_threshold"])


def segment(tile: np.ndarray, **kwargs: Any) -> np.ndarray:
    """:func:`stardist_fn` as a direct call, for the workflow's
    `method: "custom"` (`function: "segment"`).

    Parameters
    ----------
    tile : np.ndarray
        The tile.
    **kwargs
        :func:`stardist_fn`'s keyword arguments.

    Returns
    -------
    np.ndarray
        int32 labels.
    """
    return stardist_fn(**kwargs)(tile)


setattr(segment, "patchworks_kwargs_target", stardist_fn)
# Checked by the workflow before anything runs (an import spec lookup, no
# import), rather than failing in the first GPU job.
setattr(
    segment,
    "patchworks_requires",
    {"stardist": _ENV_HINT, "tensorflow": _ENV_HINT},
)
