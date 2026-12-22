"""Difference-of-Gaussians plugin for patchworks.

Optional deconvolution (pycudadecon) followed by a DoG blob/spot detector:
threshold the difference of two Gaussian blurs and label connected
components. CPU (scipy) or GPU (cupy) backed.

Usage
-----
>>> from patchworks.plugins.dog import dog_label_fn  # doctest: +SKIP
>>> from patchworks import tile_process  # doctest: +SKIP
>>>
>>> fn = dog_label_fn(low_sigma=1.0, high_sigma=3.0, threshold=0.02)  # doctest: +SKIP
>>> result = tile_process("image.zarr", fn, tile_shape=(1, 2048, 2048),  # doctest: +SKIP
...                       overlap=8, write_to="labels.zarr", progress=True)

With deconvolution first (widen `overlap` to cover the PSF support):

>>> fn = dog_label_fn(  # doctest: +SKIP
...     low_sigma=1.0, high_sigma=3.0, threshold=0.02,
...     decon_kwargs=dict(psf=psf, dxpsf=xy_scale, dxdata=xy_scale,
...                        dzpsf=z_scale, dzdata=z_scale,
...                        wavelength=wavelength, na=numerical_aperture,
...                        nimm=refractive_index),
... )
>>> result = tile_process("image.zarr", fn, tile_shape=(1, 2048, 2048), overlap=32)  # doctest: +SKIP

For the Snakemake workflow's `method: "custom"` (see
docs/guide/custom_segmentation.md), use the
:func:`segment` adapter instead of the factory directly:

>>> # custom: {module: "patchworks.plugins.dog", function: "segment",
>>> #          kwargs: {low_sigma: 1.0, high_sigma: 3.0, threshold: 0.02}}
"""

from __future__ import annotations

import logging
import threading
from functools import partial
from typing import Any, Callable

import numpy as np

from .._gpu import free_gpu_caches, retry_on_oom

logger = logging.getLogger(__name__)


def _require_cupy():
    """Raise an actionable ImportError if cupy is not installed.

    Returns
    -------
    None
    """
    try:
        import cupy  # noqa: F401
        import cupyx.scipy.ndimage  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "cupy is not installed. Install a build matching your CUDA "
            "version (e.g. pip install cupy-cuda12x), or use use_gpu=False "
            "for the CPU (scipy) path."
        ) from exc


def _require_pycudadecon():
    """Raise an actionable ImportError if pycudadecon is not installed.

    Returns
    -------
    None
    """
    try:
        import pycudadecon  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "pycudadecon is not installed. Install it with:\n"
            "    pip install pycudadecon\n"
            "or drop decon_kwargs to skip deconvolution."
        ) from exc


def decon_voxel_kwargs(
    voxel_size: dict[str, float], psf_voxel_size: dict[str, float] | None = None
) -> dict[str, float]:
    """pycudadecon's voxel-size arguments, derived from a calibration.

    `dxdata`/`dzdata` describe the **image**, so they come straight from
    its calibration. `dxpsf`/`dzpsf` describe the **PSF file**, which is
    only the same when the PSF was acquired on the same system at the same
    sampling -- pass *psf_voxel_size* when it was not.

    Getting these wrong does not fail loudly: deconvolution just returns a
    subtly wrong result, which is why deriving them beats retyping them.

    Parameters
    ----------
    voxel_size : dict
        Image calibration, e.g. from
        :func:`patchworks.plugins.ome_zarr.read_pixel_size`. Needs `x` (or
        `y`) for the lateral size and `z` for the axial one.
    psf_voxel_size : dict, optional
        The PSF's own calibration. Defaults to *voxel_size*.

    Returns
    -------
    dict
        `dxdata`/`dzdata`/`dxpsf`/`dzpsf`, omitting any the
        calibration cannot supply.

    Examples
    --------
    >>> decon_voxel_kwargs({"z": 0.2, "y": 0.1, "x": 0.1})
    {'dxdata': 0.1, 'dzdata': 0.2, 'dxpsf': 0.1, 'dzpsf': 0.2}
    """

    def _lateral(cal):
        """The lateral voxel size, warning when x and y differ.

        Parameters
        ----------
        cal : dict
            A calibration with `x` and/or `y`.

        Returns
        -------
        float or None
            x (else y); None without either.
        """
        x, y = cal.get("x"), cal.get("y")
        if x and y and abs(x - y) > 1e-9 * max(x, y):
            logger.warning(
                "anisotropic lateral calibration (x=%s, y=%s); pycudadecon "
                "takes a single lateral size, using x.",
                x,
                y,
            )
        return x or y

    psf_cal = psf_voxel_size if psf_voxel_size is not None else voxel_size
    out: dict[str, float] = {}
    for key, value in (
        ("dxdata", _lateral(voxel_size)),
        ("dzdata", voxel_size.get("z")),
        ("dxpsf", _lateral(psf_cal)),
        ("dzpsf", psf_cal.get("z")),
    ):
        if value:
            out[key] = float(value)
    return out


def dog_label_fn(
    low_sigma: float | tuple[float, ...],
    high_sigma: float | tuple[float, ...],
    threshold: float,
    *,
    use_gpu: bool = False,
    decon_kwargs: dict[str, Any] | None = None,
    voxel_size: dict[str, float] | None = None,
    sigma_units: str = "px",
    connectivity: int = 1,
    intensity_range: "tuple[float, float] | None" = None,
    low_threshold: "float | None" = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a ready-to-use DoG labeler for `tile_process`.

    Parameters
    ----------
    low_sigma, high_sigma : float or tuple[float, ...]
        Gaussian sigmas for the narrow/wide blur, one number or one per axis.
        `dog = blur(low_sigma) - blur(high_sigma)`. In pixels by default,
        which on an anisotropic stack blurs z far further (physically) than
        x/y; see *sigma_units*.
    threshold : float
        Binary threshold applied to the DoG image (`dog > threshold`):
        in the image's intensity units, or, with *intensity_range*, as a
        fraction of that range.
    use_gpu : bool, optional
        Run gaussian_filter + label on GPU via cupy/cupyx instead of scipy.
        Independent of `decon_kwargs` — pycudadecon always needs a CUDA
        GPU regardless of this flag (it takes/returns plain NumPy), and this
        flag only picks the backend for the blur/label steps that follow.
    decon_kwargs : dict[str, Any], optional
        If given, each tile is first deconvolved via
        `pycudadecon.decon(block, **decon_kwargs)` before the DoG step.
        `None` (default) skips deconvolution. pycudadecon is CUDA-only, so
        a SLURM job running this needs a GPU allocated regardless of
        `use_gpu` above. Widen `tile_process`'s `overlap` to cover the
        PSF support when deconvolving, so edge tiles don't get truncated
        context.

        `dxdata`/`dzdata`/`dxpsf`/`dzpsf` are filled in from
        *voxel_size* when you leave them out, so the voxel sizes cannot drift
        away from the image they describe. Anything you set explicitly wins.
    voxel_size : dict[str, float], optional
        Physical voxel size as `{"z": .., "y": .., "x": ..}`. The Snakemake
        workflow passes the image's own calibration automatically; from the
        API, :func:`patchworks.plugins.ome_zarr.read_pixel_size` reads it from
        a store.
    sigma_units : str, optional
        `"px"` (default) or `"um"`. With `"um"` the sigmas are
        physical distances, converted per axis with *voxel_size* -- so a
        cilium is blurred by the same distance along z as across it, however
        coarse the z-step.
    connectivity : int, optional
        Which voxels of the thresholded mask belong together: 1 (default)
        sharing a face; 2 also an edge; 3 also a corner (in 3-D, 6-, 18- and
        26-neighbours). A thin oblique cilium is a staircase of voxels that
        touch along edges or corners, and breaks into fragments at 1. The
        merge must join tiles with the same value: the workflow passes it on
        by itself; from the API, give `merge_tile_labels(connectivity=)`.

    intensity_range : tuple[float, float], optional
        `(low, high)` of the whole image's channel, from
        :func:`patchworks.intensity_range`; the workflow measures it (1st
        and 99.9th percentiles). The DoG is divided by `high - low`, so
        *threshold* means the same on an 8-bit or a 16-bit image, and on
        every tile. Without it a threshold such as 0.02 is in raw counts,
        which on a 16-bit image keeps nearly every voxel brighter than its
        surroundings and joins them into a few huge objects.
    low_threshold : float, optional
        Hysteresis: an object is every connected voxel above
        *low_threshold*, provided one of them is above *threshold*. A cilium
        keeps its dim end without dim specks being kept too. Same units as
        *threshold*, and not above it. `None` (default): *threshold* alone.
        The part of an object reaching into a tile without its bright voxels
        is dropped there, so `overlap` should cover the length of a dim end.

    Returns
    -------
    Callable[[ndarray], ndarray]
        Picklable function ready for `tile_process`.
    """
    if connectivity not in (1, 2, 3):
        raise ValueError(
            f"connectivity must be 1, 2 or 3, got {connectivity!r}"
        )
    if low_threshold is not None and low_threshold > threshold:
        raise ValueError(
            f"low_threshold ({low_threshold:g}) must not be above threshold "
            f"({threshold:g}): it extends what threshold finds"
        )
    if sigma_units not in ("px", "um"):
        raise ValueError(
            f'sigma_units must be "px" or "um", got {sigma_units!r}'
        )
    if sigma_units == "um":
        if not voxel_size:
            raise ValueError('sigma_units="um" needs voxel_size')
        low_sigma = _physical_sigma(low_sigma, voxel_size)
        high_sigma = _physical_sigma(high_sigma, voxel_size)
        logger.info(
            "DoG sigmas in pixels (z, y, x): low %s, high %s",
            low_sigma,
            high_sigma,
        )
    if use_gpu:
        _require_cupy()
    if decon_kwargs is not None:
        _require_pycudadecon()
        if voxel_size:
            # Derived values fill gaps only -- an explicit dxpsf for a PSF
            # sampled differently from the data must not be overwritten.
            derived = decon_voxel_kwargs(voxel_size)
            missing = {
                k: v for k, v in derived.items() if k not in decon_kwargs
            }
            if missing:
                logger.info(
                    "decon voxel sizes taken from the image calibration: %s",
                    missing,
                )
                decon_kwargs = {**decon_kwargs, **missing}
    cfg = {
        "low_sigma": low_sigma,
        "high_sigma": high_sigma,
        "threshold": threshold,
        "low_threshold": low_threshold,
        "use_gpu": use_gpu,
        "decon_kwargs": decon_kwargs,
        "connectivity": connectivity,
        "scale": 1.0,
    }
    if intensity_range is not None:
        low, high = (float(v) for v in intensity_range)
        cfg["scale"] = high - low if high > low else 1.0
        logger.info(
            "DoG threshold %g of the intensity range %g..%g: %g in counts",
            threshold,
            low,
            high,
            threshold * cfg["scale"],
        )
    return partial(_run, dog_dict=cfg)


# pycudadecon.decon's keywords, by the step they configure. The one-shot
# decon() rebuilds the OTF and re-initialises cudaDecon on every call -- for
# every tile -- so the plugin drives the steps itself and caches both.
_OTF_KEYS = (
    "dzpsf",
    "dxpsf",
    "wavelength",
    "na",
    "nimm",
    "otf_bgrd",
    "krmax",
    "fixorigin",
    "cleanup_otf",
    "max_otf_size",
    "skewed_decon",
)
_INIT_KEYS = (
    "dzdata",
    "dxdata",
    "dzpsf",
    "dxpsf",
    "deskew",
    "rotate",
    "width",
    "skewed_decon",
)
_RUN_KEYS = (
    "background",
    "n_iters",
    "shift",
    "napodize",
    "nz_blend",
    "pad_val",
    "dup_rev_z",
    "skewed_decon",
)
# Per process: cudaDecon keeps one global context, so one cached state.
_decon_state: dict[str, Any] = {}
_decon_lock = threading.Lock()


def _drop_decon_state_unlocked() -> None:
    """Release cudaDecon's state without acquiring `_decon_lock`."""
    if _decon_state.get("ctx_key") is not None:
        try:
            import pycudadecon

            pycudadecon.rl_cleanup()
        except Exception:  # pragma: no cover - best effort on the way out
            logger.debug("rl_cleanup failed", exc_info=True)
    otf_dir = _decon_state.get("otf_dir")
    _decon_state.clear()
    if otf_dir:
        import shutil

        shutil.rmtree(otf_dir, ignore_errors=True)


def _drop_decon_state() -> None:
    """Release cudaDecon's context and forget the cache (OOM, process end)."""
    with _decon_lock:
        _drop_decon_state_unlocked()


# cudaDecon's C functions take these as integers; a config or form gives
# 520.0 as readily as 520, and ctypes refuses a float ("argument 3:
# 'float' object cannot be interpreted as an integer").
_DECON_INT_KEYS = ("wavelength", "krmax", "fixorigin")


def _decon_ints(kwargs: dict[str, Any]) -> dict[str, Any]:
    """*kwargs* with :data:`_DECON_INT_KEYS` as integers (rounded).

    Parameters
    ----------
    kwargs : dict
        pycudadecon's keyword arguments, from a config that may hold floats.

    Returns
    -------
    dict
    """
    return {
        k: int(round(float(v)))
        if k in _DECON_INT_KEYS and v is not None and not isinstance(v, bool)
        else v
        for k, v in kwargs.items()
    }


def _cached_decon(img: np.ndarray, kwargs: dict[str, Any]) -> np.ndarray:
    """`pycudadecon.decon(img, **kwargs)`, with its setup cached per process.

    The OTF is generated once per PSF + OTF settings, and cudaDecon is
    initialised once per tile shape (edge tiles differ, and re-initialise).
    A PSF given as an array, or any keyword the cache does not model, falls
    back to the uncached one-shot call.

    Parameters
    ----------
    img : np.ndarray
        The tile, float32.
    kwargs : dict
        pycudadecon's keyword arguments: `psf` (a file), the OTF's, the
        initialisation's and the run's.

    Returns
    -------
    np.ndarray
        The deconvolved tile.
    """
    import os

    import pycudadecon

    kwargs = _decon_ints(kwargs)
    known = {"psf", *_OTF_KEYS, *_INIT_KEYS, *_RUN_KEYS}
    psf = kwargs.get("psf")
    if not isinstance(psf, (str, os.PathLike)) or set(kwargs) - known:
        with _decon_lock:
            return pycudadecon.decon(images=img, **kwargs)

    otf_kw = {k: kwargs[k] for k in _OTF_KEYS if k in kwargs}
    otf_key = (str(psf), repr(sorted(otf_kw.items())))
    init_kw = {k: kwargs[k] for k in _INIT_KEYS if k in kwargs}
    ctx_key = (tuple(img.shape), otf_key, repr(sorted(init_kw.items())))
    with _decon_lock:
        if _decon_state.get("otf_key") != otf_key:
            import tempfile

            _drop_decon_state_unlocked()
            otf_dir = tempfile.mkdtemp(prefix="pws_otf_")
            path = os.path.join(otf_dir, "otf.tif")
            pycudadecon.make_otf(str(psf), path, **otf_kw)
            _decon_state.update(otf_key=otf_key, otf_path=path, otf_dir=otf_dir)
            if not _decon_state.get("atexit"):
                import atexit

                atexit.register(_drop_decon_state)
                _decon_state["atexit"] = True

        if _decon_state.get("ctx_key") != ctx_key:
            if _decon_state.get("ctx_key") is not None:
                pycudadecon.rl_cleanup()
            pycudadecon.rl_init(img.shape, _decon_state["otf_path"], **init_kw)
            _decon_state["ctx_key"] = ctx_key
        return pycudadecon.rl_decon(
            img, **{k: kwargs[k] for k in _RUN_KEYS if k in kwargs}
        )


def _axial_fwhm_um(wavelength_nm: float, na: float, n: float) -> float:
    """Widefield axial FWHM, `0.88 lambda / (n - sqrt(n^2 - NA^2))`.

    Parameters
    ----------
    wavelength_nm : float
        Emission wavelength, nm.
    na : float
        Numerical aperture; capped just under *n*.
    n : float
        Immersion refractive index.

    Returns
    -------
    float
        In µm.
    """
    na = min(na, n * 0.999)
    return 0.88 * (wavelength_nm / 1000) / (n - (n * n - na * na) ** 0.5)


def _resolve_dup_rev_z(
    kwargs: dict[str, Any], shape: tuple[int, ...]
) -> dict[str, Any]:
    """Decide `dup_rev_z: "auto"` for a tile of *shape*.

    cudaDecon's FFTs wrap around in z, so on a tile only a few PSF lengths
    deep, light from its top planes bleeds into its bottom ones (and back):
    faint ghost copies of objects near either face. `dup_rev_z` mirrors
    the stack in z first, which removes the wrap at twice the z-work. "auto"
    turns it on when the tile is shallower than 4 axial FWHMs of the PSF
    (estimated from wavelength, NA and immersion index -- the same values
    the OTF is built from).

    Parameters
    ----------
    kwargs : dict
        pycudadecon's keyword arguments; anything but `dup_rev_z="auto"`
        is returned as is.
    shape : tuple of int
        The tile's shape, z first.

    Returns
    -------
    dict
        *kwargs* with `dup_rev_z` True or False.
    """
    if kwargs.get("dup_rev_z") != "auto":
        return kwargs
    if len(shape) < 3:
        return {**kwargs, "dup_rev_z": False}
    fwhm = _axial_fwhm_um(
        float(kwargs.get("wavelength", 520)),
        float(kwargs.get("na", 1.25)),
        float(kwargs.get("nimm", 1.3)),
    )
    depth = shape[0] * float(kwargs.get("dzdata", 0.5))
    on = depth < 4 * fwhm
    key = (tuple(shape), on)
    with _decon_lock:
        if _decon_state.get("dup_logged") != key:
            logger.info(
                "dup_rev_z auto: tile depth %.2f um vs axial FWHM %.2f um -> %s",
                depth,
                fwhm,
                "mirroring in z (tile too shallow for the PSF)"
                if on
                else "off",
            )
            _decon_state["dup_logged"] = key
    return {**kwargs, "dup_rev_z": on}


def _physical_sigma(
    sigma: float | tuple[float, ...], voxel_size: dict[str, float]
) -> tuple[float, ...]:
    """Micrometre sigma(s) -> per-axis pixel sigmas, ordered (z, y, x).

    Parameters
    ----------
    sigma : float or tuple of float
        A scalar applies to every axis; a 2-tuple is (y, x); a 3-tuple is
        (z, y, x).
    voxel_size : dict of str to float
        µm per voxel by axis; an axis it lacks falls back to 1 µm.

    Returns
    -------
    tuple of float
    """
    axes = "zyx"
    values = (
        tuple(float(v) for v in sigma)
        if isinstance(sigma, (tuple, list))
        else (float(sigma),) * 3
    )
    names = axes[-len(values) :]
    return tuple(
        v / float(voxel_size.get(a) or 1.0) for v, a in zip(values, names)
    )


def _fit_sigma(sigma: Any, ndim: int) -> Any:
    """Trim a (z, y, x) sigma to a 2-D tile's (y, x).

    Parameters
    ----------
    sigma : float or sequence of float
        A scalar is returned as is.
    ndim : int
        The tile's number of axes.

    Returns
    -------
    float or tuple of float
    """
    if np.isscalar(sigma) or len(sigma) == ndim:
        return sigma
    return tuple(sigma)[-ndim:]


def _run(block: np.ndarray, dog_dict: dict[str, Any]) -> np.ndarray:
    """Deconvolve (optional), then DoG-threshold-label one tile.

    Parameters
    ----------
    block : np.ndarray
        One image tile.
    dog_dict : dict
        Configuration from :func:`dog_label_fn`.

    Returns
    -------
    np.ndarray
        Integer (`int32`) label array of the same shape.
    """
    use_gpu = dog_dict["use_gpu"]
    # Deconvolution is CUDA whatever use_gpu says: retry device OOMs.
    gpu_involved = bool(use_gpu or dog_dict["decon_kwargs"] is not None)
    return retry_on_oom(
        lambda: _segment_once(block, dog_dict, use_gpu),
        enabled=gpu_involved,
        # Give the co-tenant cudaDecon's buffers too, not just cupy's pool.
        on_release=_drop_decon_state,
    )


# Mirrored margin around each side of a tile in y and x before deconvolution.
DECON_MARGIN = 8


def _fft_size(n: int) -> int:
    """The smallest even length >= *n* with no prime factor above 5.

    cudaDecon trims every axis down to such a length (783 -> 768), so a
    tile already that long goes through whole.

    Parameters
    ----------
    n : int
        The length needed.

    Returns
    -------
    int

    Examples
    --------
    >>> [_fft_size(n) for n in (783, 799, 1080, 1084, 126, 2)]
    [800, 800, 1080, 1152, 128, 2]
    """
    size = max(int(n), 2)
    while True:
        if size % 2 == 0:
            rest = size
            for p in (2, 3, 5):
                while rest % p == 0:
                    rest //= p
            if rest == 1:
                return size
        size += 1


def _pad_for_decon(img: np.ndarray) -> tuple[np.ndarray, tuple[slice, ...]]:
    """*img* mirrored out in y and x for deconvolution, and the slices of
    the original inside it.

    Two things went wrong at a tile's edges without it. cudaDecon trimmed
    each axis to an FFT-friendly length and the lost strip (13-15 px of a
    783 x 781 tile) had to be filled with copies of the last row and column,
    where DoG found streaks; and its FFTs wrap around, so light near one
    edge bled onto the opposite one. Both put the damage exactly where
    neighbouring tiles overlap and are stitched: seams orphaned labels at
    several times the rate inside tiles. Mirroring by at least
    :data:`DECON_MARGIN` on each side, up to a length cudaDecon keeps whole,
    moves both effects out of the tile. z is left alone: `dup_rev_z`
    covers its wrap, and its depth decides that.

    Parameters
    ----------
    img : np.ndarray
        The tile, y and x its last two axes.

    Returns
    -------
    tuple
        `(padded, inner)`: the mirrored tile, and the slices of *img*
        inside it.

    Examples
    --------
    >>> import numpy as np
    >>> padded, inner = _pad_for_decon(np.zeros((126, 783, 781), "float32"))
    >>> padded.shape, padded[inner].shape
    ((126, 800, 800), (126, 783, 781))
    """
    pad = [(0, 0)] * img.ndim
    for ax in range(max(img.ndim - 2, 0), img.ndim):
        n = img.shape[ax]
        extra = _fft_size(n + 2 * DECON_MARGIN) - n
        pad[ax] = (extra // 2, extra - extra // 2)
    inner = tuple(slice(lo, lo + n) for (lo, _), n in zip(pad, img.shape))
    return np.pad(img, pad, mode="reflect"), inner


def _restore_shape(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Restore *arr* to *shape*, anchored at the origin, cropping or padding.

    Deconvolution must not change the field of view: patchworks writes the
    result into a destination slice derived from the tile's geometry, so one
    label per input voxel is required.

    The alignment is **origin-anchored**, not centred: cudaDecon rounds each
    axis down to an FFT-efficient length (e.g. 1084 -> 1080, since
    1080 = 2**3 * 3**3 * 5 while 1084 = 4 * 271) and trims the excess off the
    high end, leaving voxel (0, 0, 0) where it was. Re-centring content that
    was never centred shifts every voxel by `excess // 2` -- measured at 2
    px in y and x on a real (32, 1084, 1084) tile, in the same direction on
    every tile. That is invisible on a cell tens of voxels across and glaring
    on a cilium a few voxels across, which is exactly how it was found.

    A mismatch is still logged at WARNING with the exact shapes, since a
    large one means the PSF or voxel sizes are wrong.

    Parameters
    ----------
    arr : np.ndarray
        The deconvolved volume.
    shape : tuple of int
        The shape it must be returned at (the input tile's).

    Returns
    -------
    np.ndarray
        An array of exactly *shape*.

    Examples
    --------
    >>> import numpy as np
    >>> _restore_shape(np.ones((13, 1020)), (14, 1024)).shape
    (14, 1024)
    """
    logger.warning(
        "deconvolution returned %s for a %s input; restoring the input shape "
        "from the origin. patchworks needs one label per input voxel. A large "
        "difference here means the PSF or voxel sizes are wrong -- check them "
        "if this is more than a few voxels.",
        arr.shape,
        shape,
    )
    # Crop first, so an axis that grew is handled before padding the rest.
    # Both keep voxel 0 where it is: cudaDecon trims off the high end (see the
    # docstring), so the low corner is the one landmark known to be unmoved.
    crop = tuple(
        slice(0, s) if a > s else slice(None) for a, s in zip(arr.shape, shape)
    )
    arr = arr[crop]
    pad = tuple(
        (0, s - a) if a < s else (0, 0) for a, s in zip(arr.shape, shape)
    )
    if any(lo or hi for lo, hi in pad):
        arr = np.pad(arr, pad, mode="edge")
    return arr


def _segment_once(
    block: np.ndarray, dog_dict: dict[str, Any], use_gpu: bool
) -> np.ndarray:
    """One decon + DoG + label pass; see :func:`_run` for the retry wrapper.

    Parameters
    ----------
    block : np.ndarray
        The tile.
    dog_dict : dict
        The settings :func:`dog_fn` built: `decon_kwargs` (None: no
        deconvolution), `low_sigma` and `high_sigma` in pixels,
        `threshold`, `low_threshold` (None: no hysteresis) and their
        `scale`, and `connectivity`.
    use_gpu : bool
        Filter and label on the GPU with cupy.

    Returns
    -------
    np.ndarray
        The tile's labels.
    """
    img = block.astype("float32")

    decon_kwargs = dog_dict["decon_kwargs"]
    if decon_kwargs is not None:
        before = img.shape
        img, inner = _pad_for_decon(img)
        padded = img.shape
        # dup_rev_z is decided on the tile's own depth: z is not padded.
        img = _cached_decon(img, _resolve_dup_rev_z(decon_kwargs, before))
        if img.shape != padded:
            # Still trimmed (a cudaDecon rule not modelled here): one label
            # per input voxel is required.
            img = _restore_shape(img, padded)
        img = img[inner]

    from scipy.ndimage import generate_binary_structure

    if use_gpu:
        import cupy as cp
        from cupyx.scipy.ndimage import gaussian_filter, label

        img = cp.asarray(img)
    else:
        from scipy.ndimage import gaussian_filter, label

    low_blur = high_blur = dog_image = mask = labels = None
    try:
        low_blur = gaussian_filter(
            img, sigma=_fit_sigma(dog_dict["low_sigma"], img.ndim)
        )
        high_blur = gaussian_filter(
            img, sigma=_fit_sigma(dog_dict["high_sigma"], img.ndim)
        )
        dog_image = low_blur - high_blur
        low_blur = high_blur = None  # peak is here; drop what's already used
        scale = dog_dict.get("scale", 1.0)
        high = dog_dict["threshold"] * scale
        low = dog_dict.get("low_threshold")
        mask = dog_image > (high if low is None else low * scale)
        if low is None:
            dog_image = None
            _warn_if_dense(mask)
        # Up to the tile's own dimensions (a 2-D tile caps at 2).
        conn = min(int(dog_dict.get("connectivity", 1)), mask.ndim)
        structure = generate_binary_structure(mask.ndim, conn)
        if use_gpu:
            structure = cp.asarray(structure)
        labels, n = label(mask, structure=structure)
        mask = None
        if low is not None:
            # Hysteresis: only the objects with a voxel above `threshold`,
            # numbered 1..N again.
            xp = cp if use_gpu else np
            keep = xp.zeros(int(n) + 1, dtype="int32")
            keep[labels[dog_image > high]] = 1
            dog_image = None
            labels = (xp.cumsum(keep) * keep)[labels]
            _warn_if_dense(labels > 0)
        labels = labels.astype("int32")
        out = cp.asnumpy(labels) if use_gpu else labels
    finally:
        if use_gpu:
            # Return cupy's pool to the driver after each tile.
            del low_blur, high_blur, dog_image, mask, labels, img
            free_gpu_caches()
    return out


# Spots, cilia and fibres fill a small part of a tile; far more above the
# threshold means it is picking up background texture.
DENSE_FRACTION = 0.05
_dense_warned: list[bool] = []


def _warn_if_dense(mask) -> None:
    """Warn once per process when the mask covers much of a tile.

    Parameters
    ----------
    mask : array of bool
        The thresholded DoG.
    """
    if _dense_warned:
        return
    fraction = float(mask.mean())
    if fraction > DENSE_FRACTION:
        _dense_warned.append(True)
        logger.warning(
            "DoG: %.0f%% of a tile is above the threshold; spots and cilia "
            "fill far less. The threshold is too low for this image: "
            "background texture joins into huge objects.",
            100 * fraction,
        )


def segment(tile: np.ndarray, **kwargs: Any) -> np.ndarray:
    """`dog_label_fn` as a direct-call function for `method: "custom"`.

    Snakemake's `custom` method (see docs/guide/snakemake.md) calls
    `segment(tile, **kwargs)` directly rather than building a factory
    first. This adapts :func:`dog_label_fn` to that contract, so this
    plugin needs no dedicated wiring in the workflow's `build_fn` —
    `method: "custom"` with `module: "patchworks.plugins.dog"` already
    covers it.

    Parameters
    ----------
    tile : np.ndarray
        One image tile.
    **kwargs : Any
        Forwarded to :func:`dog_label_fn` (`low_sigma`, `high_sigma`,
        `threshold`, `use_gpu`, `decon_kwargs`, ...).

    Returns
    -------
    np.ndarray
        Integer (`int32`) label array of the same shape.
    """
    return dog_label_fn(**kwargs)(tile)


# `segment` takes **kwargs, so its own signature accepts anything. Point at
# the function that really validates them so the workflow can reject a typo'd
# key in `prepare` instead of on a GPU node hours later.
setattr(segment, "patchworks_kwargs_target", dog_label_fn)

_CUPY_HINT = (
    "use_gpu: true needs cupy: pixi run -e cuda12 ... (or -e cuda13), or -e "
    "plantseg, which has it too; use_gpu: false runs on the CPU"
)


def _requires(kwargs: dict) -> dict[str, str]:
    """Modules these `kwargs` need (the workflow checks them up front).

    Parameters
    ----------
    kwargs : dict
        The DoG settings.

    Returns
    -------
    dict of str to str
        `{module: install hint}`: cupy with `use_gpu`.
    """
    # pycudadecon (decon_kwargs) is not listed: every workflow environment
    # has it, and checking for it refused the launcher's configs on a
    # machine that only writes them.
    return {"cupy": _CUPY_HINT} if kwargs.get("use_gpu") else {}


# Checked by the workflow before anything runs: a missing cupy failed every
# GPU job of the run instead.
setattr(segment, "patchworks_requires", _requires)


# Keep the lower-level name available for advanced users
run_dog_label = _run
