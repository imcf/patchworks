"""Auto tile-shape estimation."""

from __future__ import annotations

import logging
import math
import os
from itertools import product as _iproduct
from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)


def io_chunks(arr: Any) -> tuple[int, ...]:
    """The block a pass over a whole zarr array reads or writes at a time.

    Its shard when it is sharded, else its chunk. A sharded array's chunks
    are small (one plane of 512 x 512, for viewers): a pass taking one at a
    time would schedule millions of them, and two threads writing chunks of
    the same shard would lose each other's.

    Parameters
    ----------
    arr : zarr.Array
        The array.

    Returns
    -------
    tuple of int

    Examples
    --------
    >>> import zarr
    >>> a = zarr.create_array({}, shape=(8, 64, 64), chunks=(1, 16, 16),
    ...                       shards=(4, 32, 32), dtype="u1")
    >>> io_chunks(a), io_chunks(zarr.create_array({}, shape=(8,), dtype="u1",
    ...                                           chunks=(4,)))
    ((4, 32, 32), (4,))
    """
    shards = getattr(arr, "shards", None)
    return tuple(int(c) for c in (shards or arr.chunks))


#: Most of a viewer's dask block along y and x, in a sharded array.
VIEW_BLOCK = 2048


def view_chunks(arr: Any) -> tuple[int, ...]:
    """The dask blocks a viewer (napari) reads a zarr array in.

    The array's chunks, unless it is sharded: its chunks are then small
    (one plane of 512 x 512), and dask spends more time on a million
    blocks than reading what is shown takes (half a second for a
    2000 x 2000 view of a slide). One plane of up to
    :data:`VIEW_BLOCK` x :data:`VIEW_BLOCK` instead: zarr still reads only
    the chunks a block covers.

    Parameters
    ----------
    arr : zarr.Array
        The array.

    Returns
    -------
    tuple of int

    Examples
    --------
    >>> import zarr
    >>> a = zarr.create_array({}, shape=(126, 45961, 42072), dtype="i4",
    ...                       chunks=(1, 512, 512), shards=(16, 2048, 2048))
    >>> view_chunks(a)
    (1, 2048, 2048)
    """
    shards = getattr(arr, "shards", None)
    if not shards or len(shards) < 2:
        return tuple(int(c) for c in arr.chunks)
    lead = tuple(int(c) for c in arr.chunks[:-2])
    plane = tuple(
        max(int(c), min(int(s), VIEW_BLOCK))
        for c, s in zip(arr.chunks[-2:], shards[-2:])
    )
    return lead + plane


def dask_from_zarr(source: Any, component: str | None = None) -> Any:
    """A dask array of a zarr array, in blocks of :func:`io_chunks`.

    `dask.array.from_zarr` takes a sharded array's small chunks for its
    blocks; for a pass over the whole array (measuring, relating,
    rewriting) that is millions of tasks.

    Parameters
    ----------
    source : str, Path or zarr.Array
        The array, or the store holding it.
    component : str, optional
        The array inside *source* (a pyramid level), for a store.

    Returns
    -------
    dask.array.Array
    """
    import dask.array as da
    import zarr

    arr = (
        source
        if isinstance(source, zarr.Array)
        else zarr.open_array(str(source), path=component or "", mode="r")
    )
    return da.from_zarr(arr, chunks=io_chunks(arr))


def chunk_slices(
    shape: Sequence[int], chunks: Sequence[int]
) -> list[tuple[slice, ...]]:
    """Every chunk's index expression, in all dimensions, row-major.

    Iterating actual chunk boundaries (rather than z-slabs) keeps each read
    bounded to one chunk's worth of memory, whatever the array's shape. The
    row-major order matches `spatial_tiles`, so chunk *i* is tile *i*.

    Parameters
    ----------
    shape : sequence of int
        Array shape.
    chunks : sequence of int
        Chunk shape.

    Returns
    -------
    list of tuple of slice
        One index expression per chunk; edge chunks are clipped to *shape*.
    """
    n_per_dim = [(s + c - 1) // c for s, c in zip(shape, chunks)]
    return [
        tuple(
            slice(i * c, min((i + 1) * c, s))
            for i, c, s in zip(idx, chunks, shape)
        )
        for idx in _iproduct(*[range(n) for n in n_per_dim])
    ]


def auto_overlap(
    diameter: float,
    safety: float = 1.0,
    voxel_size: Union[Sequence[float], None] = None,
) -> Union[int, tuple[int, ...]]:
    """Recommended overlap (halo) for a given cell diameter.

    Rule: overlap >= diameter so the segmentation function always sees at
    least one full cell's worth of context on every tile edge. Cells near
    tile boundaries are then segmented correctly and only genuinely split
    cells produce touching labels at the boundary → correct merge.

    With *voxel_size* the halo is returned per axis instead of as one number.
    That matters on anisotropic stacks: a halo big enough laterally is far
    more than one cell deep in z, and the extra planes are read and
    segmented only to be trimmed away again.

    Parameters
    ----------
    diameter : float
        Expected cell diameter in **lateral** pixels (same unit as your
        image's x/y).
    safety : float, optional
        Multiplier on top of diameter. Default 1.0 (= one cell width).
        Use 1.5–2.0 for elongated or irregularly-shaped cells.
    voxel_size : Sequence[float], optional
        Physical size per axis, in any single unit (e.g. `(2.0, 0.1, 0.1)`
        for a 2 µm z-step and 100 nm pixels). `None` → one isotropic
        number, as before.

    Returns
    -------
    int or tuple of int
        Overlap depth to pass to `tile_process(..., overlap=...)`. A tuple
        (one entry per axis) when *voxel_size* is given.

    Examples
    --------
    >>> from patchworks import auto_overlap, tile_process  # doctest: +SKIP
    >>> from patchworks.plugins.cellpose import cellpose_fn  # doctest: +SKIP
    >>>
    >>> fn = cellpose_fn("cyto3", gpu=True, diameter=30)  # doctest: +SKIP
    >>> result = tile_process("image.zarr", fn,  # doctest: +SKIP
    ...                       tile_shape=(1, 2048, 2048),
    ...                       overlap=auto_overlap(30))
    >>> auto_overlap(15, voxel_size=(2.0, 0.1, 0.1))
    (1, 15, 15)
    """
    lateral = max(1, int(np.ceil(diameter * safety)))
    if voxel_size is None:
        return lateral
    # Convert the lateral halo to a physical distance, then back into pixels
    # along each axis using that axis' own voxel size.
    physical = diameter * safety * float(voxel_size[-1])
    return tuple(max(1, int(np.ceil(physical / float(v)))) for v in voxel_size)


_GPU_MEMORY_FALLBACK = 8 * 1024**3


def cpu_allocation() -> int:
    """Return the number of CPUs this process may actually use.

    `os.cpu_count()` reports the machine's cores, which on a shared cluster
    node is wildly more than a job was granted -- a 4-core allocation on a
    128-core node would size itself for 128. Prefer what the scheduler says,
    then the process' CPU affinity mask, and only then the machine.

    Returns
    -------
    int
        Usable CPU count (always >= 1).
    """
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        try:
            value = int(os.environ[var])
        except (KeyError, ValueError):
            continue
        if value > 0:
            return value
    try:
        n = max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # not POSIX
        n = max(1, os.cpu_count() or 1)
    quota = _cgroup_cpu_limit()
    return min(n, quota) if quota is not None else n


_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_CGROUP = "/proc/self/cgroup"


def _cgroup_dirs(controller: str) -> list[Path]:
    """This process' cgroup directory for *controller*, then its ancestors.

    The limit that gets a job OOM-killed sits on the job's *own* cgroup --
    e.g. `/sys/fs/cgroup/system.slice/slurmstepd.scope/job_42/...` under
    SLURM on cgroup v2 -- not on the mount root, which is all a container
    with a cgroup namespace sees. `/proc/self/cgroup` names the directory;
    every ancestor can cap it too, so all of them are returned, leaf first.

    Parameters
    ----------
    controller : str
        cgroup v1 controller name (`"memory"`, `"cpu"`). cgroup v2 has a
        single unified hierarchy and is always included.

    Returns
    -------
    list of Path
        Existing candidate directories, leaf first (v2 before v1).
    """
    try:
        lines = Path(_PROC_CGROUP).read_text().splitlines()
    except OSError:
        lines = []
    roots = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hier, controllers, rel = parts
        if hier == "0" and controllers == "":
            # v2 is mounted at the root on a pure-v2 host, or at "unified"
            # under a hybrid v1/v2 layout.
            for base in (_CGROUP_ROOT, f"{_CGROUP_ROOT}/unified"):
                roots.append((Path(base), rel))
        elif controller in controllers.split(","):
            roots.append((Path(_CGROUP_ROOT) / controllers, rel))

    dirs: list[Path] = []
    for base, rel in roots:
        leaf = base / rel.lstrip("/")
        chain = [leaf, *leaf.parents]
        for d in chain:
            if d.is_dir() and d not in dirs:
                dirs.append(d)
            if d == base:
                break
    # Fall back to the mount roots (no /proc, or paths outside the mount).
    for d in (
        Path(_CGROUP_ROOT),
        Path(_CGROUP_ROOT) / controller,
    ):
        if d.is_dir() and d not in dirs:
            dirs.append(d)
    return dirs


def _read_int(path: Path) -> "int | None":
    """An integer read from a one-line file (a cgroup limit).

    Parameters
    ----------
    path : Path
        The file, e.g. `memory.max`.

    Returns
    -------
    int or None
        Its value; None when the file is missing or holds no integer
        (`"max"`: no limit).
    """
    try:
        raw = path.read_text().strip()
    except OSError:
        return None
    try:
        return int(raw)
    except ValueError:
        return None  # "max", or garbage


def _cgroup_memory_limit() -> "int | None":
    """Memory this process' cgroups still allow it, if any limit applies.

    SLURM confines jobs with cgroups, so this is the limit that actually gets
    the process OOM-killed -- unlike the node-wide figure `psutil` reports.
    Each level's headroom is its limit minus the anonymous memory already
    charged to it (the limit alone overstates it by everything resident;
    page cache is left out, being reclaimable); the tightest level wins.

    Returns
    -------
    int or None
        Remaining bytes under the tightest limit, or None when unlimited.
    """
    best = None
    for d in _cgroup_dirs("memory"):
        for limit_file, anon_key in (
            ("memory.max", "anon"),  # cgroup v2
            ("memory.limit_in_bytes", "total_rss"),  # v1
        ):
            limit = _read_int(d / limit_file)
            # v1 reports a sentinel near 2**63 when unlimited.
            if limit is None or not 0 < limit < 2**62:
                continue
            room = max(1, limit - _cgroup_anon_bytes(d, anon_key))
            best = room if best is None else min(best, room)
    return best


def _cgroup_anon_bytes(d: Path, key: str) -> int:
    """Non-reclaimable (anonymous) memory charged to cgroup *d*.

    Not `memory.current`/`usage_in_bytes`: those include page cache,
    which reading a large store fills up to the limit and which the kernel
    drops on demand -- counting it would leave a job that has just staged
    its tiles believing it has no room for a second merge worker.

    Parameters
    ----------
    d : Path
        The cgroup's directory under `/sys/fs/cgroup`.
    key : str
        The line of `memory.stat` to read: `"anon"` (cgroup v2) or
        `"total_rss"` (v1).

    Returns
    -------
    int
        The bytes, or 0 when the file or the line is missing.
    """
    try:
        for line in (d / "memory.stat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_cpu_limit() -> "int | None":
    """CPU quota of this process' cgroups, rounded up to whole CPUs.

    Containers (`docker --cpus`, Kubernetes limits) cap CPU with a quota,
    not an affinity mask, so every core stays visible to
    `sched_getaffinity` while only a few can actually be used.

    Returns
    -------
    int or None
        The tightest quota in CPUs, or None when unlimited.
    """
    best = None
    for d in _cgroup_dirs("cpu"):
        cpus = None
        try:
            quota, period = (d / "cpu.max").read_text().split()[:2]  # v2
            if quota != "max":
                cpus = int(quota) / int(period)
        except (OSError, ValueError):
            quota_us = _read_int(d / "cpu.cfs_quota_us")  # v1
            period_us = _read_int(d / "cpu.cfs_period_us")
            if quota_us and quota_us > 0 and period_us:
                cpus = quota_us / period_us
        if cpus:
            n = max(1, math.ceil(cpus))
            best = n if best is None else min(best, n)
    return best


def _get_available_memory() -> int:
    """Return the memory this process may actually use, in bytes.

    Takes the **smallest** of everything that can constrain it: the SLURM
    allocation, the cgroup limit, and the node's free RAM. A node with 512 GB
    free must never convince a 128 GB job that it has room -- that mismatch is
    exactly how a job sizes itself into an OOM kill.

    Returns
    -------
    int
        Usable memory in bytes, or an 8 GiB fallback if nothing is knowable.
    """
    limits = []

    per_node = os.environ.get("SLURM_MEM_PER_NODE")
    if per_node:
        try:
            limits.append(int(per_node) * 1024**2)  # SLURM reports MB
        except ValueError:
            pass
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU")
    if per_cpu:
        try:
            limits.append(int(per_cpu) * 1024**2 * cpu_allocation())
        except ValueError:
            pass

    cgroup = _cgroup_memory_limit()
    if cgroup is not None:
        limits.append(cgroup)

    try:
        import psutil
    except ImportError:
        logger.debug("psutil not installed; free RAM is not considered")
    else:
        try:
            limits.append(int(psutil.virtual_memory().available))
        except Exception:  # e.g. an unreadable /proc in a sandbox
            logger.debug("psutil could not read free RAM", exc_info=True)

    if not limits:
        return 8 * 1024**3
    return max(1, min(limits))


def safe_worker_count(
    tile_nbytes: int,
    *,
    use_gpu: bool = False,
    fn_overhead: int = 4,
    ram_fraction: float = 0.8,
) -> int:
    """Concurrent tiles that fit the machine without OOM or a CPU freeze.

    Bounds the threaded scheduler by two limits and takes the smaller:

    * **CPU** — leaves at least one core free so the box stays responsive
      (never pins every core).
    * **RAM** — at most `ram_fraction` of available memory, assuming each
      in-flight tile needs `fn_overhead` copies (halo + output + temporaries).

    On GPU the answer is always 1: one evaluation at a time so concurrent
    tiles can never exhaust VRAM. Without `psutil` it returns a conservative
    default rather than guessing high.

    Parameters
    ----------
    tile_nbytes : int
        Size of one tile in bytes (`prod(tile_shape) * dtype.itemsize`).
    use_gpu : bool, optional
        Whether tiles are processed on the GPU.
    fn_overhead : int, optional
        Assumed peak number of tile-sized buffers alive per worker.
    ram_fraction : float, optional
        Fraction of available RAM the staging step may use.

    Returns
    -------
    int
        Worker-thread count (always >= 1).
    """
    cpu_cap = max(1, cpu_allocation() - 1)
    if use_gpu:
        return 1
    avail = _get_available_memory()
    per_tile = max(1, int(tile_nbytes) * max(1, fn_overhead))
    mem_cap = max(1, int(avail * ram_fraction) // per_tile)
    return max(1, min(cpu_cap, mem_cap))


# Leave room for a co-tenant: info.free is a point-in-time reading of a device
# we usually do not own outright, and sizing a tile to fill all of it is what
# turns another job's growth into our OOM.
_GPU_HEADROOM = 0.8


def _get_gpu_memory() -> int:
    """Return usable GPU VRAM in bytes for the device we were granted.

    NVML enumerates every GPU on the node regardless of `--gres=gpu:1`, so
    asking for index 0 unconditionally reads the *wrong* device's free memory
    whenever SLURM granted anything but the first one -- and tile sizing was
    built on that number. Resolve the device from `CUDA_VISIBLE_DEVICES`,
    then keep a headroom fraction rather than claiming every free byte.

    Returns
    -------
    int
        Usable VRAM, or an 8 GiB fallback if the query fails.
    """
    try:
        import pynvml

        from ._gpu import visible_device_index, visible_device_uuid

        pynvml.nvmlInit()
        try:
            uuid = visible_device_uuid()
            if uuid is not None:
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode())
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(
                    visible_device_index()
                )
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        finally:
            pynvml.nvmlShutdown()
        return int(int(info.free) * _GPU_HEADROOM)
    except Exception:
        logger.warning(
            "GPU memory query failed (nvidia-ml-py not installed?); "
            "using %.0f GiB default.",
            _GPU_MEMORY_FALLBACK / 1024**3,
        )
        return _GPU_MEMORY_FALLBACK


def auto_tile_shape(
    shape: tuple[int, ...],
    dtype: Any,
    target_bytes: int = 64 * 1024**2,
    use_gpu: bool = False,
    gpu_memory: int | None = None,
    available_memory: int | None = None,
    n_workers: int | None = None,
    n_channels: int = 1,
    verbose: bool = False,
) -> tuple[int, ...]:
    """Balanced tile shape for general-purpose 3-D processing.

    Sizes the last three axes (spatial) to stay within the memory budget while
    keeping the shape as cubic as possible. Leading axes (t, c) are always 1.

    Parameters
    ----------
    shape : tuple[int, ...]
        Full array shape, e.g. `(z, y, x)` or `(t, c, z, y, x)`.
    dtype : dtype-like
        Array dtype.
    target_bytes : int, optional
        Memory ceiling per tile. Default 64 MiB.
    use_gpu : bool, optional
        Size tiles against GPU VRAM rather than host RAM. Still capped by
        host RAM too -- see `available_memory`.
    gpu_memory : int, optional
        Available GPU VRAM in bytes; auto-queried when None.
    available_memory : int, optional
        Available host RAM in bytes; auto-queried when None. Consulted even
        when `use_gpu` is set: the tile has to be loaded into host memory
        before (and often after) it reaches the GPU, so it must fit both
        budgets, not just VRAM.
    n_workers : int, optional
        Number of parallel workers (divides the RAM budget).
    n_channels : int, optional
        Channels each tile carries (default 1). Above 1 the per-voxel cost
        scales with it, so the tile shrinks accordingly -- e.g. the workflow's
        `nuclei_channel` hands Cellpose a cyto+nuclei pair.
    verbose : bool, optional
        Log the chosen shape and estimated tile size.

    Returns
    -------
    tuple[int, ...]
        Tile shape with the same number of dimensions as *shape*.

    Examples
    --------
    >>> tile = auto_tile_shape((128, 2048, 2048), "uint16")
    >>> tile
    (128, 512, 512)
    """
    n_workers = n_workers or cpu_allocation()
    # A tile holds n_channels planes per voxel (e.g. Cellpose's
    # cyto+nuclei pair), so the per-voxel cost -- and every budget
    # derived from it below -- scales with them.
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1; got {n_channels!r}")
    itemsize = np.dtype(dtype).itemsize * n_channels
    n_spatial = min(3, len(shape))

    if use_gpu:
        # The tile is also held in host RAM: take the tighter budget.
        gpu_mem = gpu_memory if gpu_memory is not None else _get_gpu_memory()
        host_mem = available_memory or _get_available_memory()
        mem = min(gpu_mem, host_mem)
        budget = min(target_bytes * 2, mem // 2)
    else:
        mem = available_memory or _get_available_memory()
        budget = min(target_bytes, mem // (n_workers * 4))

    budget = max(32 * 1024**2, budget)

    leading = [1] * (len(shape) - n_spatial)
    spatial = list(shape[-n_spatial:])
    target_voxels = budget / itemsize
    target_side = int(target_voxels ** (1.0 / n_spatial))
    chunk_spatial = [min(s, target_side) for s in spatial]

    capped = [
        i for i, (c, s) in enumerate(zip(chunk_spatial, spatial)) if c == s
    ]
    uncapped = [i for i in range(n_spatial) if i not in capped]
    if uncapped:
        used_by_capped = (
            np.prod([chunk_spatial[i] for i in capped]) if capped else 1
        )
        remaining = target_voxels / max(1, used_by_capped)
        new_side = int(remaining ** (1.0 / len(uncapped)))
        for i in uncapped:
            chunk_spatial[i] = min(spatial[i], new_side)

    result = tuple(leading + chunk_spatial)

    if verbose:
        mib = np.prod(result) * itemsize / 1024**2
        logger.info(
            "auto_tile_shape: shape=%s dtype=%s → tiles=%s (~%.0f MiB/tile)",
            shape,
            np.dtype(dtype).name,
            result,
            mib,
        )

    return result


def auto_tile_shape_cellpose(
    shape: tuple[int, ...],
    dtype: Any,
    diameter: float | None = None,
    do_3D: bool = False,
    use_gpu: bool = False,
    gpu_memory: int | None = None,
    available_memory: int | None = None,
    n_workers: int | None = None,
    model_memory_bytes: int = 2 * 1024**3,
    cellpose_memory_factor: int = 20,
    n_channels: int = 1,
    anisotropy: float | None = None,
    verbose: bool = False,
    stitch_threshold: float | None = None,
) -> tuple[int, ...]:
    """Cellpose-optimised tile shape.

    Cellpose is fundamentally 2-D: even in 3-D mode it runs 2-D segmentation
    on orthogonal planes and takes a consensus.

    **do_3D=False (default)**
        z is set to 1. Each tile is one 2-D `(y, x)` slice.

    **do_3D=True**
        z is kept at its full extent per tile. y and x are tiled based on the
        available memory, accounting for the 3× overhead of three plane orientations.

    **stitch_threshold set (planes segmented one by one, then joined)**
        z is kept at its full extent too, for a third of the cost: one plane
        orientation, and z is not resized.

    Parameters
    ----------
    shape : tuple[int, ...]
        Spatial shape, e.g. `(z, y, x)`.
    dtype : dtype-like
        Array dtype.
    diameter : float, optional
        Expected cell diameter in pixels. Tile will be at least `4 × diameter`.
    do_3D : bool, optional
        Whether Cellpose will run in 3-D mode.
    use_gpu : bool, optional
        Size tiles for GPU VRAM. Still capped by host RAM too -- see
        `available_memory`.
    gpu_memory, available_memory, n_workers : int, optional
        Memory parameters (auto-queried when None). `available_memory` is
        consulted even when `use_gpu` is set: Cellpose's `do_3D`
        preprocessing (orthogonal-view flows, mask assembly) copies the tile
        through host memory, so VRAM headroom alone doesn't guarantee the
        job's own host allocation can hold it.
    model_memory_bytes : int, optional
        Memory consumed by the Cellpose model weights (default 2 GiB).
    cellpose_memory_factor : int, optional
        Cellpose allocates roughly this multiple of raw input bytes (default
        20×). Applied against whichever of VRAM/host RAM is tighter --
        `ponytail:` this reuses one factor for both budgets as an
        approximation; if it proves off in practice, calibrate a separate
        host-side factor from a SLURM job's peak RSS (`seff`/
        `/usr/bin/time -v`) and pass it alongside this one.
    n_channels : int, optional
        Channels each tile carries (default 1). Above 1 the per-voxel cost
        scales with it, so the tile shrinks accordingly -- e.g. the workflow's
        `nuclei_channel` hands Cellpose a cyto+nuclei pair.
    anisotropy : float, optional
        The `anisotropy` Cellpose will be given (`do_3D` only). It is not
        merely a hint to the model: Cellpose resizes the tile to
        `z * anisotropy` planes before the net runs, so a 2.2x anisotropy
        costs 2.2x the z it was handed. Budgeting against the unscaled `z`
        under-counts by exactly that factor. `None` (the default) assumes
        isotropic, i.e. no resize.
    verbose : bool, optional
        Log the chosen shape and memory estimates.
    stitch_threshold : float, optional
        The `stitch_threshold` Cellpose will be given; ignored with *do_3D*.

    Returns
    -------
    tuple[int, ...]
        Tile shape with the same number of dimensions as *shape*.

    Examples
    --------
    >>> tile = auto_tile_shape_cellpose((128, 2048, 2048), "uint16", diameter=30)
    >>> tile
    (1, 2048, 2048)
    """
    n_workers = n_workers or cpu_allocation()
    # Cellpose resizes the tile (30 / diameter, and anisotropy on z) before
    # the net runs: budget for the resized tile. Only ever shrinks it.
    rescale = max(1.0, 30.0 / diameter) if diameter else 1.0
    z_resize = max(1.0, anisotropy or 1.0)
    # A tile holds n_channels planes per voxel (e.g. Cellpose's
    # cyto+nuclei pair), so the per-voxel cost -- and every budget
    # derived from it below -- scales with them.
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1; got {n_channels!r}")
    itemsize = np.dtype(dtype).itemsize * n_channels

    if use_gpu:
        # The tile is also held in host RAM: take the tighter budget.
        gpu_mem = gpu_memory if gpu_memory is not None else _get_gpu_memory()
        host_mem = available_memory or _get_available_memory()
        total_mem = min(gpu_mem, host_mem)
    else:
        total_mem = (available_memory or _get_available_memory()) // n_workers

    usable = max(32 * 1024**2, total_mem - model_memory_bytes)
    max_raw_bytes = usable // cellpose_memory_factor

    n_spatial = min(3, len(shape))
    leading = [1] * (len(shape) - n_spatial)
    min_tile = int(4 * diameter) if diameter is not None else 1

    if n_spatial == 2 or not (do_3D or stitch_threshold):
        # Two axes resized, so the cost per configured pixel is rescale**2.
        max_pixels_2d = max(1, int(max_raw_bytes // (itemsize * rescale**2)))
        tile_side = max(min_tile, int(max_pixels_2d**0.5))
        if n_spatial == 2:
            y, x = shape[-2], shape[-1]
            chunk_spatial = [min(y, tile_side), min(x, tile_side)]
        else:
            z, y, x = shape[-3], shape[-2], shape[-1]
            chunk_spatial = [1, min(y, tile_side), min(x, tile_side)]
    else:
        z, y, x = shape[-3], shape[-2], shape[-1]
        if do_3D:
            # All three axes are resized: z by anisotropy * rescale, y/x by
            # rescale each -- so one configured voxel costs
            # anisotropy * rescale**3 of them. Three plane orientations.
            effective_z = z * z_resize * rescale**3
            budget = max_raw_bytes // 3
        else:
            effective_z = z * rescale**2
            budget = max_raw_bytes
        max_pixels_per_slice = max(1, int(budget // (effective_z * itemsize)))
        tile_side = max(min_tile, int(max_pixels_per_slice**0.5))
        chunk_spatial = [z, min(y, tile_side), min(x, tile_side)]

    result = tuple(leading + chunk_spatial)

    if verbose:
        raw_mib = np.prod(result) * itemsize / 1024**2
        logger.info(
            "auto_tile_shape_cellpose: shape=%s dtype=%s do_3D=%s "
            "→ tiles=%s (~%.0f MiB raw, ~%.0f MiB Cellpose estimate)",
            shape,
            np.dtype(dtype).name,
            do_3D,
            result,
            raw_mib,
            raw_mib * cellpose_memory_factor,
        )

    return result
