"""Snakemake script: stitch the segmented tiles into one label image.

Joins objects across tile seams, renumbers them, applies the size filter,
and writes `image.zarr/labels/<name>/`: a calibrated pyramid with its
object table, provenance and seam report.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import zarr
from patchworks import (
    capped_output_chunks,
    cpu_allocation,
    merge_tile_labels,
    provenance,
    safe_worker_count,
    set_compression,
)
from patchworks._chunks import _get_available_memory
from patchworks._merge import _MERGE_STATE
from patchworks._provenance import write_provenance
from patchworks._volume_filter import (
    filter_labels_by_size,
    max_voxels_for_volume,
    min_voxels_for_volume,
    record_size_filter,
)
from patchworks.plugins.ome_zarr import (
    _default_axes,
    label_layout,
    read_pixel_size,
    recover_interrupted_reshard,
    register_labels,
    reshard_level,
    viewer_layout,
)

from _pw import (
    check_halos,
    halo_path,
    halos_needed,
    load_tiles_json,
    merge_connectivity,
    parts_path,
    remove_stage,
    stage_path,
    stage_trash_path,
    start_log,
)

start_log(snakemake.log[0])  # noqa: F821
set_compression(snakemake.config.get("compression", "zstd"))  # noqa: F821
cfg = snakemake.config  # noqa: F821
work_dir = cfg["work_dir"]
label_name = cfg.get("label_name", "labels")
# Level 0 chunks stay viewer-friendly however large the tiles are.
LABEL_CHUNK_CAP = (16, 1024, 1024)
image_store = str(Path(work_dir) / "image.zarr")
label_group = f"{image_store}/labels/{label_name}"

# Where the segment jobs wrote: labels/<name>/0 itself, or a scratch store.
manifest = load_tiles_json(snakemake.input.tiles)  # noqa: F821
target_path = manifest["target_path"]
target_component = manifest.get("target_component", "staged")
in_place = bool(manifest.get("in_place", False))

# An earlier attempt killed in the middle of resharding level 0 can have left
# it only under its backup name; put it back before anything opens it, or
# this rerun fails with a KeyError. In place, both name the same array.
if Path(label_group).exists():
    recover_interrupted_reshard(label_group, "0")
if in_place:
    recover_interrupted_reshard(target_path, target_component)


def _finished(group: str) -> bool:
    """Whether the label group is a finished label image.

    Its pyramid registered: the merge got that far.

    Parameters
    ----------
    group : str
        The label group.

    Returns
    -------
    bool
    """
    try:
        attrs = zarr.open_group(group, mode="r").attrs.asdict()
    except Exception:  # noqa: BLE001 - absent or unreadable: not finished
        return False
    return bool(
        attrs.get("multiscales") or (attrs.get("ome") or {}).get("multiscales")
    )


def write_seam_report(group, record=None) -> None:
    """Write the seam report (do the tiling's seams show?) next to the labels,
    and print its summary.

    Parameters
    ----------
    group : str
        The label group.
    record : dict, optional
        The provenance record: the seam rates are added and it is written
        again.
    """
    # Did the tiling leave marks? Objects ending on seams vs inside tiles.
    if cfg.get("seam_report", True):
        from patchworks import seam_report

        report = seam_report(
            group,
            manifest["tile_shape"],
            max_faces=int(cfg.get("seam_report_faces", 64)),
        )
        Path(work_dir, label_name, "seams.json").write_text(
            json.dumps(report, indent=2)
        )
        seams = {
            ax: {k: row[k] for k in ("seam_rate", "interior_rate", "ratio")}
            for ax, row in report["axes"].items()
        }
        if record is not None:
            record["seams"] = seams
            write_provenance(zarr.open_group(str(group), mode="r+"), record)
        for ax, row in report["axes"].items():
            interior = row["interior_rate"]
            print(
                f"[patchworks] seams axis {ax}: {100 * row['seam_rate']:.1f}% of "
                f"labels end on a seam vs "
                f"{'n/a' if interior is None else f'{100 * interior:.1f}%'} "
                "inside tiles"
            )


def write_object_table(group, objects: dict) -> None:
    """Write the label image's object table.

    From the tiles' sums when no intensities are asked for, else measured.
    Written after the labels are registered, so relate finds it current.

    Parameters
    ----------
    group : str
        The label group.
    objects : dict
        The merge's combined per-tile sums; empty to measure instead.
    """
    # The object table, written after the labels are registered so relate
    # finds it current. Intensities need the image, so they are measured.
    if cfg.get("object_table", True):
        from patchworks._tables import compute_table, write_table_from_sums

        if objects and not cfg.get("table_channels"):
            cols = write_table_from_sums(image_store, label_name, objects)
            how = "from the tiles' sums"
        else:
            cols = compute_table(
                image_store,
                label_name,
                channels=cfg.get("table_channels") or None,
            )
            how = "measured from the labels"
        print(
            f"[patchworks] object table: {len(cols['label']):,} objects in "
            f"{group}/table ({how})"
        )
        write_object_values()


def write_object_values() -> None:
    """Each object's values (volume, length...) into the labels' metadata.

    For napari's hover; metadata only, and never fatal: the labels and their
    table are done by now. The relations come later (`relate`), so a
    parent shows only after `patchworks fix-metadata --properties`.
    """
    from patchworks._properties import write_label_properties
    from patchworks._review import Review

    try:
        # This label image's table only: other merges may be writing theirs.
        review = Review(image_store, names=[label_name])
        print(
            f"[patchworks] {write_label_properties(image_store, label_name, review=review)}"
        )
    except Exception as exc:  # noqa: BLE001 - optional, after the fact
        print(f"[patchworks] per-object values not written: {exc}")


def finish(group, record=None, objects=None) -> None:
    """Everything after the labels are registered.

    The scratch store is removed last, so a merge stopped before the end can
    simply be rerun.

    Parameters
    ----------
    group : str
        The label group.
    record : dict, optional
        The provenance record, for the seam report.
    objects : dict, optional
        The merge's combined per-tile sums, for the object table.
    """
    write_seam_report(group, record)
    write_object_table(group, objects or {})
    if not in_place:
        # The scratch store and its marker go together, and the store goes
        # whole: renamed away first, so a stop during the (long) deletion
        # never leaves a half-deleted stage for a rerun to merge again.
        remove_stage(stage_path(work_dir, label_name))
    # The tiles' files (sums, halos) go after the stage: a rerun of a merge
    # killed before here (the stage still there) merges again and must find
    # them, or it would not fuse the object table and the size filter, nor
    # stitch with the halos, as the first attempt did. One killed after the
    # stage is gone takes the finish-only path above, which reads none.
    shutil.rmtree(parts_path(work_dir, label_name), ignore_errors=True)
    shutil.rmtree(halo_path(work_dir, label_name), ignore_errors=True)
    print(f"[patchworks] labels written to {group}")
    open(snakemake.output[0], "w").close()  # noqa: F821


# A stage removal stopped part-way (remove_stage) left its trash: delete it.
if not in_place:
    shutil.rmtree(
        stage_trash_path(stage_path(work_dir, label_name)), ignore_errors=True
    )

# A merge stopped after removing the scratch store (before this order was
# fixed, or while deleting it): its labels are written if their pyramid is;
# finish the rest. If not, the segmented tiles are gone and only redoing the
# segmentation helps.
if not in_place and not Path(target_path).exists():
    if _finished(label_group):
        print(
            "[patchworks] merge: an earlier attempt wrote the labels and "
            "removed its stage store, then stopped before the end; "
            "finishing (seam report, object table)"
        )
        finish(label_group)
        raise SystemExit(0)
    raise RuntimeError(
        f"{target_path} (the segmented tiles) is gone and {label_group} is "
        "not finished: segment again -- delete "
        f"{Path(work_dir) / label_name} and {label_group}, then launch again"
    )

staged = zarr.open_group(target_path, mode="r")[target_component]

# Workers bounded by this job's CPUs and memory (each holds a few chunks).
chunk_nbytes = int(np.prod(staged.chunks)) * staged.dtype.itemsize
default_workers = min(
    cpu_allocation(), safe_worker_count(chunk_nbytes, fn_overhead=3)
)
print(
    f"[patchworks] merge: {cpu_allocation()} cpu(s), "
    f"{_get_available_memory() / 1024**3:.0f} GiB budget, "
    f"{default_workers} worker(s) for {chunk_nbytes / 1024**2:.0f} MB chunks"
)
# Labels per tile, from the segment jobs' markers: global ids follow by a
# cumulative sum. The paths are built here rather than taken from
# snakemake.input, which is a placeholder once the stage store is deleted.
label_counts = {}
seg_dir = Path(work_dir) / label_name / "seg"
for batch in range(len(manifest["batches"])):
    marker = seg_dir / f"{batch}.done"
    for index, n in json.loads(marker.read_text())["counts"].items():
        label_counts[int(index)] = int(n)

if in_place:
    out_chunks = None
else:
    root = zarr.open_group(image_store, mode="a")
    parent = root.require_group("labels")
    if label_name in parent:
        del parent[label_name]
    parent.require_group(label_name)
    out_chunks = capped_output_chunks(staged.chunks, LABEL_CHUNK_CAP)

# The size filter, in voxels at the segmented level's resolution.
min_volume = cfg.get("min_volume")
max_volume = cfg.get("max_volume")
min_voxels = max_voxels = None
if min_volume or max_volume:
    voxel_size = read_pixel_size(image_store, level=int(cfg.get("level", 0)))
    if not voxel_size:
        raise RuntimeError(
            f"min_volume/max_volume filtering needs calibration in "
            f"{image_store}, which has none -- set both to null, or make "
            "sure the source carries a pixel size at conversion time"
        )
    min_voxels = (
        min_voxels_for_volume(min_volume, voxel_size) if min_volume else None
    )
    max_voxels = (
        max_voxels_for_volume(max_volume, voxel_size) if max_volume else None
    )

# The segment jobs measured each tile's objects. With every tile's sums
# there, the merge builds the object table and applies the size filter in its
# own relabel pass; otherwise (a stage from an older version) both are done
# from the merged labels.
parts_dir = parts_path(work_dir, label_name)
fused = bool(label_counts) and all(
    (Path(parts_dir) / f"{index}.npz").exists()
    for index, n in label_counts.items()
    if n > 0
)
print(
    "[patchworks] object table: "
    + (
        "from the tiles' sums, with the merge"
        if fused
        else "measured after the merge (tiles without sums)"
    )
)
objects: dict = {}

# `shard_labels: true` shards level 0 one tile per shard as the merge writes
# it, instead of rewriting the whole level afterwards (8 min and up). Not
# when the volume filter rewrites level 0 after the merge (a stage without
# the tiles' sums): its workers write single chunks, which in a shared
# shard would be lost. A list asks for a shard shape of its own, which
# takes that second pass too.
shard_labels = cfg.get("shard_labels", False)
# The viewer layout (planes of 512 x 512 in shards) for a new store's labels:
# written after the merge, in one pass, as the merge's workers write tiles.
# A store whose label images are in the tiles layout keeps it, so relating
# them walks matching blocks. Decided before this label image is written:
# label images being merged elsewhere are not registered yet, so not seen.
layout = cfg.get("chunk_layout", "auto")
if layout == "auto":
    layout = label_layout(image_store, exclude=label_name)
viewer = layout == "viewer" and str(cfg.get("ngff_version", "auto")) != "0.4"
print(f"[patchworks] {label_name}: {'viewer' if viewer else 'tiles'} layout")
shard_in_merge = (
    not viewer
    and shard_labels is True
    and not in_place
    and (fused or not (min_voxels or max_voxels))
)

# A retry after a later step failed (reshard, pyramid, table): an in-place
# merge that finished returns at once, without the tiles' sums. Its own size
# filter (`fused`) is in the labels already, so it must not run again.
merged_before = in_place and staged.attrs.get(_MERGE_STATE) == "done"
if merged_before:
    print(
        "[patchworks] merge: an earlier attempt merged the labels; "
        "finishing the steps after it"
    )

if halos_needed(cfg, in_place, dict(staged.attrs)):
    # A missing halo file would silently degrade the stitching.
    check_halos(halo_path(work_dir, label_name), label_counts)

_, n_objects = merge_tile_labels(
    target_path,
    write_to=label_group if not in_place else target_path,
    input_component=target_component,
    output_component="0" if not in_place else target_component,
    output_chunks=out_chunks,
    # One shard per tile, written whole by the worker that relabels it.
    shard_output=shard_in_merge,
    sequential_labels=cfg.get("sequential_labels", True),
    n_workers=cfg.get("merge_workers") or default_workers,
    progress=True,
    return_count=True,
    label_counts=label_counts,
    halo_dir=(
        halo_path(work_dir, label_name)
        if cfg.get("stitch", "touch") == "iou"
        else None
    ),
    iou_threshold=float(cfg.get("iou_threshold", 0.5)),
    connectivity=merge_connectivity(cfg),
    parts_dir=parts_dir if fused else None,
    min_voxels=min_voxels if fused else None,
    max_voxels=max_voxels if fused else None,
    objects_out=objects,
)

# The size filter judges whole objects, never one tile's fragment, and runs
# before the pyramid so every level reflects it.
filtered_in_merge = bool(min_voxels or max_voxels) and bool(
    objects or (fused and merged_before)
)
if filtered_in_merge:
    n_kept = len(objects["label"]) if objects else n_objects
    which = "an earlier attempt's merge" if merged_before else "the merge"
    print(
        f"[patchworks] volume filter: [{min_volume or 0}, "
        f"{max_volume or 'inf'}] µm³ ([{min_voxels or 0}, "
        f"{max_voxels or 'inf'}] voxels) applied with {which}, "
        f"{n_kept} object(s) remain"
    )
    if n_kept is not None:
        # Recorded as the size filter records itself: `finish` removes the
        # tiles' sums before the end, so a retry after that (no longer
        # `fused`) finds level 0 filtered instead of rewriting all of it.
        record_size_filter(
            zarr.open_array(f"{label_group}/0", mode="r+"),
            min_voxels,
            max_voxels,
            cfg.get("sequential_labels", True),
            n_kept,
            None,  # the merge does not count what it dropped
        )
elif min_voxels or max_voxels:
    n_objects, n_removed = filter_labels_by_size(
        label_group,
        "0",
        min_voxels,
        max_voxels,
        relabel=cfg.get("sequential_labels", True),
    )
    print(
        f"[patchworks] volume filter: dropped {n_removed} object(s) outside "
        f"[{min_volume or 0}, {max_volume or 'inf'}] µm³ "
        f"([{min_voxels or 0}, {max_voxels or 'inf'}] voxels), "
        f"{n_objects} remain"
    )

level0 = zarr.open_array(f"{label_group}/0", mode="r")
n_chunks = int(
    np.prod([-(-s // c) for s, c in zip(level0.shape, level0.chunks)])
)
print(
    f"[patchworks] {label_name} level 0: shape={level0.shape} "
    f"chunks={level0.chunks} -> {n_chunks:,} chunks"
)

print(
    f"[patchworks] sharding: shard={cfg.get('shard', False)!r} "
    f"shard_labels={shard_labels!r}"
)
if (
    not viewer
    and (not shard_labels or not cfg.get("shard"))
    and n_chunks > 2000
):
    missing = " and ".join(
        k
        for k, on in (
            ("shard", cfg.get("shard")),
            ("shard_labels", shard_labels),
        )
        if not on
    )
    print(
        f"[patchworks] NOTE: level 0 is {n_chunks:,} chunks, and typically "
        "the great majority of this label group's files -- the pyramid "
        "levels above it shrink fourfold each. Set `" + missing + ": true` "
        "to pack them into shards: `shard` covers levels 1..N, "
        "`shard_labels` covers level 0, which is the one that counts."
    )
viewer_chunks = viewer_shards = None
if viewer:
    # One pass, one writer: level 0 into planes of 512 x 512 in shards.
    viewer_chunks, viewer_shards = viewer_layout(
        level0.shape, _default_axes(level0.ndim)
    )
    print(
        f"[patchworks] {label_name}: rewriting level 0 in chunks "
        f"{viewer_chunks} in shards {viewer_shards}, for viewers"
    )
    reshard_level(
        label_group,
        "0",
        shard=viewer_shards,
        chunks=viewer_chunks,
        progress=True,
    )
elif shard_labels and not shard_in_merge:
    # A shard shape of its own (a list), or relabeled in place: level 0 is
    # written by many processes, so it is sharded only now, in one pass.
    spec = (cfg.get("shard") or True) if shard_labels is True else shard_labels
    reshard_level(label_group, "0", shard=spec, progress=True)

# How these labels were made (read_provenance): the whole config and what
# was decided at run time.
_PRIVATE = ("notify_email", "notify_events")
settings = {k: v for k, v in cfg.items() if k not in _PRIVATE}
settings.update(
    label_name=label_name,
    tile_shape=manifest["tile_shape"],
    overlap=manifest["overlap"],
    resolved={
        "n_tiles": manifest.get("n_tiles"),
        "tiles_segmented": len(manifest.get("occupied", [])),
        "empty_threshold": manifest.get("empty_threshold"),
        "intensity_range": manifest.get("intensity_range"),
        "thresholds": manifest.get("kwargs_overrides"),
        "min_voxels": min_voxels,
        "max_voxels": max_voxels,
        "n_objects": n_objects,
    },
)
if cfg.get("method", "cellpose") == "cellpose":
    try:
        # Not plugins.cellpose: that imports Cellpose, and torch with it.
        from patchworks.plugins._cellpose_defaults import applied_defaults

        cp = cfg.get("cellpose") or {}
        settings["resolved"]["cellpose"] = {
            "normalize": cfg.get("normalize", "image"),
            **applied_defaults(bool(cp.get("do_3D", False)), cp),
        }
    except ImportError:
        pass
record = provenance(**settings)

group = register_labels(
    image_store,
    label_name,
    provenance=record,
    n_levels=int(cfg.get("pyramid_levels", 5)),
    downscale=int(cfg.get("pyramid_downscale", 2)),
    progress=True,
    n_objects=n_objects,
    sequential_labels=bool(cfg.get("sequential_labels", True)),
    chunks=viewer_chunks,
    shard=viewer_shards if viewer else cfg.get("shard", False),
    ngff_version=cfg.get("ngff_version", "auto"),
    level=int(cfg.get("level", 0)),
)

finish(group, record, objects)
