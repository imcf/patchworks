"""Reshard an existing patchworks OME-ZARR in place -- no re-conversion, no
re-segmentation.

Sharding normally has to be chosen *before* a store is written, because many
concurrent writers cannot share a shard file. But once a store is finished
nothing is writing it, so a single-threaded pass can repack it: same chunks,
same data, same metadata, far fewer files.

That makes this the cheap way to fix a store that was written unsharded --
it costs one read+write of each level instead of re-running the pipeline.

Usage
-----
    # see what it would do, change nothing
    pixi run reshard --store /path/to/image.zarr --dry-run

    # labels only -- level 0 is typically the great majority of a label
    # group's files, so this is where the win is
    pixi run reshard --store /path/to/image.zarr --labels-only

    # everything: image pyramid + every label group
    pixi run reshard --store /path/to/image.zarr

    # for viewers: every array in planes of 512 x 512 inside shards (new
    # chunks too, not only shards), as new runs write their labels
    pixi run reshard --store /path/to/image.zarr --layout viewer

The object tables stay current: only the arrays are rewritten, not what
identifies the labels. With `--layout viewer`, rewrite every label image
of a store (the default): label images of one store are related block by
block, so they should share a layout.

Run it as a batch job, not on the login node: it reads and writes every
level, and a whole-store pass on a login node is killed with no traceback,
the same way the occupancy build is. A `runtime` past your QOS's MaxWall is
refused by sbatch before the job starts, so pass `--qos` to match (see
docs/guide/snakemake.md).

SAFETY
------
* Nothing else may be touching the store while this runs. Make sure no
  Snakemake job is still going (`squeue -u $USER`). That includes the
  recovery it starts with: a level an interrupted reshard left as
  `<n>__pre_reshard` is renamed back, and its `<n>__resharding` copy
  deleted, in every group it is about to reshard -- the in-flight copy of
  a merge still resharding that group would be deleted too.
* Each level is written to a temporary sibling and only then swapped in, so
  an interruption leaves the original intact -- but it needs transient free
  space equal to the largest level being converted. --dry-run reports it.
* Array attributes are carried over, including the merge's own
  `patchworks_merge_state`. Losing that would let a later re-run merge
  already-merged ids together, so the script verifies it survived.
"""

import argparse
import shutil
import sys
from pathlib import Path


def _files(path):
    """How many files are under *path*.

    Parameters
    ----------
    path : str or Path
        A directory.

    Returns
    -------
    int
    """
    return sum(1 for p in Path(path).rglob("*") if p.is_file())


def _bytes(path):
    """How many bytes the files under *path* hold.

    Parameters
    ----------
    path : str or Path
        A directory.

    Returns
    -------
    int
    """
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def _human(n):
    """Bytes as a short human-readable string.

    Parameters
    ----------
    n : float
        Bytes.

    Returns
    -------
    str
    """
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PiB"


def _levels(group_path):
    """Numeric pyramid levels present in a group, in order.

    Parameters
    ----------
    group_path : str or Path
        An image or label group directory.

    Returns
    -------
    list of str
    """
    return sorted(
        (p.name for p in Path(group_path).iterdir() if p.name.isdigit()),
        key=int,
    )


def _recover(group_path, dry_run=False):
    """Restore the levels an interrupted earlier reshard left under backup.

    A run killed between the two renames of a swap leaves a level only as
    `<n>__pre_reshard`, which :func:`_levels` does not list: that level
    would be skipped, or the store read without it. It also deletes the
    level's `<n>__resharding` scratch copy, so nothing may be writing the
    group meanwhile: call it only on groups this run reshards.

    Parameters
    ----------
    group_path : str or Path
        An image or label group directory.
    dry_run : bool, optional
        Only report what would be restored.

    Returns
    -------
    list of str
        The levels restored (or, with *dry_run*, that would be).
    """
    from patchworks.plugins.ome_zarr import recover_interrupted_reshard

    suffix = "__pre_reshard"
    found = sorted(
        p.name[: -len(suffix)]
        for p in Path(group_path).iterdir()
        if p.name.endswith(suffix)
    )
    restored = []
    for lvl in found:
        if dry_run:
            if not (Path(group_path) / lvl).exists():
                restored.append(lvl)
        elif recover_interrupted_reshard(group_path, lvl):
            restored.append(lvl)
    for lvl in restored:
        print(
            f"{'would restore' if dry_run else 'restored'} "
            f"{Path(group_path) / lvl} from an interrupted reshard",
            flush=True,
        )
    return restored


def _axes(group_path, ndim):
    """The axes of a group's arrays, from its multiscales metadata.

    Parameters
    ----------
    group_path : str
        An image or label group.
    ndim : int
        The arrays' number of dimensions, for the default.

    Returns
    -------
    str
        One letter per axis, e.g. `"czyx"`.
    """
    import zarr

    from patchworks.plugins.ome_zarr import _default_axes, read_ngff_attr

    ms = read_ngff_attr(
        zarr.open_group(group_path, mode="r").attrs, "multiscales"
    )
    try:
        return "".join(a["name"] for a in ms[0]["axes"])
    except (TypeError, IndexError, KeyError):
        return _default_axes(ndim)


def main():
    """Reshard an existing store's levels in place (see `--help`)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="path to image.zarr")
    ap.add_argument(
        "--labels-only",
        action="store_true",
        help="skip the image pyramid, reshard only labels/*",
    )
    ap.add_argument(
        "--image-only",
        action="store_true",
        help="skip labels, reshard only the image pyramid",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would change, write nothing",
    )
    ap.add_argument(
        "--layout",
        choices=("shards", "viewer"),
        default="shards",
        help="shards: the same chunks, packed in shards (default); viewer: "
        "planes of 512 x 512 in shards, which viewers read faster",
    )
    args = ap.parse_args()

    import zarr

    from patchworks.plugins.ome_zarr import (
        is_viewer_layout,
        reshard_level,
        viewer_layout,
    )

    store = Path(args.store)
    if not store.exists():
        raise SystemExit(f"no such store: {store}")

    fmt = zarr.open_group(str(store), mode="r").metadata.zarr_format
    if fmt != 3:
        raise SystemExit(
            f"{store} is a zarr v{fmt} store (NGFF 0.4), which has no "
            "sharding codec. Nothing to do -- sharding needs zarr v3."
        )

    # The groups this run reshards, and only those: restoring a level also
    # deletes its `__resharding` scratch copy, so a group left out by
    # --labels-only / --image-only must not be touched.
    groups = []
    if not args.labels_only:
        groups.append((store, "image level"))
    if not args.image_only and (store / "labels").exists():
        for group in sorted((store / "labels").iterdir()):
            if group.is_dir():
                groups.append((group, f"labels/{group.name} level"))

    # Before listing levels: one an earlier run left only under its backup
    # name would otherwise be missed.
    for group, _ in groups:
        _recover(group, dry_run=args.dry_run)

    targets = [
        (str(group), lvl, f"{name} {lvl}")
        for group, name in groups
        for lvl in _levels(group)
    ]

    if not targets:
        raise SystemExit("found no arrays to reshard")

    print(f"store : {store}")
    print(f"arrays: {len(targets)}\n")
    print(f"{'array':34s} {'files':>9}  {'size':>10}  {'shards':>18}")
    print("-" * 78)

    total_before = biggest = 0
    todo = []
    for group_path, component, label in targets:
        path = Path(group_path) / component
        arr = zarr.open_array(str(path), mode="r")
        n, size = _files(path), _bytes(path)
        total_before += n
        already = getattr(arr, "shards", None)
        if args.layout == "viewer":
            spec = viewer_layout(
                arr.shape,
                _axes(group_path, arr.ndim),
                image=not label.startswith("labels/"),
            )
            if not is_viewer_layout(arr):
                todo.append((group_path, component, label, n, spec))
                biggest = max(biggest, size)
        elif already is None:
            todo.append((group_path, component, label, n, (None, True)))
            biggest = max(biggest, size)
        print(
            f"{label:34s} {n:>9,}  {_human(size):>10}  "
            f"{str(already) if already else 'none':>18}"
        )

    print("-" * 78)
    print(f"{'TOTAL':34s} {total_before:>9,} files")
    print(
        f"\n{len(todo)} array(s) need rewriting, "
        f"{len(targets) - len(todo)} already "
        + ("in the viewer layout." if args.layout == "viewer" else "sharded.")
    )
    if todo:
        print(
            f"transient free space needed: ~{_human(biggest)} "
            "(largest level, freed again immediately)"
        )

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    if not todo:
        print("\nNothing to do.")
        return

    free = shutil.disk_usage(store).free
    if free < biggest * 1.1:
        raise SystemExit(
            f"\nABORT: {_human(free)} free, need ~{_human(biggest)} "
            "transient. Free some space first."
        )

    print()
    total_after = 0
    for group_path, component, label, before, (chunks, shards) in todo:
        print(f"rewriting {label} ...", flush=True)
        reshard_level(
            group_path, component, shard=shards, chunks=chunks, progress=True
        )
        path = Path(group_path) / component
        after = _files(path)
        total_after += after
        arr = zarr.open_array(str(path), mode="r")
        print(
            f"  {label}: {before:,} -> {after:,} files "
            f"({before / max(1, after):.1f}x fewer), chunks={arr.chunks} "
            f"shards={arr.shards}",
            flush=True,
        )
        # The merge records how far it got in the array's attrs; losing it
        # would let a re-run merge already-merged ids and collide objects.
        if component == "0" and "labels/" in label:
            state = dict(arr.attrs)
            if "patchworks_merge_state" in state:
                print(f"    merge state carried over: {state}", flush=True)

    print(f"\nDone. Resharded {len(todo)} array(s).")
    print("Re-open the store in napari to confirm it still reads.")


if __name__ == "__main__":
    sys.exit(main())
