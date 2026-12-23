"""`patchworks` command line: convert, segment, inspect and view.

The same building blocks as the Python API and the Snakemake workflow, for a
one-off run on a workstation without writing a script or a config::

    patchworks convert scan.czi scan.zarr
    patchworks segment scan.zarr --method cellpose --model cyto3 --diameter 30
    patchworks info scan.zarr
    patchworks seams scan.zarr/labels/labels --tile-shape 16,1024,1024
    patchworks view scan.zarr
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import sys
from functools import partial
from typing import Any, Callable, Sequence

import numpy as np

logger = logging.getLogger("patchworks.cli")


def _ints(text: str) -> tuple[int, ...]:
    """Parse `"16,512,512"` as integers, for argparse.

    Parameters
    ----------
    text : str
        Comma-separated integers.

    Returns
    -------
    tuple of int

    Raises
    ------
    argparse.ArgumentTypeError
        For anything else.
    """
    try:
        return tuple(int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {text!r}"
        ) from None


def _floats(text: str) -> tuple[float, ...]:
    """Parse `"1.5,0.3"` as numbers, for argparse.

    Parameters
    ----------
    text : str
        Comma-separated numbers.

    Returns
    -------
    tuple of float

    Raises
    ------
    argparse.ArgumentTypeError
        For anything else.
    """
    try:
        return tuple(float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated numbers, got {text!r}"
        ) from None


def _channel(text: str) -> int | None:
    """Parse a channel index, or `"none"` for a single-channel image.

    Parameters
    ----------
    text : str
        An integer, or `"none"` in any case.

    Returns
    -------
    int or None

    Raises
    ------
    argparse.ArgumentTypeError
        For anything else.
    """
    if text.lower() == "none":
        return None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'expected a channel index or "none", got {text!r}'
        ) from None


def _overlap(text: str) -> int | tuple[int, ...] | str:
    """Parse `--overlap`: one width, one per axis, or `"auto"`.

    Parameters
    ----------
    text : str
        `"auto"`, an integer, or comma-separated integers.

    Returns
    -------
    int, tuple of int or str
    """
    if text == "auto":
        return text
    values = _ints(text)
    return values[0] if len(values) == 1 else values


def _threshold_label(tile: np.ndarray, threshold: float) -> np.ndarray:
    """Label connected regions above a fixed *threshold*.

    Parameters
    ----------
    tile : np.ndarray
        The tile.
    threshold : float
        Voxels above it are foreground.

    Returns
    -------
    np.ndarray
        int32 labels of the connected foreground regions.
    """
    from scipy.ndimage import label

    return label(tile > threshold)[0].astype("int32")


def _build_fn(args: argparse.Namespace, image: Any) -> Callable:
    """The per-tile segmentation function the flags describe.

    Parameters
    ----------
    args : argparse.Namespace
        `patchworks segment`'s flags: the method and its settings.
    image : dask.array.Array
        The image as it will be tiled, for an automatic threshold.

    Returns
    -------
    callable
        `fn(tile) -> labels`.
    """
    from .plugins.ome_zarr import read_pixel_size

    voxel = read_pixel_size(args.image, level=args.level)
    if args.method == "threshold":
        threshold = args.threshold
        if threshold is None:
            # One threshold for the whole image, not Otsu per tile: a
            # per-tile threshold moves with each tile's content, so the
            # same object comes out different sizes in different tiles.
            from ._io import auto_empty_threshold

            threshold = auto_empty_threshold(image, args.channel, args.level)
        logger.info("threshold: %s", threshold)
        return partial(_threshold_label, threshold=float(threshold))
    if args.method == "cellpose":
        from .plugins.cellpose import cellpose_fn
        from .plugins.ome_zarr import _multiscale_meta

        axes = [a["name"] for a in (_multiscale_meta(args.image) or {})["axes"]]
        if args.channel is None and "c" in axes:
            # The tiles would hold every channel along a leading axis that
            # Cellpose takes for z (or y), scaled by one range pooled over
            # all of them.
            raise SystemExit(
                f"--method cellpose segments one channel, and {args.image} "
                "has a channel axis: name it (--channel 0)"
            )

        # One intensity range for every tile, not each tile's own percentiles
        # (which give neighbouring tiles different contrast).
        image_range = None
        if args.normalize == "image":
            from ._intensity import intensity_range

            image_range = intensity_range(
                args.image, args.channel, level=args.level
            )
        return cellpose_fn(
            args.model,
            gpu=args.gpu,
            diameter=args.diameter,
            do_3D=args.do_3d,
            stitch_threshold=args.stitch_threshold,
            voxel_size=voxel or None,
            intensity_range=image_range,
        )
    if args.method == "dog":
        from .plugins.dog import dog_label_fn

        if args.threshold is None:
            raise SystemExit("--method dog needs --threshold")
        return dog_label_fn(
            args.low_sigma,
            args.high_sigma,
            args.threshold,
            use_gpu=args.gpu,
            voxel_size=voxel or None,
            sigma_units=args.sigma_units,
            low_threshold=args.low_threshold,
        )
    # custom: "module:function"
    module, _, name = args.fn.partition(":")
    fn = getattr(importlib.import_module(module), name or "segment")
    kwargs = json.loads(args.fn_kwargs) if args.fn_kwargs else {}
    # A function asking for voxel_size gets the store's calibration (as in
    # the workflow); a **kwargs passthrough names its real target.
    target = getattr(fn, "patchworks_kwargs_target", fn)
    try:
        takes_voxel = "voxel_size" in inspect.signature(target).parameters
    except (TypeError, ValueError):
        takes_voxel = False
    if takes_voxel and voxel and "voxel_size" not in kwargs:
        kwargs["voxel_size"] = voxel
    return partial(fn, **kwargs) if kwargs else fn


def _cmd_convert(args: argparse.Namespace) -> int:
    """Run `patchworks convert`: an image to OME-Zarr; prints the store.

    Parameters
    ----------
    args : argparse.Namespace
            The parsed flags: input, output, axes, pixel_size,
        sequence_pattern, levels, shard, overwrite, compression.

    Returns
    -------
    int
        The exit status.
    """
    from .plugins.ome_zarr import to_ome_zarr

    pixel_size = None
    if args.pixel_size:
        pixel_size = dict(zip("zyx"[-len(args.pixel_size) :], args.pixel_size))
    out = to_ome_zarr(
        args.input,
        args.output,
        axes=args.axes,
        pixel_size=pixel_size,
        sequence_pattern=args.sequence_pattern,
        n_levels=args.levels,
        shard=args.shard,
        overwrite=args.overwrite,
        compression=args.compression,
    )
    print(out)
    return 0


def _cmd_segment(args: argparse.Namespace) -> int:
    """Run `patchworks segment`: tile, segment and merge an image.

    Parameters
    ----------
    args : argparse.Namespace
            The parsed flags: the image, the method and its settings, tiling,
        stitching and output flags.

    Returns
    -------
    int
        The exit status.
    """
    from ._core import tile_process
    from ._io import compression, load_ome_zarr

    if args.method == "custom" and not args.fn:
        raise SystemExit("--method custom needs --fn module:function")
    image = load_ome_zarr(args.image, channel=args.channel, level=args.level)
    fn = _build_fn(args, image)
    if args.denoise:
        from .plugins.careamics import denoise_fn

        fn = denoise_fn(fn, args.denoise, two_channel=False)
    tile_shape: Any = args.tile_shape
    if tile_shape not in (None, "auto"):
        tile_shape = _ints(tile_shape)
    if args.overlap == "auto":
        if not isinstance(tile_shape, tuple):
            raise SystemExit("--overlap auto needs an explicit --tile-shape")
        from ._autotune import suggest_overlap

        found = suggest_overlap(image, fn, tile_shape, stitch=args.stitch)
        print(json.dumps(found), file=sys.stderr)
        if found["overlap"] is None:
            raise SystemExit(
                "no candidate overlap reproduced the untiled result; pass "
                "--overlap explicitly (see the scores above)"
            )
        args.overlap = found["overlap"]
    if args.plan:
        plan = tile_process(
            args.image,
            fn,
            tile_shape=tile_shape,
            overlap=args.overlap,
            channel=args.channel,
            level=args.level,
            use_gpu=args.gpu,
            max_workers=args.workers,
            skip_empty=args.skip_empty,
            stitch=args.stitch,
            gpus=args.gpus,
            dry_run=True,
            plan_sample=args.plan_sample,
        )
        print(json.dumps(plan, indent=2, default=str))
        return 0
    with compression(args.compression or "zstd"):
        tile_process(
            args.image,
            fn,
            tile_shape=tile_shape,
            overlap=args.overlap,
            channel=args.channel,
            level=args.level,
            use_gpu=args.gpu,
            max_workers=args.workers,
            write_to=args.output,
            output_component=args.name,
            sequential_labels=not args.no_sequential,
            skip_empty=args.skip_empty,
            stitch=args.stitch,
            iou_threshold=args.iou_threshold,
            resume=args.resume,
            gpus=args.gpus,
        )
    print(args.output or f"{args.image}/labels/{args.name}")
    return 0


def _cmd_seams(args: argparse.Namespace) -> int:
    """Run `patchworks seams`: print the seam report as JSON.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: labels, tile_shape, component, max_faces.

    Returns
    -------
    int
        The exit status.
    """
    from ._seams import seam_report

    report = seam_report(
        args.labels,
        args.tile_shape,
        component=args.component,
        max_faces=args.max_faces,
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """Run `patchworks info`: print a store's levels and label images.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store.

    Returns
    -------
    int
        The exit status.
    """
    from ._io import open_group_any
    from ._provenance import PROVENANCE_KEY, summarize
    from .plugins.ome_zarr import read_ngff_attr, read_pixel_size

    def describe(path: str, indent: str = "") -> None:
        """Print a group's axes, calibration and pyramid levels.

        Parameters
        ----------
        path : str
            The image or label group.
        indent : str, optional
            Prefix for every line (default none).
        """
        grp = open_group_any(path)
        ms = read_ngff_attr(grp.attrs, "multiscales") or []
        if not ms:
            print(f"{indent}(no multiscales metadata)")
            return
        axes = "".join(a["name"] for a in ms[0]["axes"])
        print(f"{indent}axes: {axes}  calibration: {read_pixel_size(path)}")
        for i, ds in enumerate(ms[0]["datasets"]):
            arr = grp[ds["path"]]
            codec = ", ".join(type(c).__name__ for c in arr.compressors)
            print(
                f"{indent}  level {i}: shape={arr.shape} chunks={arr.chunks} "
                f"dtype={arr.dtype} codec={codec or 'none'}"
            )

    print(args.store)
    describe(args.store)
    try:
        labels = read_ngff_attr(
            open_group_any(f"{args.store}/labels").attrs, "labels", []
        )
    except (KeyError, FileNotFoundError, ValueError):
        labels = []
    for name in labels or []:
        path = f"{args.store}/labels/{name}"
        try:
            attrs = dict(open_group_any(path).attrs)
        except (KeyError, FileNotFoundError, ValueError):
            print(
                f"labels/{name}  (listed, but missing: patchworks fix-metadata)"
            )
            continue
        n = attrs.get("n_objects")
        print(f"labels/{name}" + (f"  ({n} objects)" if n is not None else ""))
        made = summarize(attrs.get(PROVENANCE_KEY))
        if made:
            print(f"  {made}")
        describe(path, "  ")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Run `patchworks validate`: check a store against the spec.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store, quiet.

    Returns
    -------
    int
        1 when something readers may refuse was found, else 0.
    """
    from ._validate import validate

    findings, summary, spec_checked = validate(args.store)
    if not args.quiet:
        print("\n".join(summary))
        print()
    if not spec_checked:
        print(
            "OME-Zarr spec not checked: needs the validator "
            '(pip install "patchworks[validate]")'
        )
    for finding in findings:
        print(finding)
    errors = sum(f.error for f in findings)
    warnings = len(findings) - errors
    if not findings:
        print(
            "valid: "
            + ("the OME-Zarr spec and " if spec_checked else "")
            + "what patchworks writes"
        )
    else:
        print(f"{errors} error(s), {warnings} warning(s)")
    return 1 if errors else 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Run `patchworks report`: a store's results on one HTML page.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store, out, no_pictures.

    Returns
    -------
    int
        The exit status.
    """
    from ._report import run_report

    print(run_report(args.store, args.out, pictures=not args.no_pictures))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Run `patchworks compare`: several images on one page.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: runs, out.

    Returns
    -------
    int
        1 when no image could be read.
    """
    from ._compare import compare_runs, find_runs

    page, rows = compare_runs(find_runs(args.runs), args.out)
    print(page)
    return 0 if rows else 1


def _cmd_track(args: argparse.Namespace) -> int:
    """Run `patchworks track`: follow objects through a time series.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: runs, labels, max_distance, gap, out.

    Returns
    -------
    int
        The exit status.
    """
    from ._compare import find_runs
    from ._tracks import track

    runs = find_runs(args.runs)
    if len({r["image"] for r in runs if r["timepoint"] is not None}) > 1:
        print("these are several time series: name one", file=sys.stderr)
        return 1
    tracks = track(
        [r["store"] for r in runs],
        args.labels,
        max_distance=args.max_distance,
        gap=args.gap,
    )
    out = args.out or f"tracks_{args.labels}.csv"
    tracks.to_csv(out, index=False)
    n = tracks["track_id"].nunique()
    whole = int((tracks.groupby("track_id").size() == len(runs)).sum())
    print(
        f"{out}: {n:,} tracks over {len(runs)} timepoints, {whole:,} of them "
        "present throughout"
    )
    return 0


def _cmd_crops(args: argparse.Namespace) -> int:
    """Run `patchworks crops`: pieces of an image to correct by hand.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store, labels, out, number, size, depth, channels,
        seed.

    Returns
    -------
    int
        The exit status.
    """
    from ._truth import write_crops

    written = write_crops(
        args.store,
        args.labels,
        args.out,
        n=args.number,
        size=args.size,
        depth=args.depth,
        channels=args.channels,
        seed=args.seed,
    )
    print(
        f"{len(written)} crops in {args.out}. Correct every *_masks.tif, then\n"
        f"  patchworks score {args.out}\n"
        "says how right the segmentation is"
        + (
            ", and\n"
            f"  cellpose --train --use_gpu --dir {args.out} "
            "--pretrained_model <model>\n"
            "trains Cellpose on them."
            if args.depth == 1
            else "."
        )
    )
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    """Run `patchworks score`: a segmentation against corrected crops.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: crops, store, labels, iou, json.

    Returns
    -------
    int
        The exit status.
    """
    from ._truth import format_scores, score_crops

    scores = score_crops(args.crops, args.store, args.labels, args.iou)
    print(json.dumps(dict(scores)) if args.json else format_scores(scores))
    return 0


def _cmd_fix_metadata(args: argparse.Namespace) -> int:
    """Run `patchworks fix-metadata`: repair NGFF metadata, name channels.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store, properties, channel_names,
        channels_from, sequence_pattern.

    Returns
    -------
    int
        The exit status.
    """
    from .plugins.ome_zarr import fix_ngff_metadata

    changes = fix_ngff_metadata(args.store)
    if args.properties:
        from ._properties import write_label_properties
        from ._review import Review
        from .plugins.napari import _inner_label_names

        review = Review(args.store)
        for name in _inner_label_names(args.store):
            changes.append(
                write_label_properties(args.store, name, review=review)
            )
    names = None
    if args.channel_names:
        names = [n.strip() for n in args.channel_names.split(",")]
    elif args.channels_from:
        from .plugins.ome_zarr import (
            source_channel_names,
            tiff_sequence_channel_names,
        )

        names = (
            tiff_sequence_channel_names(
                args.channels_from, args.sequence_pattern
            )
            if args.sequence_pattern
            else source_channel_names(args.channels_from)
        )
        if not names:
            print(f"{args.channels_from}: no channel names in it")
            return 1
    if names:
        from .plugins.ome_zarr import write_channel_names

        write_channel_names(args.store, names)
        changes.append(f"channels named: {', '.join(names)}")
    for line in changes:
        print(line)
    if not changes:
        print(f"{args.store}: nothing to fix")
    return 0


def _cmd_sizes(args: argparse.Namespace) -> int:
    """Run `patchworks sizes`: print a label image's size report.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store, name.

    Returns
    -------
    int
        The exit status.
    """
    from ._filter import format_size_report, size_report

    print(format_size_report(args.name, size_report(args.store, args.name)))
    return 0


def _cmd_filter(args: argparse.Namespace) -> int:
    """Run `patchworks filter`: drop objects outside a size range.

    Parameters
    ----------
    args : argparse.Namespace
            The parsed flags: store, name, min_volume, max_volume, min_length,
        out.

    Returns
    -------
    int
        The exit status.
    """
    from ._filter import filter_labels

    if args.out == args.name:
        print(
            f"--out {args.out!r} is the label image being filtered; it would "
            "be deleted before it is read. Give another --out."
        )
        return 2
    if (
        args.min_volume is None
        and args.max_volume is None
        and (args.min_length is None)
    ):
        print("give --min-volume, --max-volume and/or --min-length")
        return 2
    out, kept, dropped = filter_labels(
        args.store,
        args.name,
        min_volume=args.min_volume,
        max_volume=args.max_volume,
        min_length=args.min_length,
        out=args.out,
    )
    print(
        f"labels/{out}: {kept:,} objects kept, {dropped:,} dropped "
        f"(labels/{args.name} is unchanged)"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run `patchworks serve`: serve a store for Neuroglancer.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: store, port, link_port, host.

    Returns
    -------
    int
        The exit status.
    """
    from ._serve import serve

    serve(args.store, port=args.port, host=args.host, link_port=args.link_port)
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    """Run `patchworks view`: open a store in napari.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed flags: image, labels, channel.

    Returns
    -------
    int
        The exit status.
    """
    from .plugins.napari import view_in_napari

    view_in_napari(args.image, labels=args.labels, channel=args.channel)
    return 0


def _pair(text: str) -> tuple[str, str]:
    """Parse `child:parent` as `("child", "parent")`.

    Parameters
    ----------
    text : str
        Two label image names, joined by a colon.

    Returns
    -------
    tuple of str

    Raises
    ------
    argparse.ArgumentTypeError
        When either name is missing.
    """
    child, sep, parent = text.partition(":")
    if not sep or not child or not parent:
        raise argparse.ArgumentTypeError(f"expected CHILD:PARENT, got {text!r}")
    return child, parent


def _expect(text: str) -> tuple[str, str, tuple[int, int]]:
    """Parse `parent:child=1` or `parent:child=0-2`.

    Parameters
    ----------
    text : str
        A parent and a child label image, and how many children each parent
        should hold: one number or a range.

    Returns
    -------
    tuple
        `(parent, child, (min, max))`.

    Raises
    ------
    argparse.ArgumentTypeError
        For anything else.
    """
    pair, sep, rng = text.partition("=")
    parent, child = _pair(pair)
    bounds = None
    if sep and rng:
        lo_s, dash, hi_s = rng.partition("-")
        try:
            if dash:
                if lo_s and hi_s:
                    lo, hi = int(lo_s), int(hi_s)
                    if 0 <= lo <= hi:
                        bounds = (lo, hi)
            else:
                val = int(lo_s)
                if val >= 0:
                    bounds = (val, val)
        except ValueError:
            bounds = None
    if bounds is None:
        raise argparse.ArgumentTypeError(
            f"expected PARENT:CHILD=N or PARENT:CHILD=MIN-MAX, got {text!r}"
        )
    return parent, child, bounds


def _cmd_tables(args: argparse.Namespace) -> int:
    """Run `patchworks tables`: write object tables, and relate them.

    Parameters
    ----------
    args : argparse.Namespace
            The parsed flags: store, names, channels, relate, max_distance,
        workers.

    Returns
    -------
    int
        The exit status.
    """
    from ._tables import compute_table, relate_tables
    from .plugins.napari import _inner_label_names

    names = args.names or _inner_label_names(args.store)
    for name in names:
        compute_table(
            args.store, name, channels=args.channels, n_workers=args.workers
        )
    for child, parent in args.relate or ():
        relate_tables(
            args.store,
            child,
            parent,
            max_distance_um=args.max_distance,
            n_workers=args.workers,
        )
    print(f"tables written for: {', '.join(names)}")
    from ._properties import write_label_properties
    from ._review import Review

    review = Review(args.store)
    for name in names:
        print(write_label_properties(args.store, name, review=review))
    return 0


def _position(text: str) -> tuple[str, dict]:
    """Parse `child:parent=apical` for `--position`.

    Parameters
    ----------
    text : str
        A child and a parent label image, and the parent's apical side: an
        axis direction (`+z`, `-z`...) or a label image to point away
        from.

    Returns
    -------
    tuple
        `("child", {"parent": ..., "apical": ...})`.

    Raises
    ------
    argparse.ArgumentTypeError
        For anything else.
    """
    pair, sep, apical = text.partition("=")
    child, parent = _pair(pair)
    if not sep or not apical:
        raise argparse.ArgumentTypeError(
            f"expected CHILD:PARENT=APICAL (APICAL: +z, -z, ... or a label "
            f"image to point away from), got {text!r}"
        )
    return child, {"parent": parent, "apical": apical}


def _cmd_review(args: argparse.Namespace) -> int:
    """Run `patchworks review`: open the review in napari, or export it.

    Parameters
    ----------
    args : argparse.Namespace
            The parsed flags: store, expect, min_overlap, position, summary,
        export, format, workbooks, write_labels.

    Returns
    -------
    int
        The exit status.
    """
    from ._review import Review

    expect: dict = {}
    for parent, child, bounds in args.expect or ():
        expect.setdefault(parent, {})[child] = bounds
    position = dict(args.position or ())
    if not (args.export or args.write_labels or args.summary or args.workbooks):
        from .plugins.review import review_in_napari

        review_in_napari(
            args.store,
            expect=expect,
            min_overlap=args.min_overlap,
            position=position,
        )
        return 0
    rv = Review(
        args.store,
        expect=expect,
        min_overlap=args.min_overlap,
        position=position,
    )
    if args.summary:
        print(json.dumps({n: rv.summary(n) for n in rv.names}, indent=2))
    if args.export:
        for path in rv.export(args.export, args.format):
            print(f"wrote {path}")
    if args.workbooks:
        from pathlib import Path

        Path(args.workbooks).mkdir(parents=True, exist_ok=True)
        for child, parent in rv.relations():
            out = Path(args.workbooks) / f"{child}_to_{parent}.xlsx"
            print(f"wrote {rv.relation_workbook(child, parent, out)}")
    for name in args.write_labels or ():
        print(f"wrote labels/{rv.write_reviewed_labels(name)}")
    return 0


def _cmd_denoise_train(args: argparse.Namespace) -> int:
    """Run `patchworks denoise-train`: train a Noise2Void model.

    Parameters
    ----------
    args : argparse.Namespace
            The parsed flags: image, out, channel, level, crop_shape, crops,
        patch_size, batch_size, epochs, n2v2.

    Returns
    -------
    int
        The exit status.
    """
    from .plugins.careamics import train_n2v

    out = train_n2v(
        args.image,
        args.out,
        channel=args.channel,
        level=args.level,
        crop_shape=args.crop_shape,
        n_crops=args.crops,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        n2v2=args.n2v2,
    )
    print(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The `patchworks` argument parser (exposed for tests and docs).

    Returns
    -------
    argparse.ArgumentParser
    """
    from ._properties import PROPERTY_LIMIT

    parser = argparse.ArgumentParser(
        prog="patchworks",
        description="Tiled processing of arbitrarily large images.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log at DEBUG level"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="convert an image to OME-ZARR")
    p.add_argument("input", help="image file, folder, array store or glob")
    p.add_argument("output", help="destination .zarr")
    p.add_argument("--axes", help='axis letters, e.g. "czyx" (default: auto)')
    p.add_argument(
        "--pixel-size",
        type=_floats,
        help="voxel size in um, z,y,x (default: read from the file)",
    )
    p.add_argument("--sequence-pattern", help="glob over a TIFF sequence")
    p.add_argument("--levels", type=int, default=5, help="pyramid levels")
    p.add_argument("--shard", action="store_true", help="write sharded")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--compression", help='"zstd" (default), "blosc", ...')
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("segment", help="segment an OME-ZARR tile by tile")
    p.add_argument("image", help="OME-ZARR store")
    p.add_argument(
        "--method",
        choices=("threshold", "cellpose", "dog", "custom"),
        default="threshold",
    )
    p.add_argument(
        "--channel",
        type=_channel,
        default=0,
        help='channel index, or "none" to keep every channel (default 0)',
    )
    p.add_argument("--level", type=int, default=0, help="pyramid level")
    p.add_argument(
        "--tile-shape",
        default="auto",
        help='z,y,x or "auto" (default); "none" keeps the store chunks',
    )
    p.add_argument(
        "--overlap",
        type=_overlap,
        default=16,
        help='halo: N, z,y,x, or "auto" (smallest that matches an untiled '
        "run on a central crop; needs --tile-shape)",
    )
    p.add_argument("--gpu", action="store_true")
    p.add_argument(
        "--gpus",
        type=int,
        help="segment on the first N GPUs at once (one process each)",
    )
    p.add_argument("--workers", type=int, help="staging/merge workers")
    p.add_argument(
        "--output",
        help="write here instead of into the store's labels/ group",
    )
    p.add_argument("--name", default="labels", help="label image name")
    p.add_argument("--skip-empty", action="store_true")
    p.add_argument(
        "--no-sequential",
        action="store_true",
        help="keep gappy ids instead of renumbering to 1..N",
    )
    p.add_argument("--stitch", choices=("touch", "iou"), default="touch")
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument(
        "--resume", action="store_true", help="resumable if interrupted"
    )
    p.add_argument("--compression", help='"zstd" (default), "blosc", ...')
    p.add_argument(
        "--plan",
        action="store_true",
        help="only print what the run would do (tiles, memory, size)",
    )
    p.add_argument(
        "--plan-sample",
        type=int,
        default=0,
        help="with --plan, time the method on N real tiles for an ETA",
    )
    g = p.add_argument_group("threshold / dog")
    g.add_argument(
        "--threshold",
        type=float,
        help="intensity (threshold) or DoG cutoff (dog); threshold "
        "defaults to Otsu over the whole image",
    )
    g.add_argument(
        "--low-threshold",
        type=float,
        help="dog: also keep dimmer voxels, above this, that are connected "
        "to one above --threshold",
    )
    g.add_argument("--low-sigma", type=_floats, default=(1.0,))
    g.add_argument("--high-sigma", type=_floats, default=(3.0,))
    g.add_argument(
        "--sigma-units",
        choices=("px", "um"),
        default="px",
        help="sigmas in pixels, or micrometres (per axis, from the store)",
    )
    g = p.add_argument_group("cellpose")
    g.add_argument("--model", default="cyto3")
    g.add_argument("--diameter", type=float)
    g.add_argument("--do-3d", action="store_true")
    g.add_argument(
        "--stitch-threshold",
        type=float,
        help="segment plane by plane and join outlines overlapping by this "
        "much (0.3 is a start), instead of --do-3d; needs a --tile-shape of "
        "several planes",
    )
    g.add_argument(
        "--normalize",
        choices=("image", "tile"),
        default="image",
        help="scale every tile with the image's 1-99%% range (default), or "
        "let Cellpose normalise each tile on its own",
    )
    g = p.add_argument_group("custom")
    g.add_argument("--fn", help="module:function returning labels")
    g.add_argument("--fn-kwargs", help="JSON object of keyword arguments")
    p.add_argument(
        "--denoise",
        metavar="MODEL",
        help="denoise each tile with this CAREamics model (.ckpt or .zip) "
        "before segmenting it; see `patchworks denoise-train`",
    )
    p.set_defaults(func=_cmd_segment)

    p = sub.add_parser(
        "denoise-train",
        help="train a Noise2Void denoiser on a store (CAREamics)",
        description="Train a Noise2Void model on the brightest crops of one "
        "channel -- no ground truth needed -- for `segment --denoise` or the "
        "workflow's denoise: block. Run it on a GPU node.",
    )
    p.add_argument("image", help="OME-ZARR store")
    p.add_argument("--out", required=True, help="checkpoint to write (.ckpt)")
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--level", type=int, default=0, help="pyramid level")
    p.add_argument(
        "--crop-shape",
        type=_ints,
        default=(32, 512, 512),
        help="z,y,x of each training crop (default 32,512,512)",
    )
    p.add_argument("--crops", type=int, default=4, help="how many crops")
    p.add_argument(
        "--patch-size", type=_ints, help="training patch (default 16,64,64)"
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--n2v2", action="store_true", help="use Noise2Void2")
    p.set_defaults(func=_cmd_denoise_train)

    p = sub.add_parser("seams", help="does the tiling show in the labels?")
    p.add_argument("labels", help="label group (or any zarr group)")
    p.add_argument("--tile-shape", type=_ints, required=True)
    p.add_argument("--component", default="0")
    p.add_argument("--max-faces", type=int, default=64)
    p.set_defaults(func=_cmd_seams)

    p = sub.add_parser("info", help="levels, chunks, codecs and labels")
    p.add_argument("store")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser(
        "validate",
        help="check a store against the OME-Zarr spec and what patchworks "
        "writes (exit status 1 on errors)",
    )
    p.add_argument("store")
    p.add_argument(
        "-q", "--quiet", action="store_true", help="only what is wrong"
    )
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser(
        "report",
        help="the results on one HTML page: counts, sizes, seams, what sits "
        "in what, a picture of each label image",
    )
    p.add_argument("store")
    p.add_argument(
        "--out", metavar="FILE", help="default: report.html beside the store"
    )
    p.add_argument(
        "--no-pictures", action="store_true", help="numbers and charts only"
    )
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser(
        "compare",
        help="several images on one page, grouped by condition: counts, "
        "sizes, what sits in what",
    )
    p.add_argument(
        "runs",
        nargs="+",
        metavar="[CONDITION=]PATH",
        help="an image.zarr, a run's work_dir, or a folder of them",
    )
    p.add_argument(
        "--out",
        default=".",
        metavar="FOLDER",
        help="where compare.html and compare.csv go (default: here)",
    )
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser(
        "track",
        help="follow the objects of a time series, segmented one timepoint "
        "at a time",
    )
    p.add_argument(
        "runs",
        nargs="+",
        help="the series' folder from a batch, or its images in order",
    )
    p.add_argument("--labels", required=True, help="the label image")
    p.add_argument(
        "--max-distance",
        type=float,
        metavar="UM",
        help="farthest an object moves between two timepoints (default: "
        "the objects' median diameter)",
    )
    p.add_argument(
        "--gap",
        type=int,
        default=1,
        help="timepoints an object may be missing from (default 1)",
    )
    p.add_argument("--out", metavar="FILE", help="default: tracks_LABELS.csv")
    p.set_defaults(func=_cmd_track)

    p = sub.add_parser(
        "crops",
        help="pieces of the image and its labels, to correct by hand: the "
        "truth for score, and training images for Cellpose",
    )
    p.add_argument("store")
    p.add_argument("labels", help="the label image, e.g. cells")
    p.add_argument("--out", required=True, metavar="FOLDER")
    p.add_argument("-n", "--number", type=int, default=8)
    p.add_argument("--size", type=int, default=512, help="pixels in y and x")
    p.add_argument(
        "--depth", type=int, default=1, help="planes (1: for training)"
    )
    p.add_argument(
        "--channels",
        type=int,
        nargs="+",
        help="default: the ones the labels were made from",
    )
    p.add_argument("--seed", type=int, default=0, help="other crops")
    p.set_defaults(func=_cmd_crops)

    p = sub.add_parser(
        "score",
        help="how right a segmentation is, against corrected crops: missed, "
        "split, merged and invented objects",
    )
    p.add_argument("crops", help="a folder from `patchworks crops`, corrected")
    p.add_argument(
        "--store", help="another run of the same image (default: the crops')"
    )
    p.add_argument("--labels", help="another label image")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_score)

    p = sub.add_parser(
        "fix-metadata",
        help="repair OME-Zarr metadata written by older versions (in place, "
        "metadata only)",
    )
    p.add_argument("store")
    names = p.add_mutually_exclusive_group()
    names.add_argument(
        "--channel-names",
        metavar="A,B,C",
        help="name the image's channels, in order (shown by napari, Fiji)",
    )
    names.add_argument(
        "--channels-from",
        metavar="FILE",
        help="name them as in the original file (CZI, LIF, ND2, IMS, ...), "
        "or a folder of TIFFs: its glob, with --sequence-pattern",
    )
    p.add_argument(
        "--properties",
        action="store_true",
        help="put each object's values from the tables (volume, length, "
        "parent, position...) into its label image's metadata, for napari "
        f"(label images of up to {PROPERTY_LIMIT:,} objects)",
    )
    p.add_argument(
        "--sequence-pattern",
        metavar="REGEX",
        help="with --channels-from a glob: the conversion's sequence_pattern "
        "(its (?P<C>...) group says each file's channel)",
    )
    p.set_defaults(func=_cmd_fix_metadata)

    p = sub.add_parser(
        "sizes",
        help="the objects' volumes, and the min_volume that drops the specks",
    )
    p.add_argument("store")
    p.add_argument("name", help="label image, e.g. cilia_labels")
    p.set_defaults(func=_cmd_sizes)

    p = sub.add_parser(
        "filter",
        help="a label image without the objects outside a volume range "
        "(written as a new one; run it as a job on a cluster)",
    )
    p.add_argument("store")
    p.add_argument("name", help="label image, e.g. cilia_labels")
    p.add_argument(
        "--min-volume", type=float, help="µm³ (voxels if uncalibrated)"
    )
    p.add_argument(
        "--max-volume", type=float, help="µm³ (voxels if uncalibrated)"
    )
    p.add_argument(
        "--min-length",
        type=float,
        help="µm along the object's main axis (voxels if uncalibrated)",
    )
    p.add_argument(
        "--out", help="new label image's name (default NAME_filtered)"
    )
    p.set_defaults(func=_cmd_filter)

    p = sub.add_parser(
        "serve",
        help="serve a store for Neuroglancer in the browser, through an SSH "
        "tunnel (prints the tunnel and the link)",
    )
    p.add_argument("store", help="an image.zarr (not a .zip bundle)")
    p.add_argument("--port", type=int, default=0, help="default: a free one")
    p.add_argument(
        "--link-port",
        type=int,
        help="the tunnel's port on the browser's computer, when not --port",
    )
    p.add_argument(
        "--host",
        help="address to listen on (default 127.0.0.1; in a SLURM job the "
        "node's, for the tunnel through the login node)",
    )
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("view", help="open in napari")
    p.add_argument("image")
    p.add_argument("--labels", help="label store (default: all in labels/)")
    p.add_argument("--channel", type=_channel, help="index (default: all)")
    p.set_defaults(func=_cmd_view)

    p = sub.add_parser(
        "tables", help="measure every object and relate label images"
    )
    p.add_argument("store")
    p.add_argument(
        "--names", nargs="+", help="label images (default: all in labels/)"
    )
    p.add_argument(
        "--relate",
        type=_pair,
        nargs="+",
        metavar="CHILD:PARENT",
        help="add which PARENT object each CHILD object is in",
    )
    p.add_argument(
        "--channels",
        type=_ints,
        help="image channels to add mean/std intensity for, e.g. 0,2",
    )
    p.add_argument(
        "--max-distance",
        type=float,
        metavar="UM",
        help="a CHILD touching no PARENT gets the nearest one within UM "
        "micrometres",
    )
    p.add_argument("--workers", type=int, help="parallel reads")
    p.set_defaults(func=_cmd_tables)

    p = sub.add_parser(
        "review", help="look at the likely mistakes in napari and fix them"
    )
    p.add_argument("store")
    p.add_argument(
        "--expect",
        type=_expect,
        nargs="+",
        metavar="PARENT:CHILD=N[-M]",
        help="expected children per parent, e.g. cyto_labels:nuclei_labels=1",
    )
    p.add_argument(
        "--min-overlap",
        type=float,
        help="flag children less than this fraction inside (default 0.5)",
    )
    p.add_argument(
        "--position",
        type=_position,
        nargs="+",
        metavar="CHILD:PARENT=APICAL",
        help="classify CHILD objects as apical/basal/lateral/central in "
        "their PARENT; APICAL is a direction (+z) or a label image to point "
        "away from, e.g. cilia_labels:cyto_labels=nuclei_labels",
    )
    p.add_argument("--summary", action="store_true", help="print counts")
    p.add_argument("--export", metavar="DIR", help="write corrected tables")
    p.add_argument(
        "--format", choices=("csv", "xlsx", "parquet"), default="csv"
    )
    p.add_argument(
        "--workbooks",
        metavar="DIR",
        help="write every relation workbook (<child>_to_<parent>.xlsx), "
        "corrections applied",
    )
    p.add_argument(
        "--write-labels",
        nargs="+",
        metavar="NAME",
        help="write labels/<NAME>_reviewed with the corrections applied",
    )
    p.set_defaults(func=_cmd_review)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `patchworks` command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments, without the program's name; default the command
        line's.

    Returns
    -------
    int
        The exit status.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if getattr(args, "tile_shape", None) == "none":
        args.tile_shape = None
    for key in ("low_sigma", "high_sigma"):
        value = getattr(args, key, None)
        if value is not None and len(value) == 1:
            setattr(args, key, value[0])
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
