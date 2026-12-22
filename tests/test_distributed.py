"""Tests for the per-tile distributed building blocks."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import zarr

from patchworks import (
    auto_overlap,
    capped_output_chunks,
    create_stage,
    merge_tile_labels,
    normalize_overlap,
    spatial_tiles,
    stage_tile,
)


def _fn(tile):
    from skimage.measure import label

    return label(tile > 0).astype("int32")


def test_spatial_tiles_cover():
    """Tiles tile the array exactly, in row-major order."""
    tiles = spatial_tiles((4, 5), (2, 2))
    assert len(tiles) == 2 * 3  # ceil(4/2) * ceil(5/2)
    assert tiles[0] == (slice(0, 2), slice(0, 2))
    assert tiles[-1] == (slice(2, 4), slice(4, 5))  # clipped last tile


def test_normalize_overlap_scalar_and_per_axis():
    """A scalar spreads to every axis; a sequence is taken as-is."""
    assert normalize_overlap(4, 3) == (4, 4, 4)
    assert normalize_overlap([1, 30, 30], 3) == (1, 30, 30)
    with pytest.raises(ValueError, match="entries but the tile"):
        normalize_overlap([1, 30], 3)
    with pytest.raises(ValueError, match="non-negative"):
        normalize_overlap([-1, 0, 0], 3)


def test_no_halo_on_a_one_voxel_thick_axis():
    """A 1-plane tile must get no halo on that axis.

    `tile_shape: "auto"` with `do_3D: false` produces z=1 tiles, so a z-overlap
    of 4 would read 9 planes to keep 1 (9x) -- and hand a 2-D method a stack it
    would read as channels.
    """
    assert normalize_overlap([4, 30, 30], 3, tile_shape=(1, 8000, 8000)) == (
        0,
        30,
        30,
    )
    # A tile with room keeps its halo.
    assert normalize_overlap([4, 30, 30], 3, tile_shape=(16, 1024, 1024)) == (
        4,
        30,
        30,
    )
    # Without a tile_shape nothing is clipped (the historical behaviour).
    assert normalize_overlap([4, 30, 30], 3) == (4, 30, 30)


def test_single_plane_tiles_segment_without_a_z_halo(tmp_path):
    """End to end: z=1 tiles must not pull neighbouring planes into the tile."""
    img = np.zeros((4, 32), "uint16")
    img[1, 4:10] = 500  # only plane 1 has signal
    tile = (1, 16)

    stage = str(tmp_path / "stage.zarr")
    create_stage(stage, img.shape, tile)
    seen = []

    def _recording(block):
        seen.append(block.shape)
        return _fn(block)

    for i in range(len(spatial_tiles(img.shape, tile))):
        stage_tile(img, _recording, stage, i, tile_shape=tile, overlap=[3, 2])

    assert all(s[0] == 1 for s in seen), (
        f"a z=1 tile was handed multiple planes: {seen}"
    )
    written = np.asarray(zarr.open_group(stage, mode="r")["staged"])
    assert (written[0] == 0).all(), "plane 0 has no signal and must stay empty"
    assert (written[1, 4:10] > 0).all()


def test_auto_overlap_anisotropy_shrinks_z():
    """A 20x coarser z step needs 20x fewer planes for the same distance."""
    assert auto_overlap(30) == 30  # unchanged without voxel_size
    z, y, x = auto_overlap(30, voxel_size=(2.0, 0.1, 0.1))
    assert (y, x) == (30, 30)
    assert z == 2, f"expected 2 z-planes for 3 um at a 2 um step, got {z}"


def test_per_axis_overlap_reads_less_but_still_stitches(tmp_path):
    """A thin z-halo keeps the boundary merge correct on an anisotropic tile.

    The x-halo still has to cover the object, but z carries no boundary here,
    so a per-axis overlap trims the read without changing the result.
    """
    img = np.zeros((4, 16, 32), "uint16")
    img[1:3, 4:12, 8:24] = 500  # straddles the x=16 tile boundary

    tile = (4, 16, 16)
    results = {}
    for name, overlap in (("scalar", 6), ("per_axis", [0, 6, 6])):
        stage = str(tmp_path / f"stage_{name}.zarr")
        create_stage(stage, img.shape, tile)
        for i in range(len(spatial_tiles(img.shape, tile))):
            stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=overlap)
        results[name] = merge_tile_labels(
            stage,
            write_to=str(tmp_path / f"out_{name}.zarr"),
            input_component="staged",
            sequential_labels=True,
        ).compute()

    for name, merged in results.items():
        ids = np.unique(merged[merged > 0])
        assert ids.size == 1, f"{name}: object split into {ids.size} labels"
    assert np.array_equal(results["scalar"], results["per_axis"])


def test_capped_output_chunks_never_shreds_an_axis():
    """A tile axis with no usable divisor keeps its size, not chunk-size 1.

    `auto` tile sizing takes a square root, so an axis can be any integer. A
    prime one above the cap has no divisor but 1 -- which would mean one chunk
    per voxel along that axis.
    """
    assert capped_output_chunks((16, 2048, 2048), (16, 1024, 1024)) == (
        16,
        1024,
        1024,
    )
    assert capped_output_chunks((16, 1024, 1024), (16, 1024, 1024)) == (
        16,
        1024,
        1024,
    )
    assert capped_output_chunks((1500,), (1024,)) == (750,)  # a real divisor
    for prime in (1031, 1093):
        assert capped_output_chunks((prime,), (1024,)) == (prime,)

    # Whatever it returns must still divide the tile, or concurrent workers
    # would read-modify-write a chunk they share.
    for tile in (1024, 2048, 1500, 1031, 697, 3000):
        (chunk,) = capped_output_chunks((tile,), (1024,))
        assert tile % chunk == 0, f"{chunk} does not divide {tile}"


def _relabel_canonical(arr):
    """Canonical form so two labellings can be compared up to renumbering."""
    out = np.zeros_like(arr, dtype=np.int64)
    for new, old in enumerate(
        sorted(np.unique(arr[arr > 0]).tolist()), start=1
    ):
        out[arr == old] = new
    return out


def test_offsets_match_the_renumber_pass(tmp_path):
    """Per-tile counts must produce the same labelling as the scan pass.

    The counts path replaces _make_globally_unique -- a full read+write of the
    store -- with a cumulative sum. This is the guard that deleting that pass
    changed nothing observable.
    """
    img = np.zeros((8, 48), "uint16")
    img[1:4, 4:12] = 500  # inside tile 0
    img[2:6, 14:26] = 500  # straddles the x=16 boundary
    img[5:7, 30:44] = 500  # straddles the x=32 boundary
    tile = (8, 16)

    merged = {}
    for name, use_counts in (("scan", False), ("counts", True)):
        stage = str(tmp_path / f"stage_{name}.zarr")
        create_stage(stage, img.shape, tile)
        counts = {}
        for i in range(len(spatial_tiles(img.shape, tile))):
            counts[i] = stage_tile(
                img, _fn, stage, i, tile_shape=tile, overlap=2
            )
        merged[name] = merge_tile_labels(
            stage,
            write_to=str(tmp_path / f"out_{name}.zarr"),
            input_component="staged",
            sequential_labels=True,
            label_counts=counts if use_counts else None,
        ).compute()

    assert np.array_equal(
        _relabel_canonical(merged["scan"]), _relabel_canonical(merged["counts"])
    ), "offset path disagrees with the renumber pass"
    ids = np.unique(merged["counts"][merged["counts"] > 0])
    assert set(ids.tolist()) == {1, 2, 3}, f"expected 3 objects, got {ids}"


def test_empty_chunks_are_skipped_not_just_short_circuited(tmp_path):
    """Chunks with no labels must cost neither I/O nor disk.

    A count of 0 already tells the merge the chunk is background, so it need
    not be read at all -- and leaving the output chunk unwritten means zarr
    never materialises it.
    """
    img = np.zeros((8, 64), "uint16")
    img[1:4, 1:7] = 500  # wholly inside tile 0; the other seven are empty
    tile = (8, 8)

    stage = str(tmp_path / "stage.zarr")
    create_stage(stage, img.shape, tile)
    counts = {
        i: stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=0)
        for i in range(len(spatial_tiles(img.shape, tile)))
    }
    assert sum(1 for n in counts.values() if n == 0) == 7, "7 empty tiles"

    out = str(tmp_path / "out.zarr")
    merged = merge_tile_labels(
        stage,
        write_to=out,
        input_component="staged",
        sequential_labels=True,
        label_counts=counts,
    ).compute()

    # Correctness first: the one real object survives, everything else is 0.
    assert set(np.unique(merged).tolist()) == {0, 1}
    assert merged[1:4, 1:7].min() == 1

    # And the empty chunks were never written: zarr stores only the chunks it
    # was given, so the skipped ones leave no file behind.
    chunk_dir = Path(out) / "labels" / "c" / "0"
    written = sorted(p.name for p in chunk_dir.iterdir())
    assert written == ["0"], f"only the occupied chunk should exist: {written}"


def test_relabel_progress_counts_only_the_chunks_it_relabels(
    tmp_path, monkeypatch
):
    """Counted against every chunk, the progress of a sparse merge stopped
    at 29% and the merge looked hung while it built the pyramid."""
    import patchworks._merge as merge_mod

    img = np.zeros((8, 64), "uint16")
    img[1:4, 1:7] = 500
    tile = (8, 8)
    stage = str(tmp_path / "stage.zarr")
    create_stage(stage, img.shape, tile)
    counts = {
        i: stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=0)
        for i in range(len(spatial_tiles(img.shape, tile)))
    }
    seen = []
    real = merge_mod.track

    def spy(iterable, label, total, **kw):
        items = list(real(iterable, label, total, **kw))
        seen.append((label, len(items), total))
        return iter(items)

    monkeypatch.setattr(merge_mod, "track", spy)
    merge_tile_labels(
        stage,
        write_to=str(tmp_path / "out.zarr"),
        input_component="staged",
        label_counts=counts,
        n_workers=1,
    )
    relabel = [s for s in seen if s[0] == "relabel chunks"]
    assert relabel == [("relabel chunks", 1, 1)]


def test_in_place_merge_matches_the_two_store_merge(tmp_path):
    """Relabelling back into the source must give the same labelling.

    It is safe because the boundary scan finishes before any chunk is
    rewritten, so nothing still needs the original ids -- and it saves writing
    the whole volume a second time.
    """
    img = np.zeros((8, 48), "uint16")
    img[1:4, 4:12] = 500  # inside tile 0
    img[2:6, 14:26] = 500  # straddles the x=16 boundary
    tile = (8, 16)

    results = {}
    for name in ("two_store", "in_place"):
        stage = str(tmp_path / f"stage_{name}.zarr")
        create_stage(stage, img.shape, tile)
        counts = {
            i: stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=2)
            for i in range(len(spatial_tiles(img.shape, tile)))
        }
        # in place = the merge's output *is* its input
        out = (
            stage if name == "in_place" else str(tmp_path / f"out_{name}.zarr")
        )
        component = "staged" if name == "in_place" else "labels"
        results[name] = merge_tile_labels(
            stage,
            write_to=out,
            input_component="staged",
            output_component=component,
            sequential_labels=True,
            label_counts=counts,
        ).compute()

    assert np.array_equal(results["two_store"], results["in_place"]), (
        "in-place relabelling changed the result"
    )
    assert set(np.unique(results["in_place"]).tolist()) == {0, 1, 2}

    # And it must refuse a rechunk it cannot honour, rather than silently
    # ignoring it: in place the array is rewritten, never recreated.
    stage = str(tmp_path / "stage_guard.zarr")
    create_stage(stage, img.shape, tile)
    with pytest.raises(ValueError, match="cannot differ"):
        merge_tile_labels(
            stage,
            write_to=stage,
            input_component="staged",
            output_component="staged",
            output_chunks=(8, 8),
        )


def test_in_place_merge_is_not_applied_twice(tmp_path):
    """A second in-place merge must not re-offset already-global ids.

    Re-running would add each tile's offset to ids that are already global,
    which can land two unrelated objects on the same id. The completed case
    is a no-op so a failure *after* the relabel can still be retried; a
    half-finished one refuses, because that data cannot be recovered.
    """
    img = np.zeros((8, 48), "uint16")
    img[1:4, 4:12] = 500
    img[2:6, 14:26] = 500
    tile = (8, 16)

    stage = str(tmp_path / "stage.zarr")
    create_stage(stage, img.shape, tile)
    counts = {
        i: stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=2)
        for i in range(len(spatial_tiles(img.shape, tile)))
    }
    kwargs = dict(
        write_to=stage,
        input_component="staged",
        output_component="staged",
        sequential_labels=True,
        label_counts=counts,
        return_count=True,
    )
    first, n_first = merge_tile_labels(stage, **kwargs)
    first = first.compute()

    # Re-running is a no-op: same labels, same count, nothing re-offset.
    second, n_second = merge_tile_labels(stage, **kwargs)
    assert np.array_equal(first, second.compute()), "labels were merged twice"
    assert n_second == n_first

    # A merge interrupted part-way leaves data that cannot be trusted.
    zarr.open_group(stage, mode="r+")["staged"].attrs[
        "patchworks_merge_state"
    ] = "running"
    with pytest.raises(RuntimeError, match="half-merged"):
        merge_tile_labels(stage, **kwargs)


@pytest.mark.parametrize("state", ["done", "running"])
def test_in_place_merge_recovery_after_resharding(tmp_path, state):
    """Recovery uses the saved state, not the old tile counts.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the label store.
    state : str
        Whether the original merge finished or was interrupted.
    """
    from patchworks._chunks import io_chunks
    from patchworks._merge import zarr_native_merge
    from patchworks.plugins.ome_zarr import reshard_level

    stage = str(tmp_path / "stage.zarr")
    data = np.array([[1, 0, 0, 1], [1, 0, 0, 1]], dtype="int32")
    root = zarr.open_group(stage, mode="w", zarr_format=3)
    arr = root.create_array("0", data=data, chunks=(2, 2))
    arr.attrs["custom"] = "keep me"
    assert io_chunks(arr) == (2, 2)
    merge = partial(
        zarr_native_merge,
        stage,
        "0",
        stage,
        "0",
        label_counts={0: 1, 1: 1},
        sequential=True,
        n_workers=1,
    )
    if state == "done":
        assert merge() == 2
    else:
        arr.attrs["patchworks_merge_state"] = "running"

    reshard_level(stage, shard=(2, 4), progress=False)

    arr = zarr.open_group(stage, mode="r")["0"]
    assert arr.chunks == (2, 2)
    assert arr.shards == io_chunks(arr) == (2, 4)
    assert arr.attrs["patchworks_merge_state"] == state
    assert arr.attrs["custom"] == "keep me"
    before = arr[:]
    metadata = arr.metadata.to_dict()
    if state == "done":
        assert arr.attrs["patchworks_n_objects"] == 2
        assert merge() == 2
    else:
        with pytest.raises(RuntimeError) as exc:
            merge()
        assert str(exc.value) == (
            f"{stage}/0 was left half-merged by an earlier attempt, so its "
            "labels are part local and part global and cannot be merged again. "
            "Re-run the segmentation for this label (delete the label group "
            "and its tiles.json) to rebuild it from scratch."
        )

    after = zarr.open_group(stage, mode="r")["0"]
    np.testing.assert_array_equal(after[:], before)
    assert after.metadata.to_dict() == metadata


def test_stage_tile_returns_dense_label_count(tmp_path):
    """stage_tile reports how many labels it wrote, and writes exactly 1..n."""
    img = np.zeros((8, 16), "uint16")
    img[1:3, 1:3] = 500
    img[5:7, 10:13] = 500
    stage = str(tmp_path / "stage.zarr")
    create_stage(stage, img.shape, (8, 16))

    n = stage_tile(img, _fn, stage, 0, tile_shape=(8, 16), overlap=0)
    assert n == 2

    written = np.asarray(zarr.open_group(stage, mode="r")["staged"])
    assert set(np.unique(written).tolist()) == {0, 1, 2}, "ids must be dense"


def test_stage_then_merge_stitches_boundary(tmp_path):
    """Per-tile staging + merge reproduces a cross-boundary single object."""
    img = np.zeros((16, 32), "uint16")
    img[4:12, 8:24] = 500  # block straddling the x=16 tile boundary

    stage = str(tmp_path / "stage.zarr")
    tile = (16, 16)
    create_stage(stage, img.shape, tile)
    for i in range(len(spatial_tiles(img.shape, tile))):
        stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=4)

    merged = merge_tile_labels(
        stage,
        write_to=str(tmp_path / "out.zarr"),
        input_component="staged",
        sequential_labels=True,
    ).compute()
    ids = np.unique(merged[merged > 0])
    assert ids.size == 1, f"object split into {ids.size} labels"


def test_separate_objects_keep_distinct_labels(tmp_path):
    """Different objects in different tiles must NOT collapse to one label.

    Each tile produces local labels (1..N); without the merge's global-uniqueness
    pass every tile's "1" would fuse into a single object.
    """
    img = np.zeros((16, 32), "uint16")
    # four separate objects, one per (16x16) tile, none touching a boundary
    img[3:6, 3:6] = 500
    img[3:6, 19:22] = 500
    img[10:13, 3:6] = 500
    img[10:13, 19:22] = 500

    stage = str(tmp_path / "stage.zarr")
    tile = (16, 16)
    create_stage(stage, img.shape, tile)
    for i in range(len(spatial_tiles(img.shape, tile))):
        stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=4)

    merged = merge_tile_labels(
        stage,
        write_to=str(tmp_path / "out.zarr"),
        input_component="staged",
        sequential_labels=True,
    ).compute()
    ids = np.unique(merged[merged > 0])
    assert ids.size == 4, f"expected 4 distinct objects, got {ids.size}"
    assert set(ids.tolist()) == {1, 2, 3, 4}  # contiguous after relabel


def test_stage_tile_carries_a_channel_axis(tmp_path):
    """A channel axis reaches fn but is never tiled.

    Cellpose's cyto+nucleus pair: tile geometry, the halo and the stage store
    all stay purely spatial, so fn sees `(2, z, y, x)` and owes back
    `(z, y, x)`. Without this, a second channel would either be tiled like a
    spatial axis or trip stage_tile's shape check.
    """
    import numpy as np
    import zarr

    from patchworks import create_stage, stage_tile

    # Channel 0 carries the signal, channel 1 is blank -- so a swapped or
    # collapsed channel axis fails rather than quietly segmenting the wrong one.
    img = np.stack(
        [
            np.arange(4 * 8 * 8).reshape(4, 8, 8) % 5,
            np.zeros((4, 8, 8), dtype=int),
        ]
    )
    assert img.shape == (2, 4, 8, 8)

    tile_shape = (4, 4, 4)
    stage = create_stage(tmp_path / "s.zarr", (4, 8, 8), tile_shape)

    seen = {}

    def fn(block):
        seen["shape"] = block.shape
        assert not block[1].any(), "channel 1 should be the blank one"
        return (block[0] > 2).astype("int32")

    n = stage_tile(
        img,
        fn,
        stage,
        0,
        tile_shape=tile_shape,
        overlap=1,
        channel_axis=0,
    )

    # z is already the full extent, y/x grow by the 1-voxel halo.
    assert seen["shape"] == (2, 4, 5, 5)
    assert n == 1
    staged = zarr.open_group(str(stage))["staged"][:]
    assert staged.shape == (4, 8, 8)  # store never learned about channels
    assert staged[:, :4, :4].any()  # the tile actually landed


def test_cellpose_run_pairs_channels_and_shifts_z(monkeypatch):
    """A 2-channel tile must set z_axis past the channel axis.

    With channels stacked on axis 0, z moves to axis 1; leaving z_axis=0 would
    tell Cellpose the channel axis is z. Cellpose 3 also needs the pair named
    as `channels=[1, 2]` (1-based, 0 = grayscale), which Cellpose 4 dropped.
    """
    import numpy as np

    from patchworks.plugins import cellpose as cp

    calls = {}

    class _FakeModel:
        def eval(self, img, **kwargs):
            calls["img_shape"] = img.shape
            calls["kwargs"] = kwargs
            return np.zeros(img.shape[1:], dtype="int32"), None

    monkeypatch.setattr(cp, "_get_model", lambda _cfg: _FakeModel())

    cfg = cp._make_config("cyto3", diameter=30, do_3D=True, channel_axis=0)
    block = np.zeros((2, 4, 8, 8), dtype="uint16")
    out = cp._run(block, cfg)

    assert out.shape == (4, 8, 8)  # labels come back spatial
    assert calls["kwargs"]["z_axis"] == 1
    assert calls["kwargs"]["channel_axis"] == 0
    if cp._CELLPOSE_V4:
        assert "channels" not in calls["kwargs"]
    else:
        assert calls["kwargs"]["channels"] == [1, 2]

    # Single-channel tiles keep the old geometry and grayscale pairing.
    cfg1 = cp._make_config("cyto3", diameter=30, do_3D=True)
    cp._run(np.zeros((4, 8, 8), dtype="uint16"), cfg1)
    assert calls["kwargs"]["z_axis"] == 0
    assert calls["kwargs"]["channel_axis"] is None
    if not cp._CELLPOSE_V4:
        assert calls["kwargs"]["channels"] == [0, 0]


def _by_value(tile):
    """One label per distinct non-zero value, like a model that tells two
    touching cells apart."""
    from skimage.measure import label

    return label(tile, background=0, connectivity=1).astype("int32")


def _stage_all(img, tile, overlap, stage, halo):
    create_stage(stage, img.shape, tile)
    counts = {}
    for i in range(len(spatial_tiles(img.shape, tile))):
        counts[i] = stage_tile(
            img,
            _by_value,
            stage,
            i,
            tile_shape=tile,
            overlap=overlap,
            halo_dir=halo,
        )
    return counts


def _n_objects(merged):
    return len(np.unique(np.asarray(merged))) - 1


def test_iou_stitching_keeps_touching_cells_apart(tmp_path):
    """Two cells pressed together at a seam are two, not one.

    Touching-label merging joins anything that touches across a tile
    boundary; IoU stitching joins only what both tiles saw as one object.
    """
    img = np.zeros((8, 32), "uint16")
    img[2:6, 10:16] = 1  # cell A, ends exactly at the x=16 seam
    img[2:6, 16:22] = 2  # cell B, starts there: touching, different cell
    stage, halo = str(tmp_path / "s.zarr"), tmp_path / "halo"
    counts = _stage_all(img, (8, 16), 4, stage, halo)

    touching = merge_tile_labels(
        stage,
        write_to=tmp_path / "t.zarr",
        input_component="staged",
        label_counts=counts,
    )
    assert _n_objects(touching) == 1  # the failure IoU stitching fixes

    iou = merge_tile_labels(
        stage,
        write_to=tmp_path / "i.zarr",
        input_component="staged",
        halo_dir=halo,
    )
    assert _n_objects(iou) == 2


def test_iou_stitching_still_joins_one_cell_across_seams(tmp_path):
    img = np.zeros((32, 32), "uint16")
    img[10:22, 12:20] = 1  # spans both the y=16 and x=16 seams
    img[2:5, 2:5] = 1  # an unrelated cell in one tile
    stage, halo = str(tmp_path / "s.zarr"), tmp_path / "halo"
    _stage_all(img, (16, 16), 4, stage, halo)

    merged = np.asarray(
        merge_tile_labels(
            stage,
            write_to=tmp_path / "i.zarr",
            input_component="staged",
            halo_dir=halo,
        )
    )
    assert _n_objects(merged) == 2
    assert len(np.unique(merged[10:22, 12:20])) == 1


def test_iou_stitching_without_halo_uses_slice_iou(tmp_path):
    """2-D tiles stacked in z have no z-halo: adjacent planes are matched by
    IoU (Cellpose's stitch_threshold rule) -- a big overlap joins, a sliver
    of contact does not."""
    img = np.zeros((2, 16, 16), "uint16")
    img[0, 2:8, 2:8] = 1
    img[1, 2:8, 3:9] = 1  # mostly the same footprint -> same object
    img[0, 10:14, 10:14] = 1
    img[1, 13:16, 13:16] = 1  # one-voxel contact -> different objects
    stage, halo = str(tmp_path / "s.zarr"), tmp_path / "halo"
    _stage_all(img, (1, 16, 16), [2, 2, 2], stage, halo)

    merged = merge_tile_labels(
        stage,
        write_to=tmp_path / "i.zarr",
        input_component="staged",
        halo_dir=halo,
    )
    assert _n_objects(merged) == 3


def test_iou_stitching_needs_the_tile_counts(tmp_path):
    img = np.zeros((8, 16), "uint16")
    stage = str(tmp_path / "s.zarr")
    create_stage(stage, img.shape, (8, 8))
    with pytest.raises(ValueError, match="label count"):
        merge_tile_labels(
            stage,
            write_to=tmp_path / "i.zarr",
            input_component="staged",
            halo_dir=tmp_path / "missing",
        )


@pytest.mark.parametrize("overlap", [0, 2])
def test_tiled_labels_match_whole_image_labelling_for_every_connectivity(
    tmp_path, overlap
):
    """Whatever the tiling, merging tiles labelled at a connectivity gives
    the whole image's scipy labelling at that connectivity: objects
    touching across a tile boundary only along an edge or at a corner
    (a thin oblique cilium) are joined too."""
    from scipy import ndimage as ndi

    def canonical(a):
        _, first = np.unique(a.ravel(), return_index=True)
        order = np.argsort(np.argsort(first))
        ids = np.unique(a.ravel())
        lut = dict(zip(ids.tolist(), order.tolist()))
        zero = lut.get(0)
        out = np.vectorize(lut.get)(a)
        return out if zero is None else np.where(a == 0, -1, out)

    rng = np.random.default_rng(7)
    run = 0
    for ndim in (2, 3):
        for _ in range(4):
            shape = tuple(int(n) for n in rng.integers(9, 21, ndim))
            tile = tuple(int(n) for n in rng.integers(3, 8, ndim))
            mask = rng.random(shape) < 0.25
            for conn in range(1, ndim + 1):
                struct = ndi.generate_binary_structure(ndim, conn)

                def fn(t, struct=struct):
                    return ndi.label(t, structure=struct)[0].astype("int32")

                run += 1
                stage = str(tmp_path / f"s{run}.zarr")
                create_stage(stage, shape, tile)
                counts = {
                    i: stage_tile(
                        mask.astype("uint8"),
                        fn,
                        stage,
                        i,
                        tile_shape=tile,
                        overlap=overlap,
                    )
                    for i in range(len(spatial_tiles(shape, tile)))
                }
                merged = merge_tile_labels(
                    stage,
                    write_to=str(tmp_path / f"o{run}.zarr"),
                    input_component="staged",
                    sequential_labels=True,
                    label_counts=counts,
                    connectivity=conn,
                    n_workers=2,
                ).compute()
                whole = ndi.label(mask, structure=struct)[0]
                assert np.array_equal(canonical(merged), canonical(whole)), (
                    shape,
                    tile,
                    conn,
                )


@pytest.mark.parametrize("mode", ["two_store", "in_place", "iou"])
def test_object_table_from_tile_sums_equals_measuring_the_merge(tmp_path, mode):
    """The tiles' object sums, combined through the merge's lookup table,
    give exactly the table measured from the merged labels -- objects cut by
    tile boundaries included -- and the size filter decided from them leaves
    exactly the objects that a filter of the merged labels keeps."""
    from scipy import ndimage as ndi

    from patchworks._tables import measure_objects, table_columns

    rng = np.random.default_rng(11)
    shape, tile = (12, 30, 34), (6, 9, 11)
    mask = ndi.binary_dilation(rng.random(shape) < 0.04)
    struct = ndi.generate_binary_structure(3, 3)

    def fn(t):
        return ndi.label(t, structure=struct)[0].astype("int32")

    stage = str(tmp_path / "stage.zarr")
    parts = str(tmp_path / "parts")
    halos = str(tmp_path / "halo") if mode == "iou" else None
    create_stage(stage, shape, tile)
    counts = {
        i: stage_tile(
            mask.astype("uint8"),
            fn,
            stage,
            i,
            tile_shape=tile,
            overlap=2,
            halo_dir=halos,
            parts_dir=parts,
        )
        for i in range(len(spatial_tiles(shape, tile)))
    }
    objects: dict = {}
    out = stage if mode == "in_place" else str(tmp_path / "out.zarr")
    merged = merge_tile_labels(
        stage,
        write_to=out,
        input_component="staged",
        output_component="staged" if mode == "in_place" else "labels",
        sequential_labels=True,
        label_counts=counts,
        connectivity=3,
        halo_dir=halos,
        parts_dir=parts,
        min_voxels=8,
        objects_out=objects,
        n_workers=2,
    ).compute()

    assert merged.max() == len(objects["label"]) > 0
    got = table_columns(objects, "zyx")
    want = measure_objects(merged)
    for key, values in want.items():
        np.testing.assert_allclose(got[key], values, atol=1e-9, err_msg=key)
    assert want["area_voxels"].min() >= 8
    if mode != "iou":  # touch stitching: the whole image's labelling
        whole = ndi.label(mask, structure=struct)[0]
        ids, n = np.unique(whole[whole > 0], return_counts=True)
        assert np.array_equal(merged > 0, np.isin(whole, ids[n >= 8]))


def test_iou_joins_a_cell_each_tile_sees_cut_off():
    """Across the overlap zone each tile sees the cell cut off where its
    read region ends: union-based IoU fell under 0.5 though the tiles
    agree, and the cell stayed cut at the seam."""
    import numpy as np

    from patchworks._merge import _iou_face_pairs

    a_core = np.ones((1, 4, 30), int)  # A's core next to the seam: cell 1
    b_halo = np.zeros((1, 4, 30), int)
    b_halo[..., 18:] = 2  # B sees it only near the seam
    a_halo = np.zeros((1, 4, 30), int)
    a_halo[..., :12] = 1  # A sees it only near the seam
    b_core = np.full((1, 4, 30), 2)
    pairs = _iou_face_pairs([(a_halo, b_core), (a_core, b_halo)], 0.5)
    assert pairs.tolist() == [[1, 2]]


def test_iou_does_not_glue_two_cells_through_one_blob():
    """One tile merges two cells into a blob near its edge: only the better
    of the two matches is joined, never both."""
    import numpy as np

    from patchworks._merge import _iou_face_pairs

    a = np.full((1, 4, 20), 1)  # A: one blob over both cells
    b = np.zeros((1, 4, 20), int)
    b[..., :12] = 2
    b[..., 12:] = 3
    assert _iou_face_pairs([(a, b)], 0.5).tolist() == [[1, 2]]


def test_merge_can_write_one_shard_per_tile(tmp_path):
    """shard_output: the same labels, stored in shards of one tile each,
    written whole by the worker that relabels that tile (no reshard pass)."""
    img = np.zeros((8, 48), "uint16")
    img[1:4, 4:12] = 500
    img[2:6, 14:26] = 500
    img[1:7, 30:47] = 500
    tile = (8, 16)
    results = {}
    for shard in (False, True):
        stage = str(tmp_path / f"stage_{shard}.zarr")
        create_stage(stage, img.shape, tile)
        counts = {
            i: stage_tile(img, _fn, stage, i, tile_shape=tile, overlap=2)
            for i in range(len(spatial_tiles(img.shape, tile)))
        }
        out = str(tmp_path / f"out_{shard}.zarr")
        merge_tile_labels(
            stage,
            write_to=out,
            input_component="staged",
            output_component="labels",
            sequential_labels=True,
            label_counts=counts,
            output_chunks=(4, 8),
            shard_output=shard,
            n_workers=2,
        )
        arr = zarr.open_group(out, mode="r")["labels"]
        results[shard] = arr[:]
        if shard:
            assert arr.shards == tile and arr.chunks == (4, 8)
        else:
            assert arr.shards is None
    np.testing.assert_array_equal(results[True], results[False])
    assert set(np.unique(results[True]).tolist()) == {0, 1, 2, 3}


def test_finish_tile_removes_stale_partial_when_retried_empty(tmp_path):
    """A retried tile with no labels must drop any older partial sums file."""
    from patchworks import spatial_tiles
    from patchworks._distributed import finish_tile, read_tile

    stage = str(tmp_path / "stage.zarr")
    parts = tmp_path / "parts"
    tile_shape = (2, 8, 8)
    create_stage(stage, (2, 16, 8), tile_shape)
    img = np.zeros((2, 16, 8), dtype="uint16")
    img[:, 2:6, 2:6] = 10

    tile = read_tile(img, 0, tile_shape=tile_shape, overlap=0)
    # First attempt writes non-empty labels and creates 0.npz.
    non_empty = np.ones(tile.block.shape, dtype="int32")
    assert finish_tile(tile, non_empty, stage, parts_dir=parts) == 1
    partial_file = parts / "0.npz"
    assert partial_file.exists()

    # Second attempt produces empty labels: 0.npz must not linger.
    empty = np.zeros(tile.block.shape, dtype="int32")
    assert finish_tile(tile, empty, stage, parts_dir=parts) == 0
    assert not partial_file.exists()
    assert len(spatial_tiles((2, 16, 8), tile_shape)) == 2
