"""Tests for the OME-ZARR conversion plugin."""

from pathlib import Path

import dask.array as da
import numpy as np
import pytest

import zarr

from patchworks import load_ome_zarr
from patchworks.plugins import ome_zarr as ome_zarr_mod
from patchworks.plugins.ome_zarr import (
    add_pyramid,
    read_ngff_attr,
    reshard_level,
    to_ome_zarr,
    write_labels,
)


def test_streaming_pyramid_matches_dask(tmp_path):
    """The streaming levels must be byte-identical to the dask-built ones.

    The streaming path exists to bound memory (one source chunk per task); it
    must not change a single voxel of the result.
    """
    rng = np.random.default_rng(0)
    data = rng.integers(0, 500, size=(9, 100, 100), dtype="uint16")

    streamed = tmp_path / "streamed.zarr"
    to_ome_zarr(data, streamed, axes="zyx", n_levels=4, progress=False)
    # chunks= forces the dask route through the same public entry point.
    dasked = tmp_path / "dasked.zarr"
    to_ome_zarr(
        data,
        dasked,
        axes="zyx",
        n_levels=4,
        chunks=(16, 1024, 1024),
        progress=False,
    )

    a_root = zarr.open_group(str(streamed), mode="r")
    b_root = zarr.open_group(str(dasked), mode="r")
    a_levels = [
        d["path"]
        for d in read_ngff_attr(a_root.attrs, "multiscales")[0]["datasets"]
    ]
    b_levels = [
        d["path"]
        for d in read_ngff_attr(b_root.attrs, "multiscales")[0]["datasets"]
    ]
    assert a_levels == b_levels, "both routes must produce the same levels"
    for lvl in a_levels:
        assert np.array_equal(
            np.asarray(a_root[lvl]), np.asarray(b_root[lvl])
        ), f"level {lvl} differs between the streaming and dask routes"


def test_streaming_level_reads_one_source_chunk_per_task(tmp_path):
    """Each output chunk must map onto exactly one source chunk.

    That alignment is what makes peak memory `n_workers x one chunk` and so
    is the property the OOM fix rests on -- not an incidental detail.
    """
    from patchworks.plugins.ome_zarr import _level_chunks

    # A (16, 1024, 1024) source at stride (1, 2, 2) -> (16, 512, 512).
    out = _level_chunks((16, 1024, 1024), (1, 2, 2), "zyx", (16, 4096, 4096))
    assert out == (16, 512, 512)
    # Deep levels get floored rather than fragmenting into tiny chunks.
    floored = _level_chunks((16, 128, 128), (1, 2, 2), "zyx", (16, 256, 256))
    assert floored == (16, 128, 128)
    # Never larger than the level itself.
    clamped = _level_chunks((16, 1024, 1024), (1, 2, 2), "zyx", (4, 100, 100))
    assert clamped == (4, 100, 100)


def test_ngff_layout_matches_the_zarr_version(tmp_path):
    """A zarr v3 store must carry 0.5-style nested metadata, not 0.4's.

    NGFF 0.4 is defined over zarr v2 with the keys at the top level; 0.5 is
    the v3 revision and nests them under "ome". Writing v3 data with 0.4's
    layout matches neither, and a strict 0.5 reader finds nothing.
    """
    import json

    out = tmp_path / "layout.zarr"
    to_ome_zarr(np.zeros((4, 8, 8), "uint16"), out, axes="zyx", n_levels=2)
    write_labels(out, np.ones((4, 8, 8), "int32"), name="cells", n_objects=1)

    root = json.load(open(out / "zarr.json"))["attributes"]
    assert "ome" in root, "v3 must nest NGFF keys under 'ome'"
    assert root["ome"]["version"] == "0.5"
    assert "multiscales" in root["ome"]
    assert "multiscales" not in root, "0.4 layout must not linger"

    # Both label keys land in the same place, written at different times.
    lg = zarr.open_group(f"{out}/labels/cells", mode="r")
    assert read_ngff_attr(lg.attrs, "multiscales") is not None
    assert read_ngff_attr(lg.attrs, "image-label") is not None
    # patchworks' own hints stay top-level so consumers need not know NGFF.
    assert lg.attrs["n_objects"] == 1

    # And everything still round-trips through our own readers.
    assert load_ome_zarr(out, channel=None, level=1).shape == (4, 4, 4)


def test_reader_accepts_the_legacy_04_layout(tmp_path):
    """Stores written by older patchworks (0.4 top-level) must still load."""
    store = tmp_path / "legacy.zarr"
    root = zarr.open_group(str(store), mode="w")
    root.create_array(name="0", shape=(2, 4, 4), chunks=(2, 4, 4), dtype="u2")
    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": "legacy",
            "axes": [{"name": a, "type": "space"} for a in "zyx"],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [1.0, 1.0, 1.0]}
                    ],
                }
            ],
        }
    ]
    assert load_ome_zarr(store, channel=None, level=0).shape == (2, 4, 4)
    assert read_ngff_attr(root.attrs, "multiscales")[0]["name"] == "legacy"


def _level_scale(store, level):
    root = zarr.open_group(str(store), mode="r")
    ds = read_ngff_attr(root.attrs, "multiscales")[0]["datasets"][level]
    return ds["coordinateTransformations"][0]["scale"]


def test_pixel_size_written_and_scaled(tmp_path):
    """Physical voxel size lands in NGFF scale; X/Y scale, Z stays."""
    out = tmp_path / "cal.zarr"
    to_ome_zarr(
        da.zeros((8, 8, 8), "uint16"),
        out,
        axes="zyx",
        pixel_size={"z": 2.0, "y": 0.5, "x": 0.5},
        n_levels=2,
    )
    # level 0 = physical size; level 1 doubles X/Y, keeps Z.
    assert _level_scale(out, 0) == [2.0, 0.5, 0.5]
    assert _level_scale(out, 1) == [2.0, 1.0, 1.0]
    root = zarr.open_group(str(out), mode="r")
    units = [
        a.get("unit")
        for a in read_ngff_attr(root.attrs, "multiscales")[0]["axes"]
    ]
    assert units == ["micrometer", "micrometer", "micrometer"]


def test_imaris_without_reader(tmp_path):
    """A .ims path without the reader raises an actionable ImportError."""
    try:
        import imaris_ims_file_reader  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="imaris"):
            to_ome_zarr(str(tmp_path / "scan.ims"), tmp_path / "o.zarr")
    else:
        pytest.skip("imaris reader installed; ImportError path not exercised")


def test_pyramid_roundtrip(tmp_path):
    """Levels are written, block-averaged, and read back intact."""
    a = np.arange(8 * 8 * 8, dtype="int32").reshape(8, 8, 8)
    out = tmp_path / "vol.zarr"

    to_ome_zarr(a, out, axes="zyx", n_levels=3, downscale=2)

    l0 = load_ome_zarr(out, channel=None, level=0)
    l1 = load_ome_zarr(out, channel=None, level=1)
    l2 = load_ome_zarr(out, channel=None, level=2)

    # Z is kept at full resolution; only X/Y are downsampled.
    assert l0.shape == (8, 8, 8)
    assert l1.shape == (8, 4, 4)
    assert l2.shape == (8, 2, 2)
    # Full resolution is byte-identical; an image level is the 2x2 block mean
    # (rounded half to even, as np.rint does).
    assert np.array_equal(np.asarray(l0), a)
    mean = a.reshape(8, 4, 2, 4, 2).mean(axis=(2, 4))
    assert np.array_equal(np.asarray(l1), np.rint(mean).astype("int32"))


def test_non_spatial_axis_not_downsampled(tmp_path):
    """A channel axis keeps its size across pyramid levels."""
    a = da.zeros((3, 16, 16), dtype="uint16")
    out = tmp_path / "cyx.zarr"

    to_ome_zarr(a, out, axes="cyx", n_levels=2, downscale=2)

    assert load_ome_zarr(out, channel=None, level=1).shape == (3, 8, 8)


def test_tiff_sequence_conversion(tmp_path):
    """A folder of single-plane TIFFs is wrapped lazily and converted.

    The filename pattern lists Z before C, but the output must still come
    out channel-first (patchworks' tczyx convention), since load_ome_zarr /
    tile_process hard-assume axis 0 is the channel axis.
    """
    tifffile = pytest.importorskip("tifffile")
    n_z, n_c, size = 3, 2, 8
    for z in range(n_z):
        for c in range(n_c):
            img = np.full((size, size), z * 10 + c, dtype="uint16")
            tifffile.imwrite(
                tmp_path / f"sample_Z{z:03d}_C{c}_V0.tif",
                img,
                resolution=(20000.0, 20000.0),
                resolutionunit="CENTIMETER",
            )

    out = tmp_path / "out.zarr"
    to_ome_zarr(
        str(tmp_path / "*.tif"),
        out,
        sequence_pattern=r"_Z(?P<Z>\d+)_C(?P<C>\d+)_V\d+",
        n_levels=1,
    )

    result = np.asarray(load_ome_zarr(out, channel=None))
    assert result.shape == (n_c, n_z, size, size)  # channel-first, not z-first
    # each plane's constant value encodes its (z, c) position.
    assert (
        result[:, :, 0, 0]
        == [[z * 10 + c for z in range(n_z)] for c in range(n_c)]
    ).all()
    assert _level_scale(out, 0) == pytest.approx([1.0, 1.0, 0.5, 0.5])

    # per-channel selection picks the right plane regardless of pattern order.
    ch1 = np.asarray(load_ome_zarr(out, channel=1))
    assert ch1.shape == (n_z, size, size)
    assert (ch1[:, 0, 0] == [z * 10 + 1 for z in range(n_z)]).all()


def test_tiff_sequence_drops_singleton_time_axis(tmp_path):
    """A constant T in the pattern is dropped, keeping channel at axis 0.

    Each file's own array has leading singleton dims (1, 1, y, x) — what
    tifffile.imread reports even for a plain single-page TIFF in practice —
    to make sure those get stripped instead of being mistaken for real
    sequence axes.
    """
    tifffile = pytest.importorskip("tifffile")
    n_z, n_c, size = 2, 3, 8
    for z in range(n_z):
        for c in range(n_c):
            img = np.full((1, 1, size, size), z * 10 + c, dtype="uint16")
            tifffile.imwrite(tmp_path / f"sample_T0_Z{z:03d}_C{c}_V0.tif", img)

    out = tmp_path / "out.zarr"
    to_ome_zarr(
        str(tmp_path / "*.tif"),
        out,
        sequence_pattern=r"_T(?P<T>\d+)_Z(?P<Z>\d+)_C(?P<C>\d+)_V\d+",
        n_levels=1,
    )

    result = np.asarray(load_ome_zarr(out, channel=None))
    assert result.shape == (n_c, n_z, size, size)  # no leftover T axis
    ch2 = np.asarray(load_ome_zarr(out, channel=2))
    assert ch2.shape == (n_z, size, size)
    assert (ch2[:, 0, 0] == [z * 10 + 2 for z in range(n_z)]).all()


def test_axes_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        to_ome_zarr(
            np.zeros((4, 4), "uint8"), tmp_path / "bad.zarr", axes="zyx"
        )


def test_unreadable_format_without_bioio(tmp_path):
    """A non-zarr file with bioio absent raises an actionable ImportError."""
    try:
        import bioio  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="bioio"):
            to_ome_zarr(str(tmp_path / "scan.czi"), tmp_path / "out.zarr")
    else:
        pytest.skip("bioio installed; ImportError path not exercised")


def test_add_pyramid_to_flat_store(tmp_path):
    """add_pyramid turns a single-array store into a multi-scale one."""
    base = np.arange(8 * 8 * 8, dtype="int32").reshape(8, 8, 8)
    store = str(tmp_path / "flat.zarr")
    da.to_zarr(da.from_array(base, chunks=(8, 8, 8)), store, component="0")

    add_pyramid(store, base="0", axes="zyx", n_levels=3, downscale=2)

    assert load_ome_zarr(store, channel=None, level=0).shape == (8, 8, 8)
    l1 = load_ome_zarr(store, channel=None, level=1)
    assert l1.shape == (8, 4, 4)  # Z preserved
    mean = base.reshape(8, 4, 2, 4, 2).mean(axis=(2, 4))
    assert np.array_equal(np.asarray(l1), np.rint(mean).astype("int32"))


def test_write_labels_into_store(tmp_path):
    """Labels land under labels/<name>/ as a registered NGFF pyramid."""
    store = to_ome_zarr(
        np.zeros((8, 8, 8), "uint16"), tmp_path / "img.zarr", n_levels=2
    )
    labels = np.ones((8, 8, 8), dtype="int32")

    group = write_labels(store, labels, name="cells", n_levels=2)

    # registered in the parent labels group
    labels_grp = zarr.open_group(f"{store}/labels", mode="r")
    assert "cells" in read_ngff_attr(labels_grp.attrs, "labels")
    # readable as a multi-scale label image with image-label metadata
    assert load_ome_zarr(group, channel=None, level=0).shape == (8, 8, 8)
    assert load_ome_zarr(group, channel=None, level=1).shape == (8, 4, 4)
    lg = zarr.open_group(group, mode="r")
    assert read_ngff_attr(lg.attrs, "image-label")["version"]


def test_write_labels_n_objects_persisted(tmp_path):
    """n_objects lands in the label group's attrs for a downstream reader."""
    store = to_ome_zarr(
        np.zeros((8, 8, 8), "uint16"), tmp_path / "img.zarr", n_levels=2
    )
    labels = np.ones((8, 8, 8), dtype="int32")

    group = write_labels(store, labels, name="cells", n_levels=2, n_objects=42)

    lg = zarr.open_group(group, mode="r")
    assert lg.attrs["n_objects"] == 42
    assert lg.attrs["sequential_labels"] is True


def test_write_labels_no_n_objects_by_default(tmp_path):
    """Without n_objects=, no misleading count is written."""
    store = to_ome_zarr(
        np.zeros((8, 8, 8), "uint16"), tmp_path / "img.zarr", n_levels=2
    )
    labels = np.ones((8, 8, 8), dtype="int32")

    group = write_labels(store, labels, name="cells", n_levels=2)

    lg = zarr.open_group(group, mode="r")
    assert "n_objects" not in lg.attrs
    assert "sequential_labels" not in lg.attrs


def test_reuse_pyramid_ignored_for_arrays(tmp_path):
    """reuse_pyramid only affects .ims inputs; arrays still rebuild."""
    out = to_ome_zarr(
        np.zeros((8, 8, 8), "uint16"),
        tmp_path / "arr.zarr",
        n_levels=2,
        reuse_pyramid=True,
    )
    assert load_ome_zarr(out, channel=None, level=1).shape == (8, 4, 4)


def test_sharding(tmp_path):
    """shard=True/tuple writes zarr-v3 shards; data round-trips intact."""
    import zarr as _zarr

    a = np.arange(4 * 64 * 64, dtype="uint16").reshape(4, 64, 64)

    out = to_ome_zarr(
        a,
        tmp_path / "s.zarr",
        axes="zyx",
        n_levels=2,
        chunks=(2, 16, 16),
        shard=True,
    )
    z0 = _zarr.open_array(f"{out}/0", mode="r")
    assert z0.chunks == (2, 16, 16)
    assert z0.shards is not None and z0.shards != z0.chunks
    assert np.array_equal(
        np.asarray(load_ome_zarr(out, channel=None, level=0)), a
    )

    out2 = to_ome_zarr(
        a,
        tmp_path / "e.zarr",
        axes="zyx",
        n_levels=1,
        chunks=(2, 16, 16),
        shard=(2, 32, 32),
    )
    assert _zarr.open_array(f"{out2}/0", mode="r").shards == (2, 32, 32)

    out3 = to_ome_zarr(
        a, tmp_path / "n.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    assert (
        getattr(_zarr.open_array(f"{out3}/0", mode="r"), "shards", None) is None
    )


def test_unsharded_level_keeps_dimension_names(tmp_path):
    """Writing without shards must still preserve the supplied names.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for a local Zarr v3 group.
    """
    from patchworks.plugins.ome_zarr import _to_zarr_level

    out = tmp_path / "s.zarr"
    zarr.open_group(out, mode="w", zarr_format=3)
    data = da.zeros((2, 4, 4), chunks=(1, 2, 2), dtype="uint16")
    names = ("round", None, "column")
    _to_zarr_level(
        data, str(out), "0", shard=False, progress=False, dimension_names=names
    )

    level = zarr.open_array(out / "0", mode="r")
    assert level.shards is None
    assert level.metadata.dimension_names == names


def _n_files(path):
    return sum(1 for p in path.rglob("*") if p.is_file())


def test_reshard_level_rewrites_in_place(tmp_path):
    """A level written unsharded can be resharded afterwards, losslessly.

    That is the only way a label group's level 0 can ever get shards: while
    it is being written, concurrent tile writers would read-modify-write the
    same shard file and silently drop each other's chunks. Once they are all
    done, one pass can do it safely -- and must change nothing but the file
    layout.
    """
    a = np.arange(4 * 64 * 64, dtype="uint32").reshape(4, 64, 64)
    out = to_ome_zarr(
        a, tmp_path / "s.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    before = zarr.open_array(f"{out}/0", mode="r")
    assert getattr(before, "shards", None) is None
    files_before = _n_files(tmp_path / "s.zarr" / "0")

    assert reshard_level(out, "0", shard=(2, 32, 32)) == f"{out}/0"

    after = zarr.open_array(f"{out}/0", mode="r")
    assert after.shards == (2, 32, 32)
    # Same chunking, same data: only how the chunks are packed changed.
    assert after.chunks == (2, 16, 16)
    assert np.array_equal(np.asarray(after), a)
    assert _n_files(tmp_path / "s.zarr" / "0") < files_before
    # No leftover scratch array beside it.
    assert not (tmp_path / "s.zarr" / "0__resharding").exists()


def test_reshard_level_keeps_attributes(tmp_path):
    """Array attrs must survive: the merge records its progress in them.

    Losing `patchworks_merge_state` would let a rerun merge already-merged
    ids and collide unrelated objects, so a reshard that dropped it would be
    silently destructive rather than merely wasteful.
    """
    a = np.zeros((2, 32, 32), dtype="uint32")
    out = to_ome_zarr(
        a, tmp_path / "s.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    grp = zarr.open_group(str(out), mode="a")
    grp["0"].attrs["patchworks_merge_state"] = "done"
    grp["0"].attrs["patchworks_n_objects"] = 4242

    reshard_level(out, "0", shard=True)

    attrs = dict(zarr.open_group(str(out), mode="r")["0"].attrs)
    assert attrs["patchworks_merge_state"] == "done"
    assert attrs["patchworks_n_objects"] == 4242


def _merged_level(tmp_path):
    """Write a small level 0 carrying a merge's bookkeeping attributes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory to write the store in.

    Returns
    -------
    tuple
        The store's path and the array written as its level 0.
    """
    a = np.arange(2 * 32 * 32, dtype="uint32").reshape(2, 32, 32)
    out = to_ome_zarr(
        a, tmp_path / "s.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    grp = zarr.open_group(str(out), mode="a")
    grp["0"].attrs["patchworks_merge_state"] = "done"
    grp["0"].attrs["patchworks_n_objects"] = 4242
    return out, a


def test_reshard_level_kill_during_backup_delete_keeps_attributes(
    tmp_path, monkeypatch
):
    """A kill while the old copy is deleted must not strip the merge state.

    That delete takes minutes on a real level 0. The attributes used to be
    written back only after it, so a job killed meanwhile left the merged
    array looking like untouched input to the next merge.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the store.
    monkeypatch : pytest.MonkeyPatch
        Makes the backup's delete fail as a kill would.
    """
    out, a = _merged_level(tmp_path)
    real_rmtree = ome_zarr_mod.shutil.rmtree

    def killed_rmtree(path, *args, **kwargs):
        if str(path).endswith("__pre_reshard") and not kwargs.get(
            "ignore_errors"
        ):
            raise KeyboardInterrupt("killed")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(ome_zarr_mod.shutil, "rmtree", killed_rmtree)
    with pytest.raises(KeyboardInterrupt):
        reshard_level(out, "0", shard=(2, 32, 32), progress=False)
    monkeypatch.undo()

    level = zarr.open_group(str(out), mode="r")["0"]
    assert level.attrs["patchworks_merge_state"] == "done"
    assert level.attrs["patchworks_n_objects"] == 4242
    assert np.array_equal(np.asarray(level), a)


def test_recover_drops_a_backup_left_by_a_kill_during_its_delete(
    tmp_path, monkeypatch
):
    """A half-deleted `0__pre_reshard` beside a finished level is removed.

    Killed while deleting the backup, the reshard had already swapped the
    new level in. Nothing else would ever delete the rest of the backup,
    which can be as large as level 0 itself.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the store.
    monkeypatch : pytest.MonkeyPatch
        Makes the backup's delete stop half-way, as a kill would.
    """
    out, a = _merged_level(tmp_path)
    real_rmtree = ome_zarr_mod.shutil.rmtree

    def killed_rmtree(path, *args, **kwargs):
        if str(path).endswith("__pre_reshard") and not kwargs.get(
            "ignore_errors"
        ):
            files = sorted(p for p in Path(path).rglob("*") if p.is_file())
            for f in files[: len(files) // 2]:
                f.unlink()
            raise KeyboardInterrupt("killed")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(ome_zarr_mod.shutil, "rmtree", killed_rmtree)
    with pytest.raises(KeyboardInterrupt):
        reshard_level(out, "0", shard=(2, 32, 32), progress=False)
    monkeypatch.undo()
    backup = tmp_path / "s.zarr" / "0__pre_reshard"
    assert backup.exists()

    assert ome_zarr_mod.recover_interrupted_reshard(out, "0") is False

    assert not backup.exists()
    level = zarr.open_array(f"{out}/0", mode="r")
    assert level.shards == (2, 32, 32)
    assert np.array_equal(np.asarray(level), a)
    assert level.attrs["patchworks_merge_state"] == "done"


def test_reshard_level_rerun_recovers_a_kill_between_renames(
    tmp_path, monkeypatch
):
    """A kill between the two renames of the swap must be recoverable.

    The level then exists only as `0__pre_reshard` (and a full
    `0__resharding` beside it); a rerun used to fail with a `KeyError`
    instead of putting the level back and finishing the job.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the store.
    monkeypatch : pytest.MonkeyPatch
        Makes the second rename fail as a kill would.
    """
    out, a = _merged_level(tmp_path)
    real_rename = Path.rename

    def killed_rename(self, target):
        if self.name == "0__resharding":
            raise KeyboardInterrupt("killed")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", killed_rename)
    with pytest.raises(KeyboardInterrupt):
        reshard_level(out, "0", shard=(2, 32, 32), progress=False)
    monkeypatch.undo()
    store = tmp_path / "s.zarr"
    assert not (store / "0").exists()
    assert (store / "0__pre_reshard").exists()
    assert (store / "0__resharding").exists()

    reshard_level(out, "0", shard=(2, 32, 32), progress=False)

    level = zarr.open_array(f"{out}/0", mode="r")
    assert level.shards == (2, 32, 32)
    assert np.array_equal(np.asarray(level), a)
    assert level.attrs["patchworks_merge_state"] == "done"
    assert level.attrs["patchworks_n_objects"] == 4242
    assert not (store / "0__pre_reshard").exists()
    assert not (store / "0__resharding").exists()


def test_reshard_level_discards_a_stale_scratch_array(tmp_path):
    """Leftovers of a write killed half-way must not leak into the rerun.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the store.
    """
    out, a = _merged_level(tmp_path)
    stale = tmp_path / "s.zarr" / "0__resharding"
    (stale / "c").mkdir(parents=True)
    (stale / "c" / "junk").write_bytes(b"half-written shard")

    reshard_level(out, "0", shard=(2, 32, 32), progress=False)

    level = zarr.open_array(f"{out}/0", mode="r")
    assert np.array_equal(np.asarray(level), a)
    assert level.attrs["patchworks_n_objects"] == 4242
    assert not stale.exists()
    # Nor were its half-written files swapped in with the new level.
    assert not list((tmp_path / "s.zarr" / "0").rglob("junk"))


@pytest.mark.parametrize(
    "names",
    [("z", "y", "x"), ("round", None, "column"), None],
    ids=["ome-axes", "custom-axes", "unnamed"],
)
def test_reshard_level_preserves_dimension_names(tmp_path, names):
    """Keep the original dimension names, including absent names.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for a local Zarr v3 group.
    names : tuple of (str or None) or None
        Exact names to round-trip; None means the array has no names.
    """
    out = tmp_path / "s.zarr"
    group = zarr.open_group(out, mode="w", zarr_format=3)
    data = np.arange(3 * 5 * 7, dtype="uint32").reshape(3, 5, 7)
    create_kwargs = {} if names is None else {"dimension_names": names}
    before = group.create_array(
        "0", data=data, chunks=(1, 2, 2), **create_kwargs
    )
    assert before.metadata.dimension_names == names

    reshard_level(out, shard=(2, 4, 4), progress=False)

    after = zarr.open_array(out / "0", mode="r")
    assert after.shards == (2, 4, 4)
    np.testing.assert_array_equal(after[:], data)
    assert after.metadata.dimension_names == names


def test_reshard_level_false_is_a_noop(tmp_path):
    """`shard=False` must not touch the array -- it is the default config."""
    a = np.arange(2 * 32 * 32, dtype="uint32").reshape(2, 32, 32)
    out = to_ome_zarr(
        a, tmp_path / "s.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    mtime = (tmp_path / "s.zarr" / "0").stat().st_mtime_ns

    assert reshard_level(out, "0", shard=False) == f"{out}/0"

    assert (tmp_path / "s.zarr" / "0").stat().st_mtime_ns == mtime
    z = zarr.open_array(f"{out}/0", mode="r")
    assert getattr(z, "shards", None) is None
    assert np.array_equal(np.asarray(z), a)


@pytest.mark.parametrize("shard", [(2, 32, 32), True])
def test_reshard_level_skips_an_array_already_so(tmp_path, shard):
    """A retried merge must not rewrite a level that has its layout already.

    The rewrite is a full read and write of level 0; when the chunks and
    shards asked for are on disk already it changes nothing.
    """
    a = np.arange(4 * 64 * 64, dtype="uint32").reshape(4, 64, 64)
    out = to_ome_zarr(
        a, tmp_path / "s.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    reshard_level(out, "0", shard=shard, chunks=(2, 16, 16), progress=False)
    level = tmp_path / "s.zarr" / "0"
    mtimes = {p: p.stat().st_mtime_ns for p in level.rglob("*")}

    reshard_level(out, "0", shard=shard, chunks=(2, 16, 16), progress=False)
    assert {p: p.stat().st_mtime_ns for p in level.rglob("*")} == mtimes

    # Other chunks than those on disk: rewritten.
    reshard_level(out, "0", shard=shard, chunks=(1, 16, 16), progress=False)
    after = zarr.open_array(f"{out}/0", mode="r")
    assert after.chunks == (1, 16, 16)
    assert np.array_equal(np.asarray(after), a)


def test_glob_without_sequence_pattern_says_so(tmp_path):
    """A glob input must name the missing setting, not blame the format.

    Without sequence_pattern the glob fell through to bioio, which reads one
    file and could only report "does not support the image" -- pointing at the
    path instead of at the config key that was missing.
    """
    with pytest.raises(ValueError, match="sequence_pattern is not set"):
        to_ome_zarr(str(tmp_path / "*.tif"), tmp_path / "out.zarr")

    # A real single file must still reach the normal readers.
    with pytest.raises(Exception) as exc:
        to_ome_zarr(str(tmp_path / "scan.ims"), tmp_path / "o2.zarr")
    assert "sequence_pattern" not in str(exc.value)


def test_base_chunks_never_group_source_chunks(tmp_path):
    """One output chunk must not require several source chunks.

    A folder of stitched TIFFs gives one dask chunk per file, so a plane can
    be gigabytes. The z cap of 16 would group sixteen of them into one output
    chunk -- ~58 GB held to write 32 MB, against a 64 GB job. Splitting a
    source chunk is fine; combining several is not.
    """
    from patchworks.plugins.ome_zarr import _default_chunks

    shape = (4, 126, 45961, 42072)
    # one chunk per file: (c=1, z=1, whole plane)
    assert _default_chunks(
        shape, "czyx", source_chunks=(1, 1, 45961, 42072)
    ) == (
        1,
        1,
        1024,
        1024,
    )
    # a normally-chunked source is unaffected by the cap
    assert _default_chunks(shape, "czyx", source_chunks=shape) == (
        1,
        16,
        1024,
        1024,
    )
    # and omitting it keeps the previous behaviour
    assert _default_chunks(shape, "czyx") == (1, 16, 1024, 1024)


def test_tiff_sequence_keeps_one_plane_per_chunk(tmp_path):
    """End to end: a per-file source must not be z-grouped on write."""
    tifffile = pytest.importorskip("tifffile")
    n_z, n_c, size = 4, 2, 8
    for z in range(n_z):
        for c in range(n_c):
            tifffile.imwrite(
                tmp_path / f"s_Z{z:03d}_C{c}_V0.tif",
                np.full((size, size), z * 10 + c, "uint16"),
            )

    out = tmp_path / "seq.zarr"
    to_ome_zarr(
        str(tmp_path / "*.tif"),
        out,
        sequence_pattern=r"_Z(?P<Z>\d+)_C(?P<C>\d+)_V\d+",
        n_levels=1,
        progress=False,
    )
    level0 = zarr.open_array(str(out) + "/0", mode="r")
    assert level0.chunks[1] == 1, (
        f"z was grouped into {level0.chunks[1]} planes per chunk; each source "
        "chunk is a whole file, so that multiplies the read"
    )
    # and the data still round-trips
    result = np.asarray(load_ome_zarr(out, channel=None))
    assert result.shape == (n_c, n_z, size, size)
    assert (
        result[:, :, 0, 0]
        == [[z * 10 + c for z in range(n_z)] for c in range(n_c)]
    ).all()


@pytest.mark.parametrize("shard", [False, True])
def test_large_source_chunks_are_written_slab_by_slab(
    tmp_path, monkeypatch, caplog, shard
):
    """A plane per file of gigabytes: level 0 is written a few planes at a
    time, as many as fit in memory, and still round-trips."""
    import logging

    import patchworks._chunks as chunks_mod
    import patchworks.plugins.ome_zarr as oz

    tifffile = pytest.importorskip("tifffile")
    n_z, n_c, size = 5, 2, 8
    for z in range(n_z):
        for c in range(n_c):
            tifffile.imwrite(
                tmp_path / f"s_Z{z:03d}_C{c}_V0.tif",
                np.full((size, size), z * 10 + c, "uint16"),
            )
    plane = size * size * 2
    monkeypatch.setattr(oz, "_SLAB_SOURCE_BYTES", 1)  # these planes count
    # Memory for two planes per slab (three copies each, 60% of it usable).
    monkeypatch.setattr(
        chunks_mod, "_get_available_memory", lambda: int(2 * plane * 3 / 0.6)
    )
    out = tmp_path / "seq.zarr"
    with caplog.at_level(logging.INFO, logger="patchworks"):
        to_ome_zarr(
            str(tmp_path / "*.tif"),
            out,
            sequence_pattern=r"_Z(?P<Z>\d+)_C(?P<C>\d+)_V\d+",
            n_levels=1,
            shard=shard,
            progress=True,
        )
    # A plane's pyramid (4/3 of it) is what a slab now holds: one per slab.
    assert "in one pass, 10 slab(s) of (1, 1)" in caplog.text, caplog.text
    result = np.asarray(load_ome_zarr(out, channel=None))
    assert (
        result[:, :, 0, 0]
        == [[z * 10 + c for z in range(n_z)] for c in range(n_c)]
    ).all()
    assert (result[:, :, -1, -1] == result[:, :, 0, 0]).all()


def _ome_xml(x, y, z, unit="um"):
    return (
        '<?xml version="1.0"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        f'<Image><Pixels PhysicalSizeX="{x}" PhysicalSizeXUnit="{unit}"'
        f' PhysicalSizeY="{y}" PhysicalSizeYUnit="{unit}"'
        f' PhysicalSizeZ="{z}" PhysicalSizeZUnit="{unit}"/></Image></OME>'
    )


def test_pixel_size_from_ome_xml(tmp_path):
    """OME-XML PhysicalSize* must be read, not just the resolution tags.

    Stitched output commonly writes OME-XML into ImageDescription and leaves
    the TIFF tags at their defaults, so a tag-only reader calls a perfectly
    calibrated image uncalibrated -- and it is the only source that can give
    z for a sequence of single planes.
    """
    tifffile = pytest.importorskip("tifffile")
    from patchworks.plugins.ome_zarr import _tiff_pixel_size

    path = tmp_path / "ome.tif"
    tifffile.imwrite(
        path,
        np.zeros((8, 8), "uint16"),
        description=_ome_xml(0.325, 0.325, 1.5),
    )
    assert _tiff_pixel_size(str(path)) == pytest.approx(
        {"z": 1.5, "y": 0.325, "x": 0.325}
    )

    # mm is converted, not taken at face value
    mm = tmp_path / "mm.tif"
    tifffile.imwrite(
        mm,
        np.zeros((8, 8), "uint16"),
        description=_ome_xml(0.001, 0.001, 0.002, "mm"),
    )
    assert _tiff_pixel_size(str(mm)) == pytest.approx(
        {"z": 2.0, "y": 1.0, "x": 1.0}
    )


def test_ome_xml_wins_over_the_resolution_tags(tmp_path):
    """The explicit source wins per axis when a file carries both."""
    tifffile = pytest.importorskip("tifffile")
    from patchworks.plugins.ome_zarr import _tiff_pixel_size

    path = tmp_path / "both.tif"
    tifffile.imwrite(
        path,
        np.zeros((8, 8), "uint16"),
        description=_ome_xml(0.325, 0.325, 1.5),
        resolution=(20000.0, 20000.0),  # would say 0.5 µm
        resolutionunit="CENTIMETER",
    )
    got = _tiff_pixel_size(str(path))
    assert got["x"] == pytest.approx(0.325), "OME-XML must win over the tag"
    assert got["z"] == pytest.approx(1.5)


def test_uncalibrated_tiff_reports_nothing(tmp_path):
    """No metadata gives an empty dict rather than an invented default."""
    tifffile = pytest.importorskip("tifffile")
    from patchworks.plugins.ome_zarr import _tiff_pixel_size

    path = tmp_path / "bare.tif"
    tifffile.imwrite(path, np.zeros((8, 8), "uint16"))
    assert _tiff_pixel_size(str(path)) == {}


def test_many_chunks_suggests_sharding(caplog):
    """A coarse source forces fine chunks; fine chunks mean many files.

    That trade-off is invisible until a shared filesystem is carrying a
    million of them, so it has to be said at write time -- with the remedy.
    """
    import logging

    from patchworks.plugins.ome_zarr import _warn_if_many_chunks

    real = (4, 126, 45961, 42072)  # ~950k chunks at (1, 1, 1024, 1024)
    with caplog.at_level(logging.WARNING, logger="patchworks.plugins.ome_zarr"):
        _warn_if_many_chunks(real, (1, 1, 1024, 1024), shard=False)
    assert "shard: true" in caplog.text
    assert "952,560" in caplog.text

    # Sharding already asked for, or a modest chunk count: nothing to say.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="patchworks.plugins.ome_zarr"):
        _warn_if_many_chunks(real, (1, 1, 1024, 1024), shard=True)
        _warn_if_many_chunks(
            (4, 126, 1024, 1024), (1, 16, 1024, 1024), shard=False
        )
    assert caplog.text == ""


def test_ngff_version_auto_matches_the_installed_zarr(tmp_path):
    """The default must keep writing exactly what it wrote before."""
    from patchworks.plugins.ome_zarr import ngff_version

    assert ngff_version() == "0.5"

    a = np.arange(2 * 32 * 32, dtype="uint16").reshape(2, 32, 32)
    out = to_ome_zarr(
        a, tmp_path / "a.zarr", axes="zyx", n_levels=1, chunks=(2, 16, 16)
    )
    attrs = dict(zarr.open_group(str(out), mode="r").attrs)
    assert attrs["ome"]["version"] == "0.5"


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ngff_version_pins_the_layout_and_the_zarr_format(tmp_path, version):
    """Version and zarr format are one choice, not two.

    0.4 is specified over zarr v2 with the NGFF keys at the top level; 0.5 is
    the v3 revision and nests them under `ome`. A store written half one
    way and half the other is one no reader can open.
    """
    a = np.arange(4 * 32 * 32, dtype="uint16").reshape(4, 32, 32)
    labels = np.zeros((4, 32, 32), dtype="uint32")
    labels[1:3, 4:12, 4:12] = 9

    out = to_ome_zarr(
        a,
        tmp_path / "a.zarr",
        axes="zyx",
        n_levels=2,
        chunks=(2, 16, 16),
        ngff_version=version,
    )
    write_labels(out, labels, name="cells", n_levels=2, ngff_version=version)

    expected_format = 2 if version == "0.4" else 3
    for component in ("0", "1", "labels/cells/0", "labels/cells/1"):
        arr = zarr.open_array(f"{out}/{component}", mode="r")
        assert arr.metadata.zarr_format == expected_format, component

    attrs = dict(zarr.open_group(str(out), mode="r").attrs)
    if version == "0.4":
        assert "ome" not in attrs
        assert attrs["multiscales"][0]["version"] == "0.4"
    else:
        assert attrs["ome"]["version"] == "0.5"

    # Round-trips whatever the layout.
    assert np.array_equal(
        np.asarray(load_ome_zarr(out, channel=None, level=0)), a
    )
    assert np.array_equal(
        np.asarray(zarr.open_array(f"{out}/labels/cells/0", mode="r")), labels
    )


def test_existing_store_format_beats_the_requested_version(tmp_path):
    """Labels added later must not flip the store's format underneath it.

    `merge` calls register_labels with the default "auto" long after convert
    made the image. If "auto" re-derived the format from the installed zarr
    it would write v3 label arrays into a v2 store -- half a store each way,
    readable as neither.
    """
    from patchworks.plugins.ome_zarr import register_labels

    a = np.zeros((4, 32, 32), dtype="uint16")
    out = to_ome_zarr(
        a,
        tmp_path / "a.zarr",
        axes="zyx",
        n_levels=2,  # a label image has as many levels as its image
        chunks=(2, 16, 16),
        ngff_version="0.4",
    )
    grp = zarr.open_group(f"{out}/labels/cells", mode="a", zarr_format=2)
    base = grp.create_array(
        "0", shape=(4, 32, 32), chunks=(2, 16, 16), dtype="uint32"
    )
    base[:] = 0

    # No ngff_version= at all -- exactly how workflow/scripts/merge.py calls it.
    register_labels(out, "cells", n_levels=2, progress=False, n_objects=0)

    for component in ("labels/cells/0", "labels/cells/1"):
        arr = zarr.open_array(f"{out}/{component}", mode="r")
        assert arr.metadata.zarr_format == 2, component
    label_attrs = dict(zarr.open_group(f"{out}/labels/cells", mode="r").attrs)
    assert "ome" not in label_attrs
    assert label_attrs["image-label"]["version"] == "0.4"


def test_sharding_is_refused_on_a_zarr_v2_store(tmp_path, caplog):
    """Zarr v2 has no sharding codec -- say so instead of raising."""
    from patchworks.plugins.ome_zarr import reshard_level

    a = np.arange(4 * 32 * 32, dtype="uint16").reshape(4, 32, 32)
    out = to_ome_zarr(
        a,
        tmp_path / "a.zarr",
        axes="zyx",
        n_levels=1,
        chunks=(2, 16, 16),
        ngff_version="0.4",
        shard=True,
    )
    arr = zarr.open_array(f"{out}/0", mode="r")
    assert arr.metadata.zarr_format == 2
    assert getattr(arr, "shards", None) is None

    with caplog.at_level("WARNING"):
        reshard_level(out, "0", shard=True, progress=False)
    assert "no sharding codec" in caplog.text
    arr = zarr.open_array(f"{out}/0", mode="r")
    assert arr.metadata.zarr_format == 2
    assert np.array_equal(np.asarray(arr), a)


def test_unsupported_ngff_versions_are_refused(tmp_path):
    """0.6 is released but is a different document, not a version bump."""
    from patchworks.plugins.ome_zarr import _resolve_ngff_version

    with pytest.raises(ValueError, match="coordinateSystems"):
        _resolve_ngff_version("0.6")
    with pytest.raises(ValueError, match="unknown ngff_version"):
        _resolve_ngff_version("latest")
    with pytest.raises(ValueError, match="unknown ngff_version"):
        to_ome_zarr(
            np.zeros((2, 8, 8), "uint16"),
            tmp_path / "bad.zarr",
            axes="zyx",
            n_levels=1,
            ngff_version="9.9",
        )


def test_ngff_pin_does_not_leak_out_of_the_write(tmp_path):
    """The pin is per-call: a later default write must not inherit it."""
    from patchworks.plugins.ome_zarr import ngff_version

    a = np.zeros((2, 16, 16), dtype="uint16")
    to_ome_zarr(
        a,
        tmp_path / "pinned.zarr",
        axes="zyx",
        n_levels=1,
        ngff_version="0.4",
    )
    assert ngff_version() == "0.5"

    out = to_ome_zarr(a, tmp_path / "after.zarr", axes="zyx", n_levels=1)
    assert zarr.open_array(f"{out}/0", mode="r").metadata.zarr_format == 3


def _ngff_errors(version, schema_name, doc):
    """Validate *doc* against a vendored official NGFF schema."""
    import json
    from pathlib import Path

    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    root = Path(__file__).parent / "ngff_schemas" / version
    # The schemas $ref each other by their published URL, so register the
    # local copies under exactly those URLs rather than letting the validator
    # try to fetch them -- the test has to pass offline.
    registry = Registry().with_resources(
        (
            f"https://ngff.openmicroscopy.org/{version}"
            f"/schemas/{f.stem}.schema",
            Resource.from_contents(
                json.loads(f.read_text()), default_specification=DRAFT202012
            ),
        )
        for f in root.glob("*.schema")
    )
    schema = json.loads((root / f"{schema_name}.schema").read_text())
    validator = Draft202012Validator(schema, registry=registry)
    return [
        f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
        for e in validator.iter_errors(doc)
    ]


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_output_conforms_to_the_official_ngff_schemas(tmp_path, version):
    """What patchworks writes must validate as OME-ZARR, not just load here.

    Round-tripping through patchworks' own reader proves nothing about
    whether napari, ome-zarr-py or Fiji can open the store. These are the
    schemas from ome/ngff-spec at the matching tag, so a change to how a
    store is described cannot quietly stop being OME-ZARR.
    """
    pytest.importorskip("jsonschema")
    image = np.arange(4 * 64 * 64, dtype="uint16").reshape(4, 64, 64)
    labels = np.zeros((4, 64, 64), dtype="uint32")
    labels[1:3, 10:30, 10:30] = 7

    out = to_ome_zarr(
        image,
        tmp_path / "a.zarr",
        axes="zyx",
        n_levels=3,
        chunks=(2, 32, 32),
        pixel_size={"z": 0.24, "y": 0.108, "x": 0.108},
        progress=False,
        ngff_version=version,
    )
    write_labels(
        out,
        labels,
        name="cilia",
        n_levels=3,
        progress=False,
        n_objects=1,
        ngff_version=version,
    )

    image_attrs = dict(zarr.open_group(str(out), mode="r").attrs)
    label_attrs = dict(zarr.open_group(f"{out}/labels/cilia", mode="r").attrs)

    # The image group and the label group are both multiscale images; the
    # label group additionally has to satisfy the image-label schema.
    for schema_name, doc, what in (
        ("image", image_attrs, "image group"),
        ("image", label_attrs, "label group multiscales"),
        ("label", label_attrs, "label group image-label"),
    ):
        errors = _ngff_errors(version, schema_name, doc)
        assert not errors, f"NGFF {version} {what}: {errors}"


def test_sharded_write_bounds_its_dask_pool(tmp_path):
    """The one dask rechunk in this module must not size itself to the node.

    dask's threaded scheduler defaults to one worker per *machine* core. On a
    128-core cluster node that is 128 tasks each holding a whole shard
    (~512 MB by default) inside whatever cgroup the job was granted -- the
    same class of OOM that made convert.py pin its scheduler.
    """
    seen = {}
    import dask

    real = dask.config.set

    class _spy:
        def __init__(self, *args, **kwargs):
            if "num_workers" in kwargs:
                seen["num_workers"] = kwargs["num_workers"]
                seen["scheduler"] = kwargs.get("scheduler")
            self._ctx = real(*args, **kwargs)

        def __enter__(self):
            return self._ctx.__enter__()

        def __exit__(self, *exc):
            return self._ctx.__exit__(*exc)

    a = np.arange(16 * 256 * 256, dtype="uint32").reshape(16, 256, 256)
    out = to_ome_zarr(
        a, tmp_path / "a.zarr", axes="zyx", n_levels=1, chunks=(4, 64, 64)
    )
    dask.config.set = _spy
    try:
        from patchworks.plugins.ome_zarr import reshard_level

        reshard_level(out, "0", shard=True, progress=False)
    finally:
        dask.config.set = real

    assert seen.get("scheduler") == "threads"
    assert isinstance(seen.get("num_workers"), int)
    assert seen["num_workers"] >= 1
    # and it must be a real bound, not the machine's core count
    import os

    assert seen["num_workers"] <= max(1, os.cpu_count() or 1)
    assert np.array_equal(np.asarray(zarr.open_array(f"{out}/0", mode="r")), a)


def test_downsample_mean_is_an_exact_block_average():
    """Partial edge blocks average what they have, and ints are rounded."""
    from patchworks.plugins.ome_zarr import _downsample

    a = np.array([[1, 3, 5], [3, 5, 8], [10, 10, 7]], dtype="uint16")
    out = _downsample(a, (2, 2), "mean")
    np.testing.assert_array_equal(out, [[3, 6], [10, 7]])
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(
        _downsample(a, (2, 2), "nearest"), [[1, 5], [10, 7]]
    )


@pytest.mark.parametrize("shard", [False, True])
def test_image_pyramid_is_averaged_labels_are_not(tmp_path, shard):
    """Images get block means (streamed or via dask); labels keep ids."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 4000, (2, 70, 90)).astype("uint16")
    out = to_ome_zarr(
        img, tmp_path / "a.zarr", axes="zyx", n_levels=3, shard=shard
    )
    lvl1 = np.asarray(zarr.open_group(str(out), mode="r")["1"][:])
    expect = img.astype(float).reshape(2, 35, 2, 45, 2).mean(axis=(2, 4))
    np.testing.assert_array_equal(lvl1, np.rint(expect).astype("uint16"))

    labels = np.zeros((2, 70, 90), "int32")
    labels[:, :, ::2] = 7  # averaging would invent 3s and 4s
    write_labels(out, labels, name="cells", n_levels=2, shard=shard)
    lab1 = np.asarray(zarr.open_group(f"{out}/labels/cells", mode="r")["1"][:])
    assert set(np.unique(lab1)) <= {0, 7}


def test_nearest_downsampling_can_still_be_asked_for(tmp_path):
    img = np.arange(2 * 8 * 8, dtype="uint16").reshape(2, 8, 8)
    out = to_ome_zarr(
        img, tmp_path / "a.zarr", axes="zyx", n_levels=2, downsample="nearest"
    )
    lvl1 = zarr.open_group(str(out), mode="r")["1"][:]
    np.testing.assert_array_equal(lvl1, img[:, ::2, ::2])
    with pytest.raises(ValueError, match="downsample"):
        to_ome_zarr(img, tmp_path / "b.zarr", axes="zyx", downsample="max")


def _physical_centroid(mask, scale, translation):
    idx = np.argwhere(mask).mean(axis=0)
    return idx * np.asarray(scale) + np.asarray(translation)


def test_labels_segmented_at_a_coarser_level_land_on_the_image(tmp_path):
    """Labels made at level 1 must carry level 1's geometry, not level 0's.

    They used to inherit level 0's voxel size, so a level-1 segmentation was
    drawn at half size, drifting off the image away from the origin -- a
    "shift" that grows across the field of view.
    """

    from patchworks import tile_process
    from patchworks.plugins.ome_zarr import read_pixel_size, read_translation

    img = np.zeros((4, 128, 128), "uint16")
    img[1:3, 90:100, 70:84] = 1000  # far from the origin, so drift shows
    store = to_ome_zarr(
        img,
        tmp_path / "a.zarr",
        axes="zyx",
        n_levels=3,
        pixel_size={"z": 0.5, "y": 0.2, "x": 0.2},
    )
    assert read_pixel_size(store, level=1) == {"z": 0.5, "y": 0.4, "x": 0.4}
    assert read_translation(store, level=1) == {"y": 0.1, "x": 0.1}

    def seg(tile):
        return (tile > 500).astype("int32")

    tile_process(store, seg, level=1, channel=None, overlap=0, progress=False)
    group = f"{store}/labels/labels"
    assert read_pixel_size(group) == read_pixel_size(store, level=1)

    lab = np.asarray(zarr.open_group(group, mode="r")["0"][:])
    lab_scale = [read_pixel_size(group)[a] for a in "zyx"]
    lab_t = [read_translation(group).get(a, 0.0) for a in "zyx"]
    got = _physical_centroid(lab > 0, lab_scale, lab_t)
    want = _physical_centroid(img > 0, [0.5, 0.2, 0.2], [0, 0, 0])
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_block_mode_keeps_small_objects_and_ids():
    """Majority vote: any object beats background, ties go to block order."""
    from patchworks.plugins.ome_zarr import _downsample

    a = np.array(
        [
            [0, 0, 5, 5, 0],
            [0, 9, 5, 3, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 4],
        ],
        dtype="int32",
    )
    out = _downsample(a[None], (1, 2, 2), "mode")[0]
    # 9 is one voxel in a background block: nearest would have dropped it.
    np.testing.assert_array_equal(out, [[9, 5, 0], [0, 0, 4]])
    assert _downsample(a[None], (1, 2, 2), "nearest")[0][0, 0] == 0


def test_label_pyramid_keeps_objects_nearest_would_drop(tmp_path):
    img = np.zeros((1, 64, 64), "uint16")
    labels = np.zeros((1, 64, 64), "int32")
    # 16 single-voxel objects, all on odd coordinates: decimation's sampled
    # grid (even coordinates) misses every one of them.
    ids = iter(range(1, 17))
    for y in range(1, 64, 16):
        for x in range(1, 64, 16):
            labels[0, y, x] = next(ids)
    # Three levels: a label image has as many as its image.
    store = to_ome_zarr(img, tmp_path / "a.zarr", axes="zyx", n_levels=3)
    write_labels(store, labels, name="dots")
    grp = zarr.open_group(f"{store}/labels/dots", mode="r")
    for level in ("1", "2"):
        assert set(np.unique(grp[level][:])) - {0} == set(range(1, 17))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "float32"])
def test_fast_block_mean_matches_the_general_path(dtype):
    """The whole-block fast path rounds exactly like the general one."""
    from patchworks.plugins.ome_zarr import _downsample

    rng = np.random.default_rng(3)
    hi = 200 if dtype in ("uint8", "int16") else 60000
    a = rng.integers(0, hi, (3, 16, 24)).astype(dtype)
    if dtype == "int16":
        a -= 100
    fast = _downsample(a, (1, 2, 2), "mean")
    general = np.rint(a.astype(float).reshape(3, 8, 2, 12, 2).mean((2, 4)))
    if dtype != "float32":
        np.testing.assert_array_equal(fast, general.astype(dtype))
    else:
        np.testing.assert_allclose(fast, a.reshape(3, 8, 2, 12, 2).mean((2, 4)))
    # Every .5 tie: 0,1 -> 0; 1,2 -> 2; 2,3 -> 2 (half to even).
    ties = np.array([[[0, 1, 1, 2, 2, 3]]], dtype="uint8")
    np.testing.assert_array_equal(
        _downsample(ties, (1, 1, 2), "mean"), [[[0, 2, 2]]]
    )


@pytest.mark.parametrize("downsample", ["mean", "nearest", "mode"])
@pytest.mark.parametrize("shard", [False, True])
def test_one_pass_pyramid_is_the_level_by_level_one(
    tmp_path, monkeypatch, caplog, shard, downsample
):
    """A plane per file of gigabytes: all levels from one read of each slab
    of planes. Every level, and the metadata, must be exactly what the
    level-by-level path writes -- odd sizes and edge blocks included."""
    import json
    import logging

    import patchworks._chunks as chunks_mod
    import patchworks.plugins.ome_zarr as oz

    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(1)
    n_z, n_c, ny, nx = 5, 2, 75, 61
    src = tmp_path / "src"
    src.mkdir()
    for z in range(n_z):
        for c in range(n_c):
            tifffile.imwrite(
                src / f"s_Z{z:03d}_C{c}_V0.tif",
                rng.integers(0, 5, (ny, nx)).astype("uint16")
                if downsample == "mode"
                else rng.integers(0, 60000, (ny, nx)).astype("uint16"),
            )
    plane = ny * nx * 2
    # Two planes' pyramids per slab.
    monkeypatch.setattr(
        chunks_mod,
        "_get_available_memory",
        lambda: int(2 * (plane * 4 // 3) * 3 / 0.6) + 1,
    )

    def convert(out, one_pass):
        monkeypatch.setattr(oz, "_SLAB_SOURCE_BYTES", 1 if one_pass else 10**18)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="patchworks"):
            to_ome_zarr(
                str(src / "*.tif"),
                out,
                sequence_pattern=r"_Z(?P<Z>\d+)_C(?P<C>\d+)_V\d+",
                n_levels=4,
                shard=shard,
                downsample=downsample,
                progress=True,
            )
        return caplog.text

    log = convert(tmp_path / "one.zarr", True)
    assert "in one pass" in log, log
    # Room for one more slab: each is read while the one before is written.
    assert "reading each slab while the one before is written" in log, log
    assert "in one pass" not in convert(tmp_path / "levels.zarr", False)

    def meta(path):
        attrs = zarr.open_group(str(path), mode="r").attrs.asdict()
        return json.loads(json.dumps(attrs).replace(f'"{path.stem}"', '"X"'))

    assert meta(tmp_path / "one.zarr") == meta(tmp_path / "levels.zarr")
    for level in ("0", "1", "2", "3"):
        one = zarr.open_array(f"{tmp_path}/one.zarr/{level}", mode="r")
        ref = zarr.open_array(f"{tmp_path}/levels.zarr/{level}", mode="r")
        np.testing.assert_array_equal(one[...], ref[...], err_msg=level)
        assert one.chunks[:2] == (1, 1)  # one plane deep: whole-chunk slabs


def test_sharded_label_pyramid_is_streamed_shard_by_shard(tmp_path):
    """Sharded label levels are written one whole shard per task, skipping
    empty regions, and hold exactly the block mode of the level above --
    with odd chunk widths (839 in the field), which used to make a dask
    graph of ~260k tasks for one level."""
    from patchworks.plugins.ome_zarr import _downsample, register_labels

    rng = np.random.default_rng(5)
    store = tmp_path / "img.zarr"
    to_ome_zarr(
        np.zeros((1, 6, 90, 120), "uint16"), store, axes="czyx", n_levels=3
    )
    lab = np.zeros((6, 90, 120), "int32")
    for i, (y, x) in enumerate(rng.integers(0, 60, (25, 2)), 1):
        lab[1:5, y : y + 9, x : x + 11] = (
            i  # x < 71: the right part stays empty
        )
    root = zarr.open_group(str(store), mode="a")
    base = (
        root.require_group("labels")
        .require_group("cells")
        .create_array("0", shape=lab.shape, chunks=(3, 29, 29), dtype="int32")
    )
    base[:] = lab
    register_labels(store, "cells", shard=True, progress=False)

    grp = zarr.open_group(str(store / "labels" / "cells"), mode="r")
    want = lab
    for level in (1, 2):
        arr = grp[str(level)]
        assert arr.shards is not None
        want = _downsample(want, (1, 2, 2), "mode")
        np.testing.assert_array_equal(arr[:], want, err_msg=f"level {level}")


def test_register_labels_respects_explicit_sequential_labels(tmp_path):
    """register_labels honors sequential_labels=False even when n_objects is set."""
    from patchworks.plugins.ome_zarr import register_labels

    store = tmp_path / "img.zarr"
    to_ome_zarr(np.zeros((2, 8, 8), "uint16"), store, axes="zyx", n_levels=1)
    root = zarr.open_group(str(store), mode="a")
    labels = root.require_group("labels")
    for name in ("sparse", "default"):
        arr = labels.require_group(name).create_array(
            "0", shape=(2, 8, 8), dtype="int32"
        )
        arr[0, 0, 0] = 10

    register_labels(
        store,
        "sparse",
        axes="zyx",
        n_levels=1,
        n_objects=5,
        sequential_labels=False,
        progress=False,
    )
    assert labels["sparse"].attrs["n_objects"] == 5
    assert labels["sparse"].attrs["sequential_labels"] is False

    register_labels(
        store,
        "default",
        axes="zyx",
        n_levels=1,
        n_objects=5,
        progress=False,
    )
    assert labels["default"].attrs["sequential_labels"] is True
