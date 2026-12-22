"""Merge internals: stitching across tile boundaries."""

import os

import numpy as np


def test_pair_stats_by_key_matches_unique_over_rows():
    """The int64-key pair count is the row-unique one, order included."""
    from patchworks._merge import _pair_stats

    rng = np.random.default_rng(3)
    a = rng.integers(0, 50, (30, 40)) * 1_000_003
    b = rng.integers(0, 60, (30, 40)) * 7
    pairs, inter, a_area, b_area = _pair_stats(a, b)
    av, bv = a.ravel().astype(np.int64), b.ravel().astype(np.int64)
    both = (av > 0) & (bv > 0)
    want, want_n = np.unique(
        np.stack([av[both], bv[both]], 1), axis=0, return_counts=True
    )
    np.testing.assert_array_equal(pairs, want)
    np.testing.assert_array_equal(inter, want_n)
    assert sum(a_area.values()) == int((av > 0).sum())


def _fake_small_tmp(monkeypatch):
    """Make the temp dir look full so the LUT falls back next to the store."""
    import shutil
    import tempfile
    from collections import namedtuple

    usage_t = namedtuple("usage", "total used free")
    real = shutil.disk_usage
    tmp = tempfile.gettempdir()

    def usage(path):
        if str(path) == tmp:
            return usage_t(100, 100, 0)
        return real(path)

    monkeypatch.setattr(shutil, "disk_usage", usage)


def test_lut_scratch_dir_fallback_is_outside_the_zarr_store(
    monkeypatch, tmp_path
):
    import shutil

    from patchworks._merge import _lut_scratch_dir

    _fake_small_tmp(monkeypatch)
    out = tmp_path / "image.zarr" / "labels" / "nuclei" / "0"
    out.mkdir(parents=True)
    path = _lut_scratch_dir(10**6, str(out))
    try:
        assert path.startswith(str(tmp_path))
        assert os.path.dirname(path) == str(tmp_path)
        assert not any(p.endswith(".zarr") for p in path.split(os.sep))
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_lut_scratch_dir_removes_only_stale_lut_dirs(monkeypatch, tmp_path):
    import shutil
    import time

    from patchworks._merge import _lut_scratch_dir

    _fake_small_tmp(monkeypatch)
    labels = tmp_path / "image.zarr" / "labels"
    out = labels / "nuclei"
    out.mkdir(parents=True)
    old = time.time() - 10 * 24 * 3600
    stale_outside = tmp_path / "_pws_lut_dead"
    stale_inside = labels / "_pws_lut_legacy"
    fresh = tmp_path / "_pws_lut_running"
    other = tmp_path / "_pws_other_old"
    for d in (stale_outside, stale_inside, fresh, other):
        d.mkdir()
        (d / "lut.npy").write_bytes(b"x")
    for d in (stale_outside, stale_inside, other):
        os.utime(d, (old, old))
    path = _lut_scratch_dir(10**6, str(out))
    try:
        assert not stale_outside.exists()
        assert not stale_inside.exists()
        assert fresh.exists()
        assert other.exists()
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_lut_scratch_dir_falls_back_beside_out_path_when_parent_is_read_only(
    monkeypatch, tmp_path
):
    import shutil
    import tempfile

    from patchworks._merge import _lut_scratch_dir

    _fake_small_tmp(monkeypatch)
    out = tmp_path / "image.zarr" / "labels" / "nuclei"
    out.parent.mkdir(parents=True)
    real = tempfile.mkdtemp

    def mkdtemp(*args, **kwargs):
        if kwargs.get("dir") == str(tmp_path):
            raise PermissionError("read-only project dir")
        return real(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    path = _lut_scratch_dir(10**6, str(out))
    try:
        assert os.path.dirname(path) == str(out.parent)
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_scan_iou_pairs_clamps_halo_to_neighbour_tile_width(tmp_path):
    """A halo wider than the neighbour tile must never read a third tile's labels."""
    import os

    import zarr

    from patchworks._merge import _scan_iou_pairs

    stage_path = str(tmp_path / "stage.zarr")
    root = zarr.open_group(stage_path, mode="w")
    z = root.create_array("staged", shape=(4, 18), chunks=(4, 8), dtype="int32")
    arr = np.zeros((4, 18), dtype="int32")
    arr[:, 0:8] = 1  # tile 0
    arr[:, 8:16] = 0  # tile 1: empty
    arr[:, 16:18] = 1  # tile 2: beyond tile 1
    z[:] = arr

    halo_dir = str(tmp_path / "halos")
    os.makedirs(halo_dir, exist_ok=True)
    # Halo width 10 exceeds tile 1's width (8): clamping avoids reading tile 2.
    np.savez(
        os.path.join(halo_dir, "0.npz"),
        **{"1+": np.ones((4, 10), dtype="int32")},
    )

    pairs = _scan_iou_pairs(
        stage_path,
        "staged",
        (4, 8),
        halo_dir,
        np.array([0, 100, 200], dtype="int64"),
        threshold=0.5,
        n_workers=1,
        progress=False,
    )
    assert pairs.size == 0


def test_rescue_small_pieces_handles_empty_objects_table():
    """An empty surviving objects table must not crash _rescue_small_pieces."""
    from patchworks._merge import _rescue_small_pieces

    lut = np.arange(5, dtype="int64")
    empty_objects = {
        "label": np.empty(0, dtype="int64"),
        "count": np.empty(0, dtype="int64"),
    }
    res = _rescue_small_pieces(
        [(1, 2, 0.25)], lut, empty_objects, min_voxels=10
    )
    assert res.shape == (0, 2)


def test_zarr_native_merge_checks_post_merge_label_dtype(tmp_path):
    """Merging >255 uint8 staged labels down to <=255 objects must keep uint8."""
    import zarr

    from patchworks._merge import zarr_native_merge

    # 300 chunks of (1, 1), each with local label 1 touching along x (all 1 object).
    stage = str(tmp_path / "stage_uint8.zarr")
    root = zarr.open_group(stage, mode="w")
    z = root.create_array(
        "staged",
        shape=(1, 300),
        chunks=(1, 1),
        dtype="uint8",
    )
    z[:] = np.ones((1, 300), dtype="uint8")

    out_store = str(tmp_path / "out.zarr")
    zarr_native_merge(
        stage,
        "staged",
        out_store,
        "labels",
        n_workers=1,
        label_counts=[1] * 300,
        show_progress=False,
        sequential=True,
    )
    out = zarr.open_array(out_store, path="labels", mode="r")
    assert out.dtype == np.uint8
    assert int(out[:].max()) == 1

    # In-place must also succeed without false OverflowError when post-merge fits uint8.
    zarr_native_merge(
        stage,
        "staged",
        stage,
        "staged",
        n_workers=1,
        label_counts=[1] * 300,
        show_progress=False,
        sequential=True,
    )
    assert int(z[:].max()) == 1
