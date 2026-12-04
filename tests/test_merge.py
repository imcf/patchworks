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
