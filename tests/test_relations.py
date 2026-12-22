import dask.array as da
import numpy as np
import pytest

from patchworks import label_relations


def test_label_relations_majority_overlap():
    # nucleus 1 sits fully inside cell 10; nucleus 2 straddles cells 20/21
    # with more voxels in 20 -> should match 20, not 21.
    a = np.zeros((4, 10), dtype=np.int32)
    a[0:2, 0:2] = 1
    a[0:2, 4:8] = 2
    b = np.zeros((4, 10), dtype=np.int32)
    b[0:3, 0:3] = 10
    b[0:2, 4:6] = 20  # 4 voxels overlap with label 2
    b[0:2, 6:8] = 21  # 4 voxels overlap with label 2 -> tie, but let's skew it
    b[0:2, 6:7] = 20  # tip the tie: label 20 now has 6 voxels vs 21's 2

    table = label_relations(
        da.from_array(a, chunks=(2, 5)), da.from_array(b, chunks=(2, 5))
    )

    assert table[1]["match"] == 10
    assert table[1]["overlap_voxels"] == 4
    assert table[1]["overlap_fraction"] == 1.0

    assert table[2]["match"] == 20
    assert table[2]["overlap_voxels"] == 6


def test_label_relations_no_overlap_omitted():
    a = np.zeros((2, 2), dtype=np.int32)
    a[0, 0] = 1
    b = np.zeros((2, 2), dtype=np.int32)  # all background, no overlap anywhere

    table = label_relations(
        da.from_array(a, chunks=(2, 2)), da.from_array(b, chunks=(2, 2))
    )
    assert table == {}


def test_label_relations_chunk_mismatch_raises():
    a = da.zeros((4, 4), chunks=(2, 4), dtype=np.int32)
    b = da.zeros((4, 4), chunks=(4, 4), dtype=np.int32)
    with pytest.raises(ValueError, match="chunk layout"):
        label_relations(a, b)


def test_label_relations_reports_progress(caplog, monkeypatch):
    """A multi-hour scan must say it is alive, not just print at the end.

    `ex.map` returns results in submission order, so one slow early chunk
    withheld every later result and the log stayed empty however many had
    actually finished -- a real run showed two lines after 1.5 hours,
    indistinguishable from a hang.
    """
    import dask.array as da
    import numpy as np

    from patchworks import _relations

    # Report on every chunk rather than once a minute, so the mechanism is
    # observable in a test instead of only in an hours-long job.
    monkeypatch.setattr(_relations, "_PROGRESS_INTERVAL_S", 0.0)

    rng = np.random.default_rng(0)
    a = da.from_array(
        rng.integers(0, 5, (8, 64, 64), dtype="uint32"), chunks=(4, 32, 32)
    )
    b = da.from_array(
        rng.integers(0, 5, (8, 64, 64), dtype="uint32"), chunks=(4, 32, 32)
    )

    with caplog.at_level("INFO"):
        _relations.label_relations(a, b)

    text = caplog.text
    assert "8 of 8 chunk(s) hold child labels" in text
    # Periodic lines while it runs, including a final 100%.
    assert "a -> parent: 1/8" in text  # one line per relation, named
    assert "8/8 (100%)" in text


def test_label_relations_is_independent_of_completion_order():
    """Switching to as_completed must not change a single row.

    Chunks now land in whatever order they finish rather than in submission
    order, so the merge downstream has to be order-insensitive.
    """
    import dask.array as da
    import numpy as np

    from patchworks import label_relations

    rng = np.random.default_rng(3)
    a_arr = rng.integers(0, 12, (12, 96, 96), dtype="uint32")
    b_arr = rng.integers(0, 12, (12, 96, 96), dtype="uint32")
    a = da.from_array(a_arr, chunks=(4, 32, 32))
    b = da.from_array(b_arr, chunks=(4, 32, 32))

    assert label_relations(a, b, n_workers=1) == label_relations(
        a, b, n_workers=8
    )


def test_overlap_fraction_counts_voxels_over_background():
    """Half a nucleus over background is 50% contained, not 100%.

    The denominator used to count only voxels that overlapped *some* b
    label, so any part of an a label over b's background vanished from it.
    """
    a = np.zeros((2, 8), dtype=np.int32)
    a[:, 0:4] = 1  # 8 voxels
    b = np.zeros((2, 8), dtype=np.int32)
    b[:, 0:2] = 5  # covers half of nucleus 1; the rest is background

    table = label_relations(
        da.from_array(a, chunks=(1, 2)), da.from_array(b, chunks=(1, 2))
    )
    assert table[1]["match"] == 5
    assert table[1]["overlap_voxels"] == 4
    assert table[1]["overlap_fraction"] == 0.5


def test_label_relations_breaks_ties_to_the_lowest_b():
    a = np.ones((1, 4), dtype=np.int32)
    b = np.array([[9, 9, 3, 3]], dtype=np.int32)
    table = label_relations(
        da.from_array(a, chunks=(1, 2)), da.from_array(b, chunks=(1, 2))
    )
    assert table[1]["match"] == 3


def test_many_children_read_the_parent_once_and_skip_unwritten_chunks(
    tmp_path, monkeypatch
):
    """Children of one parent are related in one pass: each parent chunk is
    read once, and only where some child wrote labels."""
    import zarr

    from patchworks import _relations

    shape, chunks = (4, 32, 32), (4, 16, 16)
    cells = np.zeros(shape, "int32")
    cells[:, :16, :] = 1
    cells[:, 16:, :] = 2
    nuc = np.zeros(shape, "int32")
    nuc[1:3, 2:6, 2:6] = 7  # in chunk (0, 0, 0) only
    cil = np.zeros(shape, "int32")
    cil[0, 20:22, 20:30] = 3  # spans chunks (0, 1, 1) and ... only (0,1,1)
    paths = {}
    for name, arr in (("cells", cells), ("nuc", nuc), ("cil", cil)):
        z = zarr.create_array(
            str(tmp_path / f"{name}.zarr"),
            shape=shape,
            chunks=chunks,
            dtype="int32",
        )
        z[:] = arr  # all-zero chunks are not written
        paths[name] = str(tmp_path / f"{name}.zarr")

    reads = []
    real = _relations._reader

    def counting(arr, grid):
        read = real(arr, grid)

        def wrapped(idx):
            reads.append((arr.store_path.store.root.name, idx))
            return read(idx)

        return wrapped

    monkeypatch.setattr(_relations, "_reader", counting)
    logged = []
    monkeypatch.setattr(
        _relations,
        "log_progress",
        lambda label, d, t, s: logged.append((label, d, t)),
    )
    out = _relations.label_relations_many(
        {"nuc": paths["nuc"], "cil": paths["cil"]},
        paths["cells"],
        parent_name="cells",
    )
    # One progress line per relation, over the chunks it needs.
    assert ("nuc -> cells", 1, 1) in logged
    assert ("cil -> cells", 1, 1) in logged
    assert out["nuc"] == {
        7: {"match": 1, "overlap_voxels": 32, "overlap_fraction": 1.0}
    }
    assert out["cil"][3]["match"] == 2
    parent_reads = [i for s, i in reads if s == "cells.zarr"]
    assert sorted(parent_reads) == [(0, 0, 0), (0, 1, 1)]  # once each
    assert ("nuc.zarr", (0, 1, 1)) not in reads  # never written: not read
    # Same answer as one pair at a time
    for name in ("nuc", "cil"):
        assert out[name] == _relations.label_relations(
            paths[name], paths["cells"], a_component="", b_component=""
        )


def test_chunk_pairs_handles_large_64bit_labels_without_overflow():
    """Large uint64/int64 label ids must not overflow int64 pair encoding."""
    from patchworks._relations import _chunk_pairs

    big_a = np.full((2, 2), 10**12, dtype="int64")
    big_b = np.full((2, 2), 10**12 + 3, dtype="int64")
    pairs, sizes = _chunk_pairs(big_a, big_b)
    assert pairs.tolist() == [[10**12, 10**12 + 3, 4]]
    assert sizes.tolist() == [[10**12, 4]]


def test_label_relations_sharded_vs_unsharded_reports_effective_grid(tmp_path):
    """Sharded vs unsharded arrays with identical inner chunks must mismatch clearly."""
    import zarr

    a = zarr.create_array(
        str(tmp_path / "a.zarr"),
        shape=(4, 16, 16),
        chunks=(4, 8, 8),
        shards=(4, 16, 16),
        dtype="int32",
    )
    a[:] = 1
    b = zarr.create_array(
        str(tmp_path / "b.zarr"),
        shape=(4, 16, 16),
        chunks=(4, 8, 8),
        dtype="int32",
    )
    b[:] = 2
    with pytest.raises(ValueError, match=r"\(4, 16, 16\).*\(4, 8, 8\)"):
        label_relations(
            str(tmp_path / "a.zarr"),
            str(tmp_path / "b.zarr"),
            a_component="",
            b_component="",
        )


def test_relate_group_matches_handles_sharded_and_unsharded_labels(
    tmp_path, monkeypatch
):
    """workflow/scripts/relate._group_matches must compare io_chunks (shards)."""
    import pathlib
    import sys

    import zarr

    sys.path.insert(
        0, str(pathlib.Path(__file__).resolve().parents[1] / "workflow/scripts")
    )
    import relate

    store = str(tmp_path / "image.zarr")
    root = zarr.open_group(store, mode="w")
    labels = root.require_group("labels")
    a = labels.require_group("nuclei").create_array(
        "0", shape=(4, 16, 16), chunks=(4, 8, 8), dtype="int32"
    )
    a[0:2, 0:8, 0:8] = 1
    b = labels.require_group("cells").create_array(
        "0",
        shape=(4, 16, 16),
        chunks=(4, 8, 8),
        shards=(4, 16, 16),
        dtype="int32",
    )
    b[:, :, :] = 10
    for name in ("nuclei", "cells"):
        labels[name].attrs["n_objects"] = 1

    res = relate._group_matches(store, ["nuclei"], "cells")
    assert res["nuclei"] == {
        1: {"match": 10, "overlap_voxels": 128, "overlap_fraction": 1.0}
    }
