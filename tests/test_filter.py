"""Object sizes and filtering a label image by volume, after a run."""

import numpy as np

from patchworks._filter import filter_labels, size_report
from patchworks._tables import compute_table, read_columns, relate_tables
from patchworks.plugins.ome_zarr import to_ome_zarr, write_labels


def _scene(path):
    """Two cells; one cilium each (27 voxels) and 30 one-voxel specks."""
    shape = (12, 64, 64)
    cells = np.zeros(shape, "int32")
    cells[:, :, :32] = 1
    cells[:, :, 32:] = 2
    cil = np.zeros(shape, "int32")
    cil[4:7, 10:13, 10:13] = 1
    cil[4:7, 40:43, 40:43] = 2
    rng = np.random.default_rng(0)
    for k, (z, y, x) in enumerate(rng.integers(0, 60, (30, 3)), start=3):
        cil[z % 12, y, x] = k
    store = to_ome_zarr(
        (cells * 10).astype("uint16"),
        path,
        axes="zyx",
        n_levels=1,
        pixel_size={"z": 0.5, "y": 0.5, "x": 0.5},
        progress=False,
    )
    for name, lab in (("cyto_labels", cells), ("cilia_labels", cil)):
        write_labels(
            store,
            lab,
            name=name,
            progress=False,
            n_objects=int(np.count_nonzero(np.unique(lab))),
        )
        compute_table(store, name)
    relate_tables(store, "cilia_labels", "cyto_labels")
    return store, cil


def test_sizes_suggest_the_cut_between_specks_and_objects(tmp_path):
    store, _ = _scene(tmp_path / "s.zarr")
    report = size_report(store, "cilia_labels")
    assert report["unit"] == "µm³" and report["n"] == 32
    assert 0.125 < report["suggested"] <= 27 * 0.125
    at = {r["min_volume"]: r for r in report["cuts"]}
    row = at[report["suggested"]]
    assert row["kept"] == 2
    assert row["per cyto_labels"] == 1.0  # one cilium per cell
    assert row["cyto_labels with one or more"] == 1.0


def test_filter_writes_a_new_label_image_without_the_specks(tmp_path):
    import zarr

    store, cil = _scene(tmp_path / "s.zarr")
    out, kept, dropped = filter_labels(store, "cilia_labels", min_volume=0.5)
    assert (out, kept, dropped) == ("cilia_labels_filtered", 2, 30)
    new = np.asarray(zarr.open_group(f"{store}/labels/{out}")["0"])
    assert sorted(np.unique(new)) == [0, 1, 2]
    assert (new > 0).sum() == 2 * 27
    table = read_columns(f"{store}/labels/{out}")
    assert table["label"].tolist() == [1, 2]
    assert table["cyto_labels_id"].tolist() == [1, 2]
    # The original is untouched.
    old = np.asarray(zarr.open_group(f"{store}/labels/cilia_labels")["0"])
    assert np.array_equal(old, cil)


def test_one_hump_is_said_and_length_separates_rods_from_specks(tmp_path):
    """Volumes in one hump give no cut ("one hump, no gap"); a cilium's
    length along its main axis does: a rod, not a speck."""
    import zarr

    from patchworks._filter import format_size_report, two_humps

    rng = np.random.default_rng(0)
    one = 10 ** rng.normal(-1, 0.6, 50_000)
    assert not two_humps(one, 0.07)
    both = np.r_[
        10 ** rng.normal(-2, 0.2, 9000), 10 ** rng.normal(0, 0.2, 1000)
    ]
    assert two_humps(both, 0.1)

    store, _ = _scene(tmp_path / "s.zarr")
    # Two rods 10 voxels (5 µm) long, in a store of one-voxel specks.
    group = zarr.open_group(f"{store}/labels/cilia_labels")
    lab = np.asarray(group["0"])
    lab[lab <= 2] = 0
    lab[5, 20, 2:12] = 1
    lab[5, 50, 40:50] = 2
    group["0"][...] = lab
    from patchworks._tables import compute_table, relate_tables

    compute_table(store, "cilia_labels")
    relate_tables(store, "cilia_labels", "cyto_labels")
    report = size_report(store, "cilia_labels")
    at = {r["min_length"]: r for r in report["by_length"]}
    assert at[1.0]["kept"] == 2 and at[1.0]["per cyto_labels"] == 1.0
    assert "min_length (µm) keeps" in format_size_report("c", report)
    out, kept, dropped = filter_labels(
        store, "cilia_labels", min_length=1.0, out="cilia_rods"
    )
    assert (kept, dropped) == (2, 30)


def test_filter_refuses_to_overwrite_its_own_source(tmp_path):
    import pytest
    import zarr

    store, cil = _scene(tmp_path / "s.zarr")
    before = read_columns(f"{store}/labels/cilia_labels")
    with pytest.raises(ValueError, match="another name"):
        filter_labels(store, "cilia_labels", min_volume=0.5, out="cilia_labels")
    # Refused before anything was written: data and table are as they were.
    old = np.asarray(zarr.open_group(f"{store}/labels/cilia_labels")["0"])
    assert np.array_equal(old, cil)
    after = read_columns(f"{store}/labels/cilia_labels")
    assert after.keys() == before.keys()
    for key in before:
        assert np.array_equal(after[key], before[key])


def test_cli_filter_same_out_exits_nonzero_and_keeps_the_source(
    tmp_path, capsys
):
    import zarr

    from patchworks.cli import main

    store, cil = _scene(tmp_path / "s.zarr")
    code = main(
        [
            "filter",
            str(store),
            "cilia_labels",
            "--min-volume",
            "0.5",
            "--out",
            "cilia_labels",
        ]
    )
    assert code != 0
    assert "Give another --out" in capsys.readouterr().out
    old = np.asarray(zarr.open_group(f"{store}/labels/cilia_labels")["0"])
    assert np.array_equal(old, cil)


def test_cli_filter_by_volume_and_by_length(tmp_path, capsys):
    """`patchworks filter` reaches `filter_labels` with each cut: the parser
    once lacked `--min-length`, so every call raised an AttributeError."""
    from patchworks.cli import main

    store, _ = _scene(tmp_path / "s.zarr")
    argv = ["filter", str(store), "cilia_labels"]
    assert main([*argv, "--min-volume", "0.5", "--out", "by_volume"]) == 0
    assert "2 objects kept, 30 dropped" in capsys.readouterr().out
    assert main([*argv, "--min-length", "1", "--out", "by_length"]) == 0
    # The 3x3x3 cilia are 1.5 µm across; the one-voxel specks are not.
    assert "objects kept" in capsys.readouterr().out
    assert read_columns(f"{store}/labels/by_length")["label"].size < 32


def test_size_report_empty_constant_uncalibrated_and_stale_filter(tmp_path):
    """Empty/constant tables, voxel length units, and stale table detection behave cleanly."""
    import pytest
    import zarr

    from patchworks._filter import format_size_report, two_humps
    from patchworks._tables import StaleTableError

    # 1. Empty label store (0 objects)
    empty = to_ome_zarr(
        np.zeros((4, 8, 8), "uint16"),
        tmp_path / "empty.zarr",
        axes="zyx",
        n_levels=1,
        progress=False,
    )
    write_labels(empty, np.zeros((4, 8, 8), "int32"), name="c", progress=False)
    compute_table(empty, "c")
    rep_empty = size_report(empty, "c")
    assert rep_empty["n"] == 0 and rep_empty["quantiles"] == {}
    assert "0 objects" in format_size_report("c", rep_empty)
    assert not two_humps(np.empty(0), 1.0)

    # 2. Constant-volume uncalibrated objects -> "voxels" unit, no ZeroDivision/flat-bin crash
    uncal = to_ome_zarr(
        np.zeros((4, 16, 16), "uint16"),
        tmp_path / "uncal.zarr",
        axes="zyx",
        n_levels=1,
        progress=False,
    )
    lab = np.zeros((4, 16, 16), "int32")
    lab[1:3, 2:4, 2:6] = 1
    lab[1:3, 8:10, 8:12] = 2
    write_labels(uncal, lab, name="c", progress=False)
    compute_table(uncal, "c")
    rep_const = size_report(uncal, "c")
    assert rep_const["unit"] == "voxels"
    assert rep_const["length_unit"] == "voxels"
    assert not rep_const["two_humps"]
    txt = format_size_report("c", rep_const)
    assert "main axis (voxels):" in txt and "min_length (voxels)" in txt

    # 3. Modifying labels invalidates the table -> filter_labels refuses with StaleTableError
    store, _ = _scene(tmp_path / "stale.zarr")
    grp = zarr.open_group(f"{store}/labels/cilia_labels", mode="r+")
    grp.attrs["n_objects"] = 999
    with pytest.raises(StaleTableError, match="out of date"):
        filter_labels(store, "cilia_labels", min_volume=0.5)
