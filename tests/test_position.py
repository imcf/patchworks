"""Shape measures, and where objects sit in their parent (apical, basal...)."""

import numpy as np
import pytest

from patchworks import provenance
from patchworks._review import Review
from patchworks._tables import compute_table, relate_tables
from patchworks.plugins.ome_zarr import to_ome_zarr, write_labels

pd = pytest.importorskip("pandas")

RULE = {"cilia_labels": {"parent": "cyto_labels", "apical": "nuclei_labels"}}


def polarity_scene(path):
    """Five tall cells (z 2..41, 24x24 in y/x), anisotropic voxels.

    Cells 1-4 have a nucleus at the bottom (basal), so apical is +z; each
    holds one cilium, placed: 1 at the top (apical, pointing up), 2 at the
    bottom (basal), 3 through the side wall (lateral, horizontal), 4 in the
    middle (central). Cell 5 has a cilium but no nucleus: no axis.
    """
    shape = (48, 32, 160)
    cells = np.zeros(shape, "int32")
    nuc = np.zeros(shape, "int32")
    cil = np.zeros(shape, "int32")
    for k in range(5):
        x0 = 4 + 32 * k
        cells[2:42, 4:28, x0 : x0 + 24] = k + 1
        if k < 4:
            nuc[4:14, 10:22, x0 + 6 : x0 + 18] = k + 1
    cx = [4 + 32 * k + 12 for k in range(5)]
    cil[36:46, 16, cx[0]] = 1  # up through the top
    cil[3:9, 16, cx[1]] = 2  # at the bottom
    cil[22, 16, cx[2] + 8 : cx[2] + 15] = 3  # out through the side
    cil[20:25, 16, cx[3]] = 4  # in the middle
    cil[36:46, 16, cx[4]] = 5  # top of the cell without a nucleus
    img = ((cells > 0) * 100).astype("uint16")
    store = to_ome_zarr(
        img, path, axes="zyx", n_levels=1, pixel_size=(0.5, 0.25, 0.25)
    )
    rec = provenance(tile_shape=[48, 32, 160], level=0)
    for name, lab in (
        ("cyto_labels", cells),
        ("nuclei_labels", nuc),
        ("cilia_labels", cil),
    ):
        write_labels(
            store,
            lab,
            name=name,
            overwrite=True,
            progress=False,
            provenance=rec,
        )
        compute_table(store, name)
    relate_tables(store, "nuclei_labels", "cyto_labels")
    relate_tables(store, "cilia_labels", "cyto_labels")
    return store


@pytest.fixture
def store(tmp_path):
    return polarity_scene(tmp_path / "p.zarr")


def test_shape_measures_in_micrometres(store):
    cilia = Review(store).effective("cilia_labels")
    # 10 voxels along z at 0.5 um: a rod of ~5 um (sqrt(n^2-1) * spacing)
    assert cilia.loc[1, "length_um"] == pytest.approx(0.5 * np.sqrt(99))
    assert cilia.loc[1, "axis_z"] == pytest.approx(1.0)
    assert cilia.loc[3, "axis_x"] == pytest.approx(1.0)  # horizontal
    assert cilia.loc[3, "length_um"] == pytest.approx(0.25 * np.sqrt(48))
    assert np.isinf(cilia.loc[1, "elongation"])  # a line: no second axis


def test_positions_from_the_nucleus(store):
    rv = Review(store, position=RULE)
    cilia = rv.effective("cilia_labels")
    assert cilia["position"].to_dict() == {
        1: "apical",
        2: "basal",
        3: "lateral",
        4: "central",
        5: "unknown",
    }
    assert cilia.loc[1, "angle_to_axis_deg"] == pytest.approx(0, abs=1e-6)
    assert cilia.loc[3, "angle_to_axis_deg"] == pytest.approx(90, abs=1e-6)
    assert cilia.loc[1, "position_axial"] > 0.5 > cilia.loc[4, "position_axial"]
    flagged = {f.label: f.reasons for f in rv.flags("cilia_labels")}
    assert flagged[5] == [
        "position unclear: its cyto has no nuclei to orient it"
    ]

    cells = rv.effective("cyto_labels")
    assert cells.loc[1, "n_cilia_labels_apical"] == 1
    assert cells.loc[3, "n_cilia_labels_lateral"] == 1
    assert cells["n_cilia_labels_basal"].sum() == 1


def test_fixed_direction_and_corrections(store):
    rv = Review(
        store,
        position={"cilia_labels": {"parent": "cyto_labels", "apical": "+z"}},
    )
    assert rv.effective("cilia_labels").loc[5, "position"] == "apical"
    rv.decide("cilia_labels", 4, "position", position="basal")
    cilia = Review(store, position=RULE).effective("cilia_labels")
    assert cilia.loc[4, "position"] == "basal" and cilia.loc[4, "qc"] == "fixed"
    with pytest.raises(ValueError):
        rv.decide("cilia_labels", 4, "position", position="upside")
    # A reference that is no label image: positions unknown, not a crash
    # (run_multi refuses such a rule up front)
    lumen = Review(
        store,
        position={"cilia_labels": {"parent": "cyto_labels", "apical": "lumen"}},
    ).effective("cilia_labels")
    assert set(lumen.loc[[1, 2, 3], "position"]) == {"unknown"}
    assert lumen.loc[4, "position"] == "basal"  # the decision stands


def test_merged_cells_keep_exact_spread(store):
    """Joining two objects combines their spread exactly (as if measured
    together), so the shape and position of the result stay right."""
    rv = Review(store)
    before = rv.effective("cyto_labels")
    rv.decide("cyto_labels", 2, "merge", into=1)
    merged = rv.effective("cyto_labels").loc[1]
    width = before.loc[1, "bbox_max_x"] - before.loc[1, "bbox_min_x"] + 1
    gap = 32  # cell 2 starts 32 voxels further along x
    xs = np.r_[np.arange(width), np.arange(width) + gap].astype(float)
    assert merged["cov_xx"] == pytest.approx(xs.var())
    assert merged["cov_zz"] == pytest.approx(before.loc[1, "cov_zz"])


def test_a_merge_applies_and_leaves_the_table_alone(store):
    """Under pandas 3, a Series made from the table's RangeIndex shared its
    cached values: the merge was written into the index itself, compared
    with itself, and never applied."""
    rv = Review(store)
    index = rv.tables["cyto_labels"].index.to_numpy().copy()
    rv.decide("cyto_labels", 2, "merge", into=1)
    merged = rv.effective("cyto_labels")
    assert 2 not in merged.index
    assert merged.loc[1, "area_voxels"] == 2 * 24 * 24 * 40
    np.testing.assert_array_equal(
        rv.tables["cyto_labels"].index.to_numpy(), index
    )


def test_relation_workbook_has_positions(store, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    rv = Review(store, position=RULE)
    book = rv.relation_workbook(
        "cilia_labels", "cyto_labels", tmp_path / "r.xlsx"
    )
    wb = openpyxl.load_workbook(book)
    header = next(wb["cilia_labels"].iter_rows(values_only=True))
    assert "position" in header
    cells = list(wb["cyto_labels"].iter_rows(values_only=True))
    assert "cilia_labels_apical" in cells[0]


def test_nearest_parent_within_a_distance(store):
    """A cilium beside its cell, not on it, gets the nearest cell -- with
    the gap in micrometres, anisotropy included."""
    import zarr

    from patchworks._tables import compute_table, relate_tables

    group = f"{store}/labels/cilia_labels"
    arr = zarr.open_group(group, mode="r+")["0"]
    lab = arr[...]
    lab[20, 16, 3 * 32 + 1] = 6  # 3 voxels (0.75 um) left of cell 4 (x 100)
    arr[...] = lab
    compute_table(store, "cilia_labels")
    relate_tables(store, "cilia_labels", "cyto_labels", max_distance_um=1.0)
    rv = Review(store)
    cilia = rv.effective("cilia_labels")
    assert cilia.loc[6, "cyto_labels_id"] == 4
    assert cilia.loc[6, "cyto_labels_distance_um"] == pytest.approx(0.75)
    assert cilia.loc[1, "cyto_labels_distance_um"] == 0
    reasons = {f.label: f.reasons for f in rv.flags("cilia_labels")}
    assert reasons[6] == ["outside cyto #4, 0.75 µm away"]

    relate_tables(store, "cilia_labels", "cyto_labels", max_distance_um=0.5)
    cilia = Review(store).effective("cilia_labels")
    assert cilia.loc[6, "cyto_labels_id"] == 0  # too far now
    assert np.isnan(cilia.loc[6, "cyto_labels_distance_um"])


def test_tables_from_before_moments_classify_as_unknown(store, caplog):
    """A table written before the spread columns existed must not break the
    review: positions are unknown, with a message saying what to do."""
    import zarr

    for name in ("cilia_labels", "cyto_labels"):
        table = zarr.open_group(f"{store}/labels/{name}/table", mode="r+")
        for key in [k for k in table.array_keys() if k.startswith("cov_")]:
            del table[key]
        meta = dict(table.attrs["patchworks_table"])
        meta["columns"] = [
            c for c in meta["columns"] if not c.startswith("cov_")
        ]
        table.attrs["patchworks_table"] = meta
    cilia = Review(store, position=RULE).effective("cilia_labels")
    assert set(cilia["position"]) == {"unknown"}
    assert "length_um" not in cilia
    assert "recompute" in caplog.text


def test_pair_workbook_loads_the_apical_reference(store, tmp_path):
    """relate writes each pair's workbook from just its two tables; the
    position rule's nuclei must come along, or the job died after hours."""
    from patchworks._review import write_rules

    write_rules(store, {"position": RULE})
    rv = Review(store, names=["cilia_labels", "cyto_labels"])
    assert "nuclei_labels" in rv.tables
    path = rv.relation_workbook(
        "cilia_labels", "cyto_labels", tmp_path / "c.xlsx"
    )
    sheet = pd.read_excel(path, sheet_name="cilia_labels", index_col=0)
    assert sheet.loc[1, "position"] == "apical"


def test_unrelated_apical_reference_leaves_positions_unknown(tmp_path, caplog):
    """The nuclei not yet related to the cells (another relate job still
    running): positions unknown and a warning, not a crash."""
    store = polarity_scene(tmp_path / "q.zarr")
    from patchworks._tables import _label_group, table_meta, write_table
    from patchworks._tables import read_columns

    group = _label_group(store, "nuclei_labels")
    cols = {
        k: v
        for k, v in read_columns(group, check=False).items()
        if not k.startswith("cyto_labels_")
    }
    meta = table_meta(group)
    write_table(
        group,
        cols,
        attrs={
            k: v
            for k, v in meta.items()
            if k not in ("labels", "columns", "version")
        },
    )
    rv = Review(store, position=RULE)
    with caplog.at_level("WARNING"):
        cilia = rv.effective("cilia_labels")
    assert set(cilia.loc[[1, 2, 3, 4], "position"]) == {"unknown"}
    assert "positions left unknown" in caplog.text


def test_a_relation_records_the_parent_labels_it_was_made_from(
    tmp_path, caplog
):
    """Without its workbook, a relation already in the tables is reused
    only if it was computed from the parent labels there now."""
    from patchworks._tables import RELATION_KEY, relation_current
    from patchworks._review import write_rules

    store = polarity_scene(tmp_path / "r.zarr")
    assert relation_current(store, "cilia_labels", "cyto_labels")
    assert not relation_current(store, "cilia_labels", "cyto_labels", 1.0)
    assert not relation_current(store, "cyto_labels", "nuclei_labels")

    # The parent re-segmented: a new provenance record, so a new fingerprint
    import zarr

    grp = zarr.open_group(f"{store}/labels/cyto_labels", mode="r+")
    attrs = dict(grp.attrs)
    attrs["n_objects"] = 99
    grp.attrs.update(attrs)
    assert not relation_current(store, "cilia_labels", "cyto_labels")

    # A column from before this was recorded: unknown, not current
    store2 = polarity_scene(tmp_path / "s.zarr")
    col = zarr.open_array(
        f"{store2}/labels/cilia_labels/table/cyto_labels_id", mode="r+"
    )
    del col.attrs[RELATION_KEY]
    assert not relation_current(store2, "cilia_labels", "cyto_labels")

    # A pair's Review does not warn about a rule for a child it left out
    write_rules(store2, {"position": RULE})
    with caplog.at_level("WARNING"):
        Review(store2, names=["nuclei_labels", "cyto_labels"])
    assert "position rule" not in caplog.text


def test_2d_parent_uses_uniform_rectangle_halfwidth_for_lateral_depth(tmp_path):
    """A 2-D rectangular cell uses 3*var (not 3-D's 2*var) so lateral edges sit at radial ~1.0."""
    # Cell 1 spans y=0..40 (height 40, apical=+y), x=0..40 (width 40).
    # Child near lateral edge (x=36..40, rel_x=+18 -> radial ~0.9), y=18..22 (axial ~0).
    shape = (40, 40)
    cells = np.ones(shape, "int32")
    cil = np.zeros(shape, "int32")
    cil[18:22, 36:40] = 1
    store = to_ome_zarr(
        np.ones(shape, "uint16"), tmp_path / "c2d.zarr", axes="yx", n_levels=1
    )
    for name, lab in (("cells", cells), ("cil", cil)):
        write_labels(store, lab, name=name, progress=False)
        compute_table(store, name)
    relate_tables(store, "cil", "cells")
    rv = Review(store, position={"cil": {"parent": "cells", "apical": "+y"}})
    df = rv.effective("cil")
    # Child base nearest centre (20, 20) is at x=36 (rel_x=16, normalized=16/20=0.8).
    # With 2-D factor 3: across = 20, radial = 0.8 -> 1 - radial = 0.2 (lateral).
    # Note bug (factor 2): across = sqrt(2/3)*20 = 16.3, radial = 0.98.
    assert df.loc[1, "position"] == "lateral"
    assert df.loc[1, "position_radial"] == pytest.approx(16 / 20, abs=0.05)
