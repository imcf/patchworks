"""Several images on one page (`patchworks compare`)."""

import csv

import numpy as np
import pytest

pytest.importorskip("pandas")

from patchworks._compare import dots, find_runs  # noqa: E402
from patchworks.cli import main  # noqa: E402


def _run(work, n, name="cells"):
    from patchworks._tables import compute_table
    from patchworks.plugins.ome_zarr import to_ome_zarr, write_labels

    labels = np.zeros((2, 32, 64), "int32")
    for k in range(n):
        labels[:, 4:12, 2 + 10 * k : 8 + 10 * k] = k + 1
    store = to_ome_zarr(
        labels.astype("uint16"),
        work / "image.zarr",
        axes="zyx",
        pixel_size={"z": 1.0, "y": 0.5, "x": 0.5},
        n_levels=1,
        progress=False,
    )
    write_labels(store, labels, name=name, progress=False)
    compute_table(store, name)
    return store


def test_images_by_condition(tmp_path, capsys, monkeypatch):
    from patchworks import Review

    a = _run(tmp_path / "ctrl" / "a", 2)
    _run(tmp_path / "ctrl" / "b & c", 4)
    for t in range(2):
        _run(tmp_path / "drug" / "movie" / f"t{t:04d}", 3 + t)
    (tmp_path / "drug" / "bad" / "image.zarr").mkdir(parents=True)
    Review(a).decide("cells", 1, "wrong")
    monkeypatch.chdir(tmp_path)
    assert main(["compare", "day 3=ctrl", "drug", "--out", "cmp"]) == 0
    with open(tmp_path / "cmp" / "compare.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [
        (r["image"], r["group"], r["timepoint"], r["objects"]) for r in rows
    ] == [
        ("a", "day 3", "", "1"),  # the review's decisions are applied
        ("b & c", "day 3", "", "4"),
        ("movie", "", "0", "3"),
        ("movie", "", "1", "4"),
    ]
    assert float(rows[0]["median_volume_um3"]) == 2 * 8 * 6 * 0.25
    page = (tmp_path / "cmp" / "compare.html").read_text(encoding="utf-8")
    # A series is one image, at the mean of its timepoints; the unreadable
    # one is named rather than silently missing.
    assert "3 images" in page and "movie: 3.5" in page
    assert "b &amp; c: 4" in page and "Left out" in page and "bad:" in page
    with pytest.raises(FileNotFoundError):
        find_runs([tmp_path / "nothing"])


def test_a_chart_of_equal_values():
    svg = dots([("a <b>", [("x", 0.0), ("y", 0.0)])])
    assert svg.count('class="dot"') == 2
    assert "nan" not in svg and "<b>" not in svg
