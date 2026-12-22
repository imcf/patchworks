"""Scores against corrected crops, and the crops themselves."""

import json

import numpy as np
import pytest

from patchworks import object_f1, score_labels
from patchworks._truth import add_scores
from patchworks.cli import main


def _scene():
    truth = np.zeros((60, 100), "int32")
    found = np.zeros_like(truth)
    truth[2:12, 2:12] = 1  # as it should be
    found[2:12, 2:12] = 7
    truth[2:12, 20:40] = 2  # cut in two
    found[2:12, 20:30] = 8
    found[2:12, 30:40] = 9
    truth[20:30, 2:12] = 3  # two in one
    truth[20:30, 12:22] = 4
    found[20:30, 2:22] = 10
    truth[20:30, 40:50] = 5  # not there
    truth[40:50, 2:22] = 6  # found, far too small
    found[40:50, 2:11] = 11
    found[40:50, 60:70] = 12  # nothing there
    return truth, found


def test_each_mistake_is_named():
    truth, found = _scene()
    r = score_labels(truth, found)
    assert r["objects"] == 6 and r["found"] == 6
    assert (r["matched"], r["split"], r["merged"]) == (1, 1, 2)
    # 45% covered: nothing covers half of it
    assert (r["missed"], r["outline"], r["invented"]) == (2, 0, 1)
    found[40:50, 2:15] = 11
    found[36:54, 11:13] = 11
    found[52:59, 2:20] = 11
    r = score_labels(truth, found)
    assert (r["missed"], r["outline"]) == (1, 1)
    # Every true object is counted once
    assert r["objects"] == sum(
        r[k] for k in ("matched", "split", "merged", "missed", "outline")
    )
    assert r["f1"] == pytest.approx(object_f1(truth, found))


def test_perfect_and_empty():
    truth, _ = _scene()
    r = score_labels(truth, truth * 3)
    assert r["f1"] == r["precision"] == r["recall"] == r["mean_iou"] == 1
    empty = np.zeros_like(truth)
    assert score_labels(empty, empty)["f1"] == 1
    r = score_labels(truth, empty)
    assert r["missed"] == 6 and r["f1"] == 0 and r["mean_iou"] is None
    assert score_labels(empty, truth)["invented"] == 6
    with pytest.raises(ValueError, match="truth is"):
        score_labels(truth, truth[1:])
    with pytest.raises(ValueError, match="at least 0.5"):
        score_labels(truth, truth, iou=0.2)


def test_crops_scored_together_are_not_averaged():
    truth, found = _scene()
    empty = np.zeros((4, 4), int)
    total = add_scores([score_labels(truth, found), score_labels(empty, empty)])
    assert total == score_labels(truth, found)


@pytest.fixture
def store(tmp_path):
    pytest.importorskip("pandas")
    from patchworks import provenance
    from patchworks._tables import compute_table
    from patchworks.plugins.ome_zarr import to_ome_zarr, write_labels

    labels = np.zeros((4, 128, 128), "int32")
    k = 0
    for y in range(4, 120, 20):
        for x in range(4, 120, 20):
            k += 1
            labels[1:3, y : y + 10, x : x + 10] = k
    image = np.stack([labels, labels * 2, labels * 3]).astype("uint16")
    path = to_ome_zarr(
        image, tmp_path / "image.zarr", axes="czyx", n_levels=1, progress=False
    )
    write_labels(
        path,
        labels,
        name="cells",
        progress=False,
        provenance=provenance(channel=1, nuclei_channel=2),
    )
    compute_table(path, "cells")
    return path


def test_crops_hold_the_corrected_labels_and_score_them(
    store, tmp_path, capsys
):
    tifffile = pytest.importorskip("tifffile")
    from patchworks._review import Review

    review = Review(store)
    review.decide("cells", 1, "wrong")
    review.decide("cells", 2, "merge", into=3)
    out = tmp_path / "crops"
    args = ["crops", store, "cells", "--out", str(out), "-n", "4", "--size"]
    assert main([*args, "48"]) == 0
    assert "cellpose --train" in capsys.readouterr().out
    record = json.loads((out / "crops.json").read_text())
    boxes = [
        tuple(map(tuple, (c["start"], c["stop"]))) for c in record["crops"]
    ]
    assert 2 <= len(set(boxes)) == len(boxes) <= 4
    # Around a corrected object first: it is where the segmentation errs
    (z, y, x), _ = boxes[0]
    assert y == 0 and x in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

    image = tifffile.imread(out / "crop_000.tif")
    masks = tifffile.imread(out / "crop_000_masks.tif")
    assert image.shape == (2, 48, 48) and masks.shape == (48, 48)
    np.testing.assert_array_equal(image[1], image[0] // 2 * 3)  # its channels
    assert masks.dtype == np.uint16
    # Object 1 was rejected: its voxels are still in the image, not the masks
    assert (image[0] > 0).sum() > (masks > 0).sum()

    # Scored as it is, the labels differ from the review only there
    assert main(["score", str(out), "--json"]) == 0
    before = json.loads(capsys.readouterr().out)["all"]
    assert before["invented"] >= 1 and before["missed"] == 0
    # A true object drawn by hand where nothing was found
    path = out / "crop_000_masks.tif"
    masks[masks == 0] = 0
    free = np.argwhere(masks == 0)[-1]
    masks[free[0] - 2 : free[0] + 1, free[1] - 2 : free[1] + 1] = 999
    tifffile.imwrite(path, masks)
    assert main(["score", str(out)]) == 0
    text = capsys.readouterr().out
    assert "crop_000" in text and "missed" in text.splitlines()[0]
    assert main(["score", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["all"]["objects"] == (
        before["objects"] + 1
    )
    # Corrections are never written over, nor a resized crop taken
    with pytest.raises(FileExistsError):
        main([*args, "48"])
    tifffile.imwrite(path, masks[:-1])
    with pytest.raises(ValueError, match="must not change"):
        main(["score", str(out)])


def test_crops_in_3d(store, tmp_path):
    pytest.importorskip("tifffile")
    from patchworks import score_crops, write_crops

    out = tmp_path / "c3"
    write_crops(store, "cells", out, n=2, size=40, depth=3)
    assert dict(score_crops(out))["all"]["f1"] == 1
