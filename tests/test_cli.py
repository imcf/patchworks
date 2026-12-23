"""Tests for the patchworks command line."""

import json

import numpy as np
import pytest
import zarr

from patchworks.cli import main
from patchworks.plugins.ome_zarr import read_pixel_size, to_ome_zarr


@pytest.fixture
def blobs():
    img = np.zeros((2, 64, 64), "uint16")
    img[:, 10:20, 10:20] = 1000
    img[:, 30:50, 28:40] = 900  # crosses the 32-px tile seams
    return img


def test_segment_info_seams(tmp_path, blobs, capsys):
    store = to_ome_zarr(blobs, tmp_path / "a.zarr", axes="zyx", n_levels=2)
    args = ["segment", store, "--method", "threshold"]
    args += ["--tile-shape", "2,32,32", "--overlap", "4", "--stitch", "iou"]
    assert main(args) == 0
    labels = zarr.open_group(f"{store}/labels/labels", mode="r")["0"][:]
    assert len(np.unique(labels)) - 1 == 2  # the seam-crossing blob is one

    capsys.readouterr()
    assert main(["info", store]) == 0
    out = capsys.readouterr().out
    assert "labels/labels" in out and "level 1" in out
    assert "ZstdCodec" in out
    # How the labels were made: when, and with what
    made = next(line for line in out.splitlines() if "made " in line)
    assert "by patchworks" in made and "level 0" in made

    seams = ["seams", f"{store}/labels/labels", "--tile-shape", "2,32,32"]
    assert main(seams) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {"axes", "worst_seams"}


def test_convert_with_pixel_size_and_codec(tmp_path, blobs):
    src = to_ome_zarr(blobs, tmp_path / "src.zarr", axes="zyx", n_levels=1)
    out = str(tmp_path / "c.zarr")
    args = ["convert", src, out, "--axes", "zyx", "--levels", "2"]
    args += ["--pixel-size", "0.5,0.2,0.2", "--compression", "blosc"]
    assert main(args) == 0
    assert read_pixel_size(out) == {"z": 0.5, "y": 0.2, "x": 0.2}
    codec = zarr.open_group(out, mode="r")["0"].compressors[0]
    assert type(codec).__name__ == "BloscCodec"


def test_segment_rejects_incomplete_methods(tmp_path, blobs):
    store = to_ome_zarr(blobs, tmp_path / "a.zarr", axes="zyx", n_levels=1)
    with pytest.raises(SystemExit, match="--fn"):
        main(["segment", store, "--method", "custom"])
    with pytest.raises(SystemExit):
        main(["segment", store, "--channel", "red"])


def test_segment_overlap_auto(tmp_path, blobs, capsys):
    store = to_ome_zarr(blobs, tmp_path / "a.zarr", axes="zyx", n_levels=1)
    args = ["segment", store, "--tile-shape", "2,32,32", "--overlap", "auto"]
    assert main(args) == 0
    found = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert found["overlap"] is not None
    with pytest.raises(SystemExit, match="tile-shape"):
        main(["segment", store, "--overlap", "auto"])


def test_cli_tables_and_review(tmp_path, capsys):
    pytest.importorskip("pandas")
    from test_tables import make_scene

    store = make_scene(tmp_path / "c.zarr")
    assert (
        main(
            [
                "tables",
                store,
                "--relate",
                "nuclei_labels:cyto_labels",
                "cilia_labels:cyto_labels",
            ]
        )
        == 0
    )
    capsys.readouterr()
    args = [
        "review",
        store,
        "--summary",
        "--expect",
        "cyto_labels:nuclei_labels=1",
    ]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["cyto_labels"]["flagged"] == 2  # cells 1 and 4
    out = tmp_path / "x"
    assert main(["review", store, "--export", str(out), "--format", "csv"]) == 0
    assert (out / "cyto_labels.csv").exists()
    books = tmp_path / "books"
    assert main(["review", store, "--workbooks", str(books)]) == 0
    assert sorted(p.name for p in books.iterdir()) == [
        "cilia_labels_to_cyto_labels.xlsx",
        "nuclei_labels_to_cyto_labels.xlsx",
    ]
    with pytest.raises(SystemExit):
        main(["review", store, "--expect", "cyto_labels=1"])


def test_cli_position_and_distance(tmp_path, capsys):
    pytest.importorskip("pandas")
    from test_position import polarity_scene

    store = polarity_scene(tmp_path / "p.zarr")
    args = ["tables", store, "--names", "cilia_labels"]
    args += ["--relate", "cilia_labels:cyto_labels", "--max-distance", "1"]
    assert main(args) == 0
    capsys.readouterr()
    out = tmp_path / "t"
    args = ["review", store, "--export", str(out)]
    args += ["--position", "cilia_labels:cyto_labels=nuclei_labels"]
    assert main(args) == 0
    import pandas as pd

    cilia = pd.read_csv(out / "cilia_labels.csv", index_col="label")
    assert cilia["position"].tolist() == [
        "apical",
        "basal",
        "lateral",
        "central",
        "unknown",
    ]
    assert "cyto_labels_distance_um" in cilia
    with pytest.raises(SystemExit):
        main(["review", store, "--position", "cilia_labels=+z"])


def test_cli_expect_validation_and_cellpose_intensity_range_level(
    tmp_path, blobs, monkeypatch
):
    """_expect rejects malformed ranges and image normalize forwards level even without channel."""
    import argparse
    import types

    from patchworks import _intensity, cli

    assert cli._expect("cells:nuclei=1") == ("cells", "nuclei", (1, 1))
    assert cli._expect("cells:nuclei=0-3") == ("cells", "nuclei", (0, 3))
    for bad in ("cells:nuclei=1-", "cells:nuclei=5-2", "cells:nuclei=-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._expect(bad)

    store = to_ome_zarr(blobs, tmp_path / "nochan.zarr", axes="zyx", n_levels=2)
    seen_calls = []

    def fake_range(s, ch, **kw):
        seen_calls.append((s, ch, kw))
        return [(0.0, 100.0)]

    monkeypatch.setattr(_intensity, "intensity_range", fake_range)
    from patchworks.plugins import cellpose as cp

    monkeypatch.setattr(cp, "cellpose_fn", lambda *a, **kw: lambda t: t)
    args = types.SimpleNamespace(
        image=store,
        method="cellpose",
        channel=None,
        level=1,
        normalize="image",
        model="cpsam",
        gpu=False,
        diameter=None,
        do_3d=True,
        stitch_threshold=None,
    )
    cli._build_fn(args, None)
    assert seen_calls == [(store, None, {"level": 1})]


def test_cellpose_refuses_every_channel_at_once(tmp_path):
    """--channel none on a multi-channel image handed Cellpose the channels
    as a spatial axis, scaled by one range pooled over all of them."""
    store = to_ome_zarr(
        np.zeros((2, 4, 16, 16), "uint16"),
        tmp_path / "c.zarr",
        axes="czyx",
        n_levels=1,
    )
    args = ["segment", store, "--method", "cellpose", "--channel", "none"]
    with pytest.raises(SystemExit, match="--channel 0"):
        main([*args, "--tile-shape", "2,4,16,16"])
