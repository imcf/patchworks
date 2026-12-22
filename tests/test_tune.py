"""Settings compared on one tile (`workflow/scripts/tune.py`)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parent.parent / "workflow" / "scripts"
pytest.importorskip("skimage")
pytest.importorskip("PIL")


@pytest.fixture
def tune(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import tune

    return tune


def test_where_a_setting_is(tune):
    cellpose = {"method": "cellpose"}
    assert tune.setting_path(cellpose, "diameter") == ["cellpose", "diameter"]
    assert tune.setting_path(cellpose, "overlap") == ["overlap"]
    custom = {"method": "custom"}
    assert tune.setting_path(custom, "custom.kwargs.a") == [
        "custom",
        "kwargs",
        "a",
    ]
    for late in ("min_volume", "work_dir", "notify_email"):
        with pytest.raises(ValueError, match="does not change how a tile"):
            tune.setting_path(custom, late)
    with pytest.raises(ValueError, match="name=value"):
        tune.parse_set("threshold")


def test_every_combination_and_the_config_untouched(tune):
    cfg = {"method": "custom", "custom": {"kwargs": {"a": 0}}}
    out = tune.combinations(cfg, [("a", [1, 2]), ("dilate", [0, 3])])
    assert [s for s, _ in out] == [
        {"a": 1, "dilate": 0},
        {"a": 1, "dilate": 3},
        {"a": 2, "dilate": 0},
        {"a": 2, "dilate": 3},
    ]
    assert out[3][1] == {
        "method": "custom",
        "custom": {"kwargs": {"a": 2}},
        "dilate": 3,
    }
    assert cfg == {"method": "custom", "custom": {"kwargs": {"a": 0}}}
    with pytest.raises(ValueError, match="at most"):
        tune.combinations(cfg, [("a", list(range(100)))])


def test_scored_best_first_on_a_page(tune, tmp_path, monkeypatch, capsys):
    tifffile = pytest.importorskip("tifffile")
    from patchworks.plugins.ome_zarr import to_ome_zarr

    work = tmp_path / "w"
    image = np.random.default_rng(0).normal(100, 3, (8, 128, 128))
    truth = np.zeros((8, 128, 128), "uint16")
    for i, (y, x) in enumerate([(20, 20), (20, 80), (80, 20), (90, 90)], 1):
        truth[2:6, y : y + 12, x : x + 12] = i
    image[truth > 0] += 400
    image[4, 60:64, 60:64] += 60  # dim: found only with a low threshold
    to_ome_zarr(
        image.astype("uint16"),
        work / "image.zarr",
        axes="zyx",
        n_levels=1,
        progress=False,
    )
    crops = tmp_path / "truth"
    crops.mkdir()
    tifffile.imwrite(crops / "crop_000_masks.tif", truth[4])
    (crops / "crops.json").write_text(
        json.dumps(
            {
                "store": str(work / "image.zarr"),
                "labels": "spots",
                "crops": [
                    {
                        "file": "crop_000.tif",
                        "start": [4, 0, 0],
                        "stop": [5, 128, 128],
                    }
                ],
            }
        )
    )
    cfg = {
        "input": "x",
        "work_dir": str(work),
        "label_name": "spots",
        "tile_shape": [8, 64, 64],
        "overlap": [0, 8, 8],
        "method": "custom",
        "custom": {
            "module": "patchworks.plugins.dog",
            "kwargs": {"low_sigma": 1, "high_sigma": 8, "threshold": 0.1},
        },
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune.py",
            str(path),
            "--set",
            "threshold=0.02,0.3,bad",
            "--truth",
            str(crops),
        ],
    )
    assert tune.main() == 0
    lines = capsys.readouterr().out.splitlines()
    rows = [json.loads(line) for line in lines[:-1]]
    assert [r["settings"]["threshold"] for r in rows] == [0.3, 0.02, "bad"]
    assert rows[0]["score"]["f1"] == 1 and rows[1]["score"]["invented"] >= 1
    assert "error" in rows[2]
    page = (work / "spots" / "tune.html").read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,") == 2 and "failed" in page
    # Only a try: the run's own overlap "auto" must not learn from it
    assert not (work / "spots" / "object_extents.json").exists()
