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


@pytest.fixture
def spots(tmp_path):
    """An image of four bright squares, its corrected crop, and two configs."""
    tifffile = pytest.importorskip("tifffile")
    from patchworks.plugins.ome_zarr import to_ome_zarr

    work = tmp_path / "w"
    image = np.random.default_rng(0).normal(100, 3, (8, 128, 128))
    truth = np.zeros((8, 128, 128), "uint16")
    for i, (y, x) in enumerate([(20, 20), (20, 80), (80, 20), (90, 90)], 1):
        truth[2:6, y : y + 12, x : x + 12] = i
    image[truth > 0] += 400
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
    where = {"file": "crop_000.tif", "start": [4, 0, 0], "stop": [5, 128, 128]}
    (crops / "crops.json").write_text(
        json.dumps(
            {"store": str(work / "image.zarr"), "labels": "s", "crops": [where]}
        )
    )
    base = {"input": "x", "work_dir": str(work), "label_name": "nuclei"}
    dog = {
        **base,
        "tile_shape": [8, 64, 128],
        "overlap": [0, 8, 8],
        "method": "custom",
        "custom": {
            "module": "patchworks.plugins.dog",
            "kwargs": {"low_sigma": 1, "high_sigma": 8, "threshold": 0.1},
        },
    }
    otsu = {
        **base,
        "tile_shape": [8, 128, 64],
        "overlap": 0,
        "method": "threshold",
    }
    for name, cfg in (("dog", dog), ("otsu", otsu)):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


def _call(tune, monkeypatch, capsys, *args):
    """Run `tune` and read the tries it printed."""
    monkeypatch.setattr(sys, "argv", ["tune.py", *map(str, args)])
    assert tune.main() == 0
    return [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
    ]


def test_methods_on_the_same_place(tune, spots, monkeypatch, capsys):
    """Their tiles differ: both segment what the smaller of each axis covers."""
    rows = _call(
        tune,
        monkeypatch,
        capsys,
        spots / "dog.yaml",
        spots / "otsu.yaml",
        "--set",
        "nuclei (dog):threshold=0.1,0.2",
        "--truth",
        spots / "truth",
    )
    assert sorted((r["label"], r["method"]) for r in rows) == [
        ("nuclei (dog)", "dog"),
        ("nuclei (dog)", "dog"),
        ("nuclei (otsu)", "threshold"),
    ]
    boxes = {json.dumps(r["box"]) for r in rows}
    assert len(boxes) == 1 and len({r["plane"] for r in rows}) == 1
    assert [b - a for a, b in rows[0]["box"]] == [8, 64, 64]
    assert all(r["score"]["matched"] == 4 for r in rows)
    page = (spots / "w" / "methods.html").read_text(encoding="utf-8")
    assert "<th>method</th>" in page and page.count("image/png") == 3


def test_added_from_another_environment(tune, spots, monkeypatch, capsys):
    page = spots / "nuclei.html"
    truth = ("--truth", spots / "truth", "--add", page)
    one = _call(tune, monkeypatch, capsys, spots / "dog.yaml", *truth)
    two = _call(tune, monkeypatch, capsys, spots / "otsu.yaml", *truth)
    assert len(one) == 1 and len(two) == 2
    assert two[0]["box"] == two[1]["box"] == one[0]["box"]
    assert two[0]["plane"] == two[1]["plane"] == one[0]["plane"]
    # The same again replaces its row
    assert (
        len(_call(tune, monkeypatch, capsys, spots / "dog.yaml", *truth)) == 2
    )
    assert page.read_text(encoding="utf-8").count("image/png") == 2
    # Scores on other crops do not go on the same page
    monkeypatch.setattr(
        sys, "argv", ["t", str(spots / "dog.yaml"), "--add", str(page)]
    )
    with pytest.raises(SystemExit, match="not scored on these crops"):
        tune.main()


def test_a_method_missing_here_says_where_it_is(
    tune, spots, monkeypatch, capsys
):
    cfg = yaml.safe_load((spots / "otsu.yaml").read_text())
    cfg.update(method="cellpose", cellpose={"model": "cpdino"})
    (spots / "dino.yaml").write_text(yaml.safe_dump(cfg))
    import _pw

    has = _pw.has_module
    monkeypatch.setattr(_pw, "has_module", lambda n: n != "dinov3" and has(n))
    rows = _call(
        tune, monkeypatch, capsys, spots / "otsu.yaml", spots / "dino.yaml"
    )
    assert "error" not in rows[0]
    assert "cellpose4-dino" in rows[1]["error"] and "--add" in rows[1]["error"]


def test_what_cannot_be_compared(tune, spots, monkeypatch):
    def fails(match, *args):
        monkeypatch.setattr(sys, "argv", ["tune.py", *map(str, args)])
        with pytest.raises(SystemExit, match=match):
            tune.main()

    fails("nothing to compare", spots / "dog.yaml")
    fails("not found", spots / "none.yaml")
    fails("no segmentation 'x'", spots / "dog.yaml", "--set", "x:a=1")
    fails("given twice", spots / "dog.yaml", spots / "dog.yaml")
