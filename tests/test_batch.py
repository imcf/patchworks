"""Many images with the same settings (`workflow/scripts/batch.py`)."""

import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "workflow" / "scripts"


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import batch

    return batch


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content))
    return path


@pytest.fixture
def setup(tmp_path):
    for name in ("d3/a.czi", "d3/b.czi", "d18/a.czi", "movie.nd2"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("")
    _write(
        tmp_path / "run.yaml",
        {"input": "x", "work_dir": "/w", "label_name": "cells", "channel": 1},
    )

    def make(**extra):
        return _write(
            tmp_path / "batch.yaml",
            {"config": "run.yaml", "output": "out", "images": [], **extra},
        )

    return make


def _images(batch, path):
    content, multi, cfgs = batch.load_batch(path)
    return batch.list_images(content, path.parent, cfgs[0]), multi, cfgs


def test_images_from_globs_and_entries(batch, setup, tmp_path, monkeypatch):
    path = setup(
        images=[
            {"input": "d3/*.czi", "group": "day 3"},
            {"input": "d18/*.czi", "name": "{folder}_{name}"},
            {"input": "movie.nd2", "timepoints": [0, 4]},
        ]
    )
    images, _, _ = _images(batch, path)
    assert [(i["name"], i["group"], i["timepoint"]) for i in images] == [
        ("a", "day 3", None),
        ("b", "day 3", None),
        ("d18_a", "", None),
        ("movie/t0000", "", 0),
        ("movie/t0004", "", 4),
    ]
    assert images[-1]["work_dir"] == str(tmp_path / "out" / "movie" / "t0004")
    assert images[-1]["image"] == "movie"
    # Two images of one name would share a work_dir.
    with pytest.raises(ValueError, match="both be named 'a'"):
        _images(batch, setup(images=["d3/*.czi", "d18/*.czi"]))
    for images, why in (
        (["d4/*.czi"], "no image matches"),
        ([{"input": "d3/a.czi", "goup": "x"}], "an image has"),
        ([], "`images` is missing"),
    ):
        with pytest.raises(ValueError, match=why):
            _images(batch, setup(images=images))
    with pytest.raises(ValueError, match="unknown"):
        _images(batch, setup(images=["d3/a.czi"], group="x"))
    # Counted once, then remembered: opening a large file takes a while.
    import patchworks.plugins.ome_zarr as oz

    calls = []
    monkeypatch.setattr(oz, "count_timepoints", lambda *a: calls.append(a) or 3)
    path = setup(images=[{"input": "movie.nd2", "timepoints": "all"}])
    assert len(_images(batch, path)[0]) == len(_images(batch, path)[0]) == 3
    assert len(calls) == 1


def test_folders_of_planes_are_images(batch, setup, tmp_path):
    _write(
        tmp_path / "run.yaml",
        {"input": "/x/*.tiff", "sequence_pattern": r"_Z(?P<Z>\d+)"},
    )
    for name in ("m1", "m2"):
        (tmp_path / "planes" / name).mkdir(parents=True)
    images, _, _ = _images(batch, setup(images=["planes/*"]))
    assert [(i["name"], Path(i["input"]).name) for i in images] == [
        ("m1", "*.tiff"),
        ("m2", "*.tiff"),
    ]
    (tmp_path / "planes" / "m1" / "a_Z1.tif").write_text("")
    images, _, _ = _images(batch, setup(images=["planes/m1/*.tif"]))
    assert [i["name"] for i in images] == ["m1"]


def test_each_image_gets_its_own_configs(batch, setup, tmp_path):
    _write(tmp_path / "common.yaml", {"input": "x", "work_dir": "/w"})
    _write(tmp_path / "nuclei.yaml", {"label_name": "nuclei", "channel": 0})
    _write(
        tmp_path / "multi.yaml",
        {
            "common": "common.yaml",
            "segmentations": ["nuclei.yaml", "run.yaml"],
            "relations": [{"a": "nuclei", "b": "cells"}],
            "bundle": {"format": "iso", "output": "/one/file.iso"},
        },
    )
    path = setup(
        config="multi.yaml",
        images=["d3/a.czi", {"input": "movie.nd2", "timepoints": [2]}],
    )
    (image, movie), multi, cfgs = _images(batch, path)
    files = batch.image_files(image, multi, cfgs)
    *segs, run = files.values()
    assert [(s["label_name"], s["channel"]) for s in segs] == [
        ("nuclei", 0),
        ("cells", 1),
    ]
    assert {s["input"] for s in segs} == {str(tmp_path / "d3" / "a.czi")}
    assert {s["work_dir"] for s in segs} == {image["work_dir"]}
    assert run["segmentations"] == list(files)[:-1]
    assert run["relations"] == [{"a": "nuclei", "b": "cells"}]
    assert run["bundle"] == {"format": "iso"}  # not one file for all
    *segs, run = batch.image_files(movie, multi, cfgs).values()
    assert {s["timepoint"] for s in segs} == {2} and run["bundle"] is False
    # Written once; a second time only what changed.
    assert batch.write_files(files) and not batch.write_files(files)
    assert batch._load_yaml(Path(list(files)[-1])) == files[list(files)[-1]]


FAKE = """
import sys, pathlib, time, yaml
multi = yaml.safe_load(open(sys.argv[sys.argv.index("--config") + 1]))
cfg = yaml.safe_load(open(multi["segmentations"][0]))
work = pathlib.Path(cfg["work_dir"])
with open(work.parent / "calls", "a") as fh:
    fh.write(work.name + " " + " ".join(sys.argv[3:]) + "\\n")
if (work.parent / "hang").exists():
    try:
        time.sleep(60)
    except KeyboardInterrupt:
        (work / "interrupted").touch()
        raise
if work.name == "b" and not (work.parent / "mended").exists():
    sys.exit("[run_multi] ERROR: conversion failed.")
(work / "cells").mkdir(exist_ok=True)
(work / "cells" / "labels.done").touch()
"""


def _script(tmp_path):
    """batch.py beside a stand-in for run_multi.py."""
    here = tmp_path / "scripts"
    here.mkdir()
    text = (SCRIPTS / "batch.py").read_text(encoding="utf-8")
    text = text.replace(
        "sys.path.insert(0, str(Path(__file__).resolve().parent))",
        f"sys.path.insert(0, {str(SCRIPTS)!r})",
    )
    (here / "batch.py").write_text(text, encoding="utf-8")
    (here / "run_multi.py").write_text(FAKE)
    return str(here / "batch.py")


def test_a_failure_does_not_stop_the_others(setup, tmp_path):
    path = str(setup(images=["d3/*.czi", "movie.nd2"], at_once=2))
    script = _script(tmp_path)
    calls = tmp_path / "out" / "calls"

    def go(*flags):
        done = subprocess.run(
            [sys.executable, script, path, *flags],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return done.returncode, done.stdout + done.stderr

    code, out = go("--cores", "8")
    assert code == 1, out
    assert "b: FAILED" in out and "conversion failed" in out
    assert sorted(calls.read_text().split("\n"))[1:] == [
        "a --cores 4",
        "b --cores 4",
        "movie --cores 4",
    ]
    code, out = go("--status", "--json")
    status = json.loads(out.splitlines()[-1])
    assert {i["name"]: i["state"] for i in status["images"]} == {
        "a": "done",
        "b": "failed",
        "movie": "done",
    }
    # The same command again: only the one that failed.
    calls.unlink()
    (tmp_path / "out" / "mended").touch()
    code, out = go("--profile", "p")
    assert code == 0, out
    assert calls.read_text() == "b --profile p\n"
    calls.unlink()
    assert go()[0] == 0 and not calls.exists()
    assert go("--again", "--only", "a")[0] == 0
    assert calls.read_text().startswith("a ")
    # Its labels deleted: to be made again.
    (tmp_path / "out" / "a" / "cells" / "labels.done").unlink()
    assert "a      waiting" in go("--status")[1]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_killed_it_stops_its_runs(setup, tmp_path):
    import time

    path = str(setup(images=["d3/a.czi"]))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "hang").touch()
    proc = subprocess.Popen(
        [sys.executable, _script(tmp_path), path],
        stdout=subprocess.PIPE,
        text=True,
    )
    for _ in range(300):
        if (tmp_path / "out" / "calls").exists():
            break
        time.sleep(0.1)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 130 and "goes on from here" in out
    assert (tmp_path / "out" / "a" / "interrupted").exists()
