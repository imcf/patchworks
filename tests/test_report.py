"""The results on one page, and the end of a run that writes it."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

from patchworks._report import bars, histogram, picture, png, run_report
from patchworks.cli import main
from patchworks.plugins.ome_zarr import (
    read_ngff_attr,
    to_ome_zarr,
    write_channel_names,
)

pytest.importorskip("pandas")
from test_position import RULE, polarity_scene  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent.parent / "workflow" / "scripts"


@pytest.fixture
def store(tmp_path):
    from patchworks._review import write_rules

    (tmp_path / "run & 1").mkdir()
    path = polarity_scene(tmp_path / "run & 1" / "image.zarr")
    write_rules(path, {"position": RULE})
    return path


def test_the_page_holds_every_result(store, capsys):
    from patchworks._provenance import PROVENANCE_KEY
    from patchworks._review import Review

    Review(store).decide("cilia_labels", 2, "wrong")
    group = zarr.open_group(f"{store}/labels/cyto_labels", mode="r+")
    record = dict(group.attrs)[PROVENANCE_KEY]
    record["seams"] = {
        "1": {"seam_rate": 0.3, "interior_rate": 0.05, "ratio": 6},
        "2": {"seam_rate": 0.01, "interior_rate": 0.01, "ratio": 1},
    }
    group.attrs[PROVENANCE_KEY] = record

    assert main(["report", store]) == 0
    out = Path(capsys.readouterr().out.strip())
    assert out == Path(store).parent / "report.html"
    page = out.read_text(encoding="utf-8")
    for name in ("cyto_labels", "nuclei_labels", "cilia_labels"):
        assert f"<h2>{name}</h2>" in page
    assert page.count("data:image/png;base64,") == 3
    assert "<b>4</b><span>objects</span>" in page  # the rejected one is out
    assert "median volume" in page and "µm³" in page
    assert "nuclei_labels per object" in page and "In cyto_labels" in page
    assert "Position in the parent" in page and "apical: 1" in page
    assert "the tiling shows" in page and "no visible seam" in page
    # Self-contained, and a folder's name is text, not markup
    assert "run &amp; 1" in page and "run & 1" not in page
    assert not re.search(r'(src|href)="(?!data:)', page)


def test_a_store_without_labels_or_tables(tmp_path):
    img = np.zeros((2, 4, 32, 32), "uint16")
    path = to_ome_zarr(
        img, tmp_path / "a.zarr", axes="czyx", n_levels=1, progress=False
    )
    write_channel_names(path, ["DAPI", "Actin"])
    page = run_report(path, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "no voxel size" in page and "DAPI, Actin" in page


def test_the_picture_outlines_the_labels(store):
    from PIL import Image

    rgb = picture(store, "cyto_labels")
    assert rgb.shape == (32, 160, 3)
    outlined = (rgb == (244, 114, 48)).all(axis=2)
    assert outlined.any() and not outlined[10:20, 10:20].any()
    import io

    assert np.array_equal(np.asarray(Image.open(io.BytesIO(png(rgb)))), rgb)


def test_charts_of_awkward_values():
    assert histogram(np.array([]), "Volume", "µm³") == ""
    assert histogram(np.array([np.nan, -1, 0]), "Volume", "µm³") == ""
    same = histogram(np.full(5, 2.0), "Volume", "µm³")
    assert "<svg" not in same and "Percentiles" in same
    spread = histogram(np.geomspace(1, 1000, 500), "Volume", "µm³")
    counts = [int(n) for n in re.findall(r"µm³: ([\d,]+)</title>", spread)]
    assert sum(counts) == 500  # every object is in a bar
    assert "0 0 420 150" in bars([], [], [], "nothing")


def test_the_end_of_a_run(store, monkeypatch, capsys):
    """After the relations: parents and positions reach the labels'
    metadata, the store is checked, the report is written. A second time
    changes nothing in the store, or it would be packed again."""
    pytest.importorskip("yaozarrs")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import finish

    work = Path(store).parent
    assert finish.finish(str(work), store)
    out = capsys.readouterr().out
    assert "store: 0 error(s)" in out and (work / "report.html").exists()
    cilia = zarr.open_group(f"{store}/labels/cilia_labels", mode="r")
    entry = read_ngff_attr(cilia.attrs, "image-label")["properties"][0]
    assert entry["cyto_labels_id"] == 1 and entry["position"] == "apical"

    def times():
        return {
            p: p.stat().st_mtime_ns
            for p in Path(store).rglob("*")
            if p.is_file()
        }

    before = times()
    assert finish.finish(str(work), store)
    assert times() == before


def test_a_step_that_fails_leaves_the_others(store, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import finish

    import patchworks._properties as props

    def broken(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(props, "write_label_properties", broken)
    assert not finish.finish(str(Path(store).parent), store)
    assert "values not written: disk full" in capsys.readouterr().out
    assert (Path(store).parent / "report.html").exists()


def test_run_multi_reports_before_it_packs(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import run_multi

    relate = {"partition": "p", "qos": "6hours", "mem": "64G", "time": 1440}
    cmd = run_multi._finish_cmd("/w", "/w/image.zarr", tmp_path, relate)
    assert cmd[:5] == ["srun", "--partition", "p", "--qos", "6hours"]
    assert cmd[cmd.index("--time") + 1] == "60"
    local = run_multi._finish_cmd("/w", "/w/image.zarr", tmp_path, None)
    assert local[0] == sys.executable
    src = (SCRIPTS / "run_multi.py").read_text()
    end = src[src.index("    def _finish():") :]
    assert end.index("_run_finish(") < end.index("_run_bundle(")

    # A report that fails is said, and does not fail the run
    monkeypatch.setattr(
        run_multi.subprocess,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 1})(),
    )
    run_multi._run_finish("/w", "/w/image.zarr", tmp_path, None)
    assert "the results themselves are complete" in capsys.readouterr().out


def test_a_single_run_ends_with_the_report_and_a_multi_run_writes_one():
    workflow = SCRIPTS.parent
    smk = (workflow / "rules" / "report.smk").read_text()
    assert "finish.py" in smk and "labels.done" in smk
    # Snakemake puts code of its own before a script's first line
    assert "from __future__" not in (SCRIPTS / "finish.py").read_text()
    src = (SCRIPTS / "run_multi.py").read_text()
    assert src.count('"PATCHWORKS_MULTI": "1"') == 2
    assert (
        'os.environ.get("PATCHWORKS_MULTI")'
        in (workflow / "Snakefile").read_text()
    )
