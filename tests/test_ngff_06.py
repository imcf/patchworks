"""Stores of other OME-Zarr versions and units: same voxel size, axes."""

import json

import numpy as np
import pytest
import zarr

from patchworks import load_ome_zarr
from patchworks._io import plain_multiscales, scale_and_offset
from patchworks._validate import validate
from patchworks.plugins.ome_zarr import (
    read_ngff_attr,
    read_pixel_size,
    read_translation,
    to_ome_zarr,
    write_channel_names,
    write_labels,
)

SIZE = {"z": 0.6, "y": 0.2, "x": 0.2}


def _as_06(path):
    """Rewrite an image's metadata as OME-Zarr 0.6 (by yaozarrs)."""
    yaozarrs = pytest.importorskip("yaozarrs")
    group = zarr.open_group(path, mode="r+")
    doc = yaozarrs.convert_version(
        yaozarrs.validate_ome_object(dict(group.attrs)["ome"]), "0.6"
    )
    group.attrs["ome"] = json.loads(
        doc.model_dump_json(exclude_none=True, by_alias=True)
    )
    return path


@pytest.fixture
def image(tmp_path):
    img = np.arange(2 * 4 * 16 * 16, dtype="uint16").reshape(2, 4, 16, 16)
    return to_ome_zarr(
        img,
        tmp_path / "a.zarr",
        axes="czyx",
        n_levels=2,
        pixel_size=SIZE,
        progress=False,
    )


def test_a_06_image_keeps_its_voxel_size_axes_and_channels(image):
    """The pixels loaded, but the voxel size came back empty, so volumes
    were in voxels without a word."""
    before = (
        read_pixel_size(image),
        read_pixel_size(image, 1),
        read_translation(image, 1),
        np.asarray(load_ome_zarr(image, channel=1)),
    )
    _as_06(image)
    ome = dict(zarr.open_group(image, mode="r").attrs)["ome"]
    assert ome["version"] == "0.6" and "axes" not in ome["multiscales"][0]
    assert read_pixel_size(image) == pytest.approx(before[0]) == SIZE
    assert read_pixel_size(image, 1) == pytest.approx(before[1])
    assert read_translation(image, 1) == pytest.approx(before[2])
    assert np.array_equal(load_ome_zarr(image, channel=1), before[3])


def test_labels_and_tables_of_a_06_image(image):
    pytest.importorskip("pandas")
    from patchworks._tables import compute_table

    _as_06(image)
    lab = np.zeros((4, 16, 16), "int32")
    lab[1:3, 2:6, 2:6] = 1
    write_labels(image, lab, name="cells", progress=False)
    cols = compute_table(image, "cells")
    assert cols["area_um3"][0] == pytest.approx(32 * 0.6 * 0.2 * 0.2)
    write_channel_names(image, ["a", "b"])
    findings, summary, checked = validate(image)
    assert checked and [str(f) for f in findings if f.error] == []
    assert "axes czyx" in summary[1]
    # Naming the channels did not relabel the image as 0.5
    root = zarr.open_group(image, mode="r")
    assert dict(root.attrs)["ome"]["version"] == "0.6"
    cells = root["labels"]["cells"]
    assert dict(cells.attrs)["ome"]["version"] == "0.6"
    assert read_pixel_size(f"{image}/labels/cells", 1) == pytest.approx(
        read_pixel_size(image, 1)
    )
    assert read_translation(f"{image}/labels/cells", 1) == pytest.approx(
        read_translation(image, 1)
    )


def test_axis_units_are_converted(image):
    """A store in nanometres was read as micrometres."""
    group = zarr.open_group(image, mode="r+")
    ome = dict(group.attrs)["ome"]
    ms = ome["multiscales"][0]
    for axis in ms["axes"]:
        if axis["type"] == "space":
            axis["unit"] = "nanometer"
    for ds in ms["datasets"]:
        for t in ds["coordinateTransformations"]:
            t[t["type"]] = [t[t["type"]][0]] + [
                v * 1000 for v in t[t["type"]][1:]
            ]
    group.attrs["ome"] = ome
    assert read_pixel_size(image) == pytest.approx(SIZE)
    # A transform of the whole multiscale applies after each level's
    ms["coordinateTransformations"] = [{"type": "scale", "scale": [1, 2, 2, 2]}]
    group.attrs["ome"] = ome
    assert read_pixel_size(image) == pytest.approx(
        {a: 2 * v for a, v in SIZE.items()}
    )


def test_a_transform_that_is_no_scale_leaves_the_size_unknown(caplog):
    rotation = {"type": "rotation", "rotation": [[0, 1], [1, 0]]}
    assert scale_and_offset([rotation], 2) is None
    ms = [
        {
            "coordinateSystems": [
                {"name": "world", "axes": [{"name": "y"}, {"name": "x"}]}
            ],
            "datasets": [
                {"path": "0", "coordinateTransformations": [rotation]}
            ],
        }
    ]
    plain = plain_multiscales(ms)[0]
    assert [a["name"] for a in plain["axes"]] == ["y", "x"]
    assert plain["datasets"][0]["coordinateTransformations"] == []
    assert "voxel size is taken as unknown" in caplog.text
    assert "coordinateSystems" in ms[0]  # the stored metadata is untouched
    assert read_ngff_attr({"multiscales": ms}, "multiscales")[0] == plain
