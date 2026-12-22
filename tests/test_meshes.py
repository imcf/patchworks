"""Objects' 3-D surfaces for Neuroglancer, made on request."""

import json
import struct
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("pandas")

from patchworks import _meshes  # noqa: E402
from patchworks._meshes import Meshes, can_mesh, surface  # noqa: E402
from patchworks._serve import _Handler, neuroglancer_state  # noqa: E402
from patchworks._tables import compute_table  # noqa: E402
from patchworks.plugins.ome_zarr import to_ome_zarr, write_labels  # noqa: E402

SIZE = (0.5, 0.2, 0.2)


@pytest.fixture
def store(tmp_path):
    labels = np.zeros((16, 64, 96), "int32")
    z, y, x = np.ogrid[:16, :64, :96]
    ball = ((z - 8) / 5) ** 2 + ((y - 20) / 12) ** 2 + ((x - 30) / 12) ** 2
    labels[ball <= 1] = 3
    labels[4, 50, 60:80] = 9  # one voxel thick
    path = to_ome_zarr(
        (labels > 0).astype("uint16"),
        tmp_path / "image.zarr",
        axes="zyx",
        n_levels=3,
        pixel_size=SIZE,
        progress=False,
    )
    write_labels(path, labels, name="cells", progress=False)
    compute_table(path, "cells")
    return path


def _decode(body):
    n = struct.unpack("<I", body[:4])[0]
    verts = np.frombuffer(body, "<f4", 3 * n, 4).reshape(-1, 3)
    faces = np.frombuffer(body, "<u4", offset=4 + 12 * n).reshape(-1, 3)
    assert faces.max() < n
    return verts, faces


def _volume(verts, faces):
    a, b, c = (verts[faces[:, i]].astype(float) for i in range(3))
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def test_a_surface_is_where_the_object_is(store):
    verts, faces = _decode(Meshes(store).mesh("cells", 3))
    # x, y, z in nanometres, a voxel's centre at its index
    centre = (verts.min(0) + verts.max(0)) / 2
    np.testing.assert_allclose(centre, [30 * 200, 20 * 200, 8 * 500], atol=60)
    voxels = 4 / 3 * np.pi * 5 * 12 * 12 * 500 * 200 * 200
    assert _volume(verts, faces) == pytest.approx(voxels, rel=0.1)


def test_a_thin_object_keeps_its_surface(store):
    """One voxel thick: a blur would erase it, and so do coarse levels."""
    verts, _ = _decode(Meshes(store).mesh("cells", 9))
    assert np.ptp(verts[:, 0]) > 18 * 200
    np.testing.assert_allclose(verts.mean(0)[1:], [50 * 200, 4 * 500], atol=30)


def test_a_large_object_is_read_coarser(store, monkeypatch):
    fine = _decode(Meshes(store).mesh("cells", 3))
    monkeypatch.setattr(_meshes, "MAX_VOXELS", 4000)
    coarse = _decode(Meshes(store).mesh("cells", 3))
    assert len(coarse[0]) < len(fine[0])
    # In the same place: a coarser level's voxels are offset
    np.testing.assert_allclose(
        (coarse[0].min(0) + coarse[0].max(0)) / 2,
        (fine[0].min(0) + fine[0].max(0)) / 2,
        atol=250,
    )
    # The thin one is found at whatever level still has it
    assert Meshes(store).mesh("cells", 9)
    # Far over the limit at every level: refused, not read into memory
    monkeypatch.setattr(_meshes, "MAX_VOXELS", 1)
    assert Meshes(store).mesh("cells", 3) is None


def test_smoothing_keeps_the_volume():
    mask = np.zeros((20, 20, 20), bool)
    mask[5:15, 5:15, 5:15] = True
    raw = _volume(*surface(mask, rounds=0))
    assert _volume(*surface(mask)) == pytest.approx(raw, rel=0.05)


def test_only_what_can_be_shown(store, tmp_path):
    assert can_mesh(store, "cells")
    flat = to_ome_zarr(
        np.ones((1, 32, 32), "uint16"),
        tmp_path / "flat.zarr",
        axes="zyx",
        n_levels=1,
        pixel_size=SIZE,
        progress=False,
    )
    write_labels(flat, np.ones((1, 32, 32), "int32"), name="a", progress=False)
    compute_table(flat, "a")
    assert not can_mesh(flat, "a")  # one plane
    write_labels(
        store, np.ones((16, 64, 96), "int32"), name="b", progress=False
    )
    assert not can_mesh(store, "b")  # no table: where are they?
    raw = to_ome_zarr(
        np.ones((4, 32, 32), "uint16"),
        tmp_path / "raw.zarr",
        axes="zyx",
        n_levels=1,
        progress=False,
    )
    write_labels(raw, np.ones((4, 32, 32), "int32"), name="a", progress=False)
    compute_table(raw, "a")
    assert not can_mesh(raw, "a")  # no voxel size

    sources = {
        lay["name"]: lay["source"]
        for lay in neuroglancer_state(store, "http://h/t/image.zarr")["layers"]
    }
    assert (
        "precomputed://http://h/t/image.zarr/.meshes/cells" in sources["cells"]
    )
    assert ".meshes" not in str(sources["b"])


def test_served_over_http(store):
    handler = partial(
        type(
            "H",
            (_Handler,),
            {
                "token": "secret",
                "store_name": "image.zarr",
                "meshes": Meshes(store),
            },
        ),
        directory=str(Path(store).parent),
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{httpd.server_address[1]}"
    base = f"{root}/secret/image.zarr/.meshes"
    try:
        info = json.load(urllib.request.urlopen(f"{base}/cells/info"))
        assert info == {"@type": "neuroglancer_legacy_mesh"}
        files = json.load(urllib.request.urlopen(f"{base}/cells/3:0"))
        body = urllib.request.urlopen(
            f"{base}/cells/{files['fragments'][0]}"
        ).read()
        assert body == Meshes(store).mesh("cells", 3)
        for bad in (
            "cells/4.mesh",
            "cells/-3.mesh",
            "cells/x",
            "cells",
            "other/info",
            "../cells/info",
            "%2E%2E/info",
        ):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(f"{base}/{bad}")
            assert err.value.code == 404, bad
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(
                f"{root}/wrong/image.zarr/.meshes/cells/info"
            )
    finally:
        httpd.shutdown()
        httpd.server_close()
