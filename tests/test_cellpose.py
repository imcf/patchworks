"""Tests for the cellpose plugin's anisotropy handling.

cellpose itself is not a test dependency (heavy, GPU-oriented), and
cellpose_fn() calls _require_cellpose() as its very first line, so it can't
be exercised end-to-end here. cellpose_anisotropy() is a pure function with
no cellpose import at all, and is where the actual math lives -- that's
what's covered directly. The wiring that fills cellpose_fn's voxel_size
parameter in from the image's calibration (workflow/scripts/_pw.py's
_with_voxel_size) is covered in tests/test_pw.py.
"""

import inspect

import pytest

import numpy as np


def test_cellpose_anisotropy_from_calibration():
    from patchworks.plugins.cellpose import cellpose_anisotropy

    calibration = {"z": 0.24, "y": 0.10833, "x": 0.10833}
    assert cellpose_anisotropy(calibration) == 0.24 / 0.10833


def test_cellpose_anisotropy_falls_back_to_y_when_x_is_missing():
    from patchworks.plugins.cellpose import cellpose_anisotropy

    assert cellpose_anisotropy({"z": 0.2, "y": 0.1}) == 2.0


def test_cellpose_anisotropy_missing_calibration_returns_none():
    from patchworks.plugins.cellpose import cellpose_anisotropy

    assert cellpose_anisotropy({}) is None
    assert cellpose_anisotropy({"z": 0.2}) is None  # no lateral size at all
    assert cellpose_anisotropy({"x": 0.1}) is None  # no z size


def test_cellpose_fn_declares_a_voxel_size_parameter():
    """workflow/scripts/_pw.py's _with_voxel_size() finds this by signature

    inspection to decide whether to fill it in -- if this parameter were
    ever renamed, that wiring would silently stop working rather than error.
    """
    from patchworks.plugins.cellpose import cellpose_fn

    params = inspect.signature(cellpose_fn).parameters
    assert "voxel_size" in params
    # anisotropy itself goes through **cellpose_kwargs (it's a cellpose
    # model.eval() argument, not a patchworks-specific one) -- only the raw
    # calibration is a named parameter.
    assert "anisotropy" not in params


def test_available_models_is_a_list():
    """Empty when Cellpose isn't installed -- then no name can be rejected."""
    from patchworks.plugins.cellpose import available_models

    assert isinstance(available_models(), list)


def test_v4_gets_the_model_name_as_pretrained_model():
    """v4 accepts `model_type=` and then ignores it ("not used in v4.0.1+"),

    leaving pretrained_model at its default -- so passing the configured name
    there segmented every config with the same default model whatever
    `model:` said. The name has to reach `pretrained_model=` on v4.
    """
    import inspect

    from patchworks.plugins import cellpose as cp

    src = inspect.getsource(cp._get_model)
    v4_branch = src.split("if _CELLPOSE_V4:")[1].split("else:")[0]
    assert "pretrained_model=model_type" in v4_branch
    assert "model_type=model_type" not in v4_branch


class _FakeModel:
    def __init__(self):
        self.seen = None

    def eval(self, img, **kwargs):
        self.seen = (np.array(img), kwargs)
        spatial = (
            img.shape[1:] if kwargs.get("channel_axis") == 0 else img.shape
        )
        return (np.ones(spatial, dtype="int32"),)


def test_intensity_range_scales_every_tile_alike(monkeypatch):
    """With an image-wide range, two tiles of different brightness reach
    Cellpose scaled by the same numbers, and Cellpose's own per-input
    normalisation is off -- else each tile gets its own contrast."""
    from patchworks.plugins import cellpose as cp

    fake = _FakeModel()
    monkeypatch.setattr(cp, "_require_cellpose", lambda: None)
    monkeypatch.setattr(cp, "_get_model", lambda _cfg: fake)
    fn = cp.cellpose_fn("cpsam", do_3D=True, intensity_range=(100, 300))
    for level in (100, 200):
        fn(np.full((2, 4, 4), level, dtype="uint16"))
        img, kwargs = fake.seen
        assert kwargs["normalize"] is False
        np.testing.assert_allclose(img, (level - 100) / 200)


def test_intensity_range_per_channel(monkeypatch):
    from patchworks.plugins import cellpose as cp

    fake = _FakeModel()
    monkeypatch.setattr(cp, "_require_cellpose", lambda: None)
    monkeypatch.setattr(cp, "_get_model", lambda _cfg: fake)
    fn = cp.cellpose_fn(
        "cpsam",
        do_3D=True,
        channel_axis=0,
        intensity_range=[(0, 10), (100, 200)],
    )
    tile = np.stack([np.full((2, 3, 3), 5), np.full((2, 3, 3), 150)])
    assert fn(tile).shape == (2, 3, 3)
    img, _ = fake.seen
    np.testing.assert_allclose(img[0], 0.5)
    np.testing.assert_allclose(img[1], 0.5)


def test_intensity_range_and_normalize_are_exclusive(monkeypatch):
    import pytest

    from patchworks.plugins import cellpose as cp

    monkeypatch.setattr(cp, "_require_cellpose", lambda: None)
    with pytest.raises(ValueError, match="not both"):
        cp.cellpose_fn("cpsam", intensity_range=(0, 1), normalize=True)


def test_image_intensity_range_samples_full_resolution(tmp_path):
    """Sampled at full resolution, in the given regions, ignoring the
    exact-zero padding of unacquired regions."""
    from patchworks import intensity_range
    from patchworks.plugins.ome_zarr import to_ome_zarr

    rng = np.random.default_rng(0)
    img = np.zeros((2, 4, 64, 64), dtype="uint16")
    img[0, :, :, :32] = rng.integers(100, 201, (4, 64, 32))
    img[0, :, :, 32:] = 5000  # outside the regions sampled
    img[1] = 1000
    store = str(tmp_path / "s.zarr")
    to_ome_zarr(img, store, axes="czyx", n_levels=3, progress=False)
    left = [
        (slice(0, 4), slice(y, y + 16), slice(0, 32)) for y in range(0, 64, 16)
    ]
    (lo0, hi0), (lo1, hi1) = intensity_range(
        store, [0, 1], regions=left, sample_shape=(4, 16, 16)
    )
    assert 100 <= lo0 < 105 and 195 < hi0 <= 200
    assert lo1 == 1000 and hi1 == 1001  # flat channel: a unit-wide range
    # Without regions, random crops; zeros alone give the identity range.
    blank = str(tmp_path / "b.zarr")
    to_ome_zarr(
        np.zeros((4, 32, 32), "uint16"), blank, axes="zyx", progress=False
    )
    assert intensity_range(blank, None) == [(0.0, 1.0)]


def test_3d_cellpose_folds_fragments_and_smooths_flows(monkeypatch):
    """3-D Cellpose fragments cells; by default the slivers are folded back
    into their cells, and the flows smoothed where Cellpose supports it."""
    from patchworks.plugins import cellpose as cp

    class Model:
        def eval(self, img, flow3D_smooth=0, **kwargs):
            self.smooth = flow3D_smooth
            masks = np.zeros(img.shape, "int32")
            masks[1:9, 2:30, 2:30] = 1
            masks[1:9, 28:30, 2:30] = 2  # a sliver of cell 1
            return (masks,)

    model = Model()
    monkeypatch.setattr(cp, "_require_cellpose", lambda: None)
    monkeypatch.setattr(cp, "_get_model", lambda _cfg: model)
    monkeypatch.setattr(
        cp, "_cellpose_models", type("M", (), {"CellposeModel": Model})
    )
    out = cp.cellpose_fn("cpsam", do_3D=True, diameter=30)(
        np.zeros((10, 32, 32), "uint16")
    )
    assert set(np.unique(out)) == {0, 1}
    assert model.smooth == 1
    # Off on request, and off by default in 2-D.
    out = cp.cellpose_fn("cpsam", do_3D=True, fragments=None, flow3D_smooth=0)(
        np.zeros((10, 32, 32), "uint16")
    )
    assert set(np.unique(out)) == {0, 1, 2} and model.smooth == 0


def test_applied_defaults_are_what_cellpose_fn_fills_in(monkeypatch):
    """The workflow records these in the labels' provenance, so they must be
    exactly what cellpose_fn applies -- explicit settings win."""
    from patchworks.plugins import cellpose as cp

    class Model:
        def eval(self, img, flow3D_smooth=0): ...

    monkeypatch.setattr(
        cp, "_cellpose_models", type("M", (), {"CellposeModel": Model})
    )
    assert cp.applied_defaults(True, {"diameter": 15}) == {
        "fragments": 0.1,
        "flow3D_smooth": 1,
    }
    # Without a diameter a cell's size is a guess: no folding.
    assert cp.applied_defaults(True, {}) == {
        "fragments": None,
        "flow3D_smooth": 1,
    }
    assert cp.applied_defaults(False, {"diameter": 15}) == {"fragments": None}
    assert cp.applied_defaults(
        True, {"fragments": None, "flow3D_smooth": 0}
    ) == {"fragments": None}


def test_fragments_are_judged_against_the_diameter_in_every_tile(monkeypatch):
    """Measured per tile, a tile of texture holding only fragments took a
    fragment for a typical cell and kept them all, while its neighbours
    were cleaned: a rectangle of fragments one tile wide."""
    from patchworks.plugins import cellpose as cp

    class Model:
        def eval(self, img, **kwargs):
            masks = np.zeros(img.shape, "int32")
            for i, y in enumerate(range(2, 60, 8)):  # specks, no cell at all
                masks[2:6, y : y + 4, 2:6] = i + 1
            return (masks,)

    monkeypatch.setattr(cp, "_require_cellpose", lambda: None)
    monkeypatch.setattr(cp, "_get_model", lambda _cfg: Model())
    out = cp.cellpose_fn("cpsam", do_3D=True, diameter=30)(
        np.zeros((8, 64, 64), "uint16")
    )
    assert not out.any()


def test_fetch_weights_downloads_without_loading_the_model(
    monkeypatch, tmp_path
):
    """Cellpose-SAM's file is fetched; the model (gigabytes) is not built:
    several segmentations do this at once inside a small controller job."""
    from types import SimpleNamespace

    import patchworks.plugins.cellpose as cp

    built = []
    fake = SimpleNamespace(
        MODEL_NAMES=["cpsam"],
        cache_CPSAM_model_path=lambda: str(tmp_path / "cpsam"),
        CellposeModel=lambda **kw: built.append(kw),
    )
    monkeypatch.setattr(cp, "_cellpose_models", fake)
    monkeypatch.setattr(cp, "_CELLPOSE_V4", True)
    assert cp.fetch_weights("cpsam") == str(tmp_path / "cpsam")
    assert built == []
    weights = tmp_path / "my_model"
    weights.write_bytes(b"w")
    assert cp.fetch_weights(str(weights)) == str(weights)
    assert built == []


def test_fetch_weights_uses_cellpose_42s_download_by_name(monkeypatch):
    """Cellpose 4.2 renamed the download (cache_model_path(name)) and added
    models; 4.0-4.1's cache_CPSAM_model_path is gone there."""
    from types import SimpleNamespace

    import patchworks.plugins.cellpose as cp

    fetched = []
    fake = SimpleNamespace(
        MODEL_NAMES=["cpsam_v2", "cpdino", "cpsam"],
        cache_model_path=lambda name: fetched.append(name) or f"/m/{name}",
        CellposeModel=lambda **kw: pytest.fail("the model was loaded"),
    )
    monkeypatch.setattr(cp, "_cellpose_models", fake)
    monkeypatch.setattr(cp, "_CELLPOSE_V4", True)
    assert cp.fetch_weights("cpsam") == "/m/cpsam"
    assert cp.fetch_weights("cpsam_v2") == "/m/cpsam_v2"
    assert fetched == ["cpsam", "cpsam_v2"]


def test_fetch_weights_on_cellpose_3(monkeypatch):
    """Cellpose 3: the model and, for the classic ones, its size model --
    downloaded, not loaded."""
    from types import SimpleNamespace

    import patchworks.plugins.cellpose as cp

    fetched = []
    fake = SimpleNamespace(
        MODEL_NAMES=["cyto3", "nuclei", "tissuenet_cp3"],
        model_path=lambda name, i=0: fetched.append(name) or f"/m/{name}",
        size_model_path=lambda name: fetched.append(f"size_{name}"),
        cache_model_path=lambda b: pytest.fail("the v4.2 path on v3"),
        Cellpose=lambda **kw: pytest.fail("the model was loaded"),
        CellposeModel=lambda **kw: pytest.fail("the model was loaded"),
    )
    monkeypatch.setattr(cp, "_cellpose_models", fake)
    monkeypatch.setattr(cp, "_CELLPOSE_V4", False)
    assert cp.fetch_weights("cyto3") == "/m/cyto3"
    assert cp.fetch_weights("tissuenet_cp3") == "/m/tissuenet_cp3"
    assert fetched == ["cyto3", "size_cyto3", "tissuenet_cp3"]


def test_fetch_weights_on_cellpose_40(monkeypatch):
    """Cellpose 4.0-4.1: cpsam through cache_CPSAM_model_path."""
    from types import SimpleNamespace

    import patchworks.plugins.cellpose as cp

    fake = SimpleNamespace(
        MODEL_NAMES=["cpsam"],
        cache_CPSAM_model_path=lambda: "/m/cpsam",
        CellposeModel=lambda **kw: pytest.fail("the model was loaded"),
    )
    monkeypatch.setattr(cp, "_cellpose_models", fake)
    monkeypatch.setattr(cp, "_CELLPOSE_V4", True)
    assert cp.fetch_weights("cpsam") == "/m/cpsam"


def test_parse_version_ignores_prerelease_suffix_digits():
    """Suffix digits like '4.0rc1' must parse as (4, 0), never (4, 1)."""
    from patchworks.plugins.cellpose import _parse_version

    assert _parse_version("4.0rc1") == (4, 0)
    assert _parse_version("4.0.1.dev0") == (4, 0)
    assert _parse_version("3.1a2") == (3, 1)
    assert _parse_version("bad") == (0,)


def test_planes_segmented_one_by_one_and_joined(monkeypatch):
    """`stitch_threshold` hands Cellpose the stack, and joins its planes
    again: its own joining reuses ids after an empty plane."""
    import patchworks.plugins.cellpose as cp

    calls = []

    class Model:
        def eval(self, img, **kwargs):
            calls.append((img.shape, kwargs))
            out = np.zeros(img.shape[-3:] if img.ndim > 2 else img.shape, "u2")
            if out.ndim == 3:
                out[0, 2:12, 2:12] = 1
                out[2:, 20:30, 20:30] = 1  # Cellpose 4.3: 1 again
            return (out,)

    monkeypatch.setattr(cp, "_cellpose_models", object())
    monkeypatch.setattr(cp, "_get_model", lambda d: Model())
    size = {"z": 1.0, "y": 0.5, "x": 0.5}
    fn = cp.cellpose_fn("m", stitch_threshold=0.3, voxel_size=size)
    labels = fn(np.zeros((5, 40, 40)))
    shape, kwargs = calls[0]
    assert shape == (5, 40, 40)
    assert kwargs["z_axis"] == 0 and kwargs["stitch_threshold"] == 0.3
    assert kwargs["do_3D"] is False and kwargs["anisotropy"] == 2.0
    assert len(np.unique(labels)) == 3
    # Two channels first: z comes after them
    cp.cellpose_fn("m", stitch_threshold=0.3, channel_axis=0)(
        np.zeros((2, 5, 40, 40))
    )
    assert calls[1][1]["z_axis"] == 1
    # One plane: nothing to join, an ordinary 2-D image
    assert fn(np.zeros((1, 40, 40))).shape == (1, 40, 40)
    assert calls[2][0] == (40, 40) and "stitch_threshold" not in calls[2][1]
    with pytest.raises(ValueError, match="needs do_3D=False"):
        cp.cellpose_fn("m", stitch_threshold=0.3, do_3D=True)
    with pytest.raises(ValueError, match="in \\(0, 1\\]"):
        cp.cellpose_fn("m", stitch_threshold=2)


def test_tiles_for_joined_planes_keep_z_and_cost_less_than_3d():
    from patchworks import auto_tile_shape_cellpose

    sizes = {}
    for key, how in (
        ("2-D", {}),
        ("3-D", {"do_3D": True}),
        ("joined", {"stitch_threshold": 0.3}),
    ):
        sizes[key] = auto_tile_shape_cellpose(
            (60, 20000, 20000),
            "uint16",
            diameter=30,
            anisotropy=2.0,
            use_gpu=True,
            gpu_memory=24 * 1024**3,
            available_memory=64 * 1024**3,
            **how,
        )
    assert sizes["2-D"][0] == 1
    assert sizes["joined"][0] == sizes["3-D"][0] == 60
    assert sizes["joined"][1] > 2 * sizes["3-D"][1]
