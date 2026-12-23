"""The StarDist plugin, with a stand-in for its models (no TensorFlow)."""

import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")


@pytest.fixture
def sd(monkeypatch):
    """The plugin with fake `stardist` and `tensorflow` modules.

    The models label what is above 0.5 of the scaled range, and record what
    they were given in `sd.seen`.
    """
    from scipy.ndimage import label

    import patchworks.plugins.stardist as plugin

    seen = []

    class Fake:
        n_dim = 2
        channels = 1

        def __init__(self, config=None, name=None, basedir=None):
            self.name = str(Path(basedir or "") / name)
            self.config = types.SimpleNamespace(
                n_dim=self.n_dim,
                n_channel_in=self.channels,
                train_batch_size=4,
                train_patch_size=(64,) * self.n_dim,
            )

        @classmethod
        def from_pretrained(cls, name):
            return cls(name=name)

        def predict_instances(self, img, **kwargs):
            seen.append({"model": self, "image": img, **kwargs})
            return label(img > 0.5)[0], {}

    models = types.ModuleType("stardist.models")
    models.StarDist2D = Fake
    models.StarDist3D = type("Fake3D", (Fake,), {"n_dim": 3})
    package = types.ModuleType("stardist")
    package.models = models
    tf = types.ModuleType("tensorflow")
    tf.config = types.SimpleNamespace(list_physical_devices=lambda kind: [])
    for name, module in (
        ("stardist", package),
        ("stardist.models", models),
        ("tensorflow", tf),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(plugin, "_model_cache", {})
    plugin.seen = seen
    yield plugin
    del plugin.seen


def _stack():
    """Two objects through four planes, and another after an empty one."""
    img = np.full((6, 40, 40), 100, "uint16")
    img[:3, 4:12, 4:12] = 900
    img[1:3, 20:30, 20:30] = 900
    img[4:, 4:12, 4:12] = 900
    return img


def test_a_2d_model_joins_the_planes_of_a_stack(sd):
    fn = pickle.loads(pickle.dumps(sd.stardist_fn(intensity_range=(100, 900))))
    labels = fn(_stack())
    assert labels.shape == (6, 40, 40) and labels.dtype == np.int32
    assert len(sd.seen) == 6 and sd.seen[0]["image"].shape == (40, 40)
    assert sd.seen[0]["image"].max() == 1  # the image's range, not the tile's
    assert len(np.unique(labels)) - 1 == 3
    assert labels[0, 5, 5] == labels[2, 5, 5] != labels[4, 5, 5]
    # A 2-D image stays 2-D
    assert fn(_stack()[1]).shape == (40, 40)


def test_a_3d_model_gets_the_stack_and_the_settings(sd):
    fn = sd.stardist_fn("3D_demo", prob_thresh=0.3, nms_thresh=0.2, scale=2)
    img = np.tile(_stack(), (1, 8, 8))
    assert fn(img).shape == img.shape
    (call,) = sd.seen
    assert call["image"].shape == img.shape
    assert call["prob_thresh"] == 0.3 and call["nms_thresh"] == 0.2
    assert call["scale"] == [2.0, 2.0, 2.0]
    # 12 planes and 640 pixels once zoomed, in patches of 64 * 4 ** (1/3)
    assert call["n_tiles"] == (1, 7, 7)
    with pytest.raises(ValueError, match="3-D model and the image is 2-D"):
        fn(img[0])


def test_a_tile_with_nothing_in_it(sd):
    empty = np.full((3, 20, 20), 7, "uint16")
    assert not sd.stardist_fn()(empty).any()
    assert sd.seen == []


def test_a_model_trained_on_your_own_crops(sd, tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"n_dim": 3}))
    sd.fetch_model(str(folder))
    model = sd._model_cache[str(folder)]
    assert model.n_dim == 3 and model.name == str(folder)


def test_what_it_refuses(sd):
    with pytest.raises(ValueError, match="neither a pretrained one"):
        sd.fetch_model("nope")
    with pytest.raises(ValueError, match="one channel"):
        sd.stardist_fn()(np.zeros((2, 3, 8, 8)))
    with pytest.raises(ValueError, match="stitch_threshold"):
        sd.stardist_fn(stitch_threshold=0)
    sys.modules["stardist.models"].StarDist2D.channels = 3
    with pytest.raises(ValueError, match="takes 3 channels"):
        sd.fetch_model("2D_demo")


def test_missing_stardist_says_how_to_get_it(monkeypatch):
    import patchworks.plugins.stardist as plugin

    monkeypatch.setitem(sys.modules, "stardist", None)
    monkeypatch.setattr(plugin, "_model_cache", {})
    with pytest.raises(ImportError, match="-e stardist"):
        plugin.fetch_model()
