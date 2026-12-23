# StarDist

[StarDist](https://github.com/stardist/stardist) gives every object a
star-convex shape, so touching nuclei come out whole and apart. It suits
nuclei and other round objects, not cells with long arms or cilia.

## In Python

```python
from patchworks import tile_process
from patchworks.plugins.stardist import stardist_fn

tile_process(
    "image.zarr",
    stardist_fn(),  # 2D_versatile_fluo: nuclei in fluorescence
    channel=0,
    tile_shape=(32, 1024, 1024),
    overlap=(0, 48, 48),
    write_to="nuclei.zarr",
    progress=True,
)
```

`pip install "patchworks[stardist]"` installs it, with TensorFlow.

## On the cluster

```yaml
label_name: "nuclei"
channel: 0
overlap: [4, 48, 48]
method: "custom"
custom:
  module: "patchworks.plugins.stardist"
  kwargs:
    model: "2D_versatile_fluo"
    # prob_thresh: 0.4      # lower finds more; default: the model's own
    # nms_thresh: 0.3       # higher keeps more overlapping nuclei
    # stitch_threshold: 0.3 # 2-D models: overlap needed between planes
    # scale: 0.5            # nuclei much larger than the model's
```

```bash
pixi run -e stardist fetch nuclei.yaml        # the model, once, on the login node
pixi run -e stardist slurm --configfile nuclei.yaml
```

In the launcher, choose *StarDist* as the method; it suggests the
environment. StarDist and Cellpose are in different environments, and a run
has one: to have both in one store, run their configs one after the other,
each in its environment, with the same `work_dir`.

## Which model

| Model | For |
| --- | --- |
| `2D_versatile_fluo` | the default: each plane is segmented, then the planes are joined |
| `2D_paper_dsb2018` | the same kind of nuclei, a smaller training set |
| `3D_demo` | 3-D, but trained on simulated nuclei only: try it, do not count on it |
| a folder | your own model, 2-D or 3-D |

Nuclei right on top of each other can be joined by a 2-D model; raise
`stitch_threshold`, or train a 3-D one.
[Compare](../guide/review.md#which-method-is-best-on-my-images) them with
Cellpose on your own image first.

## Train it on your own nuclei

Cut some blocks, correct every nucleus in them, and train:

```bash
patchworks crops image.zarr nuclei --out truth/ --number 8 --size 128 --depth 24
```

```python
from pathlib import Path

import numpy as np
from csbdeep.utils import normalize
from stardist import Rays_GoldenSpiral, calculate_extents
from stardist.models import Config3D, StarDist3D
from tifffile import imread

masks = sorted(Path("truth").glob("*_masks.tif"))
X = [normalize(imread(str(p).replace("_masks", ""))) for p in masks]
Y = [imread(p).astype("int32") for p in masks]

extents = calculate_extents(Y)
anisotropy = tuple(np.max(extents) / extents)
config = Config3D(
    rays=Rays_GoldenSpiral(96, anisotropy=anisotropy),
    anisotropy=anisotropy,
    grid=tuple(1 if a > 1.5 else 2 for a in anisotropy),
    train_patch_size=(16, 96, 96),  # at most the crops' size
    train_batch_size=2,
    train_tensorboard=False,
)
model = StarDist3D(config, name="my_nuclei_3d", basedir="models")
model.train(X[1:], Y[1:], validation_data=(X[:1], Y[:1]), epochs=100)
model.optimize_thresholds(X[:1], Y[:1])
```

Give the model's folder in the config: `model: "/path/to/models/my_nuclei_3d"`.
Judge it on crops it was not trained on (`--seed 1`, another folder).
