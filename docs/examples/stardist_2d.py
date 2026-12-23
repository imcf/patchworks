"""StarDist on a 3-D z-stack: each plane segmented, then the planes joined."""

from patchworks import tile_process
from patchworks.plugins.stardist import stardist_fn

IMAGE = "image.zarr"
OUTPUT = "nuclei.zarr"
CHANNEL = 0

tile_process(
    IMAGE,
    stardist_fn("2D_versatile_fluo"),
    channel=CHANNEL,
    tile_shape=(32, 1024, 1024),
    overlap=(0, 48, 48),
    write_to=OUTPUT,
    progress=True,
)
