"""patchworks — tiled processing for any image, any function.

Process arbitrarily large images by splitting them into overlapping tiles,
running any callable on each tile, and stitching the results back into globally
consistent labels.

📖 **Full documentation, guides and tutorials:**
<https://imcf.one/patchworks/>

Quick start
-----------
>>> from patchworks import tile_process  # doctest: +SKIP
>>>
>>> def my_fn(tile):  # doctest: +SKIP
...     from skimage.filters import threshold_otsu
...     from skimage.measure import label
...     return label(tile > threshold_otsu(tile)).astype("int32")
>>>
>>> result = tile_process("image.zarr", my_fn, write_to="labels.zarr")  # doctest: +SKIP

With Cellpose:

>>> from patchworks.plugins.cellpose import cellpose_fn  # doctest: +SKIP
>>> fn = cellpose_fn("cyto3", gpu=True, diameter=30)  # doctest: +SKIP
>>> tile_process("image.zarr", fn, tile_shape=(1, 2048, 2048),  # doctest: +SKIP
...              overlap=20, write_to="labels.zarr", progress=True)
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from ._autotune import object_f1, suggest_overlap
from ._chunks import (
    auto_overlap,
    auto_tile_shape,
    auto_tile_shape_cellpose,
    cpu_allocation,
    safe_worker_count,
)
from ._cluster import make_local_cluster
from ._core import tile_process
from ._distributed import (
    create_stage,
    normalize_overlap,
    spatial_tiles,
    stage_tile,
)
from ._io import (
    auto_empty_threshold,
    compression,
    estimate_empty_tiles,
    load_ome_zarr,
    set_compression,
)
from ._merge import capped_output_chunks, merge_tile_labels
from ._occupancy import (
    block_for_tile,
    build_occupancy_map,
    occupancy_path,
    tile_occupancy,
)
from ._postprocess import (
    absorb_fragments,
    dilate_labels,
    fill_holes,
    join_planes,
    open_labels,
)
from ._intensity import intensity_range
from ._provenance import provenance, read_provenance
from ._relabel import relabel_sequential_array, relabel_sequential_zarr
from ._relations import label_relations, label_relations_many
from ._review import Review
from ._seams import seam_report
from ._compare import compare_runs
from ._tracks import track, track_objects
from ._truth import score_crops, score_labels, write_crops
from ._tables import (
    compute_table,
    measure_objects,
    read_table,
    relate_tables,
)
from ._volume_filter import (
    filter_labels_by_size,
    max_voxels_for_volume,
    min_voxels_for_volume,
    voxel_volume,
)

try:
    __version__ = _pkg_version("patchworks")
except PackageNotFoundError:  # not installed (e.g. running from a checkout)
    __version__ = "0+unknown"
__all__ = [
    "tile_process",
    "merge_tile_labels",
    "capped_output_chunks",
    "auto_overlap",
    "auto_tile_shape",
    "auto_tile_shape_cellpose",
    "cpu_allocation",
    "safe_worker_count",
    "load_ome_zarr",
    "estimate_empty_tiles",
    "auto_empty_threshold",
    "compression",
    "set_compression",
    "block_for_tile",
    "build_occupancy_map",
    "occupancy_path",
    "tile_occupancy",
    "make_local_cluster",
    "relabel_sequential_array",
    "relabel_sequential_zarr",
    "label_relations",
    "label_relations_many",
    "measure_objects",
    "compute_table",
    "read_table",
    "relate_tables",
    "Review",
    "seam_report",
    "suggest_overlap",
    "object_f1",
    "compare_runs",
    "track",
    "track_objects",
    "score_crops",
    "score_labels",
    "write_crops",
    "intensity_range",
    "provenance",
    "read_provenance",
    "normalize_overlap",
    "spatial_tiles",
    "create_stage",
    "stage_tile",
    "absorb_fragments",
    "dilate_labels",
    "fill_holes",
    "join_planes",
    "open_labels",
    "filter_labels_by_size",
    "min_voxels_for_volume",
    "max_voxels_for_volume",
    "voxel_volume",
]
