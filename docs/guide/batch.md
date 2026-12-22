# Many images, conditions and time series

One set of settings, run on every image of an experiment.

## Run a batch

Write the settings once, as for a single image (a run config or a
[multi config](snakemake.md#several-segmentations-and-their-relations)), and
a batch file naming the images:

```yaml
config: my_multi.yaml          # its input and work_dir are not used
output: /data/results          # a folder per image
at_once: 2                     # images running at the same time (default 1)
images:
- input: /data/day3/*.czi
  group: day 3                 # the condition, for the comparison
- input: /data/day18/*.czi
  group: day 18
- /data/one_more.czi
```

```bash
pixi run batch my_batch.yaml -n                          # list, and dry-run the first
pixi run batch my_batch.yaml --profile profile/slurm
pixi run batch my_batch.yaml --status                    # a line per image
```

- Each image gets `<output>/<file name>/`, with everything a run of its own
  makes: `image.zarr`, the workbooks, `report.html`. Its configs are in
  `config/` there, its output in `batch.log`.
- **An image that fails does not stop the others.** The same command again
  runs the failed ones, and those added to the list since; finished images
  are skipped (`--again` goes through them too, e.g. to rewrite their
  workbooks after a review). `--only 'day3*'` picks images by name.
- Two files of the same name need a `name`: `name: "{folder}_{name}"`.
- Images stored as folders of TIFF planes (`sequence_pattern`): name the
  folders, `input: /data/planes/*`.

In the [launcher](launcher.md), choose **Many images** under *what to run*.

## Compare images

At the end of a batch, `<output>/compare.html` shows every measure (objects,
median volume and length, nuclei per cell...) with a dot per image and a
column per condition; `compare.csv` has the values. For runs made one by one:

```bash
patchworks compare "day 3=/data/results_d3" "day 18=/data/results_d18" --out figures/
```

A path is an `image.zarr`, a run's `work_dir`, or a folder of them. The
review's decisions are applied, so run it again after reviewing.

**The image is the unit**, not the object: the cells of one image are not
independent samples, and thousands of them make any difference between two
images look significant. Test on `compare.csv`, one row per image, or per
animal if several images come from one.

## Time series

A movie is segmented one timepoint at a time, each as an image of its own:

```yaml
images:
- input: /data/movie.nd2
  timepoints: all              # or a list: [0, 1, 2]
```

The timepoints are in `<output>/movie/t0000/`, `t0001/`... Then the objects
are followed from one to the next, into `<output>/movie/tracks_<labels>.csv`:
a row per object and timepoint, with its `track_id`, position (µm) and
volume.

- Objects are linked by their centroids, all at once so that neighbours are
  not swapped, up to a `max_distance`: by default their own median diameter.
  **Objects that move farther than that between two timepoints cannot be
  followed this way**: image faster.
- An object missing from one timepoint is still followed (`gap: 1`).
- `parent_track` names the likely mother of an object that appears beside
  one that divided: both smaller than it was. A suggestion to check, not a
  lineage; the mother's track goes on as the other daughter.

Set them in the batch file (`track: {max_distance: 5, gap: 1}`, or
`track: false`), or follow again, without segmenting, with

```bash
patchworks track /data/results/movie --labels cells --max-distance 5
```

To see them in napari:

```python
import pandas as pd
t = pd.read_csv("tracks_cells.csv")
viewer.add_tracks(t[["track_id", "timepoint", "z", "y", "x"]])
```

To segment a single timepoint in an ordinary run, set `timepoint: 0`.
