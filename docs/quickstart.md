# Quick start: your first run

Segment one image on a SLURM cluster, from a web form: the short path.

## What you need

- An account on a SLURM cluster with GPUs, and its password (or SSH key).
- Your image on the cluster: `.czi`, `.lif`, `.nd2`, `.ims`, OME-TIFF or
  `.zarr`.
- A folder on the cluster for the results (the `work_dir`).

## Set up once

Someone (you or your admin) does this once per cluster: install the
workflow there and pin the cluster in the launcher. It is the first section
of the [launcher guide](guide/launcher.md#set-up-once-per-cluster); do not
repeat it per image. Then, on your computer:

```bash
cd patchworks/workflow/launcher
pixi run start            # opens http://localhost:8501
```

## Run

1. **Connect.** In the sidebar pick the cluster `preset`, enter your
   `username` and `password`, press **Connect**. The workflow folder is
   found by itself (the sidebar says "Snakefile found").
2. **1 · Configure.** Leave *One segmentation* selected.
    - *Image*: choose the `input image` and the `work_dir (results)` with
      their folder buttons.
    - *Segmentation*: set `label_name` (the name of your result, e.g.
      `cells`) and `channel` (the one to segment, counting from 0). Method
      `cellpose` is the default: pick `cellpose.model` (for example
      `cyto3`) and `cellpose.diameter (0 = estimate)` in pixels.
    - Turn `cellpose.do_3D` off if your image is 2-D.
    - Leave tiling and everything else as it is.
3. **Check.** At the bottom, the form lists anything still missing. When it
   says "The config is complete", go on.
4. **2 · Plan & launch.** Leave the *Environment* it suggests.
    Optional, to check before spending GPU hours: choose `Convert only`,
    press **Launch**, wait until it is done, then press **Check and plan**
    (it shows the tiles, the GPU jobs and the size of the result); *Try it
    on a GPU* draws a few segmented tiles to judge your diameter by.
5. **Launch.** Choose `Everything` and the run mode
   `Submit — controller as a SLURM job (recommended)`, then press
   **Launch**. `Dry run` first if you only want to see the steps. You can
   close the browser.

## Follow it and see the result

In **3 · Jobs** each launch shows its state, its progress per
segmentation, and a log (auto-refresh is on). When it is done the results
appear there: object counts and a seam report.

Everything is written under `work_dir`:

- `image.zarr/labels/<label_name>`: your labels, stored with the image;
- `image.zarr/labels/<label_name>/table`: one row per object;
- `image.zarr.zip`: the whole store in one file.

To look at it, press **View in Neuroglancer** in the job's results, or open
the store in napari with the commands under **Look at it**.

## If something goes wrong

- A step that failed is listed under "Failed", with the line of its log
  that says why and what to do; its `log` button shows the end of the log.
- **Relaunch** (or **Launch** with the same settings) resumes where the run
  stopped: finished steps are not redone. After a killed run, press
  **Unlock** first.
- A finished segmentation is not redone after you change a setting: delete
  its folder in `work_dir` to redo it.
- More causes: [launcher](guide/launcher.md#troubleshooting) and
  [cluster](guide/snakemake.md#troubleshooting) troubleshooting.

!!! tip "Next"
    - Every field of the form: [Web launcher](guide/launcher.md)
    - Configs, resources, several segmentations: [Cluster workflow](guide/snakemake.md)
    - The settings that matter most: [Options worth knowing](guide/snakemake.md#options-worth-knowing)
    - How big images are cut and stitched: [Tiling](guide/tiling.md), [Merging](guide/merging.md)
