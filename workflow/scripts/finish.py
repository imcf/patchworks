"""The end of a run: values, validation, and the report.

After every relation, and before the store is packed, so the bundle holds
what is written here:

1. each object's values into its label image's metadata, for napari: the
   merge wrote them before the relations existed, so without parents,
   children or positions;
2. the store checked against the OME-Zarr spec (`patchworks validate`);
3. the results on one page, `<work_dir>/report.html`.

A single run does it too, as its last rule (rules/report.smk).

Usage (called by run_multi.py, as its own job under --profile):
    python scripts/finish.py --work-dir /path --image-store /path/image.zarr

Nothing here can undo the run: a step that fails is reported and the others
go on, and the exit status is 1 only then.
"""

import argparse
from pathlib import Path


def finish(work_dir: str, image_store: str) -> bool:
    """Do the three steps on a finished store.

    Parameters
    ----------
    work_dir : str
        The run's work_dir, where the report goes.
    image_store : str
        Its `image.zarr`.

    Returns
    -------
    bool
        Whether every step went through and the store is valid.
    """
    from patchworks._properties import write_label_properties
    from patchworks._report import run_report
    from patchworks._review import Review
    from patchworks._validate import validate
    from patchworks.plugins.napari import _inner_label_names

    ok = True
    try:
        review = Review(image_store)
        for name in _inner_label_names(image_store):
            print(
                "[finish] "
                + write_label_properties(image_store, name, review=review),
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001 - the next steps still count
        ok = False
        print(f"[finish] ERROR: objects' values not written: {exc}", flush=True)
    try:
        findings, _, checked = validate(image_store)
        for finding in findings:
            print(f"[finish] {finding}", flush=True)
        errors = sum(f.error for f in findings)
        ok = ok and not errors
        print(
            f"[finish] store: {errors} error(s), "
            f"{len(findings) - errors} warning(s)"
            + ("" if checked else " (the OME-Zarr spec was not checked)"),
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[finish] ERROR: store not checked: {exc}", flush=True)
    try:
        out = run_report(image_store, Path(work_dir) / "report.html")
        print(f"[finish] report: {out}", flush=True)
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[finish] ERROR: no report: {exc}", flush=True)
    return ok


def main() -> int:
    """Run the steps from the command line (see `--help`).

    Returns
    -------
    int
        1 when a step failed or the store is not valid.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--image-store", required=True)
    args = parser.parse_args()

    from _pw import start_log

    start_log(str(Path(args.work_dir) / "logs" / "finish.log"))
    return 0 if finish(args.work_dir, args.image_store) else 1


if "snakemake" in globals():  # the `report` rule
    from _pw import start_log

    start_log(snakemake.log[0])  # noqa: F821  # ty: ignore[unresolved-reference]
    finish(
        snakemake.params.work_dir,  # noqa: F821  # ty: ignore[unresolved-reference]
        snakemake.params.image,  # noqa: F821  # ty: ignore[unresolved-reference]
    )
elif __name__ == "__main__":
    raise SystemExit(main())
