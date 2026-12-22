# The end of a single run: the objects' values in the labels' metadata, the
# store checked, and report.html. A multi run does it once, after its
# relations (run_multi.py). Never fails the run: the labels are done by then.

rule report:
    input:
        f"{RUN}/labels.done",
    output:
        touch(f"{RUN}/report.done"),
    params:
        work_dir=WORK,
        image=IMAGE,
    log:
        f"{LOGS}/report.log",
    script:
        "../scripts/finish.py"
