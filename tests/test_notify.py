"""Tests for email notification.

The governing rule: a notification must never be able to fail a run. Delivery
is best-effort on someone else's mail infrastructure, and a pipeline that
segmented correctly must not report failure because an SMTP host was down.
"""

import pytest

from patchworks._notify import done_message, log_tail, send, slurm_mail_extra


def test_no_address_means_no_mail_and_no_error():
    """The default state is "unconfigured", which must be completely silent."""
    assert send(None, "subject", "body") is False
    assert send("", "subject", "body") is False
    assert slurm_mail_extra(None) == ""
    assert slurm_mail_extra("") == ""


def test_slurm_mail_extra_maps_events_to_slurm_types():
    """Config words map to SLURM's BEGIN/END/FAIL, in a stable order."""
    assert (
        slurm_mail_extra("me@x.org")
        == "--mail-type=END,FAIL --mail-user=me@x.org"
    )
    assert (
        slurm_mail_extra("me@x.org", ["error"])
        == "--mail-type=FAIL --mail-user=me@x.org"
    )
    # Order comes from SLURM's lifecycle, not from however the config listed it.
    assert slurm_mail_extra(
        "me@x.org", ["error", "start", "finish"]
    ) == slurm_mail_extra("me@x.org", ["start", "finish", "error"])


def test_retried_attempts_mail_only_what_matters():
    """Each attempt is its own SLURM job: a failure Snakemake retries is
    not worth a mail, nor is each retry's start."""
    events = ["start", "finish", "error"]
    first = slurm_mail_extra("me@x.org", events, attempt=1, retries=2)
    assert first == "--mail-type=BEGIN,END --mail-user=me@x.org"
    second = slurm_mail_extra("me@x.org", events, attempt=2, retries=2)
    assert second == "--mail-type=END --mail-user=me@x.org"
    last = slurm_mail_extra("me@x.org", events, attempt=3, retries=2)
    assert last == "--mail-type=END,FAIL --mail-user=me@x.org"
    # Nothing left to mail: no option at all.
    assert slurm_mail_extra("me@x.org", ["error"], attempt=1, retries=2) == ""


def test_a_misspelled_event_is_rejected_up_front():
    """Better a named error before submission than silently no mail.

    The value ends up in an sbatch argument, where a typo would otherwise
    either be ignored or fail every job at submission time.
    """
    with pytest.raises(ValueError, match="notify_events"):
        slurm_mail_extra("me@x.org", ["finished"])  # not "finish"


def test_delivery_failure_is_swallowed(monkeypatch):
    """An unreachable transport returns False rather than raising.

    This is the property that keeps a mail problem from turning a successful
    six-hour run into a failed one.
    """
    import patchworks._notify as notify

    monkeypatch.setattr(notify.shutil, "which", lambda *a, **k: None)

    def _boom(*args, **kwargs):
        raise OSError("no route to host")

    monkeypatch.setattr("smtplib.SMTP", _boom)
    assert send("me@x.org", "subject", "body") is False


def test_log_tail_quotes_the_end_and_survives_a_missing_file(tmp_path):
    """The tail is what makes a failure mail actionable."""
    p = tmp_path / "step.log"
    p.write_text("\n".join(f"line {i}" for i in range(200)))
    tail = log_tail(p, lines=5)
    assert tail.splitlines() == [f"line {i}" for i in range(195, 200)]

    # A missing or empty log must produce a note, not an exception -- this
    # runs inside an error handler, where raising would mask the real failure.
    assert "could not read" in log_tail(tmp_path / "nope.log")
    (tmp_path / "empty.log").write_text("")
    assert "empty" in log_tail(tmp_path / "empty.log")


def test_failing_step_reads_the_rule_from_snakemakes_log(tmp_path):
    """The failing rule must come from Snakemake, not from log timestamps.

    Guessing by mtime named the wrong step in the most common case: a
    `segment` failure leaves prepare.log the newest of the sequential steps,
    so the failure mail quoted a log that had *succeeded*.
    """
    from patchworks._notify import failing_step

    log = tmp_path / "sm.log"
    log.write_text(
        "Building DAG of jobs...\n"
        "[Wed Jul 30 11:17:20 2026]\n"
        "Error in rule segment:\n"
        "    jobid: 812\n"
        "    output: seg/203.done\n"
        "    log: /w/nuclei_labels/logs/segment/203.log (check log file(s))\n"
    )
    assert failing_step(log) == (
        "segment",
        "/w/nuclei_labels/logs/segment/203.log",
    )


def test_failing_step_accepts_snakemakes_list_log(tmp_path):
    """Snakemake 8+ passes `log` as a list, not a bare path.

    `LoggerManager.get_logfile()` returns `List[str]`, and that's what
    the `log` variable inside `onerror:` actually is. `Path(a_list)` raises
    `TypeError`, which the old code caught and turned into `(None, None)` --
    so this path was *always* silently falling back to the mtime guess it
    was written to replace, on every real failure.
    """
    from patchworks._notify import failing_step

    log = tmp_path / "sm.log"
    log.write_text(
        "Error in rule segment:\n"
        "    jobid: 69\n"
        "    output: seg/61.done\n"
        "    log: /w/nuclei_labels/logs/segment/61.log (check log file(s))\n"
    )
    expected = ("segment", "/w/nuclei_labels/logs/segment/61.log")
    assert failing_step([str(log)]) == expected
    assert failing_step((str(log),)) == expected
    assert failing_step([]) == (None, None)


def test_failing_step_degrades_quietly(tmp_path):
    """It runs inside an error handler, so it must never raise itself."""
    from patchworks._notify import failing_step

    assert failing_step(None) == (None, None)
    assert failing_step(tmp_path / "missing.log") == (None, None)
    clean = tmp_path / "ok.log"
    clean.write_text("Building DAG of jobs...\n3 of 3 steps (100%) done\n")
    assert failing_step(clean) == (None, None)


def test_done_mail_says_what_the_run_made():
    """A convert-only run must not announce labels it never wrote."""
    where = {
        "work": "/w",
        "image": "/w/image.zarr",
        "occupancy": "/w/image.occupancy.zarr/0",
        "label_name": "cells",
    }
    subject, body = done_message([], **where)  # the default: the labels
    assert subject == "[patchworks] done: cells in /w"
    assert "/w/image.zarr/labels/cells" in body

    subject, body = done_message(
        ["/w/image.zarr/zarr.json", "/w/image.occupancy.zarr/0/zarr.json"],
        **where,
    )
    assert subject == "[patchworks] converted: /w/image.zarr"
    assert "no segmentation ran" in body and "labels" not in body
    assert "occupancy map : /w/image.occupancy.zarr/0" in body

    subject, _ = done_message(["/w/cells/labels.done"], **where)
    assert subject == "[patchworks] done: cells in /w"


def test_slurm_mail_extra_rejects_injection_and_options():
    """Whitespace, newlines, shell metacharacters, and leading '-' raise ValueError."""
    for bad in (
        "a@b.com --partition=gpu",
        "-x@b.com",
        "a@b.com\n--foo",
        "a@b.com;id",
    ):
        with pytest.raises(ValueError, match="notify_email"):
            slurm_mail_extra(bad)
