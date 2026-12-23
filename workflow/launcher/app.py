"""Streamlit launcher for the patchworks Snakemake workflow.

Connects to a cluster over SSH, builds a run config through a form, shows
what Snakemake will *actually* run with (the uploaded file merged over the
cluster copy's config.yaml), and submits the workflow -- by default with the
Snakemake controller itself running as a small SLURM job. Jobs are recorded
on the cluster, so the Jobs tab finds them again after a reload.

Usage:
    pixi run start          # or: pip install -r requirements.txt
                            #     streamlit run app.py

The logic lives in launcher_core.py (no UI, tested); this file is the UI.
See README.md for the security model before sharing a deployment.
"""

from __future__ import annotations

import io
import json
import logging
import re
import secrets
import shlex
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import paramiko
import streamlit as st
import yaml

import launcher_core as core
from help_text import HELP

st.set_page_config(
    page_title="patchworks launcher",
    page_icon=":material/grid_view:",
    layout="wide",
)

# While a part of the page re-runs (the Jobs tab's auto-refresh), Streamlit
# fades what it shows until redrawn: keep it readable and usable instead.
st.markdown(
    "<style>[data-stale='true']{opacity:1 !important;transition:none "
    "!important;}</style>",
    unsafe_allow_html=True,
)

CLUSTERS = core.load_clusters(Path(__file__).with_name("clusters.yaml"))


# ---------------------------------------------------------------------------
# SSH
# ---------------------------------------------------------------------------


# Why a connection dropped, in the terminal the launcher runs in: what it
# was doing and what SSH said. The page only says "log in again".
_log = logging.getLogger("patchworks.launcher")
if not _log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s: %(message)s")
    )
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)


def _log_lost(transport, doing: str, why: str = "") -> None:
    """Log why the SSH connection was lost; never fails itself.

    Parameters
    ----------
    transport : paramiko.Transport or None
        The connection's transport, for its own error.
    doing : str
        What was being done, for the message.
    why : str, optional
        The command's own error, if any.
    """
    # Never let the diagnostic itself fail.
    try:
        reason = transport.get_exception() if transport is not None else None
    except Exception:  # noqa: BLE001
        reason = None
    _log.warning(
        "SSH connection lost while %s: %s%s",
        doing,
        why or "(no error from the command)",
        f"; the connection's own error: {reason!r}" if reason else "",
    )


# A reload (F5) starts a new Streamlit session, which knew nothing of the
# connection and asked for the password again. Open connections are kept in
# this process instead, each under a random token put in the page's address
# (?pw=...): a reload of that address, from the same computer, finds its
# connection again. Dropped after this long unused.
_RESUME_PARAM = "pw"
_RESUME_IDLE = 8 * 3600


@st.cache_resource
def _connections() -> dict[str, dict]:
    """token -> {"client", "target", "preset", "ip", "used"}: every open
    connection of this launcher process."""
    return {}


# What the cluster was asked once per connection (slow: sacctmgr, a Python
# import), kept with the connection so a reload does not ask again.
_CONNECTION_CACHE = ("cluster_info", "cellpose_models")


def _cache_with_connection(key: str) -> None:
    """Keep a session value with the connection, for a reload to restore.

    Parameters
    ----------
    key : str
        The `st.session_state` key.
    """
    entry = _connections().get(st.session_state.get("resume_token", ""))
    if entry is not None and key in st.session_state:
        entry.setdefault("cache", {})[key] = st.session_state[key]


def _viewer_ip() -> str | None:
    """The browser's address, as Streamlit has it (None when it does not)."""
    ip = getattr(st.context, "ip_address", None)
    return ip if isinstance(ip, str) else None


def _remember_connection(client, target: str, reopen=None) -> None:
    """Keep *client* for reloads of this page, and drop stale ones.

    Parameters
    ----------
    client : paramiko.SSHClient
        The open connection.
    target : str
        `user@host:port`, shown when it is restored.
    reopen : callable, optional
        Opens another connection with the same log-in: the Neuroglancer
        tunnel's own.
    """
    now = time.time()
    kept = _connections()
    for token, entry in list(kept.items()):
        transport = entry["client"].get_transport()
        if now - entry["used"] > _RESUME_IDLE or not (
            transport and transport.is_active()
        ):
            entry["reopen"] = None
            entry["client"].close()
            kept.pop(token, None)
    token = secrets.token_urlsafe(24)
    kept[token] = {
        "client": client,
        "target": target,
        "preset": {},
        "ip": _viewer_ip(),
        "used": now,
        "reopen": reopen,
    }
    st.session_state["resume_token"] = token
    st.query_params[_RESUME_PARAM] = token


def _forget_resume(close: bool = False) -> None:
    """This page's connection is no longer to be found by a reload.

    Parameters
    ----------
    close : bool, optional
        Also close the connection (default False).
    """
    entry = _connections().pop(st.session_state.pop("resume_token", ""), None)
    if entry is not None:
        entry["reopen"] = None
        if close:
            entry["client"].close()
    try:
        st.query_params.pop(_RESUME_PARAM, None)
    except Exception:  # noqa: BLE001 - outside the page's thread
        pass


def _resume_connection() -> None:
    """After a reload: take back this page's connection, if it is open."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        return  # a worker thread: nothing of the page to read
    if st.session_state.get("disconnected"):
        return
    token = st.query_params.get(_RESUME_PARAM)
    entry = _connections().get(token) if token else None
    if entry is None:
        return
    transport = entry["client"].get_transport()
    if (
        entry["ip"] != _viewer_ip()
        or time.time() - entry["used"] > _RESUME_IDLE
        or not (transport and transport.is_active())
    ):
        return
    entry["used"] = time.time()
    st.session_state.update(
        ssh_client=entry["client"],
        ssh_target=entry["target"],
        preset=entry["preset"],
        resume_token=token,
        **entry.get("cache", {}),
    )
    _guess_workflow_dir()


def get_client() -> paramiko.SSHClient | None:
    """The session's SSH connection; None (log in again) once it dropped."""
    if st.session_state.get("ssh_client") is None:
        _resume_connection()
    client = st.session_state.get("ssh_client")
    transport = client.get_transport() if client is not None else None
    if client is not None and (transport is None or not transport.is_active()):
        _log_lost(transport, "the page was redrawn")
        for key in ("ssh_client", "sftp"):
            st.session_state.pop(key, None)
        st.session_state["connection_lost"] = True
        _forget_resume()
        return None
    if client is not None and st.session_state.get("resume_token"):
        entry = _connections().get(st.session_state["resume_token"])
        if entry is not None:
            entry["used"] = time.time()
    return client


def _open_ssh(
    host,
    port,
    username,
    password,
    fingerprints,
    allow_unverified,
    use_keys=False,
):
    """Open an SSH connection to the cluster (nothing kept).

    Parameters
    ----------
    host : str
        The login node.
    port : int
        Its SSH port.
    username : str
        The cluster account.
    password : str
        The password typed; with *use_keys*, the key's passphrase, if any.
    fingerprints : list of str
        The host key fingerprints pinned for the cluster.
    allow_unverified : bool
        Accept any host key when none is pinned.
    use_keys : bool, optional
        Use the keys and agent `ssh` itself would use, not a password.

    Returns
    -------
    paramiko.SSHClient
    """
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(
        core.make_host_key_policy(fingerprints, allow_unverified)
    )
    if use_keys:
        client.connect(
            host,
            port=port,
            username=username,
            passphrase=password or None,
            timeout=15,
            look_for_keys=True,
            allow_agent=True,
        )
    else:
        client.connect(
            host,
            port=port,
            username=username,
            password=password,
            timeout=15,
            # Only the password typed here: no key or agent unless asked.
            look_for_keys=False,
            allow_agent=False,
        )
    return client


def connect(
    host,
    port,
    username,
    password,
    fingerprints,
    allow_unverified,
    use_keys=False,
):
    """Open the SSH connection.

    Parameters
    ----------
    host : str
        The login node.
    port : int
        Its SSH port.
    username : str
        The cluster account.
    password : str
        The password typed; with *use_keys*, the key's passphrase, if any.
    fingerprints : list of str
        The host key fingerprints pinned for the cluster.
    allow_unverified : bool
        Accept any host key when none is pinned.
    use_keys : bool, optional
        Use the keys and agent `ssh` itself would use, not a password.

    Returns
    -------
    paramiko.SSHClient
    """
    client = _open_ssh(
        host, port, username, password, fingerprints, allow_unverified, use_keys
    )
    # A keepalive every 30 s: firewalls drop an idle connection, and the
    # page sits idle while you fill in the form.
    client.get_transport().set_keepalive(30)
    st.session_state["ssh_client"] = client
    st.session_state["ssh_target"] = f"{username}@{host}:{port}"
    st.session_state.pop("connection_lost", None)
    # The same log-in again, for the Neuroglancer tunnel's own connection
    # (kept in this process's memory with the connection, never on disk).
    reopen = partial(
        _open_ssh,
        host,
        port,
        username,
        password,
        fingerprints,
        allow_unverified,
        use_keys,
    )
    _remember_connection(client, st.session_state["ssh_target"], reopen)
    _guess_workflow_dir()


def _remember_preset(preset: dict) -> None:
    """The cluster preset of this connection, for a reload to restore.

    Parameters
    ----------
    preset : dict
        The cluster preset in use.
    """
    st.session_state["preset"] = preset
    entry = _connections().get(st.session_state.get("resume_token", ""))
    if entry is not None:
        entry["preset"] = preset


def _guess_workflow_dir() -> None:
    """The workflow folder used last time, else a clone in the home folder
    (the usual place): fill it in if found."""
    sftp = get_sftp()
    for guess in (
        core.load_settings().get("wf_dir"),
        core.join_remote(sftp.normalize("."), "patchworks/workflow"),
    ):
        try:
            if guess:
                sftp.stat(f"{guess}/Snakefile")
                st.session_state["wf_dir__picked"] = guess
                break
        except OSError:
            continue


def get_sftp() -> paramiko.SFTPClient:
    """One SFTP channel per session, reopened if the server closed it."""
    sftp = st.session_state.get("sftp")
    if sftp is None or sftp.sock.closed:
        sftp = get_client().open_sftp()
        st.session_state["sftp"] = sftp
    return sftp


class ConnectionLost(Exception):
    """The SSH connection dropped (network, server timeout): log in again."""


def _forget_connection() -> None:
    """Drop the dead connection; the sidebar then asks to log in again (or,
    with an SSH key, logs in again by itself, once)."""
    for key in ("ssh_client", "sftp", "auto_tried"):
        st.session_state.pop(key, None)
    st.session_state["connection_lost"] = True
    _forget_resume()


def _connection_lost(why: str):
    """Leave the page after the connection dropped.

    In the page's own thread: back to the log-in prompt at once. In a
    worker thread (the Jobs tab's parallel fetches), which cannot touch the
    page: raise :class:`ConnectionLost` for its caller to do so.

    Parameters
    ----------
    why : str
        What happened.

    Raises
    ------
    ConnectionLost
    """
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is not None:
        _forget_connection()
        st.rerun()
    raise ConnectionLost(why)


def run(
    client,
    command: str,
    *,
    login: bool = True,
    timeout: float = 120,
    stdin_text: str | None = None,
):
    """Run *command* remotely; a login shell only when PATH needs it.

    A dropped connection sends the page back to the log-in prompt (see
    :func:`_connection_lost`).

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    command : str
        The shell command.
    login : bool, optional
        In a login shell, `bash -lc` (default), for the PATH the user's
        profile sets.
    timeout : float, optional
        Seconds to wait (default 120).
    stdin_text : str, optional
        Text for the command's standard input.

    Returns
    -------
    tuple
        `(exit code, stdout, stderr)`.
    """
    wrapped = f"bash -lc {shlex.quote(command)}" if login else command
    transport = client.get_transport() if client is not None else None
    doing = f"about to run {command[:120]!r}"
    if transport is None or not transport.is_active():
        _log_lost(transport, doing)
        _connection_lost("the SSH connection to the cluster dropped")
    # The server caps the channels one connection may have open at once
    # (OpenSSH's MaxSessions): one refused while others close is retried.
    for attempt in range(4):
        try:
            stdin, stdout, stderr = client.exec_command(
                wrapped, timeout=timeout
            )
            if stdin_text is not None:
                stdin.write(stdin_text)
                stdin.channel.shutdown_write()
            break
        except paramiko.ChannelException:
            if attempt == 3:
                raise
            time.sleep(0.5 * 2**attempt)
        except EOFError as exc:  # the server closed the connection
            _log_lost(transport, doing, repr(exc))
            _connection_lost(str(exc) or "the server closed the connection")
        except (paramiko.SSHException, OSError) as exc:
            if not transport.is_active():
                _log_lost(transport, doing, repr(exc))
                _connection_lost(str(exc))
            raise
    try:
        out = stdout.read().decode(errors="replace")
        err = stderr.read().decode(errors="replace")
    except TimeoutError:
        # Free the channel: the command may still be running on the cluster.
        stdout.channel.close()
        raise TimeoutError(
            f"the cluster gave no answer within {timeout} s to {command[:80]!r}"
        ) from None
    return stdout.channel.recv_exit_status(), out, err


def read_remote(client, path: str) -> str | None:
    """A remote text file's content.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    path : str
        The file.

    Returns
    -------
    str or None
        None when it cannot be read.
    """
    try:
        with client.open_sftp() as sftp, sftp.open(path) as fh:
            return fh.read().decode(errors="replace")
    except OSError:
        return None


def write_remote(client, path: str, text: str, *, append=False) -> None:
    """Write (or append to) a remote text file.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    path : str
        The file.
    text : str
        What to write.
    append : bool, optional
        Append rather than replace (default False).
    """
    with client.open_sftp() as sftp:
        if append:
            with sftp.open(path, "a") as fh:
                fh.write(text)
        else:
            sftp.putfo(io.BytesIO(text.encode()), path)


def remote_is_dir(path: str) -> bool:
    """Whether *path* is a folder on the cluster.

    Parameters
    ----------
    path : str
        A remote path.

    Returns
    -------
    bool
    """
    try:
        return stat.S_ISDIR(get_sftp().stat(path).st_mode or 0)
    except OSError:
        return False


def list_remote(path: str) -> list[tuple[str, bool]]:
    """`(name, is_dir)` for each entry of a remote folder.

    Links to folders count as folders.

    Parameters
    ----------
    path : str
        The remote folder.

    Returns
    -------
    list of tuple
    """
    sftp = get_sftp()
    entries = []
    for attr in sftp.listdir_attr(path):
        mode = attr.st_mode or 0
        is_dir = stat.S_ISDIR(mode)
        if stat.S_ISLNK(mode):  # follow links to folders
            is_dir = remote_is_dir(core.join_remote(path, attr.filename))
        entries.append((attr.filename, is_dir))
    return entries


# ---------------------------------------------------------------------------
# Remote path picker
# ---------------------------------------------------------------------------

ICONS = {
    "dir": ":material/folder:",
    "store": ":material/deployed_code:",
    "image": ":material/image:",
    "file": ":material/description:",
}
MAX_ENTRIES = 300


def _go(cwd_key: str, path: str) -> None:
    """Open folder *path* in a browser dialog.

    Parameters
    ----------
    cwd_key : str
        The dialog's folder key.
    path : str
        The folder.
    """
    st.session_state[cwd_key] = path


def _go_typed(cwd_key: str, typed_key: str) -> None:
    """Open the folder typed in a browser dialog.

    Parameters
    ----------
    cwd_key : str
        The dialog's folder key.
    typed_key : str
        The text field's key.
    """
    path = st.session_state.get(typed_key, "").strip()
    if path:
        st.session_state[cwd_key] = path


def _pick(key: str, path: str) -> None:
    """Put *path* in the field *key*, and close the dialog.

    Applied before the input is drawn on the next run: a widget's value
    cannot be changed once it is on the page.

    Parameters
    ----------
    key : str
        The field's key.
    path : str
        The path chosen.
    """
    # Applied before the input is drawn on the next run: a widget's value
    # cannot be changed once it is on the page.
    st.session_state[f"{key}__picked"] = path
    st.session_state[f"{key}__close"] = True


def _pick_tiffs(key: str, pattern_glob: str, pattern: str | None) -> None:
    """Pick a folder of TIFFs: its glob, and the sequence pattern guessed.

    Parameters
    ----------
    key : str
        The input field's key.
    pattern_glob : str
        The glob matching the folder's TIFFs.
    pattern : str or None
        The `sequence_pattern` guessed from their names.
    """
    _pick(key, pattern_glob)
    if pattern:
        st.session_state["sequence_pattern__picked"] = pattern


def _start_dir(value: str, dirs_only: bool) -> str:
    """Where a browser dialog opens: the field's folder, else home.

    Parameters
    ----------
    value : str
        The field's current path.
    dirs_only : bool
        The dialog picks folders: the path itself, if it is one.

    Returns
    -------
    str
    """
    sftp = get_sftp()
    value = value.strip()
    if value.startswith("/"):
        if dirs_only and remote_is_dir(value):
            return value
        parent = core.parent_dir(value)
        if remote_is_dir(parent):
            return parent
    return sftp.normalize(".")


@st.dialog("Choose on the cluster", width="large")
def browse(
    key: str, label: str, dirs_only: bool, tiff_folder: bool = False
) -> None:
    """The dialog choosing a path on the cluster.

    Parameters
    ----------
    key : str
        The field the path goes to.
    label : str
        What is chosen, for the dialog's text.
    dirs_only : bool
        Pick folders only.
    tiff_folder : bool, optional
        Offer to pick a folder of TIFFs as one image.
    """
    if st.session_state.pop(f"{key}__close", False):
        st.rerun()
    cwd_key = f"{key}__cwd"
    if not st.session_state.get(cwd_key):
        st.session_state[cwd_key] = _start_dir(
            st.session_state.get(key, ""), dirs_only
        )
    cwd = st.session_state[cwd_key]
    home = get_sftp().normalize(".")

    st.markdown(f"**{label}** — {'a folder' if dirs_only else 'a file'}")
    st.code(cwd, language=None)
    c1, c2, c3 = st.columns([1, 1, 3])
    c1.button(
        "Up",
        icon=":material/arrow_upward:",
        on_click=_go,
        args=(cwd_key, core.parent_dir(cwd)),
        disabled=cwd == "/",
    )
    c2.button(
        "Home", icon=":material/home:", on_click=_go, args=(cwd_key, home)
    )
    if dirs_only:
        c3.button(
            "Use this folder",
            icon=":material/check:",
            type="primary",
            on_click=_pick,
            args=(key, cwd),
        )
    c1, c2 = st.columns(2)
    c1.text_input(
        "go to",
        key=f"{key}__typed",
        placeholder="/scratch/…",
        on_change=_go_typed,
        args=(cwd_key, f"{key}__typed"),
    )
    needle = c2.text_input("filter", key=f"{key}__filter").strip().lower()

    try:
        listing = list_remote(cwd)
    except OSError as exc:
        st.error(f"cannot list {cwd}: {exc}")
        return
    entries = core.browse_entries(listing, dirs_only=dirs_only)
    tiffs = core.tiff_names(listing) if tiff_folder else []
    if len(tiffs) > 1:
        # One image stored as a plane per file: the input is a glob.
        pattern = core.guess_sequence_pattern(tiffs)
        st.button(
            f"Use this folder's {len(tiffs)} TIFFs as one image",
            icon=":material/burst_mode:",
            type="primary",
            on_click=_pick_tiffs,
            args=(key, core.tiff_glob(cwd, tiffs), pattern),
            help="each file one plane; which plane is read from the file "
            "names (sequence_pattern)",
        )
    if needle:
        entries = [e for e in entries if needle in e[0].lower()]
    with st.container(height=380):
        if not entries:
            st.caption("(nothing here)")
        for i, (name, kind) in enumerate(entries[:MAX_ENTRIES]):
            path = core.join_remote(cwd, name)
            # Folders open; stores, images and files are picked. In a
            # folder picker a store is just a folder.
            opens = kind == "dir" or dirs_only
            st.button(
                name,
                key=f"{key}__e{i}",
                icon=ICONS[kind],
                type="tertiary",
                on_click=_go if opens else _pick,
                args=(cwd_key, path) if opens else (key, path),
            )
        if len(entries) > MAX_ENTRIES:
            st.caption(
                f"… {len(entries) - MAX_ENTRIES} more: type in *filter* "
                "to narrow the list."
            )
    if dirs_only:
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        new = c1.text_input("or a new folder in here", key=f"{key}__new")
        c2.button(
            "Use it",
            disabled=not new.strip(),
            on_click=_pick,
            args=(key, core.join_remote(cwd, new.strip().strip("/"))),
        )


def _update_workflow(wf_dir: str) -> None:
    """`git pull` the cluster's clone, and look at what it has again.

    Parameters
    ----------
    wf_dir : str
        The workflow folder on the cluster.
    """
    rc, out, _ = run(get_client(), core.update_command(wf_dir), timeout=300)
    st.session_state["update_note"] = (rc, out.strip()[-2000:])
    # What the clone has, looked at again.
    st.session_state.pop("missing_scripts", None)
    st.session_state.pop("cellpose_models", None)


def workflow_version_check(wf_dir: str) -> None:
    """Warn when the cluster's clone is older than this launcher, and offer to
    update it.

    Older: it lacks scripts the launcher runs.

    Parameters
    ----------
    wf_dir : str
        The workflow folder on the cluster.
    """
    missing = st.session_state.setdefault("missing_scripts", {})
    if wf_dir not in missing:
        absent = []
        for script in core.REQUIRED_SCRIPTS:
            try:
                get_sftp().stat(f"{wf_dir}/{script}")
            except OSError:
                absent.append(script)
        missing[wf_dir] = absent
    note = st.session_state.pop("update_note", None)
    if note:
        rc, out = note
        (st.success if rc == 0 else st.error)(
            ("updated: " if rc == 0 else "git pull failed: ")
            + (out.splitlines()[-1].strip() if out else "")
        )
    if missing[wf_dir]:
        st.warning(
            "The workflow on the cluster is older than this launcher: it has "
            f"no {', '.join(s.split('/')[-1] for s in missing[wf_dir])}. "
            "Update it (git pull in the clone).",
            icon=":material/update:",
        )
        st.button(
            "Update it",
            icon=":material/download:",
            key="update_workflow",
            on_click=_update_workflow,
            args=(wf_dir,),
            help="Runs `git pull --ff-only` in the clone on the cluster: "
            "it never merges, so local changes there stop it and say so.",
        )


def remote_path(
    label: str,
    key: str,
    *,
    dirs_only: bool = False,
    help: str | None = None,
    narrow: bool = False,
    tiff_folder: bool = False,
) -> str:
    """A path on the cluster: typed in, or chosen with *Browse*.

    Parameters
    ----------
    label : str
        The field's label.
    key : str
        Its widget key.
    dirs_only : bool, optional
        Browse for folders only.
    help : str, optional
        Its explanation (default :func:`help_for`).
    narrow : bool, optional
        A narrower field.
    tiff_folder : bool, optional
        Offer to pick a folder of TIFFs as one image.

    Returns
    -------
    str
    """
    picked = st.session_state.pop(f"{key}__picked", None)
    if picked is not None:
        st.session_state[key] = picked
    c1, c2 = st.columns(
        [3, 1] if narrow else [6, 1], vertical_alignment="bottom"
    )
    value = c1.text_input(label, key=key, help=help or help_for(key))
    if c2.button(
        ":material/folder_open:",
        key=f"{key}__browse",
        help="browse the cluster",
    ):
        st.session_state[f"{key}__cwd"] = None  # start from the value
        browse(key, label, dirs_only, tiff_folder)
    return (value or "").strip()


# ---------------------------------------------------------------------------
# Config form
# ---------------------------------------------------------------------------


def section(title: str, caption: str | None = None):
    """A bordered block of the page, with a heading.

    Parameters
    ----------
    title : str
        The heading.
    caption : str, optional
        A line under it.

    Returns
    -------
    streamlit container
    """
    box = st.container(border=True)
    box.markdown(f"#### {title}")
    if caption:
        box.caption(caption)
    return box


# A segmentation's fields have short keys (`s0_cpm`): what they explain.
SHORT_KEYS = {
    "lbl": "label_name",
    "ch": "channel",
    "nuc": "nuclei_channel",
    "ov": "overlap",
    "cpm": "cp_model",
    "cpd": "cp_diameter",
    "cp3": "cp_do_3d",
    "cpg": "cp_gpu",
    "cps": "cp_stitch_threshold",
    "sdm": "sd_model",
    "sdp": "sd_prob_thresh",
    "sdn": "sd_nms_thresh",
    "sds": "sd_stitch_threshold",
    "sdx": "sd_extra_kwargs",
    "cpx": "cp_extra_kwargs",
    "norm": "normalize",
    "psm": "ps_model",
    "pss": "ps_segmentation",
    "psb": "ps_beta",
    "psmin": "ps_post_minsize",
    "nmin": "ws_nuclei_min_size",
    "seed": "seed_labels",
    "rad": "max_radius_um",
    "fg": "foreground",
    "px": "extra_kwargs",
    "dl": "dog_low_sigma",
    "dh": "dog_high_sigma",
    "dt": "dog_threshold",
    "dlt": "dog_low_threshold",
    "du": "dog_sigma_units",
    "dg": "dog_use_gpu",
    "psf": "dog_psf",
    "wl": "dog_wavelength",
    "na": "dog_na",
    "ni": "dog_nimm",
    "dup": "dog_dup_rev_z",
    "cm": "custom_module",
    "cf": "custom_function",
    "ck": "custom_kwargs",
    "stitch_True": "stitch",
    "stitch_False": "stitch",
    "iou": "iou_threshold",
    "holes": "fill_holes",
    "open": "open_radius",
    "dil": "dilate",
    "dgpu": "dilate_gpu",
    "minv": "min_volume",
    "maxv": "max_volume",
}


def help_for(key: str | None) -> str | None:
    """The explanation of the field with widget key *key* (`help_text.HELP`).

    Parameters
    ----------
    key : str or None
        The widget key; a multi run's `s<i>_` prefix is ignored.

    Returns
    -------
    str or None
    """
    if not key:
        return None
    if key in HELP:
        return HELP[key]
    short = re.sub(r"^s\d+_", "", key)
    return HELP.get(SHORT_KEYS.get(short, short))


def _init(key: str, help: str | None = None, **default) -> dict:
    """A widget's `key=`, `help=` and default.

    The default only unless the key already holds a value (one a past run's
    config put there): a widget given both warns.

    Parameters
    ----------
    key : str
        The widget key.
    help : str, optional
        Its explanation (default :func:`help_for`).
    **default
        The widget's default, e.g. `value=0`.

    Returns
    -------
    dict
        Keyword arguments for the widget.
    """
    out = {"key": key, "help": help or help_for(key)}
    if key in st.session_state:
        return out
    return {**out, **default}


def _opt_float(label: str, container=st, help=None, key=None):
    """A number field that may be left empty.

    Parameters
    ----------
    label : str
        The field's label.
    container : streamlit container, optional
        Where to draw it (default the page).
    help : str, optional
        Its explanation.
    key : str, optional
        Its widget key.

    Returns
    -------
    float or None
    """
    text = container.text_input(label, **_init(key, help=help, value=""))
    return float(text) if text.strip() else None


# The Advanced-only groups this run drew, as `(group, prefix)`: Simple hides
# them once the form is drawn (`core.simple_view`). The script runs anew
# each time, so this starts empty each run.
_advanced_drawn: list[tuple[str, str]] = []


def advanced_only(group: str, k: str = "", where=st):
    """A container for a group of fields only Advanced shows.

    The fields are drawn in both modes, so they keep their values and go
    into the config as they are: Simple only hides the container (its
    `st-key-` CSS class), and not when a field holds another value than
    the default.

    Parameters
    ----------
    group : str
        A key of `core.ADVANCED_ONLY`.
    k : str, optional
        A multi run's segmentation prefix (`s0_`), for a segmentation's
        group.
    where : streamlit container, optional
        Where to draw it (default the page, or the `with` block).

    Returns
    -------
    streamlit container
    """
    _advanced_drawn.append((group, k))
    return where.container(key=core.advanced_box_key(group, k))


def image_form() -> dict:
    """Where the image is, where results go, and how it is converted."""
    v: dict = {}
    c1, c2 = st.columns(2)
    with c1:
        v["input"] = remote_path(
            "input image",
            "input",
            tiff_folder=True,
        )
    with c2:
        v["work_dir"] = remote_path(
            "work_dir (results)",
            "work_dir",
            dirs_only=True,
        )
    picked = st.session_state.pop("sequence_pattern__picked", None)
    if picked is not None:
        st.session_state["sequence_pattern"] = picked
    v["sequence_pattern"] = None
    if core.is_glob(v["input"]):
        v["sequence_pattern"] = (
            st.text_input(
                "sequence_pattern: where the plane's index is in each file name",
                key="sequence_pattern",
                placeholder=r"_Z(?P<Z>\d+).*?_C(?P<C>\d+)",
                help="a regex; each named group (Z, C, T) is an axis, read "
                "from the digits it matches. Guessed from the file names when "
                "you use a folder's TIFFs; check it.",
            ).strip()
            or None
        )
    if v["work_dir"]:
        channels_view(v["work_dir"])
    with (
        advanced_only("conversion"),
        st.expander("Conversion", icon=":material/transform:"),
    ):
        c1, c2, c3, c4 = st.columns(4)
        v["reuse_pyramid"] = c1.checkbox(
            "reuse_pyramid", **_init("reuse_pyramid", value=False)
        )
        v["ngff_version"] = c3.selectbox(
            "ngff_version", ["auto", "0.4", "0.5"], **_init("ngff_version")
        )
        v["shard"] = c2.checkbox(
            "shard",
            disabled=v["ngff_version"] == "0.4",  # zarr v2: no shards
            **_init("shard", value=True),
        )
        v["compression"] = c4.selectbox(
            "compression",
            core.COMPRESSIONS,
            **_init("compression"),
        )
        c1, c2 = st.columns([1, 3])
        v["chunk_layout"] = c1.selectbox(
            "chunk_layout", list(core.CHUNK_LAYOUTS), **_init("chunk_layout")
        )
        v["convert_chunks"] = c2.text_input(
            "convert_chunks (YAML, e.g. [8, 512, 512]; blank = auto)",
            **_init("convert_chunks", value=""),
        )
    return v


def _channel_pictures(work_dir: str, region=None) -> dict:
    """Run scripts/channels.py on the cluster, as JSON.

    Parameters
    ----------
    work_dir : str
        The run's work_dir (its `image.zarr`).
    region : tuple of float, optional
        `(y0, y1, x0, x1)` fractions; None for the whole image.

    Returns
    -------
    dict
        The script's report; `{"error": ...}` if it could not.
    """
    # Any config of this work_dir will do: the script reads only its
    # work_dir. Written here, so this works before Configure is complete.
    probe = f"{wf_dir}/config/launcher_channels_probe.yaml"
    run(get_client(), f"mkdir -p {shlex.quote(wf_dir)}/config", login=False)
    write_remote(
        get_client(), probe, yaml.safe_dump({"work_dir": work_dir, "input": ""})
    )
    rc, out, err = run(
        get_client(),
        core.inner_command(
            wf_dir, setup_cmd, core.channels_command(probe, region=region)
        ),
        timeout=600,
    )
    return core.parse_json_output(out) or {
        "error": core.explain_remote_error(err or out) or f"exit {rc}"
    }


def _read_picture(path: str) -> bytes | None:
    """A remote picture's bytes.

    Parameters
    ----------
    path : str
        The remote file.

    Returns
    -------
    bytes or None
    """
    try:
        with get_sftp().open(path) as fh:
            return fh.read()
    except OSError:
        return None


def _outlined(picture: bytes, region) -> bytes:
    """*picture* with the zoom's *region* drawn on it.

    Parameters
    ----------
    picture : bytes
        A PNG.
    region : tuple of float
        `(y0, y1, x0, x1)` fractions.

    Returns
    -------
    bytes
        A PNG.
    """
    import io as _io

    from PIL import Image, ImageDraw

    image = Image.open(_io.BytesIO(picture)).convert("RGB")
    w, h = image.size
    y0, y1, x0, x1 = region
    left, top = int(x0 * w), int(y0 * h)
    ImageDraw.Draw(image).rectangle(
        [left, top, max(left, int(x1 * w) - 1), max(top, int(y1 * h) - 1)],
        outline=(255, 64, 64),
        width=max(2, w // 300),
    )
    buffer = _io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def channels_view(work_dir: str) -> None:
    """Each channel of the converted image, to pick the channels by; and a
    zoom into any region, with the detail of the finer levels.

    Parameters
    ----------
    work_dir : str
        The run's work_dir.
    """
    with st.expander("See the channels", icon=":material/palette:"):
        key = f"channels_{work_dir}"
        st.caption(
            "Each channel's maximum over z, once the image is converted "
            "(Plan & launch → Convert only); and its voxel size."
        )
        if st.button("Show", icon=":material/visibility:", key="show_channels"):
            st.session_state[key] = _channel_pictures(work_dir)
            st.session_state.pop(f"{key}_zoom", None)
        info = st.session_state.get(key)
        if not info:
            return
        if "error" in info:
            st.warning(info["error"], icon=":material/hourglass_empty:")
            return
        voxel = ", ".join(
            f"{a} {v:g} µm" for a, v in (info.get("voxel_um") or {}).items()
        )
        st.caption(
            f"{info['axes']} {' × '.join(map(str, info['shape']))}"
            + (f" · voxel {voxel}" if voxel else " · voxel size unknown")
        )
        # Where to zoom: the region is outlined on the pictures below.
        z1, z2, z3, z4 = st.columns([1, 2, 2, 1], vertical_alignment="bottom")
        zoom = z1.select_slider(
            "zoom", [2, 4, 8, 16, 32], value=8, key=f"{key}_factor"
        )
        x_pct = z2.slider("left ↔ right (%)", 0, 100, 50, key=f"{key}_x")
        y_pct = z3.slider("top ↕ bottom (%)", 0, 100, 50, key=f"{key}_y")
        region = core.zoom_region(zoom, x_pct, y_pct)
        if z4.button(
            "Show this region",
            icon=":material/zoom_in:",
            key="zoom_channels",
            help="reads only this region, from the pyramid level that "
            "draws it with full detail",
        ):
            with st.spinner("reading the region…"):
                st.session_state[f"{key}_zoom"] = _channel_pictures(
                    work_dir, region
                )
        cols = st.columns(min(4, max(1, len(info["pictures"]))))
        for c, path in enumerate(info["pictures"]):
            picture = _read_picture(path)
            if picture is None:
                cols[c % len(cols)].caption(f"channel {c}: no picture")
                continue
            cols[c % len(cols)].image(
                _outlined(picture, region), caption=f"channel {c}"
            )
        zoomed = st.session_state.get(f"{key}_zoom")
        if not zoomed:
            return
        if "error" in zoomed:
            st.warning(zoomed["error"], icon=":material/zoom_out:")
            return
        y0, y1, x0, x1 = zoomed["region"]
        st.markdown(
            f"**The region** (y {y0:.0%}-{y1:.0%}, x {x0:.0%}-{x1:.0%}; "
            f"pyramid level {zoomed['level']})"
        )
        cols = st.columns(min(2, max(1, len(zoomed["pictures"]))))
        for c, path in enumerate(zoomed["pictures"]):
            picture = _read_picture(path)
            if picture is not None:
                cols[c % len(cols)].image(picture, caption=f"channel {c}")


def tiling_form() -> dict:
    """The tiling fields: level, tile_shape, tiles_per_job, overlap...

    Returns
    -------
    dict
        The form's values.
    """
    v: dict = {}
    c1, c2, c3, c4 = st.columns(4)
    v["level"] = c1.number_input(
        "level", min_value=0, step=1, **_init("level", value=0)
    )
    v["tile_shape"] = c2.text_input(
        "tile_shape",
        **_init("tile_shape", value="auto"),
    )
    v["tiles_per_job"] = c3.number_input(
        "tiles_per_job", min_value=1, step=1, **_init("tiles_per_job", value=4)
    )
    v["gpu_memory_gb"] = c4.number_input(
        "gpu_memory_gb (0 = the segment GPU)",
        min_value=0,
        **_init("gpu_memory_gb", value=0),
    )
    c1, c2, _, _ = st.columns(4)
    v["skip_empty"] = c1.checkbox(
        "skip_empty", **_init("skip_empty", value=True)
    )
    v["empty_threshold"] = _opt_float(
        "empty_threshold (blank = Otsu)", c2, key="empty_threshold"
    )
    return v


def outputs_form() -> dict:
    """Merging, the label pyramid, the object table and mail."""
    v: dict = {}
    with (
        advanced_only("merge"),
        st.expander("Merge and label pyramid", icon=":material/join:"),
    ):
        st.caption("How tiles are stitched is set per segmentation.")
        v["sequential_labels"] = st.checkbox(
            "sequential_labels", **_init("sequential_labels", value=True)
        )
        c1, c2, c3, c4 = st.columns(4)
        v["pyramid_levels"] = c1.number_input(
            "pyramid_levels", min_value=1, **_init("pyramid_levels", value=5)
        )
        v["pyramid_downscale"] = c2.number_input(
            "pyramid_downscale",
            min_value=2,
            **_init("pyramid_downscale", value=2),
        )
        v["shard_labels"] = c3.checkbox(
            "shard_labels",
            disabled=st.session_state.get("ngff_version") == "0.4",
            **_init("shard_labels", value=True),
        )
        v["seam_report"] = c4.checkbox(
            "seam_report", **_init("seam_report", value=True)
        )
        workers = st.text_input(
            "merge_workers (blank = auto)", **_init("merge_workers", value="")
        )
        v["merge_workers"] = int(workers) if workers.strip() else None
    with (
        advanced_only("object_table"),
        st.expander("Object table", icon=":material/table:"),
    ):
        c1, c2 = st.columns(2)
        v["object_table"] = c1.checkbox(
            "object table (for `patchworks review`)",
            **_init("object_table", value=True),
        )
        chans = c2.text_input(
            "table_channels (e.g. 0,2; blank = none)",
            **_init("table_channels", value=""),
        )
        v["table_channels"] = [
            int(c) for c in chans.replace(" ", "").split(",") if c
        ]
    with (
        advanced_only("notifications"),
        st.expander("Notifications", icon=":material/mail:"),
    ):
        c1, c2 = st.columns(2)
        v["notify_email"] = c1.text_input(
            "notify_email", **_init("notify_email", value="")
        )
        v["notify_events"] = c2.multiselect(
            "notify_events",
            ["start", "finish", "error"],
            **_init("notify_events", default=["finish", "error"]),
        )
    return v


def _remote_yaml(path: str) -> dict:
    """A remote YAML file's content.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    dict

    Raises
    ------
    FileNotFoundError
    """
    text = read_remote(get_client(), path)
    if text is None:
        raise FileNotFoundError(path)
    return yaml.safe_load(text) or {}


def load_run(path: str, wf_dir: str) -> None:
    """Fill the form from a run's config (a callback: before the widgets).

    A multi config's segmentations and common file resolve as run_multi
    resolves them: next to the multi config, then in the workflow folder.

    Parameters
    ----------
    path : str
        The config, or a multi config, on the cluster.
    wf_dir : str
        The workflow folder on the cluster.
    """
    try:
        cfg = _remote_yaml(path)
        multi = None
        if "segmentations" in cfg:
            multi = cfg
            here = core.parent_dir(path)

            def resolve(p: str) -> str:
                """A path the multi config names, as run_multi resolves it.

                Parameters
                ----------
                p : str
                    The path as written.

                Returns
                -------
                str
                """
                if p.startswith("/"):
                    return p
                for base in (here, wf_dir):
                    candidate = core.join_remote(base, p)
                    if read_remote(get_client(), candidate) is not None:
                        return candidate
                return core.join_remote(here, p)

            common = (
                _remote_yaml(resolve(cfg["common"]))
                if cfg.get("common")
                else {}
            )
            segs = [
                {**common, **_remote_yaml(resolve(p))}
                for p in cfg["segmentations"]
            ]
        else:
            segs = [cfg]
        state, ignored = core.form_state(segs, multi)
    except Exception as exc:  # shown, not raised: a UI
        st.session_state["load_note"] = (
            "error",
            f"could not load {path}: {exc}",
        )
        return
    if not segs[0].get("input"):
        # A template: the form keeps its own image and work_dir.
        for key in core.IMAGE_KEYS:
            state.pop(key, None)
    for key in ("loaded_relations", "loaded_rules"):
        st.session_state.pop(key, None)
    st.session_state.update(state)
    st.session_state["loaded"] = st.session_state.get("loaded", 0) + 1
    st.session_state["load_note"] = (
        "ok",
        f"loaded {path}"
        + (
            f". Not in the form, so left out: {', '.join(ignored)}"
            if ignored
            else ""
        ),
    )


def templates_dir() -> str:
    """Where templates live: the preset's (a lab may share one), or the
    workflow's own config/templates/."""
    preset = st.session_state.get("preset", {})
    return preset.get("templates_dir") or f"{wf_dir}/config/templates"


def save_template_form(draft: dict) -> None:
    """Keep the form's settings under a name, to start the next run from.

    Parameters
    ----------
    draft : dict
        The run's files as the form describes them.
    """
    with st.popover("Save as template", icon=":material/bookmark_add:"):
        name = st.text_input(
            "name",
            key="template_name",
            placeholder="nuclei_cells_cilia",
            help=HELP["template_name"],
        )
        with_image = st.checkbox(
            "with the image and work_dir",
            key="template_with_image",
            help=HELP["template_with_image"],
        )
        if st.button("Save", type="primary", disabled=not name.strip()):
            out = core.template_files(
                draft, name, templates_dir(), with_image=with_image
            )
            folder = core.parent_dir(next(iter(out)))
            run(get_client(), f"mkdir -p {shlex.quote(folder)}", login=False)
            for path, cfg in out.items():
                write_remote(
                    get_client(), path, yaml.safe_dump(cfg, sort_keys=False)
                )
            st.success(f"saved as {core.safe_name(name)} in {templates_dir()}")


def start_from_form(wf_dir: str, jobs: list[dict]) -> None:
    """Reopen a past launch's config, a template, or any config file on the
    cluster.

    Parameters
    ----------
    wf_dir : str
        The workflow folder on the cluster.
    jobs : list of dict
        The past launches, from the registry.
    """
    past = list(
        dict.fromkeys(
            # A batch's settings are the multi config beside it.
            j["config"].replace("/batch.yaml", "/multi.yaml")
            for j in jobs
            if j.get("config") and j.get("kind") in ("single", "multi", "batch")
        )
    )
    directory = templates_dir()
    try:
        templates = core.template_choices(list_remote(directory), directory)
    except OSError:
        templates = {}
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    template = c1.selectbox(
        "a template",
        list(templates),
        index=None,
        placeholder="saved with Save as template" if not templates else "",
        help=f"{HELP['template']}\n\nFrom `{directory}`.",
    )
    c2.button(
        "Load",
        icon=":material/upload_file:",
        key="load_template",
        disabled=template is None,
        on_click=load_run,
        args=(templates.get(template), wf_dir),
    )
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    choice = c1.selectbox(
        "a past launch",
        past,
        index=None,
        placeholder="newest first" if past else "no launches yet",
        format_func=lambda p: p.rsplit("/config/", 1)[-1],
        help=HELP["past_launch"],
    )
    c2.button(
        "Load",
        icon=":material/upload_file:",
        key="load_past",
        disabled=choice is None,
        on_click=load_run,
        args=(choice, wf_dir),
    )
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        other = remote_path("or a config file (or a multi config)", "load_path")
    c2.button(
        "Load",
        icon=":material/upload_file:",
        key="load_file",
        disabled=not other,
        on_click=load_run,
        args=(other, wf_dir),
    )
    note = st.session_state.pop("load_note", None)
    if note:
        (st.success if note[0] == "ok" else st.error)(note[1])


def segmentation_form(
    k: str = "", label: str = "labels", others: list[str] | None = None
) -> dict:
    """One segmentation: what to label, how, and how to post-process it.

    Parameters
    ----------
    k : str, optional
        Prefixes every widget key, so several can sit on one page; the keys
        are the ones :func:`launcher_core.segmentation_state` fills in.
    label : str, optional
        The default label name.
    others : list of str, optional
        The run's other segmentations, to seed from.

    Returns
    -------
    dict
        The form's values.
    """
    v: dict = {}
    st.markdown("**What to segment**")
    c1, c2, c3, c4 = st.columns(4)
    v["label_name"] = c1.text_input(
        "label_name", **_init(f"{k}lbl", value=label)
    )
    v["channel"] = c2.number_input(
        "channel", min_value=0, step=1, **_init(f"{k}ch", value=0)
    )
    nuc = c3.text_input(
        "nuclei_channel (blank = none)", **_init(f"{k}nuc", value="")
    )
    v["nuclei_channel"] = int(nuc) if nuc.strip() else None
    with advanced_only("overlap", k, c4):
        v["overlap"] = st.text_input(
            "overlap",
            **_init(f"{k}ov", value="auto"),
        )

    st.divider()
    v["method"] = (
        st.segmented_control(
            "method",
            [
                "cellpose",
                "stardist",
                "plantseg",
                "watershed",
                "dog",
                "threshold",
                "custom",
            ],
            format_func=lambda m: {
                "dog": "DoG (+ deconvolution)",
                "stardist": "StarDist (round nuclei)",
                "plantseg": "PlantSeg (cells, membranes)",
                "watershed": "watershed (cells from nuclei)",
            }.get(m, m),
            **_init(f"{k}method", default="cellpose"),
        )
        or "cellpose"
    )
    if v["method"] == "cellpose":
        c1, c2, c3, c4 = st.columns(4)
        models = cellpose_models()
        default = "cyto3" if "cyto3" in models else models[0]
        if st.session_state.get(f"{k}cpm") not in (None, *models):
            models = [*models, st.session_state[f"{k}cpm"]]  # loaded, or own
        v["cp_model"] = c1.selectbox(
            "cellpose.model",
            models,
            accept_new_options=True,
            **_init(f"{k}cpm", index=models.index(default)),
        )
        v["cp_diameter"] = c2.number_input(
            "cellpose.diameter (0 = estimate)",
            min_value=0.0,
            **_init(f"{k}cpd", value=30.0),
        )
        v["cp_do_3d"] = c3.checkbox(
            "cellpose.do_3D", **_init(f"{k}cp3", value=True)
        )
        if not v["cp_do_3d"]:
            v["cp_stitch_threshold"] = c3.number_input(
                "join planes overlapping by (0 = off)",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                **_init(f"{k}cps", value=0.0),
            )
        with advanced_only("cellpose_gpu", k, c4):
            v["cp_gpu"] = st.checkbox(
                "cellpose.gpu", **_init(f"{k}cpg", value=True)
            )
        with advanced_only("cellpose_more", k):
            v["cp_extra_kwargs"] = st.text_area(
                "extra cellpose kwargs (YAML mapping)",
                height=68,
                **_init(f"{k}cpx", value=""),
            )
            v["normalize"] = st.radio(
                "normalize",
                ["image", "tile"],
                horizontal=True,
                format_func=lambda n: {
                    "image": "one intensity range for the whole image",
                    "tile": "each tile its own (uneven staining)",
                }[n],
                **_init(f"{k}norm"),
            )
    elif v["method"] in core.SEEDED:
        plantseg_form(v, k, others or [])
    elif v["method"] == "stardist":
        stardist_form(v, k)
    elif v["method"] == "dog":
        c1, c2, c3, c4 = st.columns(4)
        v["dog_low_sigma"] = c1.number_input(
            "low_sigma", min_value=0.0, **_init(f"{k}dl", value=1.0)
        )
        v["dog_high_sigma"] = c2.number_input(
            "high_sigma", min_value=0.0, **_init(f"{k}dh", value=3.0)
        )
        v["dog_threshold"] = c3.number_input(
            "threshold", format="%.4f", **_init(f"{k}dt", value=0.05)
        )
        v["dog_sigma_units"] = c4.selectbox(
            "sigma_units",
            ["px", "um"],
            **_init(f"{k}du"),
        )
        with advanced_only("dog_low_threshold", k):
            v["dog_low_threshold"] = st.number_input(
                "low_threshold (0 = off)",
                min_value=0.0,
                format="%.4f",
                **_init(f"{k}dlt", value=0.0),
            )
        with advanced_only("dog_gpu", k):
            v["dog_use_gpu"] = st.checkbox(
                "blur/label on GPU (cupy)", **_init(f"{k}dg", value=False)
            )
        v["dog_psf"] = remote_path(
            "deconvolution PSF (blank = no deconvolution)", f"{k}psf"
        )
        if v["dog_psf"]:
            c1, c2, c3, c4 = st.columns(4)
            v["dog_wavelength"] = c1.number_input(
                "wavelength (nm)", **_init(f"{k}wl", value=525)
            )
            v["dog_na"] = c2.number_input("NA", **_init(f"{k}na", value=1.4))
            v["dog_nimm"] = c3.number_input(
                "immersion n", **_init(f"{k}ni", value=1.515)
            )
            v["dog_dup_rev_z"] = c4.selectbox(
                "dup_rev_z",
                ["auto", "on", "off"],
                **_init(f"{k}dup"),
            )
    elif v["method"] == "threshold":
        st.caption("Otsu threshold and connected components: no settings.")
    elif v["method"] == "custom":
        c1, c2 = st.columns(2)
        v["custom_module"] = c1.text_input(
            "custom.module", **_init(f"{k}cm", value="")
        )
        v["custom_function"] = c2.text_input(
            "custom.function", **_init(f"{k}cf", value="segment")
        )
        v["custom_kwargs"] = st.text_area(
            "custom.kwargs (YAML mapping)",
            height=68,
            **_init(f"{k}ck", value=""),
        )

    # PlantSeg and the watershed give every voxel to a cell, so cells touch
    # at every seam: they need iou. The key carries that, so the default
    # follows the method when it changes.
    fills = core.fills_space(v)
    with advanced_only("stitching", k):
        st.divider()
        st.markdown("**Stitching across tiles**")
        c1, c2, _ = st.columns([1, 1, 2])
        v["stitch"] = c1.selectbox(
            "stitch",
            ["touch", "iou"],
            **_init(f"{k}stitch_{fills}", index=1 if fills else 0),
        )
        if v["stitch"] == "iou":
            v["iou_threshold"] = c2.number_input(
                "iou_threshold",
                min_value=0.05,
                max_value=1.0,
                **_init(f"{k}iou", value=0.5),
            )

    st.divider()
    st.markdown("**Clean-up**")
    c1, c2, c3, c4, c5 = st.columns(5)
    holes = c1.selectbox(
        "fill_holes", ["off", "3-D", "per plane"], **_init(f"{k}holes")
    )
    v["fill_holes"] = {"off": False, "3-D": True, "per plane": "per_plane"}[
        holes
    ]
    v["open_radius"] = c2.number_input(
        "open_radius",
        min_value=0,
        **_init(f"{k}open", value=0),
    )
    v["dilate"] = c3.number_input(
        "dilate (px)", min_value=0, **_init(f"{k}dil", value=0)
    )
    if v["dilate"]:
        v["dilate_gpu"] = c3.checkbox(
            "on the GPU", **_init(f"{k}dgpu", value=False)
        )
    v["min_volume"] = _opt_float("min_volume (um³)", c4, key=f"{k}minv")
    v["max_volume"] = _opt_float("max_volume (um³)", c5, key=f"{k}maxv")
    return v


def cellpose_models() -> list[str]:
    """The models the cluster's Cellpose accepts, asked once per session."""
    if "cellpose_models" not in st.session_state:
        out = ""
        with st.spinner("asking the cluster's Cellpose for its models…"):
            try:
                _, out, _ = run(
                    get_client(),
                    core.inner_command(
                        wf_dir, setup_cmd, core.CELLPOSE_MODELS_COMMAND
                    ),
                    timeout=120,
                )
            except TimeoutError:
                # A busy login node, or pixi installing after an update:
                # the list is a convenience, not worth blocking the form.
                st.info(
                    "The cluster took too long to list its Cellpose models; "
                    "showing the usual ones (any name can still be typed)."
                )
        st.session_state["cellpose_models"] = core.parse_models(out)
        _cache_with_connection("cellpose_models")
    return st.session_state["cellpose_models"] or list(
        core.CELLPOSE_FALLBACK_MODELS
    )


def plantseg_form(v: dict, k: str, others: list[str]) -> None:
    """PlantSeg or the watershed: cells filling space, from a membrane stain.

    Both can grow one cell per nucleus: nuclei from a channel (the
    nuclei_channel above) or another segmentation's objects (seed_labels).

    Parameters
    ----------
    v : dict
        The segmentation's form values, added to.
    k : str
        Its widget keys' prefix.
    others : list of str
        The run's other segmentations, to seed from.
    """
    if v["method"] == "plantseg":
        c1, c2, c3, c4 = st.columns(4)
        models = list(core.PLANTSEG_MODELS)
        if st.session_state.get(f"{k}psm") not in (None, *models):
            models.append(st.session_state[f"{k}psm"])  # a loaded one
        v["ps_model"] = c1.selectbox(
            "model",
            models,
            accept_new_options=True,
            **_init(f"{k}psm"),
        )
        v["ps_segmentation"] = c2.selectbox(
            "segmentation",
            core.PLANTSEG_SEGMENTATIONS,
            **_init(f"{k}pss"),
        )
        v["ps_beta"] = c3.number_input(
            "beta",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            **_init(f"{k}psb", value=0.6),
        )
        v["ps_post_minsize"] = c4.number_input(
            "smallest cell (voxels)",
            min_value=0,
            **_init(f"{k}psmin", value=100),
        )
        uses_nuclei = v["ps_segmentation"] in core.PLANTSEG_NUCLEI
    else:
        v["ws_nuclei_min_size"] = st.number_input(
            "smallest nucleus (voxels)",
            min_value=0,
            **_init(f"{k}nmin", value=50),
        )
        uses_nuclei = True
    c1, c2, c3 = st.columns(3)
    if uses_nuclei:
        source = c1.radio(
            "nuclei from",
            ["channel", "labels"],
            format_func=lambda s: {
                "channel": "the nuclei channel (above)",
                "labels": "another segmentation",
            }[s],
            disabled=not others,
            **_init(f"{k}seed_from"),
        )
        if source == "labels" and others:
            v["seed_labels"] = c2.selectbox(
                "grow from", others, **_init(f"{k}seed")
            )
        v["max_radius_um"] = _opt_float(
            "at most this far from a nucleus (µm)",
            c3,
            help="blank: up to the walls",
            key=f"{k}rad",
        )
    with advanced_only("seeded_more", k):
        c1, c2 = st.columns([1, 3])
        v["foreground"] = c1.selectbox(
            "foreground",
            ["otsu", "none"],
            **_init(f"{k}fg"),
        )
        v["extra_kwargs"] = c2.text_area(
            "more settings (YAML mapping)",
            height=68,
            **_init(f"{k}px", value=""),
        )


def stardist_form(v: dict, k: str) -> None:
    """StarDist: round nuclei, from one channel.

    Parameters
    ----------
    v : dict
        The segmentation's form values, added to.
    k : str
        Its widget keys' prefix.
    """
    c1, c2, c3, c4 = st.columns(4)
    models = list(core.STARDIST_MODELS)
    if st.session_state.get(f"{k}sdm") not in (None, *models):
        models.append(st.session_state[f"{k}sdm"])  # a loaded one
    v["sd_model"] = c1.selectbox(
        "model", models, accept_new_options=True, **_init(f"{k}sdm")
    )
    for col, name, key, label in (
        (c2, "sd_prob_thresh", "sdp", "prob_thresh (0 = the model's)"),
        (c3, "sd_nms_thresh", "sdn", "nms_thresh (0 = the model's)"),
        (c4, "sd_stitch_threshold", "sds", "stitch_threshold (0 = 0.3)"),
    ):
        v[name] = col.number_input(
            label,
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            **_init(f"{k}{key}", value=0.0),
        )
    with advanced_only("stardist_more", k):
        v["sd_extra_kwargs"] = st.text_area(
            "more settings (YAML mapping)",
            height=68,
            **_init(f"{k}sdx", value=""),
        )


DEFAULT_LABELS = ["nuclei_labels", "cyto_labels", "cilia_labels"]


def segmentations_form() -> list[dict]:
    """Several segmentations, one tab each."""
    n = st.columns(4)[0].number_input(
        "how many segmentations",
        min_value=1,
        max_value=8,
        step=1,
        **_init("n_segs", value=2),
    )
    defaults = [
        DEFAULT_LABELS[i] if i < len(DEFAULT_LABELS) else f"labels_{i + 1}"
        for i in range(int(n))
    ]
    # A tab is named after its label_name as typed on the previous run.
    names = [
        f"{i + 1} · {st.session_state.get(f's{i}_lbl', defaults[i])}"
        for i in range(int(n))
    ]
    labels = [
        st.session_state.get(f"s{i}_lbl", defaults[i]) for i in range(int(n))
    ]
    segs = []
    for i, tab in enumerate(st.tabs(names)):
        with tab:
            others = [x for j, x in enumerate(labels) if j != i]
            segs.append(segmentation_form(f"s{i}_", defaults[i], others))
    return segs


def jobs_form(single: bool) -> tuple[dict, dict]:
    """The zip of the results, and the SLURM settings of the jobs that end
    a run.

    Parameters
    ----------
    single : bool
        Whether the run is one segmentation: it has no relate jobs.

    Returns
    -------
    tuple
        `(relate job settings, bundle settings)`.
    """
    c1, c2 = st.columns(2)
    zipped = c1.checkbox("zip the results", **_init("bundle", value=True))
    fmt = c2.selectbox(
        "as", ["zip", "iso"], disabled=not zipped, **_init("bundle_format")
    )
    what = "zip" if single else "relate and zip"
    with (
        advanced_only("end_jobs"),
        st.expander(f"{what.capitalize()} jobs (SLURM)", icon=":material/dns:"),
    ):
        info = cluster_info()
        c1, c2, c3, c4, c5 = st.columns(5)
        relate = {
            "partition": slurm_choice(
                c1,
                f"{what} partition",
                "relate_partition",
                sorted((info or {}).get("partitions", {})),
            ),
            "qos": slurm_choice(
                c2,
                f"{what} qos",
                "relate_qos",
                core.usable_qos(
                    info or {}, st.session_state.get("relate_partition") or None
                ),
            ),
        }
        if not single:
            relate["mem"] = c3.text_input(
                "relate mem", **_init("relate_mem", value="")
            )
            for col, key, label in (
                (c4, "cpus", "relate cpus (0 = default)"),
                (c5, "time", "relate minutes (0 = default)"),
            ):
                relate[key] = (
                    int(
                        col.number_input(
                            label,
                            min_value=0,
                            **_init(f"relate_{key}", value=0),
                        )
                    )
                    or None
                )
    return relate, {"format": fmt if zipped else None}


def relations_form(labels: list[str]) -> tuple[list[dict], dict]:
    """Relations between segmentations, and the review rules.

    Parameters
    ----------
    labels : list of str
        The run's label names.

    Returns
    -------
    tuple
        `(relations, review rules)`.
    """
    st.caption(
        "Each row relates every object of `a` to the `b` object it overlaps "
        "most, written as a two-sheet Excel workbook in work_dir."
    )
    # A loaded config brings its own rows; the key changes with each load,
    # since an editor only takes its rows when first drawn.
    loaded = st.session_state.get("loaded", 0)
    rows = st.data_editor(
        st.session_state.get(
            "loaded_relations",
            [{"a": labels[0], "b": labels[-1], "output": "relations.xlsx"}]
            if len(labels) > 1
            else [],
        ),
        num_rows="dynamic",
        column_config={
            "a": st.column_config.SelectboxColumn(
                "a",
                options=labels,
                help="The objects to relate, one row each in the workbook "
                "(say the nuclei).",
            ),
            "b": st.column_config.SelectboxColumn(
                "b",
                options=labels,
                help="What each of them is related to: the b object it "
                "overlaps most (say the cell holding the nucleus).",
            ),
            "output": st.column_config.TextColumn(
                "output (.xlsx)",
                help="The workbook's file name, in work_dir: a sheet per "
                "a object and one per b object (with its count of a).\n\n"
                "Example: `nuclei_to_cells.xlsx`",
            ),
            "max_distance_um": st.column_config.NumberColumn(
                "max distance (µm)",
                min_value=0.0,
                help="an `a` object touching no `b` gets the nearest one "
                "within this distance (blank: overlap only)",
            ),
        },
        key=f"relations_{loaded}",
    )
    relations = [
        r for r in rows if r.get("a") and r.get("b") and r.get("output")
    ]
    with st.expander(
        "Review rules (what `patchworks review` flags)",
        icon=":material/rule:",
    ):
        st.caption(
            "A child outside every parent, or less than min_overlap inside "
            "one, is always flagged. Add how many of each child a parent "
            "should hold: a cell with no nucleus, or 3 cilia, is then "
            "flagged too."
        )
        rules = st.data_editor(
            st.session_state.get("loaded_rules", []),
            num_rows="dynamic",
            column_config={
                "parent": st.column_config.SelectboxColumn(
                    "parent",
                    options=labels,
                    help="The objects that hold others (say the cells).",
                ),
                "child": st.column_config.SelectboxColumn(
                    "child",
                    options=labels,
                    help="What they should hold (say the nuclei).",
                ),
                "min": st.column_config.NumberColumn(
                    "min",
                    min_value=0,
                    step=1,
                    help="The fewest a parent should hold; fewer is flagged."
                    "\n\nExample: 1 nucleus per cell",
                ),
                "max": st.column_config.NumberColumn(
                    "max",
                    min_value=0,
                    step=1,
                    help="The most; blank: the same as min.\n\n"
                    "Example: 2 cilia per cell",
                ),
            },
            key=f"review_rules_{loaded}",
        )
        min_overlap = st.number_input(
            "min_overlap",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            **_init("min_overlap", value=0.5),
        )
        st.markdown("**Position** (apical / basal / lateral / central)")
        c1, c2, c3 = st.columns(3)
        pos_child = c1.selectbox(
            "classify", ["(none)"] + labels, **_init("pos_child")
        )
        pos_parent = c2.selectbox(
            "in", labels, **_init("pos_parent", index=min(1, len(labels) - 1))
        )
        pos_apical = c3.selectbox(
            "apical is",
            [f"away from {n}" for n in labels] + ["+z", "-z"],
            **_init("pos_apical"),
        )
    expect: dict = {}
    for r in rules:
        if r.get("parent") and r.get("child") and r.get("min") is not None:
            hi = r.get("max") if r.get("max") is not None else r["min"]
            expect.setdefault(r["parent"], {})[r["child"]] = (
                int(r["min"]) if hi == r["min"] else [int(r["min"]), int(hi)]
            )
    review = {
        "expect": expect,
        "min_overlap": None if min_overlap == 0.5 else float(min_overlap),
    }
    if pos_child != "(none)":
        review["position"] = {
            pos_child: {
                "parent": pos_parent,
                "apical": pos_apical.removeprefix("away from "),
            }
        }
    return relations, review


def simple_view(notice) -> None:
    """Hide the Advanced-only groups drawn, unless they hold changes.

    A group whose fields hold another value than the default (from a
    template, a past run, or set in Advanced) stays in sight, and *notice*
    says which, so Simple never hides a setting that changes the run.

    Parameters
    ----------
    notice : streamlit container
        Where to say what is shown anyway (under the mode switch).
    """
    hidden, kept = core.simple_view(st.session_state, _advanced_drawn)
    style = core.simple_style(hidden)
    if style:
        st.html(style)
    if kept:
        parts = []
        for group, k, keys in kept:
            title = core.ADVANCED_ONLY[group][0]
            where = ""
            if k:
                i = int(k[1:-1])
                where = f"{st.session_state.get(f'{k}lbl') or i + 1}: "
            names = ", ".join(f"`{SHORT_KEYS.get(key, key)}`" for key in keys)
            parts.append(f"{where}{title} ({names})")
        notice.caption(
            ":material/visibility: Shown although Simple hides them, as "
            "they are not at their defaults: "
            + "; ".join(parts)
            + ". **Advanced** shows every setting."
        )


# ---------------------------------------------------------------------------
# Check, plan and launch
# ---------------------------------------------------------------------------


def upload(client, files: dict) -> None:
    """Write the run's config files to the cluster.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    files : dict
        The run's config files, `{remote path: config}`.
    """
    for path in files:
        parent = path.rsplit("/", 1)[0]
        run(client, f"mkdir -p {shlex.quote(parent)}", login=False)
    for path, content in files.items():
        write_remote(client, path, yaml.safe_dump(content, sort_keys=False))


def run_config_path(files: dict) -> str:
    """The file a run is started from: its multi.yaml, or its one config.

    Parameters
    ----------
    files : dict
        The run's config files, `{remote path: config}`.

    Returns
    -------
    str
    """
    return next(
        (p for p in files if p.endswith("/multi.yaml")), next(iter(files))
    )


def check_on_cluster(client, wf_dir, setup, files) -> dict:
    """Upload the configs and run `scripts/check.py` on them there.

    On the cluster, in the run's environment: the installed Cellpose
    models, the plugins and the converted image are all there to check
    against, as the run itself will.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    wf_dir : str
        The workflow folder on the cluster.
    setup : str
        The environment setup line (module load, pixi shell-hook ...).
    files : dict
        The run's config files, `{remote path: config}`.

    Returns
    -------
    dict
        check.py's report; `{"error", "output"}` if it could not run.
    """
    upload(client, files)
    rc, out, err = run(
        client,
        core.inner_command(
            wf_dir, setup, core.check_command(run_config_path(files))
        ),
        timeout=600,
    )
    report = core.parse_json_output(out)
    if report is None:
        return {
            "error": core.explain_remote_error(err or out) or f"exit {rc}",
            "output": (out + err)[-20000:],
        }
    return report


def _wide_image(picture, **kwargs) -> None:
    """An image as wide as the page (Streamlit renamed the option).

    Parameters
    ----------
    picture : bytes
        The image.
    **kwargs
        More `st.image` arguments, e.g. `caption`.
    """
    try:
        st.image(picture, width="stretch", **kwargs)
    except Exception:  # noqa: BLE001 - an older Streamlit
        st.image(picture, use_container_width=True, **kwargs)


def show_previews(report: dict) -> None:
    """Each segmentation's tried tile, full width, with what it found.

    Parameters
    ----------
    report : dict
        check.py's report.
    """
    for seg in report.get("segmentations", []):
        plan = seg.get("plan") or {}
        if not plan.get("preview"):
            continue
        with st.container(border=True):
            st.markdown(f"##### {seg['label_name']}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("objects in this tile", plan.get("preview_objects", "?"))
            c2.metric("seconds per tile", f"{plan['seconds_per_tile']:.0f}")
            if plan.get("gpu_hours") is not None:
                c3.metric("GPU hours, whole run", f"{plan['gpu_hours']:.1f}")
            if plan.get("suggested_overlap"):
                c4.metric("overlap auto uses", str(plan["suggested_overlap"]))
            try:
                with get_sftp().open(plan["preview"]) as fh:
                    picture = fh.read()
            except OSError:
                st.caption(f"no picture at {plan['preview']}")
                continue
            plane = plan.get("preview_plane")
            _wide_image(
                picture,
                caption=f"The fullest tile tried (#{plan['preview_tile']}"
                + (
                    ""
                    if plane is None
                    else f", plane {plane}, the one with the most objects"
                )
                + "): the image, and the objects outlined. Objects up to "
                + (
                    f"{plan['object_extent_p90']} pixels ([z, y, x], 90%)."
                    if plan.get("object_extent_p90")
                    else "? pixels."
                ),
            )


def show_check(report: dict) -> None:
    """Problems first, then the plan of every segmentation.

    Parameters
    ----------
    report : dict
        check.py's report.
    """
    if "error" in report:
        st.error(f"check could not run: {report['error']}")
        with st.expander("output", icon=":material/terminal:"):
            st.code(report.get("output") or "(none)", language="text")
        return
    for problem in report["shared_problems"]:
        st.error(problem, icon=":material/error:")
    for seg in report["segmentations"]:
        for problem in seg["problems"]:
            st.error(f"**{seg['label_name']}**: {problem}")
        if seg.get("plan_error"):
            st.error(f"**{seg['label_name']}**: {seg['plan_error']}")
        # What Launch will do: redone work and ignored changes stand out.
        launch = seg.get("launch") or {}
        text = f"**{seg['label_name']}** on Launch: {launch.get('text')}"
        if launch.get("state") == "redo":
            st.warning(text, icon=":material/restart_alt:")
        elif launch.get("state") == "done_other_settings":
            st.warning(text, icon=":material/info:")
        elif launch:
            st.caption(text)
    rows = [
        core.plan_row(seg["label_name"], seg["plan"], seg.get("launch"))
        for seg in report["segmentations"]
        if seg.get("plan")
    ]
    if report["valid"]:
        st.success("Every config is valid.", icon=":material/check_circle:")
    if rows:
        # One column per segmentation: a dozen fields stay readable.
        import pandas as pd

        table = pd.DataFrame(rows).set_index("segmentation").T.astype(str)
        st.dataframe(table)
    elif report["valid"] and not report["converted"]:
        st.info(
            "Not converted yet, so no plan: launch **Convert only** below, "
            "and check again once that job is DONE (Jobs tab).",
            icon=":material/hourglass_empty:",
        )


def start_job(
    client, *, wf_dir, setup, inner, name, mode, slurm, record
) -> dict | None:
    """Start *inner* as a SLURM job or detached on the login node, and record
    it on the cluster so the Jobs tab finds it again.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    wf_dir : str
        The workflow folder on the cluster.
    setup : str
        The environment setup line (module load, pixi shell-hook ...).
    inner : str
        The shell line to run.
    name : str
        The run's name, `<kind>_<stamp>`: its log's and script's names.
    mode : str
        :data:`launcher_core.SLURM_JOB`, or the login node.
    slurm : dict
        The controller job's settings (`time`, `mem`, `partition`...).
    record : dict
        More to record with the job (`kind`, `config`...).

    Returns
    -------
    dict or None
        The job recorded; None when it could not start.
    """
    log_dir = f"{wf_dir}/{core.LOG_DIR}"
    log = f"{log_dir}/{name}.log"
    rc, _, err = run(client, f"mkdir -p {shlex.quote(log_dir)}", login=False)
    if rc:
        st.error(f"could not create {log_dir}: {err}")
        return None
    job = {
        **record,
        "name": name,
        "log": log,
        "started": name.rsplit("_", 1)[-1],
        "mode": mode,
        # What Relaunch and Unlock need, later and from any browser.
        "setup": setup,
        "inner": inner,
        "slurm": slurm,
    }
    if mode == core.SLURM_JOB:
        script = f"{log_dir}/{name}.sbatch"
        write_remote(client, script, core.controller_job_script(inner, **slurm))
        label = name.rsplit("_", 1)[0]
        rc, out, err = run(
            client,
            core.inner_command(
                wf_dir,
                setup,
                core.sbatch_command(script, name=f"pw-{label}", log=log),
            ),
        )
        job["slurm_job"] = core.parse_sbatch(out)
        if rc or not job["slurm_job"]:
            st.error(f"sbatch failed ({rc}):\n{out}\n{err}")
            why = core.explain_sbatch_error(
                f"{out}\n{err}", cluster_info(), slurm
            )
            if why:
                st.info(why, icon=":material/lightbulb:")
            return None
        st.success(f"submitted as SLURM job {job['slurm_job']}")
    else:
        rc, out, err = run(client, core.detached_command(inner, log))
        job["pid"] = core.parse_tag(out, "PID")
        if not job["pid"]:
            st.error(f"failed to start:\n{out}\n{err}")
            return None
        st.success(f"started on the login node (PID {job['pid']})")
    write_remote(
        client,
        f"{wf_dir}/{core.REGISTRY}",
        core.registry_line(job),
        append=True,
    )
    st.caption(f"log: {log} — follow it in the Jobs tab")
    return job


def launch(
    client,
    *,
    wf_dir,
    setup_cmd,
    files,
    name,
    mode,
    profile,
    slurm,
    convert_only=False,
    batch=None,
):
    """Upload *files* and start the run.

    A single config runs `snakemake`; a multi run (whose files include a
    `multi.yaml`) runs `scripts/run_multi.py`, which segments, relates
    and bundles.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    wf_dir : str
        The workflow folder on the cluster.
    setup_cmd : str
        The environment setup line.
    files : dict
        The run's config files, `{remote path: config}`.
    name : str
        The run's name.
    mode : str
        Dry run, or one of the two submit modes.
    profile : str
        The Snakemake workflow profile.
    slurm : dict
        The controller job's settings.
    convert_only : bool, optional
        Only the conversion runs (from the first segmentation's config), as
        run_multi's first phase would.
    batch : dict, optional
        Run these settings on many images instead: the batch file
        (:func:`launcher_core.build_batch`).

    Returns
    -------
    dict or None
        The job started.
    """
    if convert_only:
        name = f"convert_{name.rsplit('_', 1)[-1]}"
    if batch:
        name = f"batch_{name.rsplit('_', 1)[-1]}"
    st.write(f":material/upload: uploading {len(files)} config file(s)…")
    upload(client, files)
    multi = next((p for p in files if p.endswith("/multi.yaml")), None)
    first = next(p for p in files if not p.endswith("/multi.yaml"))
    work_dir = files[first]["work_dir"]
    if convert_only:
        state = f"{work_dir.rstrip('/')}/.snakemake_convert"
        run(client, f"mkdir -p {shlex.quote(state)}", login=False)
        command = core.convert_command(
            first, files[first], mode, workflow_dir=wf_dir, profile=profile
        )
        multi = None
    elif batch:
        batch_path = f"{multi.rsplit('/', 1)[0]}/batch.yaml"
        upload(client, {batch_path: batch})
        command = core.batch_command(batch_path, mode, profile=profile)
    elif multi:
        command = core.multi_command(multi, mode, profile=profile)
    else:
        command = core.snakemake_command(
            first,
            mode,
            profile=profile,
            label=files[first].get("label_name", "labels"),
        )
    inner = core.inner_command(wf_dir, setup_cmd, command)

    if mode != core.DRY_RUN and not convert_only:
        # Here, on the login node: the controller job and the GPU nodes may
        # have no internet access, and the first segment job would fail.
        st.write(
            ":material/cloud_download: fetching the models on the login node…"
        )
        with st.spinner("fetching the models on the login node…"):
            rc, out, err = run(
                client,
                core.inner_command(
                    wf_dir, setup_cmd, core.fetch_command(multi or first)
                ),
                timeout=1800,
            )
        if rc:
            st.warning(
                "Could not fetch the models here: "
                f"{core.explain_remote_error(err or out)}. The run fetches them "
                "itself, which fails if its nodes have no internet access.",
                icon=":material/cloud_off:",
            )
        else:
            st.caption(
                ":material/cloud_done: "
                + "; ".join(
                    line.removeprefix("[fetch] ")
                    for line in out.splitlines()
                    if line.startswith("[fetch]")
                )
            )
    if mode == core.DRY_RUN:
        with st.spinner("dry run…"):
            rc, out, err = run(client, inner, timeout=900)
        (st.success if rc == 0 else st.error)(f"dry run exited {rc}")
        st.code(
            (out + err)[-20000:] or "(no output)", language="text", height=400
        )
        return rc == 0
    st.write(
        ":material/send: submitting the controller job…"
        if mode == core.SLURM_JOB
        else ":material/play_arrow: starting the controller…"
    )
    return start_job(
        client,
        wf_dir=wf_dir,
        setup=setup_cmd,
        inner=inner,
        name=name,
        mode=mode,
        slurm=slurm,
        record={
            "config": batch_path if batch else multi or first,
            "work_dir": batch["output"] if batch else work_dir,
            "kind": "convert"
            if convert_only
            else "batch"
            if batch
            else "multi"
            if multi
            else "single",
        },
    )


def batch_form(config: str, cfg: dict) -> dict:
    """Which images to run these settings on, and where the results go.

    Parameters
    ----------
    config : str
        The run's multi config on the cluster.
    cfg : dict
        The first segmentation's config: its image and results folder are
        what the fields start from.

    Returns
    -------
    dict
        The batch file.
    """
    # A folder of planes is named by its folder in a batch.
    image = str(cfg["input"])
    if core.is_glob(image):
        image = image.rsplit("/", 1)[0]
    text = st.text_area(
        "images, one per line",
        placeholder="control = /data/day3/*.czi\ntreated = /data/day18/*.czi",
        **_init("batch_images", value=image),
    )
    c1, c2, c3 = st.columns([4, 1, 2], vertical_alignment="bottom")
    output = c1.text_input(
        "results folder of all the images",
        **_init(
            "batch_output", value=f"{str(cfg['work_dir']).rstrip('/')}_batch"
        ),
    )
    at_once = c2.number_input(
        "at once", 1, 20, **_init("batch_at_once", value=2)
    )
    series = c3.checkbox(
        "they are time series", **_init("batch_series", value=False)
    )
    st.caption(
        "The image and results folder of the Configure tab are not used: "
        "only its settings. Check and Try above are of that image."
    )
    return core.build_batch(
        config, text, output.strip(), at_once=int(at_once), series=series
    )


# A click on Launch is kept until the page reaches the button again: one
# made while the page was still drawing (it waits on the cluster) was lost
# to the next redraw -- a refresh of the Jobs tab, or the page catching up
# -- and had to be made twice. Only a recent one counts.
_LAUNCH_REQUEST_TTL = 300


def _request_launch() -> None:
    """The Launch button's callback: ask for a launch on the next run."""
    st.session_state["launch_requested"] = time.time()
    # At once, before the page is redrawn (which takes a while).
    st.toast(
        "Launching… the page first catches up, then each step shows below "
        "the button.",
        icon=":material/rocket_launch:",
    )


def _launch_requested() -> bool:
    """Whether Launch was clicked (once: the request is used up)."""
    asked = st.session_state.pop("launch_requested", None)
    return asked is not None and time.time() - asked < _LAUNCH_REQUEST_TTL


def _launch_now(
    mode,
    overrides,
    profile,
    profile_text,
    run_setup,
    files,
    slurm,
    convert_only,
    batch=None,
) -> bool:
    """The Launch button: this run's profile (with the resource changes),
    then :func:`launch`.

    Parameters
    ----------
    mode : str
        Dry run, or one of the two submit modes.
    overrides : dict
        The resource changes, `{rule: {key: value}}`.
    profile : str
        The workflow profile.
    profile_text : str
        Its YAML, for this run's own copy.
    run_setup : str
        The environment setup line.
    files : dict
        The run's config files, `{remote path: config}`.
    slurm : dict
        The controller job's settings.
    convert_only : bool
        Only the conversion.
    batch : dict, optional
        The batch file, to run many images.

    Returns
    -------
    bool
        Whether the run started.
    """
    run_profile = profile
    if overrides and mode != core.DRY_RUN:
        st.write(":material/tune: writing this run's profile…")
        # This run's own copy of the profile, with the changes.
        run_profile = (
            f"{wf_dir}/config/launcher_{st.session_state['run_name']}_profile"
        )
        run(client, f"mkdir -p {shlex.quote(run_profile)}", login=False)
        write_remote(
            client,
            f"{run_profile}/config.yaml",
            core.profile_with_overrides(profile_text, overrides),
        )
    return bool(
        launch(
            client,
            wf_dir=wf_dir,
            setup_cmd=run_setup,
            files=files,
            name=st.session_state["run_name"],
            mode=mode,
            profile=run_profile,
            slurm=slurm,
            convert_only=convert_only,
            batch=batch,
        )
    )


def submit_timing(client, *, wf_dir, setup, files, name, segment, account):
    """A short GPU job trying the method on real tiles (check --sample).

    It runs where the segment jobs run -- their partition, QOS and GPU --
    so the seconds per tile are the ones the run will see, and draws one
    segmented tile per segmentation, to judge the settings by.

    Parameters
    ----------
    client : paramiko.SSHClient
        The connection to the cluster.
    wf_dir : str
        The workflow folder on the cluster.
    setup : str
        The environment setup line (module load, pixi shell-hook ...).
    files : dict
        The run's config files, `{remote path: config}`.
    name : str
        The run's name.
    segment : dict
        The segment rule's resources.
    account : str
        The SLURM account; empty for the default.

    Returns
    -------
    dict or None
        The job started.
    """
    upload(client, files)
    first = next(c for p, c in files.items() if not p.endswith("multi.yaml"))
    stamp = name.rsplit("_", 1)[-1]
    previews = f"{first['work_dir'].rstrip('/')}/previews/{stamp}"
    inner = core.inner_command(
        wf_dir,
        setup,
        core.check_command(run_config_path(files), sample=3, preview=previews),
    )
    mem = core.first_attempt(segment.get("mem_mb")) or 16000
    # The segment jobs' time (tiles can take many minutes each), capped: a
    # try stops itself in time to report what it has (plan_run).
    minutes = min(int(core.first_attempt(segment.get("runtime")) or 60), 240)
    return start_job(
        client,
        wf_dir=wf_dir,
        setup=setup,
        inner=inner,
        name=f"timing_{name.rsplit('_', 1)[-1]}",
        mode=core.SLURM_JOB,
        slurm={
            "time": f"{minutes // 60:02d}:{minutes % 60:02d}:00",
            "mem": f"{mem}M",
            "partition": segment.get("slurm_partition") or "",
            "qos": segment.get("qos") or "",
            "account": account,
            "gres": segment.get("gres") or "",
            "cpus": int(segment.get("cpus_per_task") or 4),
        },
        record={
            "config": run_config_path(files),
            "kind": "check",
            "previews": previews,
        },
    )


def cluster_info(refresh: bool = False) -> dict | None:
    """Partitions, QOS and accounts (sinfo, sacctmgr), once per connection.

    Parameters
    ----------
    refresh : bool, optional
        Ask the cluster again.

    Returns
    -------
    dict or None
        None when the cluster answers neither (not SLURM, or no such
        commands on the login shell's PATH): the fields are then typed in.
    """
    if refresh or "cluster_info" not in st.session_state:
        _, out, _ = run(get_client(), core.CLUSTER_INFO_COMMAND, timeout=60)
        info = core.parse_cluster_info(out)
        st.session_state["cluster_info"] = (
            info if info["partitions"] or info["assoc"] else None
        )
        _cache_with_connection("cluster_info")
    return st.session_state["cluster_info"]


def controller_qos_default(preset: dict, time: str) -> str:
    """The controller's QOS: the preset's, else one that allows *time* when
    the default QOS may not.

    Follows *time* and the partition while the QOS shown is still the one
    chosen here, not one the user picked.

    Parameters
    ----------
    preset : dict
        The cluster preset.
    time : str
        The controller's time limit.

    Returns
    -------
    str
        "" for the default.
    """
    if preset.get("controller_qos"):
        return preset["controller_qos"]
    suggested = core.qos_for(
        cluster_info() or {},
        st.session_state.get("ctrl_partition") or None,
        core.slurm_minutes(time),
    )
    if (
        "ctrl_qos" in st.session_state
        and st.session_state["ctrl_qos"]
        == st.session_state.get("ctrl_qos_auto")
        and suggested != st.session_state["ctrl_qos"]
    ):
        st.session_state["ctrl_qos"] = suggested
    st.session_state["ctrl_qos_auto"] = (
        suggested
        if st.session_state.get("ctrl_qos", suggested) == suggested
        else st.session_state.get("ctrl_qos_auto")
    )
    return suggested


def _set_qos(qos: str) -> None:
    """Put *qos* in the controller's QOS field.

    Parameters
    ----------
    qos : str
        The QOS.
    """
    st.session_state["ctrl_qos"] = qos


def slurm_choice(
    container,
    label: str,
    key: str,
    options: list[str],
    default: str = "",
    help: str | None = None,
) -> str:
    """A dropdown of what the cluster offers; anything else can be typed.

    Blank means SLURM's default (the default partition, the account's
    default QOS).

    Parameters
    ----------
    container : streamlit container
        Where to draw it.
    label : str
        The field's label.
    key : str
        Its widget key.
    options : list of str
        What the cluster offers; with none, a text field.
    default : str, optional
        The value shown first.
    help : str, optional
        Its explanation.

    Returns
    -------
    str
    """
    if not options:
        return container.text_input(
            label, **_init(key, help=help, value=default)
        )
    choices = ["", *options]
    if default and default not in choices:
        choices.append(default)
    if key in st.session_state and st.session_state[key] not in choices:
        choices.append(st.session_state[key])
    return (
        container.selectbox(
            label,
            choices,
            format_func=lambda o: o or "(default)",
            accept_new_options=True,
            **_init(key, help=help, index=choices.index(default)),
        )
        or ""
    )


def resources_editor(resources: dict, info: dict | None = None) -> dict:
    """The profile's resources per rule, editable.

    With the cluster's *info*, partition, QOS and GPU are picked from what
    it has and the account may use.

    Parameters
    ----------
    resources : dict
        Each rule's resources, from the profile.
    info : dict, optional
        What :func:`launcher_core.parse_cluster_info` read.

    Returns
    -------
    dict
        The overrides, `{rule: {key: value}}`.
    """
    rules = [
        r for r in ("segment", "convert", "prepare", "merge") if r in resources
    ]
    rows = [
        {
            "rule": rule,
            "partition": resources[rule].get("slurm_partition") or "",
            "qos": resources[rule].get("qos") or "",
            "gres": resources[rule].get("gres") or "",
            "CPUs": core.first_attempt(resources[rule].get("cpus_per_task")),
            "runtime (min)": core.first_attempt(resources[rule].get("runtime")),
            "memory (MB, 1st try)": core.first_attempt(
                resources[rule].get("mem_mb")
            ),
        }
        for rule in rules
    ]
    pick: dict = {}
    if info:

        def column(name, values, help):
            """A dropdown column of *values* (and any value already in it).

            Parameters
            ----------
            name : str
                The column.
            values : iterable of str
                What the cluster offers.
            help : str
                Its explanation.

            Returns
            -------
            streamlit column config
            """
            current = {r[name] for r in rows if r[name]}
            return st.column_config.SelectboxColumn(
                name, options=sorted(set(values) | current), help=help
            )

        pick = {
            "partition": column(
                "partition", info["partitions"], "from sinfo: see Partitions"
            ),
            "qos": column(
                "qos", core.usable_qos(info), "the QOS your account may use"
            ),
            "gres": column(
                "gres",
                {g for p in info["partitions"].values() for g in p["gres"]},
                "a GPU of any type (gpu:1) or of one type",
            ),
        }
    edited = st.data_editor(
        rows,
        hide_index=True,
        disabled=["rule"],
        key=f"resources_{hash(str(rows))}",
        column_config={
            **pick,
            "CPUs": st.column_config.NumberColumn(
                min_value=1,
                step=1,
                help="cpus_per_task: the job's CPU cores. Segment: Cellpose "
                "builds 3-D masks on the CPU while the GPU waits, and the "
                "next tile is read meanwhile (8-12 helps); merge and "
                "convert use every core they get.",
            ),
            "runtime (min)": st.column_config.NumberColumn(min_value=1),
            "memory (MB, 1st try)": st.column_config.NumberColumn(
                min_value=1000, help="each retry asks for this much more"
            ),
        },
    )
    overrides: dict = {}
    names = {
        "partition": "slurm_partition",
        "qos": "qos",
        "gres": "gres",
        "CPUs": "cpus_per_task",
        "runtime (min)": "runtime",
        "memory (MB, 1st try)": "mem_mb",
    }
    for before, after in zip(rows, edited):
        for column, key in names.items():
            if after[column] != before[column]:
                value = after[column]
                if key == "cpus_per_task" and value not in (None, ""):
                    value = int(value)
                overrides.setdefault(after["rule"], {})[key] = value
        # A partition changed, its QOS not: the old one is usually refused
        # there (a100 takes a100-*, not rtx4090-1day). Pick one it takes.
        if info and after["partition"] != before["partition"]:
            part = after["partition"]
            if core.qos_refused(info, part, after["qos"]):
                minutes = core.first_attempt(after["runtime (min)"])
                qos = core.fitting_qos(info, part, minutes)
                overrides.setdefault(after["rule"], {})["qos"] = qos
                st.caption(
                    f":material/build: {after['rule']}: QOS "
                    f"**{qos or 'your default'}**, as partition {part} does "
                    f"not take {after['qos']}"
                )
    return overrides


STATE_COLORS = {
    "RUNNING": "green",
    "PENDING": "orange",
    "DONE": "gray",
    "UNKNOWN": "orange",
}


def job_actions(
    job: dict,
    state: str,
    alive: bool,
    setup: str,
    auto: bool = False,
    run_jobs: list[str] | None = None,
    queue: list[dict] | None = None,
) -> None:
    """The job's state, and Stop / Cancel all / Unlock / Relaunch.

    Parameters
    ----------
    job : dict
        The launched run, as the registry records it.
    state : str
        RUNNING, PENDING, DONE or UNKNOWN.
    alive : bool
        Whether it still runs.
    setup : str
        The environment setup line (module load, pixi shell-hook ...).
    auto : bool, optional
        The page refreshes itself.
    run_jobs : list of str, optional
        This run's SLURM jobs still in the queue (its controller included),
        pre-selected in "Cancel jobs".
    queue : list of dict, optional
        All your patchworks jobs in the queue, any of which may be added.
    """
    ident = job.get("slurm_job") or job.get("pid")
    kind = "SLURM job" if job.get("slurm_job") else "PID"
    color = STATE_COLORS.get(state, "red")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"**state**  \n:{color}[**{state}**]")
        c2.markdown(f"**{kind}**  \n{ident}")
        c3.markdown(f"**started**  \n{job['started']}")
        c4.button("Refresh", icon=":material/refresh:", key="refresh_job")
        c4.caption(
            f":material/schedule: updated {time.strftime('%H:%M:%S')}"
            + (" · every 15 s" if auto and alive else "")
        )
        st.caption(f"config: `{job.get('config')}`")
        c1, c2, c3 = st.columns(3)
        if alive:
            with c1.popover("Stop", icon=":material/stop_circle:"):
                st.markdown(
                    "Stops the run as Ctrl-C would: Snakemake cancels the "
                    "jobs it submitted, then exits. Finished steps stay "
                    "done; launching again resumes."
                )
                if st.button("Stop it", type="primary", key="stop"):
                    rc, out, err = run(
                        client,
                        core.inner_command(
                            wf_dir, setup_cmd, core.stop_command(job)
                        )
                        if job.get("slurm_job")
                        else core.stop_command(job),
                        login=bool(job.get("slurm_job")),
                        timeout=60,
                    )
                    (st.success if rc == 0 else st.error)(
                        "asked to stop" if rc == 0 else f"{out}{err}"
                    )
                if st.button("Force stop", key="kill"):
                    rc, out, err = run(
                        client,
                        core.inner_command(
                            wf_dir,
                            setup_cmd,
                            core.stop_command(job, force=True),
                        )
                        if job.get("slurm_job")
                        else core.stop_command(job, force=True),
                        login=bool(job.get("slurm_job")),
                        timeout=60,
                    )
                    (st.success if rc == 0 else st.error)(
                        "killed" if rc == 0 else f"{out}{err}"
                    )
                    st.caption(
                        "Jobs it had submitted may keep running: "
                        "**Cancel all its jobs** ends them."
                    )
        queue = queue or []
        run_jobs = run_jobs or []
        if queue:
            names = {r["job"]: r["name"] for r in queue}
            label = (
                f"Cancel jobs ({len(run_jobs)} of this run)"
                if run_jobs
                else "Cancel jobs"
            )
            with st.popover(label, icon=":material/cancel:"):
                st.markdown(
                    "Cancels the chosen SLURM jobs at once: running steps are "
                    "lost, finished ones stay. Then **Unlock** this run "
                    "before launching it again. Pre-selected: the jobs this "
                    "run's log says it submitted, and its controller."
                )
                chosen = st.multiselect(
                    "jobs",
                    list(names),
                    default=run_jobs,
                    format_func=lambda i: (
                        f"{i} · {names[i]}"
                        + (" · this run" if i in run_jobs else "")
                    ),
                    key="cancel_ids",
                )
                if st.button(
                    "Cancel them",
                    type="primary",
                    key="cancel_all",
                    disabled=not chosen,
                ):
                    rc, out, err = run(
                        client,
                        core.inner_command(
                            wf_dir, setup_cmd, core.cancel_command(chosen)
                        ),
                        timeout=60,
                    )
                    (st.success if rc == 0 else st.error)(
                        f"cancelled {len(chosen)} job(s)"
                        if rc == 0
                        else core.explain_remote_error(err or out)
                    )
        elif job.get("slurm_job"):
            st.caption(
                ":material/check_circle: None of your patchworks jobs is in "
                "the queue."
            )
        unlock = core.unlock_command(job, wf_dir)
        if not alive and unlock:
            if c2.button(
                "Unlock",
                icon=":material/lock_open:",
                help="after a run was killed: Snakemake then refuses to "
                "start again (directory cannot be locked) until unlocked",
            ):
                rc, out, err = run(
                    client,
                    core.inner_command(wf_dir, setup, unlock),
                    timeout=300,
                )
                (st.success if rc == 0 else st.error)(
                    "unlocked"
                    if rc == 0
                    else core.explain_remote_error(err or out)
                )
        if not alive and job.get("inner"):
            if c3.button(
                "Relaunch",
                icon=":material/replay:",
                help="the same command again: it resumes where this one "
                "stopped",
            ):
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                start_job(
                    client,
                    wf_dir=wf_dir,
                    setup=job.get("setup", setup_cmd),
                    inner=job["inner"],
                    name=f"{job['name'].rsplit('_', 1)[0]}_{stamp}",
                    mode=job["mode"],
                    slurm=job.get("slurm") or {},
                    record={
                        k: job[k]
                        for k in ("config", "work_dir", "kind")
                        if k in job
                    },
                )


def clear_jobs(container, jobs: list[dict], text: str, picked: dict) -> None:
    """Shorten the job list (and Configure's past launches).

    This job, or every job that has ended. Logs and results stay on the
    cluster.

    Parameters
    ----------
    container : streamlit container
        Where to draw the button.
    jobs : list of dict
        The jobs listed.
    text : str
        The registry file's text.
    picked : dict
        The job shown.
    """
    path = f"{wf_dir}/{core.REGISTRY}"
    with container.popover("Clear", icon=":material/delete_sweep:"):
        st.caption(
            "Takes jobs off this list and off Configure's past launches. "
            "Their logs and results stay on the cluster."
        )
        if st.button(
            f"Forget {picked['name']}",
            key="forget_one",
            disabled=st.session_state.get(f"alive_{picked['name']}", False),
            help="not while it runs: stop it first",
        ):
            write_remote(
                client, path, core.registry_without(text, {picked["name"]})
            )
            st.rerun()
        if st.button("Forget all ended jobs", key="forget_ended"):
            _, out, _ = run(
                client,
                core.inner_command(
                    wf_dir, setup_cmd, core.running_command(jobs)
                ),
                timeout=60,
            )
            ended = core.ended_jobs(jobs, out)
            write_remote(client, path, core.registry_without(text, ended))
            st.toast(f"forgot {len(ended)} ended job(s)")
            st.rerun()


def queue_view(rows: list[dict]) -> None:
    """Your patchworks jobs in the SLURM queue, and why each waits.

    Parameters
    ----------
    rows : list of dict
        From :func:`launcher_core.parse_queue`.
    """
    if not rows:
        return
    running = sum(r["state"] == "RUNNING" for r in rows)
    with section(
        ":material/queue: In the queue",
        f"{running} running, {len(rows) - running} waiting (all your "
        "patchworks jobs)",
    ):
        st.dataframe(rows, hide_index=True)
        for row in rows:
            if row["why it waits"].startswith("NEVER STARTS"):
                st.error(
                    f"job {row['job']} ({row['name']}): {row['why it waits']}",
                    icon=":material/block:",
                )


# The logs' last lines, fetched together once per refresh (fetch_job).
_TAILS: dict[str, str] = {}
TAIL_LINES = 300


def _fetch_tails(paths) -> None:
    """The last lines of each log in *paths*, in one command.

    Parameters
    ----------
    paths : iterable of str
        Remote logs; those already fetched are skipped.
    """
    paths = [p for p in dict.fromkeys(paths) if p and p not in _TAILS]
    if not paths:
        return
    _, out, _ = run(
        client,
        core.tails_command(TAIL_LINES),
        login=False,
        timeout=60,
        stdin_text="".join(f"{p}\n" for p in paths),
    )
    _TAILS.update(core.parse_tails(out, paths))


def _tail(path: str, lines: int = 60) -> str:
    """The last *lines* of a remote log (fetched once per page).

    Parameters
    ----------
    path : str
        The log.
    lines : int, optional
        How many lines (default 60).

    Returns
    -------
    str
    """
    if path not in _TAILS:
        _fetch_tails([path])
    return "\n".join(_TAILS[path].splitlines()[-lines:])


def fetch_job(job: dict, setup: str) -> dict:
    """Everything the Jobs tab shows of *job*, fetched first and in parallel.

    So the page is redrawn at once rather than piece by piece.

    Parameters
    ----------
    job : dict
        The launched run, as the registry records it.
    setup : str
        The environment setup line (module load, pixi shell-hook ...).

    Returns
    -------
    dict
        The commands' results, by what they are.
    """
    _TAILS.clear()
    calls = {
        # squeue may live behind `module load`, so SLURM jobs are checked
        # through the setup line; a PID check and a tail need neither it
        # nor a login shell.
        "state": lambda: run(
            client,
            core.inner_command(wf_dir, setup_cmd, core.status_command(job))
            if job.get("slurm_job")
            else core.status_command(job),
            login=bool(job.get("slurm_job")),
            timeout=30,
        ),
        "log": lambda: _fetch_tails([job["log"]]),
    }
    if job.get("slurm_job"):
        # Where the job is in the queue (a try waiting for a GPU, too).
        calls["queue"] = lambda: run(client, core.QUEUE_COMMAND, timeout=30)
    if job.get("config") and job.get("kind") != "check":
        calls |= {
            "steps": lambda: run(
                client, core.steps_command(job["log"]), login=False, timeout=30
            ),
            "status": lambda: run(
                client,
                core.inner_command(
                    wf_dir,
                    setup,
                    core.batch_status_command(job["config"])
                    if job.get("kind") == "batch"
                    else core.run_status_command(
                        job["config"],
                        # This run's failures, not an earlier run's (with
                        # a margin for clocks that differ a little).
                        since=(core.started_epoch(job) or 300) - 300,
                    ),
                ),
                timeout=60,
            ),
        }
    # A few at once: the server caps a connection's open channels.
    with ThreadPoolExecutor(min(4, len(calls))) as pool:
        got = {
            k: f.result()
            for k, f in {k: pool.submit(c) for k, c in calls.items()}.items()
        }
    data = {
        "state": got["state"][1].strip() or "unknown",
        "queue": core.parse_queue(got["queue"][1]) if "queue" in got else [],
        # squeue refused (SLURM busy, not found): said, not an empty queue.
        "queue_error": (
            core.explain_remote_error(got["queue"][2] or got["queue"][1])
            if "queue" in got and got["queue"][0]
            else None
        ),
        "steps": core.parse_steps(got["steps"][1]) if "steps" in got else [],
        "status": got.get("status"),
    }
    # Then the step logs the page shows: failed steps, those not done.
    status = core.parse_json_output((data["status"] or (0, "", ""))[1]) or {}
    _fetch_tails(
        [
            f["log"]
            for f in list(status.get("failures") or [])
            + [
                f
                for seg in status.get("segmentations") or []
                for f in seg.get("failures") or []
            ]
        ]
        # The steps whose logs the page opens (the last few not done), and
        # those whose progress lines fill a bar -- not every running
        # step's: a multi run has hundreds.
        + [
            path
            for step in [s for s in data["steps"] if s["state"] != "done"][-5:]
            + [
                s
                for s in data["steps"]
                if s["state"] != "done"
                and s["rule"] in ("convert", "occupancy", "merge")
            ]
            for path in (step.get("log"), step.get("slurm_log"))
        ]
        # Why the earlier attempts failed: what SLURM wrote at their end.
        + [
            e["slurm_log"]
            for step in data["steps"][-40:]
            for e in step["earlier"]
        ]
    )
    return data


def step_progress(step: dict | None) -> tuple[float, str]:
    """How far a running step got, from the progress lines in its log.

    Parameters
    ----------
    step : dict or None
        The step.

    Returns
    -------
    tuple
        `(fraction, text)`.
    """
    if not step or not step.get("log"):
        return 0.0, "waiting to start"
    progress = core.last_progress(_tail(step["log"], TAIL_LINES))
    earlier = earlier_attempts(step)
    attempt = (
        f" (attempt {step['attempt']}; {'; '.join(earlier)})" if earlier else ""
    )
    if step["state"] == "failed":
        return 0.0, f"failed{attempt}"
    if not progress:
        return 0.0, f"started{attempt}, no progress line yet"
    return progress["fraction"], (
        f"{progress['label']}: {progress['fraction']:.0%}, "
        f"~{progress['left']} left{attempt}"
    )


def segmentation_progress(seg: dict, steps: list[dict]) -> tuple[float, str]:
    """One segmentation's bar.

    Tiles segmented (any method: segment_tile.py checkpoints each), then
    the merge's own progress lines.

    Parameters
    ----------
    seg : dict
        Its status, from status.py.
    steps : list of dict
        The run's steps, from its controller's log
        (:func:`launcher_core.parse_steps`).

    Returns
    -------
    tuple
        `(fraction, text)`.
    """
    total, done = seg["batches"], seg["batches_done"]
    if seg["stage"] == "done":
        return 1.0, "merged"
    # A multi run records each segmentation's Snakemake (scripts/run_multi.py).
    snakemake = seg.get("snakemake") or {}
    if snakemake.get("state") == "failed":
        tiles = seg.get("tiles")
        frac = (
            seg.get("tiles_done", 0) / tiles
            if tiles
            else done / total
            if total
            else 0.0
        )
        text = (
            f"stopped: its Snakemake exited with code {snakemake.get('exit')}"
            f" · {snakemake.get('error') or 'no error message'}"
        )
        if snakemake.get("hint"):
            text += f" → {snakemake['hint']}"
        return frac, text
    if seg["stage"] == "merging":
        merge = next(
            (
                s
                for s in reversed(steps)
                if s["rule"] == "merge"
                and (s.get("log") or "").endswith(
                    f"/{seg['label_name']}/logs/merge.log"
                )
            ),
            None,
        )
        frac, text = step_progress(merge)
        return frac, f"merging · {text}"
    if seg.get("waits_for") and not total:
        return 0.0, (
            f"waiting for {seg['waits_for']} (its seeds) to be merged; "
            "it starts then"
        )
    if not total and seg["stage"] == "converted":
        prepare = next(
            (
                s
                for s in reversed(steps)
                if s["rule"] == "prepare"
                and (s.get("log") or "").endswith(
                    f"/{seg['label_name']}/logs/prepare.log"
                )
            ),
            None,
        )
        if prepare and prepare["state"] != "done":
            return 0.0, (
                "preparing the tiles"
                if prepare["state"] != "failed"
                else "preparing the tiles failed"
            )
        if snakemake.get("state") == "running":
            last = snakemake.get("last") or []
            return 0.0, (
                f"converted; its Snakemake says: {last[-1][:200]}"
                if last
                else "converted; its Snakemake has printed nothing yet"
            )
        return 0.0, "converted, waiting to prepare the tiles"
    if total:
        tiles = seg.get("tiles")
        if tiles:
            return seg.get("tiles_done", 0) / tiles, (
                f"{seg.get('tiles_done', 0)}/{tiles} tiles segmented "
                f"({done}/{total} GPU jobs done)"
            )
        return done / total, f"{done}/{total} GPU jobs done"
    return 0.0, seg["stage"]


def _gb(mem_mb) -> str:
    """Megabytes as GB, for a table.

    Parameters
    ----------
    mem_mb : int or None
        Megabytes.

    Returns
    -------
    str
        `"?"` when unknown.
    """
    return f"{mem_mb / 1000:g} GB" if mem_mb else "?"


def earlier_attempts(step: dict) -> list[str]:
    """Each earlier attempt of *step*: how it ended, with its memory.

    Parameters
    ----------
    step : dict
        The step.

    Returns
    -------
    list of str
    """
    return [
        f"{e['attempt']}: "
        + (
            (
                core.why_killed(_tail(e["slurm_log"]))
                if e.get("slurm_log")
                else None
            )
            or "failed"
        )
        + f" at {_gb(e['mem_mb'])}"
        for e in step.get("earlier", [])
    ]


def memory_advice(steps: list[dict]) -> list[str]:
    """Per step that ran out of memory: how much ran out, what its retry got,
    and the first-try memory to give it next time.

    Parameters
    ----------
    steps : list of dict
        The run's steps, from its controller's log
        (:func:`launcher_core.parse_steps`).

    Returns
    -------
    list of str
    """
    out = []
    for rule in sorted({s["rule"] for s in steps}):
        hit = [
            s
            for s in steps
            if s["rule"] == rule
            and any("out of memory" in a for a in earlier_attempts(s))
        ]
        if not hit:
            continue
        short = max(
            (e["mem_mb"] or 0 for s in hit for e in s.get("earlier", [])),
            default=0,
        )
        worked = [
            s["mem_mb"] for s in hit if s["state"] == "done" and s.get("mem_mb")
        ]
        trying = max((s.get("mem_mb") or 0 for s in hit), default=0)
        enough = max(worked) if worked else trying
        text = f"**{rule}** ran out of memory at {_gb(short)}"
        if worked:
            text += f" and worked when retried with {_gb(enough)}."
        elif trying:
            text += f"; its retry is trying {_gb(trying)}."
        else:
            text += " and was retried with more."
        text += " Each retry costs the time the failed attempt ran."
        if enough:
            text += (
                f" For the next run, {'' if worked else 'if that works, '}"
                f"enter **{enough}** as {rule}'s *memory (MB, 1st try)* in "
                "Plan & launch → Cluster resources (or set its mem_mb to "
                f'`"attempt * {enough}"` in the profile).'
            )
        out.append(text)
    return out


def steps_view(steps: list[dict], queue: list[dict]) -> None:
    """The workflow's steps: where each runs, and the log of each one not
    done.

    Parameters
    ----------
    steps : list of dict
        From the controller's log.
    queue : list of dict
        Your jobs in the queue, for their states.
    """
    if not steps:
        return
    states = {r["job"]: r["state"].lower() for r in queue}
    rows = [
        {
            "step": s["rule"]
            + (f" ({s['wildcards']})" if s["wildcards"] else ""),
            "state": states.get(s["slurm_job"] or "", s["state"]),
            "attempt": s["attempt"],
            "memory": _gb(s.get("mem_mb")) if s.get("mem_mb") else "",
            "SLURM job": s["slurm_job"] or "",
            "earlier attempts": "; ".join(earlier_attempts(s)),
        }
        for s in steps[-40:]
    ]
    advice = memory_advice(steps[-40:])
    with section(
        ":material/account_tree: Steps",
        f"{sum(s['state'] == 'done' for s in steps)} of {len(steps)} done; "
        "the latest attempt of each",
    ):
        st.dataframe(rows, hide_index=True)
        for text in advice:
            st.warning(text, icon=":material/memory:")
        open_steps = [s for s in steps if s["state"] != "done"][-5:]
        for s in open_steps:
            state = states.get(s["slurm_job"] or "", s["state"])
            name = s["rule"] + (
                f" ({s['wildcards']})" if s["wildcards"] else ""
            )
            with st.expander(
                f"{name} · {state} · its log",
                icon=":material/terminal:",
                expanded=state in ("running", "failed"),
            ):
                for label, path in (
                    ("step log", s.get("log")),
                    ("SLURM log", s.get("slurm_log")),
                ):
                    if not path:
                        continue
                    st.caption(f"{label}: `{path}`")
                    st.code(
                        _tail(path) or "(empty so far)",
                        language="text",
                        height=250,
                    )


def _relation_progress(rel: dict, steps: list[dict]) -> dict | None:
    """The progress of one relation, from its relate job's log.

    Each logs a line per relation (`nuclei -> cells: 4,839/12,000 (40%)
    ...`).

    Parameters
    ----------
    rel : dict
        The relation, `{a, b, ...}`.
    steps : list of dict
        The run's steps, from its controller's log
        (:func:`launcher_core.parse_steps`).

    Returns
    -------
    dict or None
        As :func:`launcher_core.last_progress`.
    """
    parent = re.sub(r"[^A-Za-z0-9_-]", "-", rel["b"])
    for step in reversed(steps):
        if (
            step["rule"] == "relate"
            and step.get("log")
            and step["wildcards"].endswith(f"to-{parent}")
        ):
            return core.last_progress(
                _tail(step["log"], TAIL_LINES), f"{rel['a']} -> {rel['b']}"
            )
    return None


def job_progress(job: dict, steps: list[dict], result) -> dict | None:
    """How far the run got (scripts/status.py), drawn as bars.

    Parameters
    ----------
    job : dict
        The launched run, as the registry records it.
    steps : list of dict
        The run's steps, from its controller's log
        (:func:`launcher_core.parse_steps`).
    result : tuple
        status.py's `(exit code, stdout, stderr)`.

    Returns
    -------
    dict or None
        The status; None when it could not be read.
    """
    rc, out, err = result
    status = core.parse_json_output(out)
    if not status or "segmentations" not in status:
        st.caption(
            f"progress unavailable: {core.explain_remote_error(err or out)}"
        )
        return None
    convert_only = job.get("kind") == "convert"
    with section(":material/data_usage: Progress", f"`{status['work_dir']}`"):
        # The shared steps first, while they matter: convert, occupancy.
        latest = {s["rule"]: s for s in steps}
        for rule, done, what in (
            ("convert", status.get("converted"), "converted"),
            ("occupancy", status.get("occupancy"), "occupancy map built"),
        ):
            if done is None or (done and not convert_only):
                continue
            frac, text = (
                (1.0, what) if done else step_progress(latest.get(rule))
            )
            st.progress(frac, text=f"**{rule}** · {text}")
        if convert_only:
            return status
        for seg in status["segmentations"]:
            frac, what = segmentation_progress(seg, steps)
            st.progress(frac, text=f"**{seg['label_name']}** · {what}")
        # Then the relations (a multi run), once every segmentation is
        # merged, and the bundle: each done, at work, or waiting.
        relations = status.get("relations") or []
        merged = all(s["stage"] == "done" for s in status["segmentations"])
        said = (
            [
                line.removeprefix("[relate] ")
                for line in _tail(job["log"], TAIL_LINES).splitlines()
                if line.startswith("[relate]")
            ]
            if merged
            else []
        )
        for rel in relations:
            # "current" is missing from an older status script: files then.
            if rel.get("current", bool(rel["files"])):
                frac, what = 1.0, "related"
            elif merged and (got := _relation_progress(rel, steps)):
                frac = got["fraction"]
                what = f"relating: {frac:.0%}, ~{got['left']} left"
            elif merged:
                frac, what = 0.0, "relating" + (f": {said[-1]}" if said else "")
            else:
                frac, what = 0.0, "after the segmentations"
            st.progress(frac, text=f"**{rel['a']} → {rel['b']}** · {what}")
        if "bundle_current" in status:
            related = all(r.get("current") for r in relations)
            if status["bundle_current"]:
                frac, what = 1.0, "packed"
            elif merged and related:
                frac, what = 0.0, "packing"
            else:
                frac, what = 0.0, "last, after the relations"
            name = Path(status.get("bundle_path") or "image.zarr.zip").name
            st.progress(frac, text=f"**bundle** {name} · {what}")
    return status


def batch_view(job: dict, result, setup: str) -> None:
    """The images of a batch: a line each, then the one picked in detail.

    Parameters
    ----------
    job : dict
        The batch, as the registry records it.
    result : tuple
        `batch.py --status`'s `(exit code, stdout, stderr)`.
    setup : str
        The environment setup line (module load, pixi shell-hook ...).
    """
    rc, out, err = result
    status = core.parse_json_output(out)
    if not status or "images" not in status:
        st.caption(
            f"progress unavailable: {core.explain_remote_error(err or out)}"
        )
        return
    images = status["images"]
    counts: dict[str, int] = {}
    for image in images:
        counts[image["state"]] = counts.get(image["state"], 0) + 1
    with section(":material/photo_library: Images", f"`{status['output']}`"):
        st.progress(
            counts.get("done", 0) / max(len(images), 1),
            text=" · ".join(f"{n} {state}" for state, n in counts.items()),
        )
        st.dataframe(core.batch_rows(status), hide_index=True)
        if counts.get("failed"):
            st.caption("Relaunch runs the failed ones again, not the others.")
        if status.get("compare"):
            download_button(status["compare"], "the comparison: compare.html")
            download_button(
                status["compare"].removesuffix("html") + "csv", "its values"
            )
    started = [i for i in images if i["state"] != "waiting"]
    if not started:
        return
    name = st.selectbox(
        "look at one image",
        [i["name"] for i in started],
        index=None,
        placeholder="its progress, failures and results",
        key=f"batch_image_{job['name']}",
        help="What the Jobs tab shows of a run of its own.",
    )
    if name is None:
        return
    picked = next(i for i in started if i["name"] == name)
    one = core.batch_image_job(job, picked["work_dir"])
    # Not a SLURM job of its own: only its log and status.
    data = fetch_job({**one, "slurm_job": None, "pid": "0"}, setup)
    found = job_progress(one, data["steps"], data["status"])
    steps_view(data["steps"], data["queue"])
    if found:
        job_failures(found)
        job_results(found)


def job_failures(status: dict) -> None:
    """The steps that failed, what to do, and their logs.

    Parameters
    ----------
    status : dict
        The run's status, from status.py.
    """
    failed = list(status.get("failures") or []) + [
        {**f, "step": f"{seg['label_name']}: {f['step']}"}
        for seg in status["segmentations"]
        for f in seg.get("failures") or []
    ]
    dismissed_path = f"{wf_dir}/{core.DISMISSED}"
    try:
        dismissed = set(json.loads(read_remote(client, dismissed_path) or "[]"))
    except ValueError:
        dismissed = set()
    hidden = [f for f in failed if core.failure_key(f) in dismissed]
    failed = [f for f in failed if core.failure_key(f) not in dismissed]
    if hidden:
        if st.button(
            f"Show {len(hidden)} dismissed failure(s)",
            icon=":material/visibility:",
            key="undismiss",
            type="tertiary",
        ):
            keys = dismissed - {core.failure_key(f) for f in hidden}
            write_remote(client, dismissed_path, json.dumps(sorted(keys)))
            st.rerun()
    if failed:
        # Folded: the progress and steps above stay in view; the label
        # says how many failed.
        with st.expander(
            f"Failed: {len(failed)} step{'s' if len(failed) > 1 else ''}, "
            "and what to do about it",
            icon=":material/error:",
        ):
            for f in failed:
                st.error(f"**{f['step']}**: `{f['error']}`")
                if f.get("hint"):
                    st.markdown(f":material/lightbulb: {f['hint']}")
                # A pop-up, not an expander: expanders do not nest.
                with st.popover("log", icon=":material/terminal:"):
                    st.caption(f"`{f['log']}`")
                    st.code(
                        _tail(f["log"], 80) or "(empty)",
                        language="text",
                        height=400,
                    )
            if st.button(
                "Dismiss these failures",
                icon=":material/done_all:",
                key="dismiss",
                help="hide them (fixed, or not worth a rerun); a step that "
                "fails again differently shows again",
            ):
                keys = dismissed | {core.failure_key(f) for f in failed}
                write_remote(client, dismissed_path, json.dumps(sorted(keys)))
                st.rerun()


@st.cache_resource
def _tunnels() -> dict:
    """Open tunnels of this launcher process, by the server's log path:
    kept across reloads, closed by Stop."""
    return {}


def _open_tunnel(
    client, host: str, port: int, local_port: int = 0, reopen=None
):
    """Forward a local port to *host*:*port* as the cluster sees it.

    The `ssh -L` the user would otherwise run. With *reopen*, over a
    connection of its own (opened again whenever it dropped), so viewing
    can neither slow nor break the launcher's own; else over *client*'s.

    Parameters
    ----------
    client : paramiko.SSHClient
        The launcher's connection to the cluster.
    host : str
        The node the server runs on.
    port : int
        Its port.
    local_port : int, optional
        The local port to listen on (the one the server's link names);
        else *port*, else any free one.
    reopen : callable, optional
        Opens a new connection with the launcher's log-in.

    Returns
    -------
    socketserver.ThreadingTCPServer
        Serving in a thread; its `server_address` holds the local port, and
        its `close()` stops it and its own connection.
    """
    import socket
    import socketserver
    import threading

    own: dict = {"client": None}
    lock = threading.Lock()

    def transport():
        """A live transport to open the next channel on.

        Returns
        -------
        paramiko.Transport
            The tunnel's own connection's (opened again when it dropped),
            else the launcher's.
        """
        with lock:
            mine = own["client"]
            t = mine.get_transport() if mine is not None else None
            if t is not None and t.is_active():
                return t
            if mine is not None:
                try:
                    mine.close()
                except Exception:  # noqa: BLE001 - already dropped
                    pass
                own["client"] = None
            if reopen is not None:
                try:
                    mine = reopen()
                    t = mine.get_transport()
                    t.set_keepalive(30)
                    # Larger windows: chunks of megabytes, not a shell.
                    t.default_window_size = 16 << 20
                    own["client"] = mine
                    return t
                except Exception:  # noqa: BLE001 - the launcher's, then
                    _log.warning("the tunnel's own connection failed")
            return client.get_transport()

    def pump(read, write) -> None:
        """Copy one direction until it ends or either side fails.

        Parameters
        ----------
        read : callable
            `recv` of the side read.
        write : callable
            `sendall` of the side written.
        """
        try:
            while True:
                data = read(1 << 16)
                if not data:
                    break
                write(data)
        except (OSError, EOFError):
            pass  # the browser or the server went away: nothing to report

    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            """Pump one browser connection through an SSH channel until
            either side closes.

            One thread per direction, blocking reads: no `select` on
            paramiko's internal pipes, whose descriptors a closing channel
            frees under a select still using them.
            """
            try:
                chan = transport().open_channel(
                    "direct-tcpip", (host, port), self.request.getpeername()
                )
            except Exception:  # noqa: BLE001 - the browser retries
                return
            if chan is None:
                return
            # An answer comes in pieces: Nagle kept the last one back.
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def browser_to_server() -> None:
                """Copy the browser's requests up; once it hangs up, close
                the channel, which ends the other direction too (the server
                would keep a keep-alive connection open)."""
                pump(self.request.recv, chan.sendall)
                chan.close()

            up = threading.Thread(target=browser_to_server, daemon=True)
            up.start()
            try:
                pump(chan.recv, self.request.sendall)
            finally:
                # shutdown, not just close: the other thread is blocked
                # reading this socket, and a close alone neither wakes it
                # nor tells the browser the answer has ended (a server
                # ending its answer by closing hung the browser).
                try:
                    self.request.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                for close in (chan.close, self.request.close):
                    try:
                        close()
                    except OSError:
                        pass
                up.join(timeout=5)

    class Tunnel(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

        def close(self) -> None:
            """Stop listening, and close the tunnel's own connection."""
            self.shutdown()
            self.server_close()
            with lock:
                mine = own["client"]
                own["client"] = None
            if mine is not None:
                mine.close()

    server = None
    for want in dict.fromkeys(
        p for p in (local_port, port, 0) if p is not None
    ):
        try:
            server = Tunnel(("127.0.0.1", want), Forward)
            break
        except OSError:
            continue
    assert server is not None  # port 0 always binds
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _stop_neuroglancer(ng: dict) -> None:
    """Close the tunnel and stop the server.

    Parameters
    ----------
    ng : dict
        The running server: its `log`, and `job` or `pid`.
    """
    tunnel = _tunnels().pop(ng["log"], None)
    if tunnel is not None:
        tunnel.close()
    stop = (
        f"scancel {shlex.quote(str(ng['job']))}"
        if ng.get("job")
        else f"kill -- -{shlex.quote(str(ng['pid']))}"
    )
    try:
        run(get_client(), stop, timeout=30)
    except Exception:  # noqa: BLE001 - it may have ended already
        pass
    st.session_state.pop("neuroglancer", None)


def _free_local_port() -> int:
    """A port free on this computer, for the tunnel's local end.

    Returns
    -------
    int
    """
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _reopen():
    """The current connection's log-in, to open another with.

    Returns
    -------
    callable or None
        None when the connection was not made on this page (restored
        without it): the tunnel then shares the launcher's.
    """
    entry = _connections().get(st.session_state.get("resume_token", ""))
    return (entry or {}).get("reopen")


def neuroglancer_view(store: str) -> None:
    """Start `patchworks serve` on the cluster, tunnel it here, and link
    Neuroglancer to it: the store viewed in the browser, nothing copied.

    The tunnel's local port is picked first and handed to the server, so
    its link names it; the tunnel has its own SSH connection; and the
    server is checked on each redraw, so one that ended (its time limit)
    says so instead of leaving a link to nothing.

    Parameters
    ----------
    store : str
        The `image.zarr` on the cluster.
    """
    st.markdown("**In Neuroglancer** (in the browser, nothing copied)")
    ng = st.session_state.get("neuroglancer")
    if ng is None or ng.get("store") != store:
        where = st.radio(
            "run the server",
            [
                *(f"as a SLURM job, {t}" for t in core.SERVE_TIMES),
                "on the login node",
            ],
            horizontal=True,
            key="ng_where",
            help="It reads the store while you browse: a job keeps that off "
            "the login node, until its time is up. Stop it when done.",
        )
        if st.button("View in Neuroglancer", icon=":material/3d_rotation:"):
            in_job = where.startswith("as a SLURM")
            minutes = core.SERVE_TIMES.get(where.rsplit(", ", 1)[-1], 360)
            info = cluster_info() if in_job else None
            qos = core.qos_for(info, None, minutes) if info else ""
            preset = st.session_state.get("preset", {})
            partition = preset.get("controller_partition", "")
            account = st.session_state.get(
                "ctrl_account", preset.get("controller_account", "")
            )
            local_port = _free_local_port()
            log = f"{wf_dir}/{core.LOG_DIR}/serve_{int(time.time())}.log"
            run(get_client(), f"mkdir -p {shlex.quote(wf_dir)}/{core.LOG_DIR}")
            _, out, err = run(
                get_client(),
                core.serve_command(
                    wf_dir,
                    setup_cmd,
                    store,
                    log,
                    in_job=in_job,
                    time=core._duration(minutes),
                    partition=partition,
                    qos=qos,
                    account=account,
                    link_port=local_port,
                ),
                timeout=60,
            )
            started = re.search(r"(JOB|PID):(\d+)", out)
            if not started:
                st.error(
                    "the server did not start: "
                    + (
                        core.explain_sbatch_error(err or out, info, {})
                        or core.explain_remote_error(err or out)
                    )
                )
                return
            kind, ident = started.groups()
            st.session_state["neuroglancer"] = {
                "store": store,
                "log": log,
                "local_port": local_port,
                "job" if kind == "JOB" else "pid": ident,
            }
            st.rerun()
        return
    c1, c2 = st.columns([3, 1])
    if c2.button("Stop", icon=":material/stop_circle:", key="ng_stop"):
        _stop_neuroglancer(ng)
        st.rerun()
    _, alive, _ = run(get_client(), core.serve_alive_command(ng), timeout=30)
    log_text = read_remote(get_client(), ng["log"]) or ""
    if alive.strip() == "STOPPED":
        tunnel = _tunnels().pop(ng["log"], None)
        if tunnel is not None:
            tunnel.close()
        why = core.why_killed(log_text[-20000:]) or core.last_error_line(
            log_text
        )
        c1.warning(
            "The Neuroglancer server has stopped"
            + (f": {why}" if why else "")
            + ". Start it again for a new link.",
            icon=":material/power_off:",
        )
        if c1.button("Start again", key="ng_again"):
            st.session_state.pop("neuroglancer", None)
            st.rerun()
        return
    info = core.parse_serve(log_text)
    if info is None:
        c1.info(
            "Starting the server"
            + (
                f" (SLURM job {ng['job']}: waiting for a node)"
                if ng.get("job")
                else ""
            )
            + "… refresh in a moment.",
            icon=":material/hourglass_top:",
        )
        c1.button("Refresh", key="ng_refresh")
        return
    host = info["host"] if ng.get("job") else "127.0.0.1"
    tunnel = _tunnels().get(ng["log"])
    if tunnel is None:
        tunnel = _tunnels()[ng["log"]] = _open_tunnel(
            get_client(),
            host,
            int(info["port"]),
            local_port=int(ng.get("local_port") or 0),
            reopen=_reopen(),
        )
    local = tunnel.server_address[1]
    link = core.neuroglancer_link(
        info["state"],
        int(info.get("link_port") or info["port"]),
        local,
        info.get("viewer"),
    )
    c1.link_button(
        "Open Neuroglancer", link, icon=":material/open_in_new:", type="primary"
    )
    if info.get("link_port") and int(info["link_port"]) != local:
        c1.warning(
            f"Port {info['link_port']} was taken on this computer meanwhile: "
            "the viewer may open without data. Stop, then start it again."
        )
    st.caption(
        f"Served from {info['host']}:{info['port']}, tunnelled to "
        f"localhost:{local} on the computer this launcher runs on (the "
        "browser must be there too). Each channel is a layer, the first "
        "shown; the label images are segmentation layers: tick them. "
        "The single xy panel is the fast one: side views read every plane."
    )


def job_results(status: dict) -> None:
    """What the run made: objects, seams, relations, how to look at it.

    Parameters
    ----------
    status : dict
        The run's status, from status.py.
    """
    done = [s for s in status["segmentations"] if s["stage"] == "done"]
    if not done and not status.get("relations"):
        return
    with section(":material/inventory_2: Results"):
        rows = []
        for seg in done:
            row = {"segmentation": seg["label_name"], "objects": seg["objects"]}
            for ax, rates in (seg.get("seams") or {}).items():
                row[f"seam {ax} (%)"] = round(
                    100 * (rates["seam_rate"] or 0), 1
                )
                inner = rates["interior_rate"]
                row[f"inside {ax} (%)"] = (
                    None if inner is None else round(100 * inner, 1)
                )
            rows.append(row)
        if rows:
            st.dataframe(rows, hide_index=True)
            st.caption(
                "seam: objects ending on a tile seam, against inside: on an "
                "arbitrary plane inside the tiles. Far more at the seams "
                "means the stitching cut objects."
            )
        for rel in status.get("relations", []):
            name = f"{rel['a']} → {rel['b']}"
            if not rel["files"]:
                st.caption(f"{name}: not yet")
            for path in rel["files"]:
                download_button(path, f"{name}: {path.rsplit('/', 1)[-1]}")
        if status.get("report"):
            download_button(status["report"], "the report: report.html")
        store = f"{status['work_dir'].rstrip('/')}/image.zarr"
        bundle = status.get("bundle")
        st.markdown("**Look at it**")
        st.code(
            f"# on the cluster (needs a display)\n"
            f"cd {wf_dir} && pixi run -e viewer napari {store}\n"
            f"cd {wf_dir} && pixi run -e viewer review {store}\n"
            + (
                f"# or on your computer: copy the bundle, then\n"
                f"scp {st.session_state['ssh_target'].rsplit(':', 1)[0]}:"
                f"{bundle} .\n"
                f"cd patchworks/workflow/viewer && pixi run napari "
                f"{bundle.rsplit('/', 1)[-1]}"
                if bundle
                else ""
            ),
            language="bash",
        )
        neuroglancer_view(store)


MAX_DOWNLOAD = 200 * 1024**2


def _fetch(path: str, key: str) -> None:
    """Fetch a remote file into the session (a button's callback).

    Parameters
    ----------
    path : str
        The remote file.
    key : str
        The session key to keep it under.
    """
    sftp = get_sftp()
    with sftp.open(path) as fh:
        st.session_state[key] = fh.read()


def download_button(path: str, label: str) -> None:
    """Fetch a result file from the cluster on demand, then download it.

    Parameters
    ----------
    path : str
        The remote file.
    label : str
        The button's label.
    """
    key = f"dl_{path}"
    data = st.session_state.get(key)
    if data is None:
        try:
            size = get_sftp().stat(path).st_size or 0
        except OSError:
            st.caption(f"{label}: missing")
            return
        if size > MAX_DOWNLOAD:
            st.caption(f"{label}: {size / 1024**2:.0f} MB, copy it with scp")
            return
        st.button(
            f"{label} ({size / 1024**2:.1f} MB)",
            icon=":material/cloud_download:",
            key=f"get_{path}",
            on_click=_fetch,
            args=(path, key),
        )
        return
    st.download_button(
        f"Save {label}",
        data,
        file_name=path.rsplit("/", 1)[-1],
        icon=":material/download:",
        key=f"save_{path}",
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### :material/dns: Cluster")
    if get_client() is None:
        if st.session_state.get("connection_lost"):
            st.warning(
                "The connection to the cluster was lost: log in again. "
                "Jobs keep running.",
                icon=":material/link_off:",
            )
        # Last time's choices (this computer's settings), else the preset.
        saved = core.load_settings()
        names = ["Custom"] + sorted(CLUSTERS)
        name = st.selectbox(
            "preset",
            names,
            index=names.index(saved["preset"])
            if saved.get("preset") in names
            else 0,
            help=HELP["preset"],
        )
        preset = CLUSTERS.get(name, {})
        same = saved.get("preset") == name
        fps = preset.get("host_key_fingerprints", [])
        host = st.text_input(
            "host",
            value=(same and saved.get("host")) or preset.get("host", ""),
            help=HELP["host"],
        )
        port = st.number_input(
            "port",
            help=HELP["port"],
            value=int((same and saved.get("port")) or preset.get("port", 22)),
            min_value=1,
            max_value=65535,
        )
        allow_unverified = False
        if not fps:
            st.warning(
                "No pinned host-key fingerprint for this host, so its "
                "identity cannot be verified. Pin it in clusters.yaml."
            )
            allow_unverified = st.checkbox(
                "allow an unverified host key (only if you run this app "
                "yourself)",
                help=HELP["allow_unverified"],
            )
        auth = (
            st.segmented_control(
                "log in with",
                ["Password", "SSH key"],
                default="SSH key" if saved.get("auth") == "key" else "Password",
                help=HELP["auth"],
            )
            or "Password"
        )
        use_keys = auth == "SSH key"
        username_default = (same and saved.get("username")) or ""
        # With an SSH key and last time's user: connect by itself, once a
        # session (and once after a dropped connection) -- not after
        # Disconnect. Never to an unverified host: its key must be pinned
        # or in ~/.ssh/known_hosts (as after any ssh to it), else this
        # fails and the form below is there.
        if (
            use_keys
            and host
            and username_default
            and not st.session_state.get("auto_tried")
            and not st.session_state.get("disconnected")
        ):
            st.session_state["auto_tried"] = True
            try:
                with st.spinner(
                    f"connecting as {username_default} with your SSH key…"
                ):
                    connect(
                        host,
                        int(port),
                        username_default,
                        None,
                        fps,
                        False,
                        use_keys=True,
                    )
                _remember_preset(preset)
                st.rerun()
            except Exception as exc:  # shown, then the form below
                st.info(
                    f"Could not log in with your SSH key ({exc}): log in "
                    "below.",
                    icon=":material/key_off:",
                )
        # A form that clears on submit: the password does not linger in
        # the session's widget state after the connection is made.
        with st.form("login", clear_on_submit=True):
            username = st.text_input(
                "username", value=username_default, help=HELP["username"]
            )
            password = st.text_input(
                "key passphrase (if any)" if use_keys else "password",
                type="password",
                help=HELP["key_passphrase" if use_keys else "password"],
            )
            submitted = st.form_submit_button("Connect", type="primary")
        if submitted and host and username:
            try:
                connect(
                    host,
                    int(port),
                    username,
                    password,
                    fps,
                    allow_unverified,
                    use_keys=use_keys,
                )
                _remember_preset(preset)
                st.session_state.pop("disconnected", None)
                core.save_settings(
                    {
                        "preset": name,
                        "host": host,
                        "port": int(port),
                        "username": username,
                        "auth": "key" if use_keys else "password",
                    }
                )
                st.rerun()
            except Exception as exc:  # shown, not raised: a UI
                st.error(f"connection failed: {exc}")
    else:
        st.success(
            f"connected as **{st.session_state['ssh_target']}**",
            icon=":material/link:",
        )
        if st.button("Disconnect", icon=":material/link_off:"):
            # The Neuroglancer tunnels' own connections too (the servers
            # run on: Stop ends them).
            for tunnel in list(_tunnels().values()):
                tunnel.close()
            _tunnels().clear()
            get_client().close()
            _forget_resume(close=True)
            # Not straight back in with the SSH key: you asked to leave.
            st.session_state["disconnected"] = True
            for key in (
                "ssh_client",
                "sftp",
                "preset",
                "pixi_envs",
                "plans",
                "neuroglancer",
            ):
                st.session_state.pop(key, None)
            st.rerun()

    st.divider()
    st.markdown("### :material/folder_code: Workflow on the cluster")
    preset = st.session_state.get("preset", {})
    hint = preset.get("workflow_dir_hint", "/path/to/patchworks/workflow")
    if get_client() is None:
        wf_dir = ""
        st.caption("Connect first.")
    else:
        wf_dir = remote_path(
            "workflow folder",
            "wf_dir",
            dirs_only=True,
            help=f"the clone's workflow/ folder, e.g. {hint}",
            narrow=True,
        ).rstrip("/")
        if wf_dir:
            checked = st.session_state.setdefault("wf_checked", {})
            if wf_dir not in checked:
                try:
                    get_sftp().stat(f"{wf_dir}/Snakefile")
                    checked[wf_dir] = True
                except OSError:
                    checked[wf_dir] = False
            if checked[wf_dir]:
                st.caption(":green[:material/check_circle: Snakefile found]")
                if core.load_settings().get("wf_dir") != wf_dir:
                    core.save_settings({"wf_dir": wf_dir})
                workflow_version_check(wf_dir)
            else:
                st.warning(
                    "No Snakefile in this folder: pick the clone's "
                    "`workflow/` folder."
                )
    setup_cmd = st.text_area(
        "environment setup (run before snakemake)",
        value=preset.get("setup_cmd", 'eval "$(pixi shell-hook)"'),
        help="puts snakemake, patchworks and sbatch on PATH. Which pixi "
        "environment is chosen in *Plan & launch*, from the config.",
        height=68,
    )

st.title(":material/grid_view: patchworks launcher")

# Simple or Advanced, kept while the page is away (no connection yet, or
# lost): set here, a widget's value survives the runs that do not draw it.
st.session_state["form_mode"] = st.session_state.get(
    "form_mode", core.FORM_MODES[0]
)

client = get_client()
if client is None:
    st.info(
        "Connect to a cluster in the sidebar to continue.",
        icon=":material/arrow_back:",
    )
    st.stop()
if not wf_dir:
    st.info(
        "Choose the workflow folder in the sidebar to continue.",
        icon=":material/arrow_back:",
    )
    st.stop()

st.caption(f"{st.session_state['ssh_target']} · `{wf_dir}`")

tab_config, tab_launch, tab_jobs = st.tabs(
    [
        ":material/tune: 1 · Configure",
        ":material/rocket_launch: 2 · Plan & launch",
        ":material/monitor_heart: 3 · Jobs",
    ]
)

with tab_config:
    st.radio(
        "settings",
        core.FORM_MODES,
        horizontal=True,
        key="form_mode",
        help=HELP["form_mode"],
    )
    # Filled once the form is drawn: what Simple shows although it is
    # Advanced-only.
    simple_notice = st.empty()
    with st.expander(
        "Start from a template or a past run", icon=":material/history:"
    ):
        start_from_form(
            wf_dir,
            core.parse_registry(
                read_remote(client, f"{wf_dir}/{core.REGISTRY}") or ""
            ),
        )
    with section(":material/alt_route: Run"):
        kind = (
            st.segmented_control(
                "how many label images",
                core.RUN_KINDS,
                **_init("run_kind", default=core.RUN_KINDS[0]),
            )
            or core.RUN_KINDS[0]
        )
    single = kind.startswith("One")

    with section(
        ":material/image: Image",
        "The image to segment, and where every result goes.",
    ):
        shared = image_form()
    with (
        advanced_only("tiling"),
        section(
            ":material/grid_on: Tiling",
            "How the image is cut into tiles for the GPU jobs.",
        ),
    ):
        shared |= tiling_form()

    if single:
        relations, review = [], {}
        with section(":material/category: Segmentation"):
            segs = [segmentation_form()]
    else:
        with section(
            ":material/category: Segmentations",
            "Each gets its own label name, channel and method; they share "
            "the image and tiling above.",
        ):
            segs = segmentations_form()
        labels = [s["label_name"] for s in segs]
        with section(":material/hub: Relations and review"):
            relations, review = relations_form(labels)

    with section(":material/output: Outputs"):
        relate, bundle = jobs_form(single)
        shared |= outputs_form()

    if st.session_state["form_mode"] == core.FORM_MODES[0]:
        simple_view(simple_notice)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    files: dict = {}
    problems: list[str] = []
    try:
        # One segmentation too: run_multi zips the results at the end.
        name = f"multi_{stamp}"
        if single:
            name = f"{core.safe_name(segs[0]['label_name'])}_{stamp}"
        files = core.build_multi(
            shared,
            segs,
            relations,
            directory=f"{wf_dir}/config/launcher_{name}",
            relate=relate,
            bundle=bundle,
            review=review,
        )
        problems = core.multi_problems(files)
        seg_cfgs = [c for p, c in files.items() if not p.endswith("multi.yaml")]
        missing = sorted({m for c in seg_cfgs for m in core.missing_fields(c)})
        problems += sorted(
            {p for c in seg_cfgs for p in core.config_problems(c)}
        )
        if missing:
            problems.insert(0, f"still to fill in: {', '.join(missing)}")
    except Exception as exc:
        problems = [f"the config is not valid yet: {exc}"]

    with section(":material/fact_check: Check"):
        draft = files  # what the form holds, even with problems left
        if problems:
            files = {}
            for problem in problems:
                st.warning(problem, icon=":material/edit_note:")
        else:
            st.success(
                "The config is complete: go to **2 · Plan & launch**.",
                icon=":material/check_circle:",
            )
            for path, content in files.items():
                title = path.rsplit("/", 1)[-1]
                with st.expander(
                    f"Config to upload: {title}", icon=":material/code:"
                ):
                    st.caption(f"`{path}`")
                    st.code(yaml.safe_dump(content, sort_keys=False), "yaml")
        if draft:
            save_template_form(draft)
    st.session_state["files"] = files
    st.session_state["run_name"] = name if files else None

with tab_launch:
    files = st.session_state.get("files")
    if not files:
        st.info(
            "Finish the config in **1 · Configure** first.",
            icon=":material/arrow_back:",
        )
    else:
        seg_cfgs = [c for p, c in files.items() if not p.endswith("multi.yaml")]
        many = len(seg_cfgs) > 1
        with section(
            ":material/deployed_code: Environment",
            "The pixi environment of the workflow the run starts from; its "
            "jobs inherit it. PlantSeg, CAREamics and GPU (cupy) steps "
            "each need one that has them.",
        ):
            envs = st.session_state.setdefault("pixi_envs", {})
            if wf_dir not in envs:
                envs[wf_dir] = core.pixi_environments(
                    read_remote(client, f"{wf_dir}/pixi.toml")
                )
            available = envs[wf_dir]
            suggested, reasons = core.suggest_environment(seg_cfgs, available)
            env = st.selectbox(
                "pixi environment",
                available,
                index=available.index(suggested) if suggested else 0,
                # A new suggestion (the config changed) resets the choice.
                key=f"pixi_env_{suggested}",
                help=HELP["pixi_env"],
            )
            for reason in reasons:
                st.caption(f":material/info: {reason}")
            if suggested is None:
                st.warning(
                    "No environment of the workflow's pixi.toml has every "
                    "package this run needs; split it, or add one."
                )
            elif env != suggested:
                st.warning(
                    f"`{suggested}` is the one with what this run needs."
                )
            run_setup = core.setup_with_environment(setup_cmd, env)
            if run_setup is None:
                run_setup = setup_cmd
                st.warning(
                    "The environment setup line (sidebar) does not use "
                    "`pixi shell-hook`, so the environment is not switched: "
                    f"make sure it activates `{env}`."
                )
            st.caption("runs first, in the workflow folder:")
            st.code(run_setup or "(nothing)", language="bash")

        with section(
            ":material/dns: Cluster resources",
            "What each step's jobs ask SLURM for, from the workflow "
            "profile. Change a cell to change it for this run only.",
        ):
            profile = st.text_input(
                "workflow profile",
                preset.get("profile", "profile/slurm"),
                help="A folder of the workflow holding the SLURM settings "
                "(`config.yaml`): partitions, GPUs, memory and time per step. "
                "A preset may name its own.\n\nExample: `profile/slurm`",
            )
            profile_text = read_remote(
                client, f"{wf_dir}/{profile.rstrip('/')}/config.yaml"
            )
            resources: dict = {}
            overrides: dict = {}
            if profile_text is None:
                st.warning(
                    f"No `{profile}/config.yaml` in the workflow folder."
                )
            else:
                resources = core.profile_resources(profile_text)
                overrides = resources_editor(resources, cluster_info())
                for rule, values in overrides.items():
                    resources[rule] = {**resources[rule], **values}
                # Cellpose's "auto" tiles, sized for the GPU the segment
                # jobs get rather than an 8 GB guess.
                if any(core.needs_gpu_memory(c) for c in seg_cfgs):
                    gb, gpu = core.gpu_memory_gb(
                        resources.get("segment", {}), cluster_info()
                    )
                    if gb:
                        files = core.with_gpu_memory(files, gb)
                        seg_cfgs = [
                            c
                            for p, c in files.items()
                            if not p.endswith("multi.yaml")
                        ]
                        st.caption(
                            f":material/memory: tiles sized for the segment "
                            f"GPU, {gpu}: gpu_memory_gb {gb} (set it in "
                            "Tiling, in Advanced, to override)"
                        )
                    else:
                        st.warning(
                            f'tile_shape "auto" will be sized for an 8 GB GPU '
                            f"({gpu}): set gpu_memory_gb in Tiling (Advanced) "
                            "to the segment GPU's memory for larger tiles.",
                            icon=":material/memory:",
                        )
                if "mem_mb" in overrides.get("segment", {}):
                    st.caption(
                        "prepare gets the segment memory too: it sizes "
                        '`tile_shape: "auto"` from its own allocation.'
                    )
                # Checked as you change it, against what the cluster has
                # and the account may use.
                info = cluster_info()
                if info is None:
                    st.caption(
                        "sinfo/sacctmgr gave nothing here, so partitions and "
                        "QOS are typed in and not checked."
                    )
                else:
                    problems = core.resource_problems(resources, info)
                    for problem in problems:
                        st.error(problem, icon=":material/block:")
                    if not problems:
                        st.success(
                            "Every partition, QOS, GPU and runtime fits the "
                            "cluster and your account.",
                            icon=":material/check_circle:",
                        )
            if cluster_info() is not None:
                with st.expander("Partitions", icon=":material/view_list:"):
                    st.dataframe(
                        core.partition_rows(cluster_info()), hide_index=True
                    )
                    st.button(
                        "Refresh",
                        icon=":material/refresh:",
                        key="refresh_cluster",
                        on_click=cluster_info,
                        args=(True,),
                        help="idle CPUs change all the time",
                    )

        with section(
            ":material/fact_check: Check and plan",
            "Checks the configs on the cluster, in the environment above, "
            "as the run will. Once the image is converted it also plans "
            "each segmentation: tiles, how many hold signal, GPU jobs, "
            "memory per tile, size of the result.",
        ):
            c1, c2 = st.columns(2)
            if c1.button("Check and plan", icon=":material/play_arrow:"):
                with st.spinner("checking on the cluster…"):
                    st.session_state["report"] = check_on_cluster(
                        client, wf_dir, run_setup, files
                    )
            if c2.button(
                "Try it on a GPU",
                icon=":material/science:",
                help="a short SLURM job on the segment partition runs the "
                "method on 3 real tiles: a picture of one with its objects "
                "outlined, to judge the settings by, and the hours a job and "
                "the run take. It shows in the Jobs tab.",
                disabled="segment" not in resources,
            ):
                submit_timing(
                    client,
                    wf_dir=wf_dir,
                    setup=run_setup,
                    files=files,
                    name=st.session_state["run_name"],
                    segment=resources.get("segment", {}),
                    account=st.session_state.get(
                        "ctrl_account", preset.get("controller_account", "")
                    ),
                )
            if st.session_state.get("report"):
                show_check(st.session_state["report"])

        with section(
            ":material/rocket_launch: Launch",
            "Uploads the config"
            + (f"s of all {len(seg_cfgs)} segmentations" if many else "")
            + " and starts the run. Launching the same settings again "
            "resumes it.",
        ):
            what = (
                st.segmented_control(
                    "what to run",
                    ["Everything", "Convert only", "Many images"],
                    default="Everything",
                    help=HELP["what_to_run"],
                )
                or "Everything"
            )
            convert_only = what == "Convert only"
            batch = None
            batch_wrong: list[str] = []
            if what == "Many images":
                batch = batch_form(run_config_path(files), seg_cfgs[0])
                batch_wrong = core.batch_problems(batch)
                for problem in batch_wrong:
                    st.warning(problem, icon=":material/edit_note:")
            mode = st.radio("run mode", core.RUN_MODES, help=HELP["run_mode"])
            slurm: dict = {}
            if mode == core.SLURM_JOB:
                # What the controller is, in one line, filled in below once
                # its settings (defaults, or changed in the panel) are known.
                summary = st.container()
                panel = st.expander(
                    "Change the controller job",
                    icon=":material/settings:",
                    expanded=bool(st.session_state.get("ctrl_problems")),
                )
                panel.caption(
                    "Only for the controller. Each step's own CPUs, memory "
                    "and GPU are under Cluster resources above."
                )
                c1, c2, c3, c4, c5 = panel.columns(5)
                ctrl_time = c1.text_input(
                    "time",
                    preset.get("controller_time", "3-00:00:00"),
                    help=HELP["ctrl_time"],
                )
                slurm = {
                    "time": ctrl_time,
                    "mem": c2.text_input(
                        "mem",
                        preset.get("controller_mem", "16G"),
                        help=HELP["ctrl_mem"],
                    ),
                    "partition": slurm_choice(
                        c3,
                        "partition",
                        "ctrl_partition",
                        sorted((cluster_info() or {}).get("partitions", {})),
                        preset.get("controller_partition", ""),
                    ),
                    "qos": slurm_choice(
                        c4,
                        "qos",
                        "ctrl_qos",
                        core.usable_qos(
                            cluster_info() or {},
                            st.session_state.get("ctrl_partition") or None,
                        ),
                        controller_qos_default(preset, ctrl_time),
                    ),
                    "account": slurm_choice(
                        c5,
                        "account",
                        "ctrl_account",
                        (cluster_info() or {}).get("accounts", []),
                        preset.get("controller_account", ""),
                    ),
                }
                summary.markdown(
                    ":material/smart_toy: A small **controller** job (1 CPU, "
                    f"{slurm['mem']}) submits each step's jobs and waits for "
                    "them; it ends as soon as the run ends. It may run up to "
                    f"**{slurm['time']}**"
                    + f" · QOS **{slurm['qos'] or 'your default'}**"
                    + f" · partition **{slurm['partition'] or 'the default'}**"
                    + "."
                )
                summary.caption(
                    "The defaults suit a whole run. If the time runs out "
                    "first, launch again: the run resumes where it stopped."
                )
                problems = (
                    core.resource_problems(
                        {
                            "controller": {
                                "slurm_partition": slurm["partition"],
                                "qos": slurm["qos"],
                                "runtime": core.slurm_minutes(slurm["time"]),
                            }
                        },
                        cluster_info(),
                    )
                    if cluster_info() is not None
                    else []
                )
                st.session_state["ctrl_problems"] = problems
                if cluster_info() is not None:
                    for problem in problems:
                        st.error(problem, icon=":material/block:")
                    better = core.better_qos(
                        cluster_info(),
                        slurm["partition"] or None,
                        slurm["qos"],
                        core.slurm_minutes(slurm["time"]),
                    )
                    if better:
                        st.button(
                            f"Use QOS {better}",
                            icon=":material/build:",
                            on_click=_set_qos,
                            args=(better,),
                        )
            elif mode == core.LOGIN_NODE:
                st.warning(
                    "The controller runs for the whole workflow on the login "
                    "node, where a reboot or a process reaper ends it. Prefer "
                    "the SLURM-job mode unless your cluster forbids it."
                )
            if overrides and mode != core.DRY_RUN:
                st.caption(
                    ":material/tune: with your resource changes: "
                    + "; ".join(
                        f"{r}: "
                        + ", ".join(f"{k}={v}" for k, v in vals.items())
                        for r, vals in overrides.items()
                    )
                )
            with st.expander("Files to upload", icon=":material/upload:"):
                st.code("\n".join(files), language=None)
            st.button(
                "Dry run" if mode == core.DRY_RUN else "Launch",
                type="primary",
                icon=":material/rocket_launch:",
                key="launch_button",
                on_click=_request_launch,
                disabled=bool(batch_wrong),
            )
            if _launch_requested() and not batch_wrong:
                status = st.status(
                    "Dry run…" if mode == core.DRY_RUN else "Launching…",
                    expanded=True,
                )
                with status:
                    ok = _launch_now(
                        mode,
                        overrides,
                        profile,
                        profile_text,
                        run_setup,
                        files,
                        slurm,
                        convert_only,
                        batch,
                    )
                status.update(
                    label=(
                        ("Dry run done" if mode == core.DRY_RUN else "Launched")
                        if ok
                        else "Did not start: see below"
                    ),
                    state="complete" if ok else "error",
                    expanded=True,
                )
                # Kept for the next redraws (the Jobs tab may redraw the
                # page as soon as it sees the new job).
                st.session_state["last_launch"] = {
                    "ok": ok,
                    "dry": mode == core.DRY_RUN,
                    "name": st.session_state.get("run_name", ""),
                }
            elif st.session_state.get("last_launch"):
                last = st.session_state["last_launch"]
                if last["dry"]:
                    pass  # its output was shown once; nothing to follow
                elif last["ok"]:
                    st.success(
                        f"Launched {last['name']}: follow it in the Jobs tab.",
                        icon=":material/rocket_launch:",
                    )
                else:
                    st.error(
                        f"{last['name']} did not start: launch again to see "
                        "why.",
                        icon=":material/error:",
                    )


with tab_jobs:
    text = read_remote(client, f"{wf_dir}/{core.REGISTRY}") or ""
    jobs = core.parse_registry(text)
    if not jobs:
        st.info(
            "No jobs launched from this workflow folder yet.",
            icon=":material/inbox:",
        )
    else:
        with section(":material/monitor_heart: Job"):
            c1, c2, c3 = st.columns([6, 2, 1], vertical_alignment="bottom")
            pick = c1.selectbox(
                "job",
                range(len(jobs)),
                format_func=lambda i: (
                    f"{jobs[i]['name']} · {jobs[i].get('kind', '')} · "
                    f"{jobs[i]['mode']}"
                ),
            )
            auto = c2.toggle("auto-refresh every 15 s", value=True)
            clear_jobs(c3, jobs, text, jobs[pick])

        # Refreshed while the job runs; once it has ended, nothing changes.
        alive_key = f"alive_{jobs[pick]['name']}"

        @st.fragment(
            run_every=15
            if auto and st.session_state.get(alive_key, True)
            else None
        )
        def monitor(job=jobs[pick]):
            """The picked job, redrawn every 15 s while it runs.

            Parameters
            ----------
            job : dict
                The launched run, as the registry records it.
            """
            setup = job.get("setup", setup_cmd)
            try:
                data = fetch_job(job, setup)
            except ConnectionLost:
                # The whole page again: the sidebar asks to log in, and
                # says the jobs keep running.
                _forget_connection()
                st.rerun()
            state = data["state"]
            unknown = state.startswith("UNKNOWN")
            if unknown:
                # SLURM did not answer: not DONE. Kept as alive, so it is
                # asked again at the next refresh and nothing is unlocked.
                st.warning(
                    "SLURM did not answer, so whether the run is still going "
                    f"is not known: {state.removeprefix('UNKNOWN').strip()}",
                    icon=":material/help:",
                )
                state = "UNKNOWN"
            if data.get("queue_error"):
                st.warning(
                    f"Could not list the queue: {data['queue_error']}",
                    icon=":material/help:",
                )
            alive = unknown or state in (
                "RUNNING",
                "PENDING",
                "CONFIGURING",
                "COMPLETING",
            )
            was_alive = st.session_state.get(alive_key, True)
            st.session_state[alive_key] = alive
            if was_alive != alive:  # started or ended: (un)set auto-refresh
                st.rerun()
            job_actions(
                job,
                state,
                alive,
                setup,
                auto,
                run_jobs=core.run_jobs_in_queue(
                    job, data["steps"], data["queue"]
                ),
                queue=data["queue"],
            )
            if (
                not alive
                and job.get("kind") != "check"
                and job.get("config")
                and not data["steps"]
            ):
                # Ended without starting a single step: say why.
                problem = core.controller_problem(_tail(job["log"], TAIL_LINES))
                if problem:
                    line, hint = problem
                    st.error(
                        "The run stopped before starting any step: "
                        f"`{line}`"
                        + (f"\n\n:material/lightbulb: {hint}" if hint else ""),
                        icon=":material/error:",
                    )
            if job.get("kind") == "check":
                if alive:
                    # Nothing in its log until it runs: say where it is.
                    row = next(
                        (
                            r
                            for r in data["queue"]
                            if r["job"] == str(job.get("slurm_job"))
                        ),
                        None,
                    )
                    if row and row["state"] == "PENDING":
                        st.info(
                            "Waiting for a GPU: "
                            f"{row['why it waits'] or 'in the queue'}. The "
                            "tiles are tried once it starts.",
                            icon=":material/hourglass_top:",
                        )
                    elif row:
                        st.info(
                            f"Trying the tiles on a GPU, for {row['running for']} "
                            "so far: the result shows here when it ends.",
                            icon=":material/science:",
                        )
                if not alive:
                    report = core.parse_json_output(
                        _tail(job["log"], TAIL_LINES)
                    )
                    if report:
                        with section(":material/science: Tried on real tiles"):
                            show_check(report)
                            show_previews(report)
            elif job.get("kind") == "batch":
                if alive:
                    queue_view(data["queue"])
                batch_view(job, data["status"], setup)
            elif job.get("config"):
                if alive:
                    queue_view(data["queue"])
                # How far it got and its steps first; then what failed (with
                # its logs) and what it made; the controller's log last.
                status = job_progress(job, data["steps"], data["status"])
                steps_view(data["steps"], data["queue"])
                if status:
                    job_failures(status)
                    job_results(status)
            with st.expander(
                "The try's log"
                if job.get("kind") == "check"
                else "Snakemake log (the controller)",
                icon=":material/terminal:",
                # Open while running if nothing above shows the run's steps.
                expanded=alive
                and (job.get("kind") == "check" or not data["steps"]),
            ):
                st.caption(f"`{job['log']}`")
                tail = _tail(job["log"], 300)
                st.code(
                    tail or "(log is empty so far)",
                    language="text",
                    height=500,
                )

        monitor()

# The page was drawn to the end without reaching Launch (a config problem
# hid it): a click from before must not launch later, when it shows again.
st.session_state.pop("launch_requested", None)
