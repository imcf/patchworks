"""Tests for the Streamlit launcher's logic (workflow/launcher)."""

import json
import time
import re
import sys
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow" / "launcher"))
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))

import launcher_core as core  # noqa: E402

BASE = {
    "input": "/data/scan.czi",
    "work_dir": "/scratch/run",
    "label_name": "cells",
}


@pytest.mark.parametrize(
    "extra",
    [
        {
            "method": "cellpose",
            "cp_model": "cyto3",
            "cp_diameter": 30.0,
            "cp_extra_kwargs": "flow_threshold: 0.4",
        },
        {
            "method": "threshold",
            "stitch": "iou",
            "fill_holes": "per_plane",
            "compression": "zstd:3",
        },
        {
            "method": "dog",
            "dog_psf": "/psf.tif",
            "dog_dup_rev_z": "auto",
            "dog_sigma_units": "um",
            "dog_wavelength": 525,
            "dog_na": 1.4,
            "dog_nimm": 1.515,
        },
        {
            "method": "custom",
            "custom_module": "patchworks.plugins.dog",
            "custom_kwargs": "{low_sigma: 1, high_sigma: 3, threshold: 0.1}",
        },
    ],
)
def test_generated_configs_pass_the_workflows_own_validation(extra):
    """Whatever the form builds, the pipeline must accept."""
    from _pw import validate_config

    cfg = core.build_config({**BASE, **extra})
    validate_config(cfg)
    for key in (
        "stitch",
        "compression",
        "fill_holes",
        "open_radius",
        "seam_report",
        "min_volume",
        "nuclei_channel",
    ):
        assert key in cfg  # complete, so nothing leaks from the remote file


def test_dog_method_becomes_the_custom_plugin_with_decon():
    cfg = core.build_config(
        {**BASE, "method": "dog", "dog_psf": "/p.tif", "dog_dup_rev_z": "auto"}
    )
    assert cfg["method"] == "custom"
    assert cfg["custom"]["module"] == "patchworks.plugins.dog"
    decon = cfg["custom"]["kwargs"]["decon_kwargs"]
    assert decon == {"psf": "/p.tif", "dup_rev_z": "auto"}


def test_nothing_is_inherited_from_the_cluster_config_yaml():
    """The Snakefile reads only the --configfile given (and its defaults).

    The launcher used to warn about keys "taken from config/config.yaml";
    if the Snakefile ever reads that file again, the warning is due back.
    """
    snakefile = (ROOT / "workflow" / "Snakefile").read_text()
    assert "configfile:" not in snakefile


PLANTSEG = {
    "method": "custom",
    "custom_module": "patchworks.plugins.plantseg",
    "label_name": "cyto",
}
DOG_GPU = {"method": "dog", "dog_use_gpu": True, "label_name": "cilia"}
STARDIST = {"method": "stardist", "label_name": "nuclei"}
DINO = {"method": "cellpose", "cp_model": "cpdino", "label_name": "cells"}


def test_environment_matches_what_the_workflow_checks():
    """needed_packages names what _pw.environment_problems would refuse."""
    from _pw import environment_problems, has_module

    for extra in (PLANTSEG, DOG_GPU, STARDIST, DINO):
        cfg = core.build_config({**BASE, **extra})
        needs = core.needed_packages(cfg)
        assert needs
        refused = " ".join(environment_problems(cfg))
        for module in needs:
            assert has_module(module) or repr(module) in refused


def test_suggested_environment():
    toml = (ROOT / "workflow" / "pixi.toml").read_text()
    envs = core.pixi_environments(toml)
    assert envs[0] == "default" and "plantseg" in envs and "cuda12" in envs
    cfg = lambda extra: core.build_config({**BASE, **extra})  # noqa: E731
    plain = cfg({"method": "threshold"})
    assert core.suggest_environment([plain], envs) == ("default", [])
    assert core.suggest_environment([cfg(DOG_GPU)], envs)[0] == "cuda12"
    env, reasons = core.suggest_environment(
        [plain, cfg(PLANTSEG), cfg(DOG_GPU)], envs
    )
    assert env == "plantseg" and len(reasons) == 2
    assert core.suggest_environment([cfg(PLANTSEG)], ["default"])[0] is None
    assert core.suggest_environment([cfg(STARDIST)], envs)[0] == "stardist"
    assert core.suggest_environment([cfg(DINO)], envs)[0] == "cellpose4-dino"
    # TensorFlow and PlantSeg are not in one environment: said, not guessed
    both = [cfg(STARDIST), cfg(PLANTSEG)]
    assert core.suggest_environment(both, envs)[0] is None


@pytest.mark.parametrize(
    "extra, block",
    [
        (
            {
                "method": "cellpose",
                "cp_do_3d": False,
                "cp_stitch_threshold": 0.4,
            },
            {"do_3D": False, "stitch_threshold": 0.4},
        ),
        (
            {
                "method": "stardist",
                "sd_model": "/models/mine",
                "sd_prob_thresh": 0.4,
                "sd_extra_kwargs": "scale: [1, 0.5, 0.5]",
            },
            {
                "model": "/models/mine",
                "prob_thresh": 0.4,
                "scale": [1, 0.5, 0.5],
            },
        ),
    ],
)
def test_planes_and_stardist_come_back_as_written(extra, block):
    import yaml

    cfg = core.build_config({**BASE, **extra})
    kept = cfg.get("cellpose") or cfg["custom"]["kwargs"]
    assert block.items() <= kept.items()
    state = core.segmentation_state(cfg)
    if extra["method"] == "cellpose":
        assert state["cps"] == 0.4 and state["cp3"] is False
        assert state["cpx"] == ""
    else:
        assert state["method"] == "stardist" and state["sdp"] == 0.4
        assert yaml.safe_load(state["sdx"]) == {"scale": [1, 0.5, 0.5]}
    # 3-D wins over a join left in the form
    cfg = core.build_config(
        {**BASE, **DINO, "cp_do_3d": True, "cp_stitch_threshold": 0.4}
    )
    assert "stitch_threshold" not in cfg["cellpose"]


def test_stardist_takes_one_channel():
    cfg = core.build_config({**BASE, **STARDIST, "nuclei_channel": 1})
    assert "one channel" in core.config_problems(cfg)[0]


def test_setup_line_gets_the_environment():
    hook = 'eval "$(pixi shell-hook)"'
    assert core.setup_with_environment(hook, "default") == hook
    assert core.setup_with_environment(hook, "cuda12") == (
        'eval "$(pixi shell-hook -e cuda12)"'
    )
    swapped = core.setup_with_environment(
        'module load X && eval "$(pixi shell-hook -e cuda12)"', "plantseg"
    )
    assert swapped == (
        "export CONDA_OVERRIDE_CUDA=12.0 && module load X && "
        'eval "$(pixi shell-hook -e plantseg)"'
    )
    assert core.setup_with_environment("conda activate pw", "cuda12") is None


def test_convert_only_command_matches_run_multi_phase_a():
    import shlex

    cfg = core.build_config({**BASE, "method": "threshold", "level": 1})
    cmd = shlex.split(
        core.convert_command(
            "/w/c.yaml", cfg, core.SLURM_JOB, workflow_dir="/w"
        )
    )
    assert (
        cmd[cmd.index("--directory") + 1] == "/scratch/run/.snakemake_convert"
    )
    assert cmd[cmd.index("--workflow-profile") + 1] == "/w/profile/slurm"
    assert cmd[cmd.index("--slurm-jobname-prefix") + 1] == "pw-convert"
    assert cmd[cmd.index("--") + 1 :] == [
        "/scratch/run/image.zarr/zarr.json",
        "/scratch/run/image.occupancy.zarr/1/zarr.json",
    ]
    dry = core.convert_command(
        "/w/c.yaml", cfg, core.DRY_RUN, workflow_dir="/w"
    )
    assert "-n" in shlex.split(dry)
    assert core.config_problems({**cfg, "work_dir": "results"})
    assert not core.config_problems(cfg)


def test_host_key_rules():
    fp = core.fingerprint(b"server-key")
    core.check_host_key("h", fp, [fp, "SHA256:other"], False)  # pinned ok
    with pytest.raises(ValueError, match="matches none"):
        core.check_host_key("h", fp, ["SHA256:other"], True)
    with pytest.raises(ValueError, match="no pinned"):
        core.check_host_key("h", fp, [], False)
    core.check_host_key("h", fp, [], True)  # explicit local opt-in


def test_clusters_accept_old_and_new_fingerprint_fields(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text(
        "a: {host: x, host_key_fingerprint: 'SHA256:one'}\n"
        "b: {host: y, host_key_fingerprints: ['SHA256:1', 'SHA256:2']}\n"
        "c: {host: z}\n"
    )
    c = core.load_clusters(f)
    assert c["a"]["host_key_fingerprints"] == ["SHA256:one"]
    assert c["b"]["host_key_fingerprints"] == ["SHA256:1", "SHA256:2"]
    assert c["c"]["host_key_fingerprints"] == []
    shipped = core.load_clusters(ROOT / "workflow/launcher/clusters.yaml")
    assert "scicore" in shipped


def test_commands_and_parsing():
    snake = core.snakemake_command("/w/config/x.yaml", core.SLURM_JOB)
    assert "--workflow-profile profile/slurm" in snake
    assert "-n" in core.snakemake_command("c.yaml", core.DRY_RUN).split()
    # The run's SLURM jobs are named after what it does.
    named = core.snakemake_command("c.yaml", core.SLURM_JOB, label="cells")
    assert "--slurm-jobname-prefix pw-cells" in named
    assert core.jobname_prefix("cilia/v2 (test)") == "pw-cilia-v2--test-"
    inner = core.inner_command("/w dir", 'eval "$(pixi shell-hook)"', snake)
    assert inner.startswith("cd '/w dir' && eval")
    script = core.controller_job_script(inner, partition="long", qos="1week")
    assert "#SBATCH --cpus-per-task=1" in script
    assert "#SBATCH --partition=long" in script and inner in script
    assert "--output" not in script  # not shell-parsed there
    sb = core.sbatch_command("/w/j.sbatch", name="pw x", log="/w/my log.txt")
    assert sb == (
        "sbatch --parsable '--job-name=pw x' '--output=/w/my log.txt' "
        "/w/j.sbatch"
    )
    assert core.parse_sbatch("12345\n") == "12345"
    assert core.parse_sbatch("678;cluster1") == "678"
    assert core.parse_tag("noise\nPID:4321\n", "PID") == "4321"
    assert "squeue" in core.status_command({"slurm_job": "12"})
    assert "kill -0" in core.status_command({"pid": "9"})
    jobs = core.parse_registry(
        core.registry_line({"name": "a"})
        + "garbage\n"
        + core.registry_line({"name": "b"})
    )
    assert [j["name"] for j in jobs] == ["b", "a"]


def test_stop_unlock_and_script_commands():
    import shlex

    slurm = {"slurm_job": "42", "config": "/w/c.yaml", "kind": "single"}
    assert core.stop_command(slurm) == "scancel --full --signal=INT 42"
    assert core.stop_command(slurm, force=True) == "scancel 42"
    login = {"pid": "99", "config": "/w/m.yaml", "kind": "multi"}
    assert core.stop_command(login) == "kill -INT -- -99"
    assert shlex.split(core.unlock_command(login, "/w")) == [
        "python",
        "scripts/run_multi.py",
        "--config",
        "/w/m.yaml",
        "--unlock",
    ]
    assert core.unlock_command(slurm, "/w").endswith("c.yaml --unlock")
    convert = {"config": "/w/c.yaml", "kind": "convert", "work_dir": "/s/r"}
    assert "--directory /s/r/.snakemake_convert" in core.unlock_command(
        convert, "/w"
    )
    assert core.unlock_command({"kind": "check", "config": "x"}, "/w") is None
    assert core.check_command("/w/m.yaml", sample=3).split()[-2:] == [
        "--sample",
        "3",
    ]
    assert core.parse_json_output('log line\n{"a": 1}\nmore\n') == {"a": 1}
    assert core.parse_json_output("Traceback") is None


def test_profile_overrides_and_account_limits():
    import yaml

    text = (ROOT / "workflow" / "profile" / "slurm" / "config.yaml").read_text()
    res = core.profile_resources(text)
    assert res["segment"]["gres"] == "gpu:1"
    assert core.first_attempt(res["segment"]["mem_mb"]) == 128000
    assert (
        res["convert"]["slurm_partition"] == res["default"]["slurm_partition"]
    )
    new = yaml.safe_load(
        core.profile_with_overrides(
            text,
            {
                "segment": {
                    "mem_mb": 96000,
                    "qos": "",
                    "runtime": 300,
                    "cpus_per_task": 8,
                }
            },
        )
    )
    seg = new["set-resources"]["segment"]
    assert seg["mem_mb"] == "attempt * 96000" and "qos" not in seg
    assert seg["runtime"] == 300 and seg["cpus_per_task"] == 8
    assert "cpus_per_task" in core.RESOURCE_KEYS
    # prepare sizes "auto" tiles from its own memory: it follows segment.
    assert new["set-resources"]["prepare"]["mem_mb"] == "attempt * 96000"
    assert new["executor"] == "slurm"  # the rest of the profile is kept

    info = core.parse_cluster_info(CLUSTER)
    assert info["default_partition"] == "scicore"
    assert info["accounts"] == ["biehlmai"]
    assert info["maxwall"]["1day"] == 1440
    gpu = info["partitions"]["rtx4090"]
    # Two sinfo lines (node groups) of one partition add up.
    assert gpu["gres"] == ["gpu:1", "gpu:rtx4090:1"] and gpu["cpus"] == 192
    assert core.usable_qos(info, "rtx4090") == [
        "rtx4090-1day",
        "rtx4090-6hours",
    ]
    assert core.usable_qos(info, "a100") == []
    ok = {
        "segment": {
            "slurm_partition": "rtx4090",
            "qos": "rtx4090-6hours",
            "gres": "gpu:1",
            "runtime": 300,
        }
    }
    assert core.resource_problems(ok, info) == []
    too_long = {"segment": {**ok["segment"], "runtime": 1400}}
    assert (
        "23:20:00 is longer than QOS 'rtx4090-6hours' allows (06:00:00)"
        in core.resource_problems(too_long, info)[0]
    )
    wrong_qos = {"segment": {**ok["segment"], "qos": "1day"}}
    assert (
        "not one your account may use on"
        in core.resource_problems(wrong_qos, info)[0]
    )
    down = core.resource_problems(
        {"merge": {"slurm_partition": "a100", "runtime": 10}}, info
    )
    assert "is down" in down[0] and "no association" in down[1]
    unknown = {"merge": {"slurm_partition": "h100"}}
    assert "no partition 'h100'" in core.resource_problems(unknown, info)[0]
    # No partition named: the cluster's default, and its time limit.
    long_merge = {"merge": {"runtime": 2000}}
    assert (
        "than partition 'scicore' allows (1-00:00:00)"
        in core.resource_problems(long_merge, info)[0]
    )
    no_gpu = {"segment": {"slurm_partition": "scicore", "gres": "gpu:1"}}
    assert "has no GPUs" in core.resource_problems(no_gpu, info)[0]
    rows = core.partition_rows(info)
    assert rows[-1]["partition"] == "scicore (default)"  # GPU ones first
    assert rows[1]["idle CPUs"] == "82 / 192"
    assert core.parse_cluster_info("")["partitions"] == {}
    # QOS left blank: the default QOS's MaxWall holds (sciCORE: 6 hours).
    assert core.default_qos(info) == "6hours"
    assert core.default_qos(info, "rtx4090") == "rtx4090-6hours"
    controller = {"controller": {"runtime": 1000}}
    (problem,) = core.resource_problems(controller, info)
    assert "default QOS '6hours'" in problem and "QOS '1day'" in problem
    assert core.qos_for(info, None, 3 * 1440) == "1week"
    assert core.qos_for(info, None, 300) == ""  # the default allows it
    assert core.qos_for(info, "scicore", 1000) == "1day"  # the shortest
    assert core.qos_for(info, None, 30 * 1440) == ""  # none allows it
    # A QOS chosen that is too short: the one to switch to.
    assert core.better_qos(info, None, "1day", 3 * 1440) == "1week"
    assert core.better_qos(info, None, "1week", 3 * 1440) == ""
    assert core.better_qos(info, None, "", 300) == ""  # the default fits
    # Default QOS not known (inherited from the account): name one.
    unknown = {**info, "default_qos": {}}
    assert core.qos_for(unknown, None, 3 * 1440) == "1week"
    # Older output without the defaultqos column still parses.
    old = core.parse_cluster_info("#assoc\nbiehlmai|scicore|1day")
    assert old["assoc"] == {"scicore": {"1day"}} and old["default_qos"] == {}
    why = core.explain_sbatch_error(
        "sbatch: error: QOSMaxWallDurationPerJobLimit",
        info,
        {"time": "3-00:00:00", "partition": "", "qos": ""},
    )
    assert "Choose QOS '1week'" in why and "1week (7-00:00:00)" in why
    assert core.explain_sbatch_error("sbatch: error: other", info, {}) is None
    assert core.slurm_minutes("2-03:04:05") == 2 * 1440 + 3 * 60 + 5
    assert core.slurm_minutes("UNLIMITED") is None
    assert core.slurm_minutes("3 days") is None


def test_app_renders_the_login_screen():
    """Headless smoke test: the page loads and asks to connect."""
    pytest.importorskip("paramiko")
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(
        str(ROOT / "workflow/launcher/app.py"), default_timeout=30
    )
    at.run()
    assert not at.exception
    assert any("Connect to a cluster" in i.value for i in at.info)


def _multi_files(tmp_path, relations=None):
    shared = {
        "input": "/data/scan.czi",
        "work_dir": str(tmp_path / "run"),
        "tile_shape": "[16, 512, 512]",
        "compression": "zstd:1",
    }
    segs = [
        {"label_name": "nuclei_labels", "method": "threshold", "channel": 0},
        {
            "label_name": "cyto_labels",
            "method": "cellpose",
            "cp_model": "cyto3",
            "channel": 1,
            "nuclei_channel": 0,
        },
        {"label_name": "cilia_labels", "method": "dog", "channel": 2},
    ]
    if relations is None:
        relations = [
            {"a": "nuclei_labels", "b": "cyto_labels", "output": "n_c.xlsx"},
            {
                "a": "cilia_labels",
                "b": "cyto_labels",
                "output": "ci_c.xlsx",
                "max_distance_um": 1.5,
            },
        ]
    return core.build_multi(
        shared,
        segs,
        relations,
        directory="/w/config/launcher/run1",
        relate={"partition": "rtx4090", "mem": "", "time": None},
        bundle={"format": ""},
        review={
            "expect": {
                "cyto_labels": {"nuclei_labels": 1, "cilia_labels": [0, 2]}
            },
            "min_overlap": None,
            "position": {
                "cilia_labels": {
                    "parent": "cyto_labels",
                    "apical": "nuclei_labels",
                }
            },
        },
    )


def test_build_multi_writes_what_run_multi_accepts(tmp_path):
    import run_multi
    from _pw import validate_config

    files = _multi_files(tmp_path)
    multi = files["/w/config/launcher/run1/multi.yaml"]
    assert multi["segmentations"] == [
        f"/w/config/launcher/run1/seg_{n}.yaml"
        for n in ("nuclei_labels", "cyto_labels", "cilia_labels")
    ]
    assert multi["relate"] == {"partition": "rtx4090"}  # blanks dropped
    # "none" picked: written out, since a run zips by default.
    assert multi["bundle"] is False and "common" not in multi
    assert len(multi["relations"]) == 2
    assert run_multi._relate_settings(multi, argparse_ns()) is not None

    cfgs = [files[p] for p in multi["segmentations"]]
    for cfg in cfgs:
        validate_config(cfg)
    assert cfgs[1]["nuclei_channel"] == 0 and cfgs[2]["method"] == "custom"
    paths = [Path(p) for p in multi["segmentations"]]
    assert run_multi._validate_configs(paths, cfgs) == str(tmp_path / "run")
    assert core.multi_problems(files) == []
    labels = [c["label_name"] for c in cfgs]
    rules = run_multi._review_rules(multi, labels)
    assert rules["expect"] == {
        "cyto_labels": {"nuclei_labels": 1, "cilia_labels": [0, 2]}
    }
    assert rules["position"]["cilia_labels"]["apical"] == "nuclei_labels"
    assert multi["relations"][1]["max_distance_um"] == 1.5
    assert all(c["object_table"] is True for c in cfgs)


def argparse_ns():
    import argparse

    return argparse.Namespace(
        relate_partition=None, relate_mem=None, relate_cpus=None,
        relate_time=None, relate_qos=None,
    )  # fmt: skip


def test_multi_problems_catch_bad_relations(tmp_path):
    files = _multi_files(
        tmp_path,
        relations=[
            {"a": "nuclei_labels", "b": "nope", "output": "x.xlsx"},
            {"a": "cyto_labels", "b": "cyto_labels", "output": "x.xlsx"},
            {"a": "nuclei_labels", "b": "cyto_labels", "output": "y.csv"},
        ],
    )
    problems = "\n".join(core.multi_problems(files))
    assert "'nope' is not a segmentation" in problems
    assert "to itself" in problems
    assert "must be .xlsx" in problems
    assert "outputs must differ" in problems


def test_multi_command():
    cmd = core.multi_command("/w/config/m.yaml", core.SLURM_JOB)
    assert cmd.startswith(
        "python scripts/run_multi.py --config /w/config/m.yaml"
    )
    assert "--profile" in cmd
    assert core.multi_command("m.yaml", core.DRY_RUN).split()[-1] == "-n"


def test_controller_job_forgets_its_own_slurm_context():
    script = core.controller_job_script("run")
    unset = script.index("unset")
    assert "SLURM|SBATCH" in script and unset < script.index("\nrun\n")


def test_required_fields_and_plan_helpers():
    cfg = core.build_config({**BASE, "method": "threshold"})
    assert core.missing_fields(cfg) == []
    empty = core.build_config(
        {**BASE, "input": "", "work_dir": " ", "method": "threshold"}
    )
    # An empty work_dir is what planned /image.zarr.
    assert core.missing_fields(empty) == ["input", "work_dir"]
    plan = {
        "shape": [10, 2048, 2048],
        "tile_shape": [10, 1024, 1024],
        "grid": [1, 2, 2],
        "tiles": 4,
        "tiles_with_signal": None,
        "gpu_jobs": None,
        "tile_read_bytes": 1073741824,
        "labels_bytes_uncompressed": 0,
        "seconds_per_tile": None,
    }
    row = core.plan_row("cells", plan)
    assert row["tiles"] == 4 and row["grid"] == "1 × 2 × 2"
    assert row["with signal"] == "?" and "GPU hours" not in row
    assert row["read per tile (GiB)"] == 1.0
    timed = core.plan_row(
        "cells",
        {
            **plan,
            "seconds_per_tile": 12.0,
            "hours_per_job": 0.5,
            "gpu_hours": 3.2,
        },
    )
    assert timed["s / tile"] == 12.0 and timed["GPU hours"] == 3.2
    # What Launch does to it comes first, after its name
    redo = core.plan_row("cells", plan, {"state": "redo", "text": "..."})
    assert list(redo)[:2] == ["segmentation", "on Launch"]
    assert redo["on Launch"] == "REDO (settings changed)"
    assert "on Launch" not in row
    assert core.last_error_line("a\nFileNotFoundError: x\n\n") == (
        "FileNotFoundError: x"
    )


def test_browse_entries_and_paths():
    entries = [
        ("b.czi", False),
        (".hidden", True),
        ("notes.txt", False),
        ("image.zarr", True),
        ("Data", True),
        ("a.ims", False),
    ]
    assert core.browse_entries(entries) == [
        ("Data", "dir"),
        ("image.zarr", "store"),
        ("a.ims", "image"),
        ("b.czi", "image"),
        ("notes.txt", "file"),
    ]
    assert core.browse_entries(entries, dirs_only=True) == [
        ("Data", "dir"),
        ("image.zarr", "store"),
    ]
    assert core.parent_dir("/a/b/") == "/a" and core.parent_dir("/a") == "/"
    assert core.parent_dir("/") == "/"
    assert core.join_remote("/", "x") == "/x"
    assert core.join_remote("/a/", "x") == "/a/x"


class _FakeAttr:
    def __init__(self, name, is_dir, size=0):
        import stat

        self.filename = name
        self.st_mode = stat.S_IFDIR if is_dir else stat.S_IFREG
        self.st_size = size


class _FakeSFTP:
    """Just enough of paramiko's SFTPClient over a dict of folders, and of
    files (path -> bytes) it can read and write."""

    tree: ClassVar[dict[str, list[str]]] = {
        "/home/u": ["patchworks", "data"],
        "/home/u/patchworks": ["workflow"],
        "/home/u/patchworks/workflow": ["Snakefile", "config", "scripts"],
        "/home/u/patchworks/workflow/scripts": [
            s.split("/")[-1] for s in core.REQUIRED_SCRIPTS
        ],
        "/home/u/data": ["scan.czi", "old.zarr"],
    }

    def __init__(self, files=None):
        self.files = {} if files is None else files

    class sock:
        closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def normalize(self, path):
        return "/home/u"

    def _is_dir(self, path):
        return path in self.tree or path.endswith(".zarr")

    def stat(self, path):
        parent, name = path.rsplit("/", 1)
        if path in self.files:
            return _FakeAttr(name, False, len(self.files[path]))
        if path in self.tree or name in self.tree.get(parent, []):
            return _FakeAttr(name, self._is_dir(path))
        raise FileNotFoundError(path)

    def listdir_attr(self, path):
        # Files written in this test show in their folders too.
        written = {}
        for f in self.files:
            if f.startswith(path.rstrip("/") + "/"):
                rest = f[len(path.rstrip("/")) + 1 :]
                written[rest.split("/")[0]] = "/" in rest
        if path not in self.tree and not written:
            raise FileNotFoundError(path)
        return [
            _FakeAttr(n, self._is_dir(f"{path}/{n}"))
            for n in self.tree.get(path, [])
        ] + [_FakeAttr(n, d) for n, d in written.items()]

    def open(self, path, mode="r"):
        import io

        if "a" in mode:
            files = self.files

            class _Append(io.BytesIO):
                def write(self, text):
                    data = text.encode() if isinstance(text, str) else text
                    files[path] = files.get(path, b"") + data

            return _Append()
        if path not in self.files:
            raise FileNotFoundError(path)
        return io.BytesIO(self.files[path])

    def putfo(self, fh, path):
        self.files[path] = fh.read()


@pytest.fixture(autouse=True)
def _own_settings_file(tmp_path, monkeypatch):
    """The launcher's remembered settings: a file of this test's, never the
    real ~/.config."""
    monkeypatch.setenv(
        "PATCHWORKS_LAUNCHER_SETTINGS", str(tmp_path / "launcher.yaml")
    )


def app_tail_lines():
    return 300  # app.TAIL_LINES


class _FakeSSH:
    """An SSH client: canned answers by command, files kept in memory."""

    def __init__(self, answers=None, files=None):
        self.commands = []
        self.active = True
        self.drop_on = ()
        self.answers = answers or {}
        self.files = {} if files is None else files

    def get_transport(self):
        from types import SimpleNamespace

        return SimpleNamespace(is_active=lambda: self.active)

    def open_sftp(self):
        return _FakeSFTP(self.files)

    def exec_command(self, command, timeout=None):
        from types import SimpleNamespace

        self.commands.append(command)
        if any(k in command for k in self.drop_on):
            # The connection drops while the page talks to the cluster.
            import paramiko

            self.active = False
            raise paramiko.SSHException("SSH session not active")

        def answer(cmd):
            return next((v for k, v in self.answers.items() if k in cmd), "")

        sent = []  # what the app writes to the command's standard input

        def read():
            if core.TAIL_MARK not in command:
                return answer(command).encode()
            # The logs' tails: each path from standard input, as the shell
            # loop would print it.
            out = ""
            for path in "".join(sent).splitlines():
                text = answer(f"tail -n {app_tail_lines()} {path}")
                out += f"{core.TAIL_MARK}\n" + text
                out += "" if text.endswith("\n") or not text else "\n"
            return out.encode()

        chan = SimpleNamespace(recv_exit_status=lambda: 0)
        stdin = SimpleNamespace(
            write=sent.append,
            channel=SimpleNamespace(shutdown_write=lambda: None),
        )
        stdout = SimpleNamespace(read=read, channel=chan)
        return stdin, stdout, SimpleNamespace(read=lambda: b"")

    def close(self):
        pass


WF = "/home/u/patchworks/workflow"

CLUSTER = """#partitions
scicore*|up|1-00:00:00|(null)|1200/400/0/1600
rtx4090|up|7-00:00:00|gpu:rtx4090:8(S:0-1)|100/60/0/160
rtx4090|up|7-00:00:00|gpu:rtx4090:4|10/22/0/32
a100|down|2-00:00:00|gpu:a100:4|0/0/64/64
#assoc
biehlmai|scicore|1day,1week,6hours|6hours
biehlmai|rtx4090|rtx4090-1day,rtx4090-6hours|rtx4090-6hours
#qos
1day|1-00:00:00
1week|7-00:00:00
6hours|06:00:00
rtx4090-1day|1-00:00:00
rtx4090-6hours|06:00:00
"""


def _app(ssh, **state):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(
        str(ROOT / "workflow/launcher/app.py"), default_timeout=30
    )
    at.session_state["ssh_client"] = ssh
    at.session_state["ssh_target"] = "u@host:22"
    at.session_state["wf_dir"] = WF
    for key, value in state.items():
        at.session_state[key] = value
    return at


def _one_cfg(at):
    """The segmentation config of a one-segmentation run's files."""
    (cfg,) = (
        c
        for p, c in at.session_state["files"].items()
        if not p.endswith("multi.yaml")
    )
    return cfg


def test_sharding_and_3d_are_on_by_default():
    """The boxes start checked; NGFF 0.4 has no shards."""
    pytest.importorskip("paramiko")
    at = _app(_FakeSSH(), input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    for key in ("shard", "shard_labels", "cp3"):
        assert at.checkbox(key=key).value is True, key
    cfg = _one_cfg(at)
    assert cfg["shard"] is cfg["shard_labels"] is True
    assert cfg["cellpose"]["do_3D"] is True
    # The workflow would refuse the config.
    at.selectbox(key="ngff_version").set_value("0.4").run()
    cfg = _one_cfg(at)
    assert cfg["shard"] is cfg["shard_labels"] is False
    assert at.checkbox(key="shard").disabled
    assert at.checkbox(key="shard_labels").disabled


def test_one_segmentation_zips_by_default():
    """A run of one segmentation zips too, and so goes through run_multi."""
    pytest.importorskip("paramiko")
    at = _app(_FakeSSH(), input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception

    def multi():
        files = at.session_state["files"]
        return next(c for p, c in files.items() if p.endswith("/multi.yaml"))

    assert multi()["bundle"] == {"format": "zip"}
    assert multi()["relations"] == []

    # Loaded back: one segmentation still, zipped or not as it was.
    at.checkbox(key="bundle").uncheck().run()
    assert multi()["bundle"] is False
    state, ignored = core.form_state([_one_cfg(at)], multi())
    assert state["run_kind"] == core.RUN_KINDS[0] and not ignored
    assert state["bundle"] is False and state["cp3"] is True


def _report(labels, converted, plans=True):
    plan = {
        "shape": [10, 2048, 2048],
        "tile_shape": [10, 1024, 1024],
        "grid": [1, 2, 2],
        "tiles": 4,
        "tiles_with_signal": 3,
        "gpu_jobs": 1,
        "tile_read_bytes": 1,
        "labels_bytes_uncompressed": 1,
        "seconds_per_tile": None,
    }
    return json.dumps(
        {
            "shared_problems": [],
            "converted": converted,
            "valid": True,
            "segmentations": [
                {
                    "label_name": label,
                    "config": f"{label}.yaml",
                    "problems": [],
                    "plan": plan if converted and plans else None,
                }
                for label in labels
            ],
        }
    )


def test_app_connected_flow_validates_and_checks_on_the_cluster():
    """With a (fake) connection: required fields, then check.py's report."""
    pytest.importorskip("paramiko")
    ssh = _FakeSSH({"scripts/check.py": _report(["labels"], converted=False)})
    at = _app(ssh)
    at.run()
    assert not at.exception
    assert any(
        "still to fill in: input, work_dir" in w.value for w in at.warning
    )

    at.text_input(key="input").set_value("/home/u/data/scan.czi")
    at.text_input(key="work_dir").set_value("/scratch/run")
    at.run()
    assert not at.exception
    assert any("config is complete" in s.value for s in at.success)

    next(b for b in at.button if b.label == "Check and plan").click().run()
    assert not at.exception
    assert any("Not converted yet" in i.value for i in at.info)
    # The configs went up first, then check.py ran on them, there.
    uploaded = [p for p in ssh.files if p.startswith(f"{WF}/config/launcher_")]
    (multi,) = [p for p in uploaded if p.endswith("/multi.yaml")]
    assert any("scripts/check.py" in c and multi in c for c in ssh.commands)


def test_app_plans_every_segmentation_of_a_multi_run():
    pytest.importorskip("paramiko")
    ssh = _FakeSSH(
        {
            "scripts/check.py": _report(
                ["nuclei_labels", "cyto_labels"], converted=True
            )
        }
    )
    at = _app(ssh, input="/home/u/data/scan.czi", work_dir="/scratch/run")
    at.run()
    at.button_group[0].set_value("Several segmentations + relations").run()
    assert not at.exception
    next(b for b in at.button if b.label == "Check and plan").click().run()
    assert not at.exception
    # One column per segmentation.
    table = next(d.value for d in at.dataframe if "tile shape" in d.value.index)
    assert list(table.columns) == ["nuclei_labels", "cyto_labels"]
    # check.py ran once, on the multi config.
    checks = [c for c in ssh.commands if "scripts/check.py" in c]
    assert len(checks) == 1 and "multi.yaml" in checks[0]


def test_app_resources_change_for_one_run():
    """A changed resource goes into this run's own copy of the profile."""
    pytest.importorskip("paramiko")
    profile = (ROOT / "workflow/profile/slurm/config.yaml").read_bytes()
    cluster = CLUSTER.replace("rtx4090-1day,", "")  # not the profile's QOS
    ssh = _FakeSSH(
        {"sbatch": "123\n", "#partitions": cluster},
        files={f"{WF}/profile/slurm/config.yaml": profile},
    )
    at = _app(ssh, input="/home/u/data/scan.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    # Checked as soon as shown: the profile's segment QOS is not the account's.
    assert any("'rtx4090-1day' is not one" in e.value for e in at.error)
    partitions = next(
        d.value for d in at.dataframe if "partition" in d.value.columns
    )
    assert "rtx4090" in partitions["partition"].tolist()
    # Each step's CPUs, from the profile, editable like the rest.
    cpus = dict(zip(partitions["rule"], partitions["CPUs"]))
    assert cpus["segment"] == 4 and cpus["merge"] == 32
    next(r for r in at.radio if r.label == "run mode").set_value(
        core.SLURM_JOB
    ).run()
    # The controller's partition, QOS and account are dropdowns of what
    # the cluster has; anything else may still be typed.
    assert "rtx4090" in at.selectbox(key="ctrl_partition").options
    assert at.selectbox(key="ctrl_account").options == ["(default)", "biehlmai"]
    at.selectbox(key="ctrl_partition").set_value("scicore").run()
    assert "1day" in at.selectbox(key="ctrl_qos").options
    assert "rtx4090-6hours" not in at.selectbox(key="ctrl_qos").options
    # The default QOS (6 hours) is too short for the controller's 3 days:
    # one that allows them is chosen.
    assert at.selectbox(key="ctrl_qos").value == "1week"
    # In one line, what the controller is and what it was given.
    (line,) = [m.value for m in at.markdown if "**controller**" in m.value]
    assert "**3-00:00:00**" in line and "QOS **1week**" in line
    # A QOS picked that is too short: flagged, with a button to fix it.
    at.selectbox(key="ctrl_qos").set_value("1day").run()
    assert any("longer than QOS '1day'" in e.value for e in at.error)
    next(b for b in at.button if b.label == "Use QOS 1week").click().run()
    assert at.selectbox(key="ctrl_qos").value == "1week"
    assert not any("QOS '1day'" in e.value for e in at.error)
    # A shorter time: the QOS chosen for the user follows it.
    next(t for t in at.text_input if t.label == "time").set_value(
        "04:00:00"
    ).run()
    assert at.selectbox(key="ctrl_qos").value == ""
    next(t for t in at.text_input if t.label == "time").set_value(
        "3-00:00:00"
    ).run()
    next(b for b in at.button if b.label == "Launch").click().run()
    assert not at.exception
    # What happened, step by step, in a status box that ends "Launched".
    # Said where the button is, whether or not the page was redrawn since.
    assert [x.label for x in at.get("status")] == ["Launched"] or any(
        "Launched" in m.value for m in at.success
    )
    at.run()
    assert any("Launched" in m.value for m in at.success)
    fetched = next(
        i for i, c in enumerate(ssh.commands) if "fetch_models.py" in c
    )
    submitted = next(i for i, c in enumerate(ssh.commands) if "sbatch" in c)
    assert fetched < submitted  # the models first, on the login node
    record = json.loads(ssh.files[f"{WF}/{core.REGISTRY}"].decode())
    assert record["slurm_job"] == "123" and record["kind"] == "multi"
    # Cellpose's "auto" tiles: sized for the segment partition's RTX 4090,
    # not the 8 GB fallback.
    import yaml

    multi = yaml.safe_load(ssh.files[record["config"]])
    assert multi["bundle"] == {"format": "zip"}
    (path,) = multi["segmentations"]
    uploaded = yaml.safe_load(ssh.files[path])
    assert uploaded["gpu_memory_gb"] == 24
    assert record["inner"] and record["setup"] is not None

    # A click made while the page was still drawing, then lost to a redraw:
    # kept, and honoured when the page reaches the button again.
    sbatches = sum("sbatch" in c for c in ssh.commands)
    at.session_state["launch_requested"] = time.time()
    at.run()
    assert sum("sbatch" in c for c in ssh.commands) == sbatches + 1
    assert "launch_requested" not in at.session_state
    # ... but not an old one.
    at.session_state["launch_requested"] = time.time() - 3600
    at.run()
    assert sum("sbatch" in c for c in ssh.commands) == sbatches + 1


def _job(**extra):
    return {
        "name": "cells_20261013-120000",
        "log": f"{WF}/{core.LOG_DIR}/cells.log",
        "started": "20261013-120000",
        "mode": core.SLURM_JOB,
        "slurm_job": "42",
        "config": f"{WF}/config/launcher_cells.yaml",
        "kind": "single",
        "setup": 'eval "$(pixi shell-hook)"',
        "inner": "cd /w && snakemake ...",
        "slurm": {"time": "1:00:00"},
        **extra,
    }


def test_jobs_tab_progress_results_and_actions():
    pytest.importorskip("paramiko")
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [
            {
                "label_name": "nuclei",
                "stage": "done",
                "batches": 4,
                "batches_done": 4,
                "objects": 1234,
                "seams": {"x": {"seam_rate": 0.1, "interior_rate": 0.05}},
            },
            {
                "label_name": "cells",
                "stage": "segmenting",
                "batches": 10,
                "batches_done": 3,
                "tiles": 40,
                "tiles_done": 14,
                "objects": None,
                "seams": None,
            },
            {
                "label_name": "cyto",
                "stage": "converted",
                "batches": None,
                "batches_done": 0,
                "objects": None,
                "seams": None,
                "waits_for": "nuclei",
            },
            {
                "label_name": "cilia",
                "stage": "merging",
                "batches": 2,
                "batches_done": 2,
                "objects": None,
                "seams": None,
            },
            {
                "label_name": "dapi",
                "stage": "converted",
                "batches": None,
                "batches_done": 0,
                "objects": None,
                "seams": None,
                "snakemake": {
                    "state": "failed",
                    "exit": 1,
                    "error": "LockException: Directory cannot be locked.",
                    "hint": "unlock first",
                },
            },
            {
                "label_name": "ki67",
                "stage": "converted",
                "batches": None,
                "batches_done": 0,
                "objects": None,
                "seams": None,
                "snakemake": {
                    "state": "running",
                    "last": ["Building DAG of jobs..."],
                },
            },
        ],
        "relations": [
            {"a": "nuclei", "b": "cells", "files": ["/scratch/run/n_c.xlsx"]}
        ],
        "bundle": None,
    }
    ssh = _FakeSSH(
        {
            "scripts/status.py": json.dumps(status),
            "squeue": "DONE\n",
            "sbatch": "77\n",
            "grep -E": "rule merge:\n    log: /scratch/run/cilia/logs/merge.log\n"
            "    jobid: 7\n",
            "cilia/logs/merge.log": "labels/cilia/0: 50/200 (25%) after 2m, "
            "~6m left\n",
            "tail -n": "the log\n",
        },
        files={
            f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode(),
            "/scratch/run/n_c.xlsx": b"xlsx bytes",
        },
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    texts = [p.proto.text for p in at.get("progress")]
    assert any(
        "cells** · 14/40 tiles segmented (3/10 GPU jobs done)" in t
        for t in texts
    )
    assert any(
        "cilia** · merging · labels/cilia/0: 25%, ~6m left" in t for t in texts
    ), texts
    assert any("cyto** · waiting for nuclei (its seeds)" in t for t in texts)
    assert any("nuclei** · merged" in t for t in texts)
    assert any(
        "dapi** · stopped: its Snakemake exited with code 1 · LockException"
        in t
        and "→ unlock first" in t
        for t in texts
    ), texts
    assert any(
        "ki67** · converted; its Snakemake says: Building DAG of jobs" in t
        for t in texts
    ), texts
    rows = next(d.value for d in at.dataframe if "objects" in d.value.columns)
    assert rows["objects"].tolist() == [1234]
    labels = [b.label for b in at.button]
    assert "Unlock" in labels and "Relaunch" in labels
    # Stop is offered only while the run is alive.
    assert "Stop it" not in labels

    next(b for b in at.button if b.label == "Unlock").click().run()
    assert any("--unlock" in c for c in ssh.commands)
    next(b for b in at.button if b.label == "Relaunch").click().run()
    lines = ssh.files[f"{WF}/{core.REGISTRY}"].decode().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["inner"] == _job()["inner"]

    fetch = next(b for b in at.button if "n_c.xlsx" in b.label)
    fetch.click().run()
    assert not at.exception
    assert at.session_state["dl_/scratch/run/n_c.xlsx"] == b"xlsx bytes"


def test_jobs_tab_stop_while_running():
    pytest.importorskip("paramiko")
    ssh = _FakeSSH(
        {"squeue": "RUNNING\n", "scripts/status.py": "{}"},
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "Unlock" not in labels and "Relaunch" not in labels
    next(b for b in at.button if b.label == "Stop it").click().run()
    assert any("scancel --full --signal=INT 42" in c for c in ssh.commands)


def test_a_folder_of_tiffs_becomes_a_glob_and_a_pattern():
    tifffile = pytest.importorskip("tifffile")
    listing = [
        *(
            (f"s_T0_Z{z:03d}_C{c}_V0.tif", False)
            for z in range(3)
            for c in (0, 1)
        ),
        ("notes.txt", False),
        (".hidden.tif", False),
        ("sub.tif", True),
    ]
    names = core.tiff_names(listing)
    assert len(names) == 6
    assert core.tiff_glob("/data/scan", names) == "/data/scan/*.tif"
    assert core.tiff_glob("/d", ["a.TIFF", "b.TIFF"]) == "/d/*.TIFF"
    pattern = core.guess_sequence_pattern(names)
    # What the converter hands it to: the constant T0 is no axis.
    axes, shape = tifffile.tifffile.parse_filenames(names, pattern)[:2]
    assert (axes, shape) == (("Z", "C"), (3, 2))
    numbered = [f"plane{z:04d}.tif" for z in range(5)]
    pattern = core.guess_sequence_pattern(numbered)
    assert tifffile.tifffile.parse_filenames(numbered, pattern)[:2] == (
        ("Z",),
        (5,),
    )
    assert core.guess_sequence_pattern(["one.tif"]) is None

    cfg = core.build_config(
        {**BASE, "input": "/d/*.tif", "method": "threshold"}
    )
    assert any("sequence_pattern" in p for p in core.config_problems(cfg))
    cfg["sequence_pattern"] = pattern
    assert not core.config_problems(cfg)


def test_stitch_is_per_segmentation(tmp_path):
    """touch for the nuclei, iou for the cells, in one multi run."""
    import run_multi
    from _pw import validate_config

    shared = {"input": "/data/scan.czi", "work_dir": str(tmp_path / "run")}
    segs = [
        {"label_name": "nuclei", "method": "threshold", "stitch": "touch"},
        {
            "label_name": "cells",
            "method": "custom",
            "custom_module": "patchworks.plugins.watershed",
            "nuclei_channel": 1,  # the watershed grows from nuclei
            "stitch": "iou",
            "iou_threshold": 0.3,
        },
    ]
    files = core.build_multi(shared, segs, [], directory=str(tmp_path / "c"))
    paths = [p for p in files if not p.endswith("multi.yaml")]
    cfgs = [files[p] for p in paths]
    assert [c["stitch"] for c in cfgs] == ["touch", "iou"]
    assert cfgs[1]["iou_threshold"] == 0.3
    for cfg in cfgs:
        validate_config(cfg)
        # The launcher wants a path on the (Linux) cluster: tmp_path is a
        # C:\ path on Windows.
        assert not core.config_problems({**cfg, "work_dir": "/scratch/run"})
    assert core.multi_problems(files) == []
    from pathlib import Path

    assert run_multi._validate_configs([Path(p) for p in paths], cfgs)

    # A method that fills space, stitched by touch: refused, as the
    # workflow would.
    touch = core.build_config({**shared, **segs[1], "stitch": "touch"})
    (problem,) = core.config_problems({**touch, "work_dir": "/scratch/run"})
    assert 'use stitch "iou"' in problem
    with pytest.raises(ValueError, match="iou"):
        validate_config(touch)


def test_fills_space_lists_the_plugins_that_say_so():
    import importlib

    for module in core.FILLS_SPACE:
        try:
            plugin = importlib.import_module(module)
        except ImportError:
            continue
        assert getattr(plugin.segment, "patchworks_stitch", None) == "iou"
    assert core.fills_space(
        {"method": "custom", "custom_module": "patchworks.plugins.plantseg"}
    )
    assert not core.fills_space({"method": "cellpose"})


def test_a_dropped_connection_asks_to_log_in_again():
    pytest.importorskip("paramiko")
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(
        str(ROOT / "workflow/launcher/app.py"), default_timeout=30
    )
    ssh = _FakeSSH()
    at.session_state["ssh_client"] = ssh
    at.session_state["ssh_target"] = "u@host:22"
    at.session_state["wf_dir"] = "/home/u/patchworks/workflow"
    at.run()
    assert not at.exception
    ssh.active = False
    at.run()
    assert not at.exception
    assert any(
        "connection to the cluster was lost" in w.value for w in at.warning
    )
    assert any("Connect to a cluster" in i.value for i in at.info)


def _roundtrip_files(directory):
    shared = {
        "input": "/data/planes/*.tif",
        "sequence_pattern": "_Z(?P<Z>\\d+)",
        "work_dir": "/scratch/run",
        "tile_shape": "[16, 512, 512]",
        "compression": "zstd:3",
        "level": 1,
        "tiles_per_job": 2,
        "gpu_memory_gb": 24,
        "skip_empty": False,
        "empty_threshold": 120.0,
        "pyramid_levels": 4,
        "table_channels": [0, 2],
        "notify_email": "me@example.org",
        "notify_events": ["error"],
        "merge_workers": 8,
    }
    segs = [
        {
            "label_name": "nuclei",
            "method": "cellpose",
            "channel": 1,
            "overlap": "[4, 30, 30]",
            "cp_model": "nuclei",
            "cp_diameter": 17.0,
            "cp_do_3d": True,
            "cp_extra_kwargs": "flow_threshold: 0.6",
            "fill_holes": "per_plane",
            "min_volume": 5.0,
        },
        {
            "label_name": "cells",
            "method": "plantseg",
            "channel": 0,
            # One cell grown from each of the nuclei segmented above.
            "seed_labels": "nuclei",
            "ps_model": "generic_light_sheet_3D_unet",
            "ps_segmentation": "nuclei_watershed",
            "ps_beta": 0.5,
            "max_radius_um": 12.0,
            "extra_kwargs": "patch: [64, 128, 128]",
            "stitch": "iou",
            "iou_threshold": 0.3,
            "dilate": 2,
        },
        {
            "label_name": "cilia",
            "method": "dog",
            "channel": 2,
            "dog_low_sigma": 0.5,
            "dog_high_sigma": 2.0,
            "dog_threshold": 0.05,
            "dog_low_threshold": 0.02,
            "dog_sigma_units": "um",
            "dog_use_gpu": True,
            "dog_psf": "/psf.tif",
            "dog_wavelength": 488,
            "dog_na": 1.1,
            "dog_nimm": 1.33,
            "dog_dup_rev_z": "on",
            "open_radius": 1,
        },
    ]
    return core.build_multi(
        shared,
        segs,
        [
            {"a": "nuclei", "b": "cells", "output": "n_c.xlsx"},
            {
                "a": "cilia",
                "b": "cells",
                "output": "c_c.xlsx",
                "max_distance_um": 1.5,
            },
        ],
        directory=directory,
        relate={"partition": "gpu", "mem": "64G", "cpus": 8, "time": 90},
        bundle={"format": "iso"},
        review={
            "expect": {"cells": {"nuclei": 1, "cilia": [0, 2]}},
            "min_overlap": 0.7,
            "position": {"cilia": {"parent": "cells", "apical": "nuclei"}},
        },
    )


def test_a_past_run_loads_back_into_the_form_unchanged():
    """Every setting the form writes comes back from the config files."""
    pytest.importorskip("paramiko")
    import yaml

    directory = f"{WF}/config/launcher_multi_1"
    files = _roundtrip_files(directory)
    multi_path = f"{directory}/multi.yaml"
    remote = {p: yaml.safe_dump(c).encode() for p, c in files.items()}
    remote[f"{WF}/{core.REGISTRY}"] = core.registry_line(
        _job(config=multi_path, kind="multi")
    ).encode()
    at = _app(_FakeSSH({"squeue": "DONE"}, files=remote))
    at.run()
    assert not at.exception
    past = next(s for s in at.selectbox if s.label == "a past launch")
    past.set_value(multi_path).run()
    next(b for b in at.button if b.key == "load_past").click().run()
    assert not at.exception
    note = next(s.value for s in at.success if "loaded" in s.value)
    assert "left out" not in note
    rebuilt = at.session_state["files"]
    by_label = {
        c["label_name"]: c
        for p, c in rebuilt.items()
        if not p.endswith("multi.yaml")
    }
    for path, cfg in files.items():
        if path.endswith("multi.yaml"):
            continue
        assert by_label[cfg["label_name"]] == cfg, cfg["label_name"]
    new_multi = next(c for p, c in rebuilt.items() if p.endswith("multi.yaml"))
    old_multi = files[multi_path]
    for key in ("relations", "relate", "bundle", "review"):
        assert new_multi.get(key) == old_multi.get(key), key


def test_form_state_says_what_the_form_cannot_hold():
    cfg = core.build_config({**BASE, "method": "threshold"})
    cfg["seed_labels"] = "nuclei"
    cfg["denoise"] = {"model": "n2v"}
    state, ignored = core.form_state([cfg])
    assert ignored == ["denoise"]  # seed_labels has a field now
    assert (
        state["run_kind"] == core.RUN_KINDS[0]
        and state["method"] == "threshold"
    )


def test_a_decon_without_optics_keeps_the_plugins_defaults():
    """The form's defaults (an oil objective) are not what a config that
    leaves them out meant: the plugin's own are."""
    cfg = core.build_config(
        {**BASE, "method": "dog", "dog_psf": "/p.tif", "dog_wavelength": 488}
    )
    del cfg["custom"]["kwargs"]["decon_kwargs"]["wavelength"]
    state, _ = core.form_state([cfg])
    assert (state["wl"], state["na"], state["ni"]) == (520, 1.25, 1.3)


def test_a_config_file_loads_into_the_one_segmentation_form():
    pytest.importorskip("paramiko")
    import yaml

    cfg = core.build_config(
        {
            **BASE,
            "method": "watershed",
            "nuclei_channel": 1,
            "ws_nuclei_min_size": 200,
            "foreground": "none",
            "dilate": 1,
            "dilate_gpu": True,
            "stitch": "iou",
            "overlap": "[2, 20, 20]",
            "max_volume": 900.0,
            "shard": True,
        }
    )
    path = "/home/u/my_run.yaml"
    at = _app(_FakeSSH(files={path: yaml.safe_dump(cfg).encode()}))
    at.run()
    at.text_input(key="load_path").set_value(path).run()
    next(b for b in at.button if b.key == "load_file").click().run()
    assert not at.exception
    assert _one_cfg(at) == cfg


@pytest.mark.parametrize(
    "extra",
    [
        {"method": "watershed", "nuclei_channel": 1, "max_radius_um": "15"},
        {"method": "watershed", "seed_labels": "nuclei", "foreground": "none"},
        {
            "method": "plantseg",
            "ps_segmentation": "nuclei_watershed",
            "seed_labels": "nuclei",
        },
        {"method": "plantseg", "ps_model": "my_own_model", "ps_beta": 0.3},
    ],
)
def test_seeded_methods_write_what_the_workflow_accepts(extra):
    """PlantSeg and the watershed from the form: valid to the workflow,
    but for packages this test environment may lack."""
    from _pw import environment_problems, validate_config

    cfg = core.build_config({**BASE, "stitch": "iou", **extra})
    assert cfg["method"] == "custom"
    assert cfg["custom"]["module"] == core.SEEDED[extra["method"]]
    assert core.config_problems(cfg) == []
    missing = environment_problems(cfg)
    try:
        validate_config(cfg)
    except ValueError as exc:
        others = [
            line
            for line in str(exc).splitlines()[1:]
            if not any(m in line for m in missing)
        ]
        assert others == [], others


def test_seed_rules():
    def problems(**extra):
        return core.config_problems(
            core.build_config({**BASE, "stitch": "iou", **extra})
        )

    assert "nuclei" in problems(method="watershed")[0]
    assert (
        "not both"
        in problems(method="watershed", seed_labels="nuclei", nuclei_channel=1)[
            0
        ]
    )
    assert "from itself" in problems(method="watershed", seed_labels="cells")[0]
    assert (
        "would ignore it"
        in problems(method="plantseg", seed_labels="nuclei")[0]
    )
    assert (
        "uses nuclei"
        in problems(method="plantseg", ps_segmentation="lifted_multicut")[0]
    )


def test_gpu_memory_from_the_segment_gpu():
    info = core.parse_cluster_info(CLUSTER)
    rtx = {"slurm_partition": "rtx4090", "gres": "gpu:1"}
    assert core.gpu_memory_gb(rtx, info) == (24, "rtx4090")
    assert core.gpu_memory_gb({"gres": "gpu:a100:1"}, info) == (40, "a100")
    assert core.gpu_memory_gb({"gres": "gpu:mystery:1"}, info)[0] is None
    assert core.gpu_memory_gb({"slurm_partition": "scicore"}, info)[0] is None

    cellpose = core.build_config({**BASE, "method": "cellpose"})
    threshold = core.build_config({**BASE, "method": "threshold"})
    fixed = core.build_config(
        {**BASE, "method": "cellpose", "tile_shape": "[16, 512, 512]"}
    )
    assert core.needs_gpu_memory(cellpose)
    assert not core.needs_gpu_memory(threshold)  # sized to host memory
    assert not core.needs_gpu_memory(fixed)
    files = core.with_gpu_memory({"a": cellpose, "b": threshold, "m": {}}, 24)
    assert files["a"]["gpu_memory_gb"] == 24
    assert files["b"]["gpu_memory_gb"] is None and files["m"] == {}


def test_launcher_and_workflow_agree_on_the_8gb_fallback():
    from _pw import sized_for_fallback_gpu, with_defaults

    for extra in (
        {"method": "cellpose"},
        {"method": "cellpose", "cp_gpu": False},
        {"method": "threshold"},
        {"method": "cellpose", "gpu_memory_gb": 24},
        {"method": "cellpose", "tile_shape": "[8, 256, 256]"},
    ):
        cfg = with_defaults(core.build_config({**BASE, **extra}))
        assert core.needs_gpu_memory(cfg) == sized_for_fallback_gpu(cfg), extra


def test_jobs_tab_shows_a_tried_tile():
    pytest.importorskip("paramiko")
    report = json.loads(_report(["cells"], converted=True))
    report["segmentations"][0]["plan"].update(
        {
            "seconds_per_tile": 4.2,
            "preview": "/scratch/run/previews/1/cells.png",
            "preview_tile": 3,
            "preview_objects": 57,
            "preview_plane": 8,
        }
    )
    import io

    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (8, 4)).save(png, format="PNG")
    job = _job(kind="check", previews="/scratch/run/previews/1")
    ssh = _FakeSSH(
        {"squeue": "DONE\n", "tail -n": "[check] log\n" + json.dumps(report)},
        files={
            f"{WF}/{core.REGISTRY}": core.registry_line(job).encode(),
            "/scratch/run/previews/1/cells.png": png.getvalue(),
        },
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    (image,) = [e for e in at.main if type(e).__name__ == "Image"]
    assert "(#3, plane 8, the one with the most objects)" in str(image.proto)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["objects in this tile"] == "57"
    assert metrics["seconds per tile"] == "4"


def test_configure_shows_the_channels():
    pytest.importorskip("paramiko")
    import io

    from PIL import Image

    png = io.BytesIO()
    Image.new("L", (4, 4)).save(png, format="PNG")
    info = {
        "store": "/scratch/run/image.zarr",
        "axes": "czyx",
        "shape": [3, 40, 2048, 2048],
        "channels": 3,
        "voxel_um": {"z": 0.5, "y": 0.1, "x": 0.1},
        "level": 1,
        "pictures": [
            f"/scratch/run/previews/channels/channel_{c}.png" for c in range(3)
        ],
    }
    zoomed = {
        **info,
        "level": 0,
        "region": [0.4375, 0.5625, 0.4375, 0.5625],
        "pictures": [p.replace(".png", "_zoom.png") for p in info["pictures"]],
    }
    ssh = _FakeSSH(
        {
            "--region": json.dumps(zoomed),
            "scripts/channels.py": json.dumps(info),
        },
        files={
            p: png.getvalue() for p in info["pictures"] + zoomed["pictures"]
        },
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    at.button(key="show_channels").click().run()
    assert not at.exception
    images = [e for e in at.main if type(e).__name__ == "Image"]
    assert len(images) == 3
    assert any(
        "3 × 40 × 2048 × 2048 · voxel z 0.5 µm" in c.value for c in at.caption
    )
    # Zoom 8x on the middle: that region, read from a finer level.
    at.button(key="zoom_channels").click().run()
    assert not at.exception
    (cmd,) = [c for c in ssh.commands if "--region" in c]
    assert "0.4375,0.5625,0.4375,0.5625" in cmd
    images = [e for e in at.main if type(e).__name__ == "Image"]
    assert len(images) == 6  # the overviews, and the region of each channel
    assert core.zoom_region(4, 100, 0) == (0.0, 0.25, 0.75, 1.0)  # kept inside


QUEUE = """101|pw-cells|RUNNING|None|1:02:03|3-00:00:00|scicore
102|pw-cells_3f2a|PENDING|Priority|0:00|1-00:00:00|rtx4090
103|pw-cells_3f2a|PENDING|QOSMaxWallDurationPerJobLimit|0:00|2-00:00:00|rtx4090
104|my_other_job|PENDING|Priority|0:00|1:00:00|scicore
"""


def test_checkpoint_steps_and_one_command_tails():
    (step,) = core.parse_steps(
        "checkpoint prepare:\n    log: /w/cells/logs/prepare.log\n"
        "    jobid: 3\n"
        "Job 3 has been submitted with SLURM jobid 9 (log: /s/9.log).\n"
    )
    assert step["rule"] == "prepare" and step["slurm_job"] == "9"
    paths = ["/nope/a.log", "/w/b.log"]
    out = f"{core.TAIL_MARK}\n{core.TAIL_MARK}\nline 1\nline 2\n"
    assert core.parse_tails(out, paths) == {
        "/nope/a.log": "",
        "/w/b.log": "line 1\nline 2",
    }


def test_tails_command_stays_short_however_many_logs():
    """The paths go on standard input: a command naming hundreds of long
    paths exceeded the SSH server's largest message, and it dropped the
    connection (EOFError, then \"log in again\")."""
    cmd = core.tails_command(300)
    assert len(cmd) < 200 and "/" not in cmd.replace("2>/dev/null", "")


def test_queue_names_without_the_run_id():
    (row,) = core.parse_queue(
        "7|pw-convert_95532d08-6b48-4383-9e49-39a6642fe344|RUNNING|None|"
        "1:00|6:00:00|scicore\n"
    )
    assert row["name"] == "pw-convert" and row["job"] == "7"


def test_queue_rows_say_why_jobs_wait():
    rows = core.parse_queue(QUEUE)
    assert [r["job"] for r in rows] == ["101", "102", "103"]  # ours only
    assert rows[0]["running for"] == "1:02:03" and rows[0]["why it waits"] == ""
    assert rows[1]["why it waits"].startswith("waiting its turn")
    assert rows[2]["why it waits"].startswith("NEVER STARTS")


def test_jobs_tab_shows_failures_and_the_queue():
    pytest.importorskip("paramiko")
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [
            {
                "label_name": "cells",
                "stage": "segmenting",
                "batches": 10,
                "batches_done": 3,
                "objects": None,
                "seams": None,
                "failures": [
                    {
                        "step": "segment job 4",
                        "log": "/scratch/run/cells/logs/segment/4.log",
                        "error": "torch.OutOfMemoryError: CUDA out of memory",
                        "hint": "the GPU ran out of memory: smaller tiles",
                    }
                ],
            }
        ],
        "failures": [],
    }
    ssh = _FakeSSH(
        {
            "%i|%j": QUEUE,
            "squeue": "RUNNING\n",
            "scripts/status.py": json.dumps(status),
            "tail -n 80": "CUDA out of memory\n",
        },
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    assert any("segment job 4" in e.value for e in at.error)
    # Folded into one panel that says how many failed.
    assert any(e.label.startswith("Failed: 1 step,") for e in at.expander)
    assert any("GPU ran out of memory" in m.value for m in at.markdown)
    assert any("NEVER STARTS" in e.value and "103" in e.value for e in at.error)
    queue = next(
        d.value for d in at.dataframe if "why it waits" in d.value.columns
    )
    assert len(queue) == 3


CONTROLLER_LOG = """[Mon Oct 19 09:44:01 2026]
rule convert:
    output: /scratch/run/image.zarr/zarr.json
    log: /scratch/run/logs/convert.log
    jobid: 0
    reason: Missing output files: /scratch/run/image.zarr/zarr.json
    resources: tmpdir=<TBD>, mem_mb=64000, mem=64 GB, cpus_per_task=32
Job 0 has been submitted with SLURM jobid 201 (log: /s/slurm_logs/rule_convert/201.log).
[Mon Oct 19 09:48:01 2026]
Error in rule convert:
    message: SLURM-job '201' failed
    jobid: 0
    log: /scratch/run/logs/convert.log (check log file(s) for error details)
Trying to restart job 0.
[Mon Oct 19 09:56:32 2026]
rule convert:
    output: /scratch/run/image.zarr/zarr.json
    log: /scratch/run/logs/convert.log
    jobid: 0
    resources: tmpdir=<TBD>, mem_mb=128000, mem=128 GB, cpus_per_task=32
Job 0 has been submitted with SLURM jobid 203 (log: /s/slurm_logs/rule_convert/203.log).
"""


def test_steps_from_the_controllers_log():
    (step,) = core.parse_steps(CONTROLLER_LOG)
    assert step["rule"] == "convert" and step["attempt"] == 2
    assert step["slurm_job"] == "203" and step["state"] == "submitted"
    assert step["log"] == "/scratch/run/logs/convert.log"
    assert step["slurm_log"] == "/s/slurm_logs/rule_convert/203.log"
    assert step["mem_mb"] == 128000
    assert step["earlier"] == [
        {
            "attempt": 1,
            "slurm_job": "201",
            "slurm_log": "/s/slurm_logs/rule_convert/201.log",
            "mem_mb": 64000,
        }
    ]
    assert core.why_killed("srun: error: sca02: task 0: Out Of Memory") == (
        "out of memory"
    )
    assert core.why_killed("Traceback ...") is None
    done = core.parse_steps(
        CONTROLLER_LOG + "Finished jobid: 0 (Rule: convert)\n"
    )
    assert done[0]["state"] == "done"
    progress = core.last_progress(
        "12:00 INFO patchworks - image.zarr/0: 1,234/5,000 (24%) after 3m, "
        "~9m left\nother line\n"
    )
    assert progress["label"] == "image.zarr/0" and progress["left"] == "9m"
    assert round(progress["fraction"], 2) == 0.25
    assert core.last_progress("nothing yet") is None


def test_jobs_tab_convert_only_shows_the_convert_step():
    """A convert-only run: its progress is the conversion's, from the step's
    own log, not the segmentations'; each step's log is one click away."""
    pytest.importorskip("paramiko")
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [
            {
                "label_name": "nuclei",
                "stage": "not started",
                "batches": None,
                "batches_done": 0,
                "objects": None,
                "seams": None,
            }
        ],
        "failures": [],
        "converted": False,
        "occupancy": False,
    }
    ssh = _FakeSSH(
        {
            "%i|%j": "203|patchworks_95|RUNNING|None|12:00|6:00:00|scicore\n",
            "squeue": "RUNNING\n",
            "scripts/status.py": json.dumps(status),
            "grep -E": CONTROLLER_LOG,
            "201.log": "error: Detected 1 oom_kill event in StepId=201.0\n",
            "/scratch/run/logs/convert.log": "image.zarr/0: 1,234/5,000 "
            "(24%) after 3m, ~9m left\n",
            "tail -n": "the log\n",
        },
        files={
            f"{WF}/{core.REGISTRY}": core.registry_line(
                _job(kind="convert", slurm_job="42")
            ).encode()
        },
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    texts = [p.proto.text for p in at.get("progress")]
    assert any(
        "convert** · image.zarr/0: 25%, ~9m left (attempt 2; "
        "1: out of memory at 64 GB)" in t
        for t in texts
    ), texts
    assert any("occupancy** · waiting to start" in t for t in texts)
    assert not any("nuclei" in t for t in texts)
    steps = next(d.value for d in at.dataframe if "step" in d.value.columns)
    assert steps["state"].tolist() == ["running"]
    assert any("convert · running" in e.label for e in at.expander)
    assert steps["earlier attempts"].tolist() == ["1: out of memory at 64 GB"]
    # What ran out, what the retry got, and what to enter next time.
    assert any(
        "**convert** ran out of memory at 64 GB; its retry is trying 128 GB"
        in w.value
        and "if that works, enter **128000** as convert's" in w.value
        for w in at.warning
    ), [w.value for w in at.warning]
    assert any(
        "updated" in c.value and "every 15 s" in c.value for c in at.caption
    )


def test_cellpose_model_dropdown_lists_the_clusters_models():
    pytest.importorskip("paramiko")
    ssh = _FakeSSH({"available_models": 'MODELS:["cpsam"]\n'})
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    model = at.selectbox(key="cpm")
    # Cellpose 4 only: its model, and the form's default is not offered.
    assert model.options == ["cpsam"] and model.value == "cpsam"
    cfg = _one_cfg(at)
    assert cfg["cellpose"]["model"] == "cpsam"
    # Asked once, not on every rerun.
    at.run()
    assert sum("available_models" in c for c in ssh.commands) == 1
    assert core.parse_models("Traceback") == []


def test_template_files():
    single = {
        "/w/config/launcher_a.yaml": core.build_config(
            {**BASE, "method": "threshold"}
        )
    }
    ((path, cfg),) = core.template_files(single, "my run", "/t").items()
    assert path == "/t/my-run.yaml"
    assert "input" not in cfg and "work_dir" not in cfg
    kept = core.template_files(single, "x", "/t", with_image=True)
    assert kept["/t/x.yaml"]["input"] == BASE["input"]

    files = _roundtrip_files("/w/config/launcher_multi_1")
    out = core.template_files(files, "lab", "/t")
    multi = out["/t/lab/multi.yaml"]
    assert multi["segmentations"] == [
        "seg_nuclei.yaml",
        "seg_cells.yaml",
        "seg_cilia.yaml",
    ]
    assert (
        multi["relations"]
        == files["/w/config/launcher_multi_1/multi.yaml"]["relations"]
    )
    assert "input" not in out["/t/lab/seg_cells.yaml"]
    assert core.template_choices(
        [
            ("lab", True),
            ("lab.yaml", False),  # saved by an older launcher
            ("my-run.yaml", False),
            ("notes.txt", False),
        ],
        "/t",
    ) == {"lab": "/t/lab/multi.yaml", "my-run": "/t/my-run.yaml"}


def test_save_a_template_and_start_the_next_run_from_it():
    """Settings saved without the image; loaded, the form keeps its own."""
    pytest.importorskip("paramiko")
    ssh = _FakeSSH()
    at = _app(ssh, input="/data/first.czi", work_dir="/scratch/first")
    at.run()
    at.selectbox(key="cpm").set_value("nuclei")
    at.text_input(key="ov").set_value("[4, 20, 20]").run()
    at.text_input(key="template_name").set_value("nuclei 3D").run()
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception
    saved = f"{WF}/config/templates/nuclei-3D/seg_labels.yaml"
    import yaml

    template = yaml.safe_load(ssh.files[saved])
    assert template["cellpose"]["model"] == "nuclei" and "input" not in template

    # The next image: another form, its own image, the template's settings.
    at = _app(ssh, input="/data/second.czi", work_dir="/scratch/second")
    at.run()
    next(s for s in at.selectbox if s.label == "a template").set_value(
        "nuclei-3D"
    ).run()
    at.button(key="load_template").click().run()
    assert not at.exception
    cfg = _one_cfg(at)
    assert cfg["input"] == "/data/second.czi"
    assert cfg["work_dir"] == "/scratch/second"
    assert cfg["cellpose"]["model"] == "nuclei" and cfg["overlap"] == [
        4,
        20,
        20,
    ]


INPUTS = (
    "TextInput",
    "NumberInput",
    "Selectbox",
    "Checkbox",
    "TextArea",
    "Radio",
    "Multiselect",
    "ButtonGroup",
)


@pytest.mark.parametrize(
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
)
def test_every_setting_explains_itself(method):
    """Each field has its question mark: what it does, and an example."""
    pytest.importorskip("paramiko")
    profile = (ROOT / "workflow/profile/slurm/config.yaml").read_bytes()
    ssh = _FakeSSH(
        {"#partitions": CLUSTER},
        files={f"{WF}/profile/slurm/config.yaml": profile},
    )
    at = _app(
        ssh,
        input="/data/planes/*.tif",
        sequence_pattern="_Z(?P<Z>\\d+)",
        work_dir="/scratch/run",
    )
    at.run()
    at.button_group[0].set_value(core.RUN_KINDS[1]).run()
    next(b for b in at.button_group if b.proto.label == "method").set_value(
        method
    ).run()
    # The fields shown only once others are set, and what a method needs
    # before the launch settings show: nuclei for the watershed, a module.
    for key, value in (
        ("s0_psf", "/psf.tif"),
        ("s0_nuc", "1" if method == "watershed" else ""),
        ("s0_cm", "my_seg"),
    ):
        try:
            at.text_input(key=key).set_value(value).run()
        except KeyError:
            pass  # not this method's field
    at.number_input(key="s0_dil").set_value(1).run()
    next(r for r in at.radio if r.label == "run mode").set_value(
        core.SLURM_JOB
    ).run()
    assert not at.exception
    silent = sorted(
        {
            e.proto.label
            for e in list(at.main) + list(at.sidebar)
            if type(e).__name__ in INPUTS and not e.proto.help
        }
    )
    assert silent == []


def test_help_keys_point_at_texts():
    """Every short key of a segmentation's fields names an explanation."""
    import ast

    from help_text import HELP

    tree = ast.parse((ROOT / "workflow/launcher/app.py").read_text())
    short = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "SHORT_KEYS"
    )
    targets = [ast.literal_eval(v) for v in short.values]
    assert [t for t in targets if t not in HELP] == []
    assert all(len(text) > 20 for text in HELP.values())


def test_an_older_workflow_on_the_cluster_is_said_and_updated():
    """The launcher pulled on a computer, the cluster's clone not: its new
    scripts are missing there. Said in the sidebar, with Update it."""
    pytest.importorskip("paramiko")
    scripts = f"{WF}/scripts"
    old = [n for n in _FakeSFTP.tree[scripts] if n != "channels.py"]

    class Old(_FakeSSH):
        updated = False

        def open_sftp(self):
            ssh = self

            class Live(_FakeSFTP):
                # What the clone holds now: one SFTP channel is reused.
                @property
                def tree(self):
                    return {
                        **_FakeSFTP.tree,
                        scripts: _FakeSFTP.tree[scripts]
                        if ssh.updated
                        else old,
                    }

            return Live(self.files)

        def exec_command(self, command, timeout=None):
            if "git pull" in command:
                self.updated = True
            return super().exec_command(command, timeout)

    ssh = Old({"git pull": "Fast-forward\n 5 files changed\n"})
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert any(
        "older than this launcher" in w.value for w in at.sidebar.warning
    )
    at.button(key="update_workflow").click().run()
    assert any("git pull --ff-only" in c for c in ssh.commands)
    assert any(
        "updated: 5 files changed" in m.value for m in at.sidebar.success
    )
    assert not any(
        "older than this launcher" in w.value for w in at.sidebar.warning
    )


def test_a_missing_script_says_what_to_do():
    error = (
        "python: can't open file '/scicore/home/lab/me/patchworks/workflow/"
        "scripts/channels.py': [Errno 2] No such file or directory"
    )
    said = core.explain_remote_error(error)
    assert "no scripts/channels.py" in said and "git pull" in said
    assert core.explain_remote_error("x\nValueError: y") == "ValueError: y"


def test_a_connection_dropped_during_a_refresh():
    """The connection drops during the Jobs tab's refresh (its fetches run
    in worker threads): the page goes back to the log-in prompt, saying
    the jobs keep running, instead of a traceback."""
    pytest.importorskip("paramiko")
    ssh = _FakeSSH(
        {"squeue": "RUNNING\n"},
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    ssh.drop_on = ("status_command", "%i %T")
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["connection_lost"]
    assert any(
        "connection to the cluster was lost" in w.value for w in at.warning
    )


def test_settings_remember_how_to_connect_but_never_a_password(tmp_path):
    path = tmp_path / "s.yaml"
    core.save_settings(
        {"host": "h", "username": "u", "password": "secret", "auth": "key"},
        path,
    )
    core.save_settings({"wf_dir": "/w"}, path)
    assert core.load_settings(path) == {
        "host": "h",
        "username": "u",
        "auth": "key",
        "wf_dir": "/w",
    }
    assert "secret" not in path.read_text()
    assert core.load_settings(tmp_path / "missing.yaml") == {}


def test_ssh_key_login_connects_by_itself(monkeypatch):
    """Remembered: the scicore preset, a user, the SSH key. The launcher
    connects at start with the keys ssh uses, no password, and the
    workflow folder of last time is filled in."""
    pytest.importorskip("paramiko")
    testing = pytest.importorskip("streamlit.testing.v1")
    import paramiko

    calls = []
    files = {f"{WF}/Snakefile": b""}

    class FakeClient(_FakeSSH):
        def __init__(self):
            super().__init__(files=files)

        def load_system_host_keys(self):
            pass

        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, host, **kw):
            calls.append((host, kw))

        def get_transport(self):
            from types import SimpleNamespace

            return SimpleNamespace(
                is_active=lambda: True, set_keepalive=lambda s: None
            )

    monkeypatch.setattr(paramiko, "SSHClient", FakeClient)
    preset = "scicore"
    core.save_settings(
        {"preset": preset, "username": "guerard", "auth": "key", "wf_dir": WF}
    )
    at = testing.AppTest.from_file(
        str(ROOT / "workflow/launcher/app.py"), default_timeout=30
    )
    at.run()
    assert not at.exception, at.exception
    ((host, kw),) = calls
    assert kw["username"] == "guerard" and kw["look_for_keys"]
    assert kw["allow_agent"] and kw.get("password") is None
    assert at.session_state["ssh_target"].startswith("guerard@")
    assert at.session_state["wf_dir"] == WF
    # Disconnect: not straight back in.
    next(b for b in at.button if b.label == "Disconnect").click().run()
    assert len(calls) == 1


def test_cancel_all_of_a_runs_jobs_after_a_force_stop():
    """The controller is gone (force-stopped); a step it submitted still
    runs. "Cancel all its jobs" cancels it -- found by its id in the run's
    log -- and nothing else of the user's."""
    pytest.importorskip("paramiko")
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [],
        "failures": [],
        "converted": False,
        "occupancy": False,
    }
    ssh = _FakeSSH(
        {
            # 203: this run's convert step; 999: some other job of the user.
            "%i|%j": "203|pw-convert_95|RUNNING|None|12:00|6:00:00|"
            "scicore\n999|pw-other_1|RUNNING|None|1:00|1:00:00|scicore\n",
            "squeue": "\n",  # the controller: no longer in the queue
            "scripts/status.py": json.dumps(status),
            "grep -E": CONTROLLER_LOG,
            "scancel": "",
        },
        files={
            f"{WF}/{core.REGISTRY}": core.registry_line(
                _job(kind="convert", slurm_job="42")
            ).encode()
        },
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Cancel them").click().run()
    assert not at.exception
    (cancel,) = [c for c in ssh.commands if "scancel" in c]
    assert (
        "scancel 203" in cancel and "999" not in cancel and " 42" not in cancel
    )
    assert core.cancel_command(["1", "x; rm -rf /"]) == "scancel 1"


def test_steps_of_interleaved_snakemakes_keep_their_jobs():
    """run_multi's Snakemake processes share the log and all number their
    jobs from 0: each submission goes to the step waiting for it."""
    log = (
        "rule segment:\n    log: /w/a/logs/segment/0.log\n    jobid: 5\n"
        "rule segment:\n    log: /w/b/logs/segment/0.log\n    jobid: 5\n"
        "Job 5 has been submitted with SLURM jobid 11 (log: /s/11.log).\n"
        "Job 5 has been submitted with SLURM jobid 12 (log: /s/12.log).\n"
    )
    a, b = core.parse_steps(log)
    assert {a["slurm_job"], b["slurm_job"]} == {"11", "12"}


def test_clear_forgets_ended_jobs_and_keeps_running_ones():
    pytest.importorskip("paramiko")
    running = _job(name="cells_20261013-120000", slurm_job="42")
    ended = _job(name="nuclei_20261012-090000", slurm_job="7")
    text = core.registry_line(ended) + core.registry_line(running)
    assert core.ended_jobs([running, ended], "42\n") == {ended["name"]}
    assert core.registry_without(text, {ended["name"]}) == core.registry_line(
        running
    )
    ssh = _FakeSSH(
        {"squeue --me -h -o %i 2": "42\n", "squeue": "RUNNING\n"},
        files={f"{WF}/{core.REGISTRY}": text.encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    next(
        b for b in at.button if b.label == "Forget all ended jobs"
    ).click().run()
    assert not at.exception
    left = core.parse_registry(ssh.files[f"{WF}/{core.REGISTRY}"].decode())
    assert [j["name"] for j in left] == [running["name"]]


def test_failures_can_be_dismissed_and_shown_again():
    pytest.importorskip("paramiko")
    failure = {
        "step": "segment job 0",
        "log": "/scratch/run/cilia/logs/segment/0.log",
        "error": "ctypes.ArgumentError: argument 3",
        "hint": None,
    }
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [
            {
                "label_name": "cilia",
                "stage": "segmenting",
                "batches": 2,
                "batches_done": 0,
                "objects": None,
                "seams": None,
                "failures": [failure],
            }
        ],
        "failures": [],
    }
    ssh = _FakeSSH(
        {"squeue": "DONE\n", "scripts/status.py": json.dumps(status)},
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert any(e.label.startswith("Failed: 1 step") for e in at.expander)
    next(
        b for b in at.button if b.label == "Dismiss these failures"
    ).click().run()
    assert not at.exception
    assert not any(e.label.startswith("Failed") for e in at.expander)
    show = next(b for b in at.button if b.label.startswith("Show 1 dismissed"))
    show.click().run()
    assert any(e.label.startswith("Failed: 1 step") for e in at.expander)


def test_a_run_that_stopped_at_once_says_why():
    """The controller ended before any step (a killed run's lock): the
    page says so and what to do, instead of an empty DONE."""
    pytest.importorskip("paramiko")
    log = (
        "Building DAG of jobs...\n"
        "LockException:\nError: Directory cannot be locked. Please make sure "
        "that no other Snakemake process is trying to create the same files\n"
    )
    assert "Unlock" in core.controller_problem(log)[1]
    assert core.controller_problem("all fine\n") is None
    ssh = _FakeSSH(
        {"%i %T": "DONE\n", "tail -n": log},
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    (stopped,) = [e.value for e in at.error if "stopped before" in e.value]
    assert "cannot be locked" in stopped and "press Unlock" in stopped


def test_slurm_not_answering_is_not_done():
    pytest.importorskip("paramiko")
    ssh = _FakeSSH(
        {"%i %T": "UNKNOWN slurm_load_jobs error: Socket timed out\n"},
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    assert any("SLURM did not answer" in w.value for w in at.warning)
    assert "Unlock" not in [b.label for b in at.button]  # maybe still running
    status = core.run_status_command("/w/m.yaml", since=1700000000)
    assert status.startswith("PATCHWORKS_STATUS_SINCE=1700000000 python")
    assert core.started_epoch({"started": "nonsense"}) is None


def test_cancelling_a_running_job_keeps_the_connection():
    pytest.importorskip("paramiko")
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [],
        "failures": [],
        "converted": False,
        "occupancy": False,
    }
    ssh = _FakeSSH(
        {
            "%i|%j": "203|pw-convert_95|RUNNING|None|12:00|6:00:00|scicore\n"
            "42|pw-convert|RUNNING|None|12:00|6:00:00|scicore\n",
            "%i %T": "RUNNING\n",
            "scripts/status.py": json.dumps(status),
            "grep -E": CONTROLLER_LOG,
            "scancel": "",
        },
        files={
            f"{WF}/{core.REGISTRY}": core.registry_line(
                _job(kind="convert", slurm_job="42")
            ).encode()
        },
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    next(b for b in at.button if b.label == "Cancel them").click().run()
    assert any("scancel 203 42" in c for c in ssh.commands)
    # The next refresh: the run has ended.
    ssh.answers["%i %T"] = "DONE\n"
    ssh.answers["%i|%j"] = ""
    at.run()
    assert not at.exception
    assert "ssh_client" in at.session_state
    assert (
        not at.session_state["connection_lost"]
        if ("connection_lost" in at.session_state)
        else True
    )


def test_a_try_waiting_for_a_gpu_says_so():
    """A try's log stays empty until it runs: the Jobs tab says it waits
    for a GPU, and why."""
    pytest.importorskip("paramiko")
    job = _job(name="timing_20261021-111644", kind="check", slurm_job="77")
    ssh = _FakeSSH(
        {
            "%i|%j": "77|pw-timing|PENDING|Priority|0:00|30:00|rtx4090\n",
            "%i %T": "PENDING\n",
        },
        files={f"{WF}/{core.REGISTRY}": core.registry_line(job).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    (waiting,) = [i.value for i in at.info if "Waiting for a GPU" in i.value]
    assert "waiting its turn" in waiting


def test_a_failed_step_is_matched_to_its_own_segmentation():
    """run_multi's Snakemakes share one log and the same job ids: an error
    in one's merge must not mark the other's merge failed."""
    merge = (
        "rule merge:\n"
        "    log: /w/{label}/logs/merge.log\n"
        "    jobid: 5\n"
        "    resources: mem_mb=64000\n"
        "Job 5 has been submitted with SLURM jobid {slurm} "
        "(log: /s/{slurm}.log).\n"
    )
    log = merge.format(label="cilia", slurm=301) + merge.format(
        label="cyto", slurm=302
    )
    error = (
        "Error in rule merge:\n"
        "    message: SLURM-job '301' failed, SLURM status is: 'OUT_OF_MEMORY'\n"
        "    jobid: 5\n"
        "    log: /w/cilia/logs/merge.log (check log file(s) for error details)\n"
    )
    for text in (
        log + error,
        # Without the SLURM job, the step's log tells them apart.
        log + error.replace("SLURM-job '301' failed", "None"),
        # The filter the launcher greps the log with keeps those lines.
        "\n".join(
            line
            for line in (log + error).splitlines()
            if re.search(core.STEPS_FILTER, line)
        ),
    ):
        steps = {s["log"]: s for s in core.parse_steps(text)}
        assert steps["/w/cilia/logs/merge.log"]["state"] == "failed"
        assert steps["/w/cyto/logs/merge.log"]["state"] == "submitted"


def test_a_reload_keeps_the_connection(monkeypatch):
    """F5 starts a new Streamlit session: it finds its connection again by
    the token in the page's address, instead of asking for the password."""
    paramiko = pytest.importorskip("paramiko")
    testing = pytest.importorskip("streamlit.testing.v1")

    class Fake(_FakeSSH):
        def load_system_host_keys(self):
            pass

        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, *a, **k):
            pass

        def get_transport(self):
            from types import SimpleNamespace

            return SimpleNamespace(
                is_active=lambda: self.active, set_keepalive=lambda s: None
            )

    ssh = Fake()
    monkeypatch.setattr(paramiko, "SSHClient", lambda: ssh)
    monkeypatch.setattr(core, "save_settings", lambda s: None)

    def page():
        return testing.AppTest.from_file(
            str(ROOT / "workflow/launcher/app.py"), default_timeout=30
        )

    at = page()
    at.run()
    at.sidebar.text_input[0].set_value("login.example.org")
    next(t for t in at.text_input if t.label == "username").set_value("u")
    next(t for t in at.text_input if t.label == "password").set_value("pw")
    next(b for b in at.button if b.label == "Connect").click().run()
    assert at.session_state["ssh_client"] is ssh
    token = at.query_params["pw"]
    token = token[0] if isinstance(token, list) else token

    reload = page()
    reload.query_params["pw"] = token
    reload.run()
    assert not reload.exception
    assert reload.session_state["ssh_client"] is ssh
    assert "Connect" not in [b.label for b in reload.button]

    # Another address (no token, or a wrong one): log in again.
    other = page()
    other.query_params["pw"] = "guess"
    other.run()
    assert "ssh_client" not in other.session_state


def test_a_partition_takes_only_its_own_qos():
    """sbatch: "Job's QOS not permitted to use this partition (a100 allows
    a100-30min,...,projects not rtx4090-1day)". The partitions' AllowQos
    are read, a mismatch is flagged before launching, and a QOS the new
    partition takes is picked for the job's runtime."""
    info = core.parse_cluster_info(
        "#partitions\n"
        "rtx4090|up|7-00:00:00|gpu:rtx4090:8|0/0/0/160\n"
        "a100|up|7-00:00:00|gpu:a100:4|0/64/0/64\n"
        "#assoc\n"
        "biehlmai||a100-6hours,a100-1day,a100-1week,rtx4090-1day,1day|1day\n"
        "#qos\n"
        "a100-6hours|06:00:00\n"
        "a100-1day|1-00:00:00\n"
        "a100-1week|7-00:00:00\n"
        "rtx4090-1day|1-00:00:00\n"
        "1day|1-00:00:00\n"
        "#partqos\n"
        "PartitionName=a100 AllowGroups=ALL "
        "AllowQos=a100-30min,a100-6hours,a100-1day,a100-1week,projects "
        "Default=NO\n"
        "PartitionName=scicore AllowQos=ALL Default=YES\n"
    )
    assert core.usable_qos(info, "a100") == [
        "a100-1day",
        "a100-1week",
        "a100-6hours",
    ]
    assert core.qos_refused(info, "a100", "rtx4090-1day")
    assert not core.qos_refused(info, "scicore", "rtx4090-1day")  # ALL
    assert not core.qos_refused(info, "rtx4090", "rtx4090-1day")  # unknown
    assert core.fitting_qos(info, "a100", 1400) == "a100-1day"
    problems = core.resource_problems(
        {
            "segment": {
                "slurm_partition": "a100",
                "qos": "rtx4090-1day",
                "runtime": 1400,
            }
        },
        info,
    )
    assert any("does not accept QOS 'rtx4090-1day'" in p for p in problems)


def test_relations_and_the_bundle_are_steps():
    """run_multi starts the relations and the bundle itself, not Snakemake:
    they are in the Steps table too, with their logs."""
    log = (
        "[run_multi] $ srun --partition scicore --job-name "
        "pw-relate-to-cyto_labels_cpsam python /w/scripts/relate.py "
        "--work-dir /r --relations [] --log /r/logs/relate/to_cyto.log\n"
        "[run_multi] $ srun --partition scicore --job-name "
        "pw-relate-cilia_labels-to-nuclei_labels_cpsam python "
        "/w/scripts/relate.py --log /r/logs/relate/cilia_to_nuclei.log\n"
        "[run_multi] relate nuclei_labels_cpsam, cilia_labels -> "
        "cyto_labels_cpsam: ok\n"
        "[run_multi] relate cilia_labels -> nuclei_labels_cpsam: failed\n"
        "[run_multi] $ srun --job-name pw-bundle-zip python "
        "/w/scripts/export_iso.py --store /r/image.zarr\n"
    )
    import re

    kept = "\n".join(
        line for line in log.splitlines() if re.search(core.STEPS_FILTER, line)
    )
    steps = {(s["rule"], s["wildcards"]): s for s in core.parse_steps(kept)}
    to_cyto = steps[("relate", "to-cyto_labels_cpsam")]
    assert to_cyto["state"] == "done"
    assert to_cyto["log"] == "/r/logs/relate/to_cyto.log"
    assert (
        steps[("relate", "cilia_labels-to-nuclei_labels_cpsam")]["state"]
        == "failed"
    )
    assert steps[("bundle", "")]["state"] == "running"
    done = core.parse_steps(kept + "\n[run_multi] bundle: ok")
    assert [s["state"] for s in done if s["rule"] == "bundle"] == ["done"]


def test_a_finished_step_of_one_segmentation_is_not_lost_to_another():
    """run_multi's Snakemakes share one log and number their jobs alike:
    "Finished job 5" marked the latest step 5 done again, and the other
    segmentation's step 5 stayed "submitted" for ever."""
    block = (
        "rule segment:\n    log: /r/{label}/logs/segment/{b}.log\n"
        "    jobid: 5\n    wildcards: batch={b}\n"
    )
    log = (
        block.format(label="cyto", b=1)
        + block.format(label="cilia", b=2)
        + "Finished jobid: 5 (Rule: segment)\n"
        + "Finished jobid: 5 (Rule: segment)\n"
    )
    assert [s["state"] for s in core.parse_steps(log)] == ["done", "done"]


def test_a_relation_shows_its_own_progress():
    """A relate job logs one progress line per relation; the Progress bar
    of each relation reads its own."""
    log = (
        "11:46:32 INFO patchworks._progress: nuclei -> cells: "
        "4,839/25,245 (19%) after 17m, ~72m left\n"
        "11:46:32 INFO patchworks._progress: cilia -> cells: "
        "900/1,000 (90%) after 17m, ~2m left\n"
    )
    nuclei = core.last_progress(log, "nuclei -> cells")
    assert nuclei["done"] == 4839 and nuclei["left"] == "72m"
    assert core.last_progress(log, "cilia -> cells")["fraction"] == 0.9
    assert core.last_progress(log, "cells -> tissue") is None


def test_neuroglancer_from_the_results(monkeypatch):
    """View in Neuroglancer starts `pixi run serve` as a SLURM job, waits for
    the line it prints, tunnels its port over the launcher's own SSH
    connection and links Neuroglancer to the local end; Stop ends both."""
    pytest.importorskip("paramiko")
    status = {
        "work_dir": "/scratch/run",
        "segmentations": [
            {
                "label_name": "cells",
                "stage": "done",
                "batches": 1,
                "batches_done": 1,
                "objects": 12,
                "seams": None,
            }
        ],
        "relations": [],
        "bundle": None,
    }
    ssh = _FakeSSH(
        {
            "scripts/status.py": json.dumps(status),
            "pw-serve": "JOB:4242\n",
            "SERVING": "SERVING\n",
            "squeue": "DONE\n",
            "tail -n": "the log\n",
        },
        files={f"{WF}/{core.REGISTRY}": core.registry_line(_job()).encode()},
    )
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    assert not at.exception
    next(
        b for b in at.button if b.label == "View in Neuroglancer"
    ).click().run()
    sent = next(c for c in ssh.commands if "pw-serve" in c)
    assert "--wrap" in sent and "pixi run serve /scratch/run/image.zarr" in sent
    ng = at.session_state["neuroglancer"]
    # The tunnel's local port, picked first: the server's link names it.
    assert f"--link-port {ng['local_port']}" in sent
    assert "--time=06:00:00" in sent and "--mem=8G" in sent
    assert ng["job"] == "4242"
    assert any("Starting the server" in i.value for i in at.info)
    # The server is up: its line in the job's log.
    local = ng["local_port"]
    viewer = f"http://localhost:{local}/v/abc/"
    ssh.files[ng["log"]] = (
        "PATCHWORKS_SERVE "
        + json.dumps(
            {
                "host": "sca30",
                "port": 39001,
                "link_port": local,
                "base": "",
                "state": {"layers": []},
                "viewer": viewer,
            }
        )
        + "\n"
    ).encode()
    at.run()
    assert not at.exception
    (link,) = [b for b in at.get("link_button")]
    # The server's own viewer, at the tunnel's port, which was free.
    assert link.proto.url == viewer
    assert not any("was taken" in w.value for w in at.warning), [
        w.value for w in at.warning
    ]
    # Its time is up: said, with why, instead of a link to nothing.
    ssh.answers["SERVING"] = "STOPPED\n"
    ssh.files[ng["log"]] += (
        b"error: *** JOB 4242 CANCELLED DUE TO TIME LIMIT ***\n"
    )
    at.run()
    assert not at.exception
    assert not list(at.get("link_button"))
    assert any("stopped" in w.value and "time" in w.value for w in at.warning)
    ssh.answers["SERVING"] = "SERVING\n"
    next(b for b in at.button if b.label == "Stop").click().run()
    assert any("scancel 4242" in c for c in ssh.commands)
    assert "neuroglancer" not in at.session_state


def test_the_link_to_the_servers_own_neuroglancer():
    """A serve running Neuroglancer itself: the link is its viewer, moved to
    the tunnel's local port; without one, the public viewer with the
    state in the link."""
    state = {"layers": [{"source": "zarr3://http://localhost:39001/t/i.zarr"}]}
    link = core.neuroglancer_link(
        state, 39001, 50000, "http://localhost:39001/v/abc/"
    )
    assert link == "http://localhost:50000/v/abc/"
    public = core.neuroglancer_link(state, 39001, 50000)
    assert public.startswith(core.NEUROGLANCER + "#!")
    assert "localhost%3A50000" in public or "localhost:50000" in public


def test_the_tunnel_forwards_to_the_server(tmp_path):
    """The launcher's port forward: a browser's request to the local port
    reaches the server through the SSH connection's channel."""
    pytest.importorskip("paramiko")
    import socket
    import threading
    import types
    import urllib.request
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    (tmp_path / "hello.txt").write_text("through the tunnel")
    from functools import partial

    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        partial(SimpleHTTPRequestHandler, directory=str(tmp_path)),
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    opened = []

    def open_channel(kind, dest, origin):
        # What sshd does for direct-tcpip: connect to dest on its side.
        opened.append((kind, dest))
        return socket.create_connection(dest)

    client = types.SimpleNamespace(
        get_transport=lambda: types.SimpleNamespace(open_channel=open_channel)
    )
    # The function alone: the app runs a page when imported.
    source = (ROOT / "workflow/launcher/app.py").read_text()
    start = source.index("def _open_tunnel(")
    end = source.index("\ndef _stop_neuroglancer(")
    namespace: dict = {}
    exec(source[start:end], namespace)
    tunnel = namespace["_open_tunnel"](client, "127.0.0.1", port)
    local = tunnel.server_address[1]
    body = urllib.request.urlopen(f"http://127.0.0.1:{local}/hello.txt").read()
    assert body == b"through the tunnel"
    assert opened == [("direct-tcpip", ("127.0.0.1", port))]
    # Many at once, as Neuroglancer asks, and a browser hanging up early:
    # every answer arrives, and nothing is left broken.
    from concurrent.futures import ThreadPoolExecutor

    def fetch(_):
        return urllib.request.urlopen(
            f"http://127.0.0.1:{local}/hello.txt"
        ).read()

    with ThreadPoolExecutor(16) as pool:
        assert set(pool.map(fetch, range(64))) == {b"through the tunnel"}
    rude = socket.create_connection(("127.0.0.1", local))
    rude.sendall(b"GET /hello.txt HTTP/1.1\r\nHost: x\r\n\r\n")
    rude.close()
    assert fetch(0) == b"through the tunnel"
    tunnel.shutdown()
    httpd.shutdown()


def test_the_tunnel_has_a_connection_of_its_own(tmp_path):
    """With the launcher's log-in to open another, the tunnel uses a
    connection of its own (viewing cannot slow or break the launcher's),
    opens it again once it dropped, and closes it with the tunnel."""
    pytest.importorskip("paramiko")
    import socket
    import threading
    import types
    import urllib.request
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    (tmp_path / "hello.txt").write_text("through its own connection")
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        partial(SimpleHTTPRequestHandler, directory=str(tmp_path)),
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    opened, closed = [], []

    def make_client(name):
        state = {"active": True}
        transport = types.SimpleNamespace(
            open_channel=lambda kind, dest, origin: (
                opened.append(name) or socket.create_connection(dest)
            ),
            is_active=lambda: state["active"],
            set_keepalive=lambda s: None,
        )
        return types.SimpleNamespace(
            get_transport=lambda: transport,
            close=lambda: closed.append(name),
            state=state,
        )

    launchers = make_client("launcher's")
    reopened = []

    def reopen():
        reopened.append(make_client(f"own {len(reopened)}"))
        return reopened[-1]

    source = (ROOT / "workflow/launcher/app.py").read_text()
    start = source.index("def _open_tunnel(")
    end = source.index("\ndef _stop_neuroglancer(")
    namespace: dict = {"_log": types.SimpleNamespace(warning=print)}
    exec(source[start:end], namespace)
    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    want = free.getsockname()[1]
    free.close()
    tunnel = namespace["_open_tunnel"](
        launchers, "127.0.0.1", port, local_port=want, reopen=reopen
    )
    assert tunnel.server_address[1] == want  # the port the link names
    url = f"http://127.0.0.1:{want}/hello.txt"
    assert urllib.request.urlopen(url).read() == b"through its own connection"
    assert urllib.request.urlopen(url).read() == b"through its own connection"
    assert opened == ["own 0", "own 0"] and len(reopened) == 1
    reopened[0].state["active"] = False  # it dropped
    assert urllib.request.urlopen(url).read() == b"through its own connection"
    assert opened[-1] == "own 1"
    tunnel.close()
    assert closed == ["own 0", "own 1"]
    httpd.shutdown()


def test_simple_mode_rules():
    """What Simple hides: Advanced-only groups at their defaults."""
    assert core.FORM_MODES[0] == "Simple"  # the default
    state = {"compression": "zstd", "tile_shape": "[8, 512, 512]"}
    assert core.advanced_changes(state, "conversion") == []
    assert core.advanced_changes(state, "tiling") == ["tile_shape"]
    # A field not drawn yet holds its default.
    assert core.advanced_changes({}, "merge") == []
    # A segmentation's, by its prefix only.
    state = {"ov": "auto", "s1_ov": "[2, 20, 20]"}
    assert core.advanced_changes(state, "overlap") == []
    assert core.advanced_changes(state, "overlap", "s1_") == ["ov"]
    hidden, kept = core.simple_view(
        state, [("overlap", ""), ("overlap", "s1_"), ("tiling", "")]
    )
    assert hidden == [("overlap", ""), ("tiling", "")]
    assert kept == [("overlap", "s1_", ["ov"])]
    style = core.simple_style(hidden)
    assert ".st-key-advanced_overlap," in style
    assert ".st-key-advanced_tiling{display:none" in style
    assert "s1_" not in style
    assert core.simple_style([]) == ""
    assert core.advanced_box_key("overlap", "s1_") == "advanced_s1_overlap"


def _advanced_boxes(at) -> list[str]:
    """The keys of the Advanced-only containers the app drew."""
    keys = []

    def walk(node):
        for child in getattr(node, "children", {}).values():
            key = getattr(getattr(child, "proto", None), "id", "")
            if "-advanced_" in key:
                keys.append(key.rsplit("-", 1)[1])
            walk(child)

    walk(at.main)
    return keys


def _simple_hidden(at) -> set[str]:
    """The keys of the containers Simple's style hides."""
    style = "".join(h.proto.body for h in at.get("html"))
    return set(re.findall(r"\.st-key-(advanced_\w+)", style))


def _notice(at) -> str:
    return next(
        (c.value for c in at.caption if "Simple hides them" in c.value), ""
    )


def _cfg_files(at) -> str:
    """The configs the form writes, without the run's time stamp."""
    text = json.dumps(at.session_state["files"], sort_keys=True)
    return re.sub(r"\d{8}-\d{6}", "<stamp>", text)


@pytest.mark.parametrize(
    "method",
    ["cellpose", "stardist", "plantseg", "watershed", "dog", "custom"],
)
def test_simple_mode_hides_the_advanced_groups_at_their_defaults(method):
    """A fresh form's values are the defaults `ADVANCED_ONLY` says, so
    Simple hides every group it drew, with no notice."""
    pytest.importorskip("paramiko")
    at = _app(_FakeSSH(), input="/x.czi", work_dir="/scratch/run")
    at.run()
    at.button_group[0].set_value(core.RUN_KINDS[1]).run()
    next(b for b in at.button_group if b.proto.label == "method").set_value(
        method
    ).run()
    if method == "dog":  # the optics show with a PSF
        at.text_input(key="s0_psf").set_value("/psf.tif").run()
    assert not at.exception
    assert at.radio(key="form_mode").value == "Simple"
    boxes = _advanced_boxes(at)
    expected = {
        "cellpose": "cellpose_more",
        "stardist": "stardist_more",
        "plantseg": "seeded_more",
        "watershed": "seeded_more",
        "dog": "dog_gpu",
        "custom": "stitching",
    }[method]
    assert f"advanced_s0_{expected}" in boxes
    assert {"advanced_conversion", "advanced_s1_overlap"} <= set(boxes)
    for group, (_, defaults) in core.ADVANCED_ONLY.items():
        for prefix in ("", "s0_", "s1_"):
            assert core.advanced_changes(at.session_state, group, prefix) == []
    assert _simple_hidden(at) == set(boxes)
    assert _notice(at) == ""
    # Advanced: the same containers, none hidden.
    at.radio(key="form_mode").set_value("Advanced").run()
    assert _advanced_boxes(at) == boxes
    assert _simple_hidden(at) == set()
    # One segmentation's change: that one's group, named by its label.
    at.text_input(key="s1_ov").set_value("[2, 20, 20]").run()
    at.radio(key="form_mode").set_value("Simple").run()
    assert "cyto_labels: overlap (`overlap`)" in _notice(at)
    assert _simple_hidden(at) == set(boxes) - {"advanced_s1_overlap"}


def test_simple_and_advanced_write_the_same_config_and_lose_nothing():
    pytest.importorskip("paramiko")
    at = _app(_FakeSSH(), input="/x.czi", work_dir="/scratch/run")
    at.run()
    at.text_input(key="lbl").set_value("cells").run()
    simple = _cfg_files(at)
    assert simple != "{}"
    at.radio(key="form_mode").set_value("Advanced").run()
    assert _cfg_files(at) == simple
    # Changed in Advanced...
    at.selectbox(key="compression").set_value("zstd:3")
    at.text_input(key="tile_shape").set_value("[8, 512, 512]")
    at.text_input(key="ov").set_value("[2, 20, 20]")
    at.text_input(key="notify_email").set_value("me@example.org")
    at.checkbox(key="cpg").uncheck().run()
    assert not at.exception
    advanced = _cfg_files(at)
    cfg = _one_cfg(at)
    assert cfg["compression"] == "zstd:3" and cfg["cellpose"]["gpu"] is False
    # ...kept in Simple, which shows them, and back in Advanced.
    at.radio(key="form_mode").set_value("Simple").run()
    assert not at.exception
    assert _cfg_files(at) == advanced
    notice = _notice(at)
    for name in ("Conversion (`compression`)", "Tiling (`tile_shape`)"):
        assert name in notice
    assert "`overlap`" in notice and "`cp_gpu`" in notice
    assert "`notify_email`" in notice
    hidden = _simple_hidden(at)
    assert "advanced_merge" in hidden and "advanced_stitching" in hidden
    assert not hidden & {
        "advanced_conversion",
        "advanced_tiling",
        "advanced_overlap",
        "advanced_cellpose_gpu",
        "advanced_notifications",
    }
    at.radio(key="form_mode").set_value("Advanced").run()
    assert _cfg_files(at) == advanced
    assert at.selectbox(key="compression").value == "zstd:3"
    # Back to the defaults: Simple hides them again.
    at.selectbox(key="compression").set_value("zstd").run()
    at.radio(key="form_mode").set_value("Simple").run()
    assert "advanced_conversion" in _simple_hidden(at)
    assert "Conversion" not in _notice(at)


def test_the_mode_survives_a_dropped_connection():
    pytest.importorskip("paramiko")
    ssh = _FakeSSH()
    at = _app(ssh, input="/x.czi", work_dir="/scratch/run")
    at.run()
    at.radio(key="form_mode").set_value("Advanced").run()
    del at.session_state["ssh_client"]
    at.run()  # the login screen: no form, no switch
    assert any("Connect to a cluster" in i.value for i in at.info)
    at.session_state["ssh_client"] = ssh
    at.run()
    assert not at.exception
    assert at.radio(key="form_mode").value == "Advanced"


def test_a_loaded_config_shows_what_simple_would_hide():
    """A config's own settings are never hidden; a default one's are."""
    pytest.importorskip("paramiko")
    import yaml

    plain = core.build_config({**BASE, "method": "cellpose"})
    tuned = core.build_config(
        {
            **BASE,
            "method": "cellpose",
            "overlap": "[2, 20, 20]",
            "compression": "blosc",
            "normalize": "tile",
        }
    )
    files = {
        "/home/u/plain.yaml": yaml.safe_dump(plain).encode(),
        "/home/u/tuned.yaml": yaml.safe_dump(tuned).encode(),
    }
    at = _app(_FakeSSH(files=files))
    at.run()
    at.text_input(key="load_path").set_value("/home/u/plain.yaml").run()
    next(b for b in at.button if b.key == "load_file").click().run()
    assert not at.exception
    assert _one_cfg(at) == plain
    assert _notice(at) == ""
    at.text_input(key="load_path").set_value("/home/u/tuned.yaml").run()
    next(b for b in at.button if b.key == "load_file").click().run()
    assert not at.exception
    assert _one_cfg(at) == tuned  # in Simple, as loaded
    notice = _notice(at)
    assert "Conversion (`compression`)" in notice
    assert "overlap (`overlap`)" in notice and "`normalize`" in notice
    assert not _simple_hidden(at) & {
        "advanced_conversion",
        "advanced_overlap",
        "advanced_cellpose_more",
    }


def test_controller_job_script_rejects_multiline_slurm_directives():
    """Newlines or NULs in SLURM directive values must raise ValueError."""
    import pytest

    for field in ("mem", "time", "partition", "qos", "account", "gres"):
        for bad in ("gpu\n#SBATCH --foo", "val\r", "val\x00"):
            with pytest.raises(ValueError, match="single line"):
                core.controller_job_script("run", **{field: bad})


def test_serve_command_runs_setsid_before_nohup():
    """Login-node serve starts a new session before nohup so it outlives SSH."""
    cmd = core.serve_command(
        "/w", "true", "/w/image.zarr", "/w/serve.log", in_job=False
    )
    assert cmd.startswith("setsid nohup ")


def test_stop_neuroglancer_kills_process_group_and_clears_state():
    """_stop_neuroglancer closes the tunnel, kills the pgid quoted, and clears state."""
    import shlex
    import types

    source = (ROOT / "workflow/launcher/app.py").read_text()
    start = source.index("def _stop_neuroglancer(")
    end = source.index("\ndef _free_local_port(")
    closed = []
    cmds = []
    tunnels = {"l": types.SimpleNamespace(close=lambda: closed.append("l"))}
    fake_st = types.SimpleNamespace(
        session_state={"neuroglancer": {"log": "l"}}
    )
    namespace: dict = {
        "shlex": shlex,
        "_tunnels": lambda: tunnels,
        "get_client": lambda: "client",
        "run": lambda c, cmd, timeout=30: cmds.append(cmd),
        "st": fake_st,
    }
    exec(source[start:end], namespace)

    namespace["_stop_neuroglancer"]({"log": "l", "pid": "123 456"})
    assert closed == ["l"]
    assert cmds == ["kill -- -'123 456'"]
    assert "neuroglancer" not in fake_st.session_state


def test_the_report_step_is_shown():
    """run_multi's report step beside its relations and bundle, with its log;
    one that failed is red, though the run is not."""
    line = (
        "[run_multi] $ srun --partition p --job-name pw-report python "
        "/wf/scripts/finish.py --work-dir /w --image-store /w/image.zarr"
    )
    for outcome, state in (("ok, /w/report.html", "done"), ("see x", "failed")):
        steps = {}
        assert core._run_multi_step(steps, line)
        step = steps[("run_multi", "report", "")]
        assert step["log"] == "/w/logs/finish.log"
        assert step["state"] == "running"
        assert core._run_multi_step(steps, f"[run_multi] report: {outcome}")
        assert step["state"] == state
    assert re.search(core.STEPS_FILTER.replace("\\s", " "), line)


def test_the_images_of_a_batch_as_typed():
    text = "# mine\nday 3 = /d/a b/*.czi\n\n/d/x=1.tif\n"
    images = [
        {"input": "/d/a b/*.czi", "group": "day 3"},
        {"input": "/d/x=1.tif"},
    ]
    assert core.parse_images(text) == images
    batch = core.build_batch("/w/multi.yaml", text, "/out", series=True)
    assert batch["images"][1] == {"input": "/d/x=1.tif", "timepoints": "all"}
    assert core.batch_problems(batch) == []
    wrong = core.batch_problems(core.build_batch("/w/m.yaml", "x.tif", "out"))
    assert len(wrong) == 2 and "full path" in wrong[0]
    assert core.batch_problems(core.build_batch("/w/m.yaml", "", "/out"))
    assert core.batch_command("/w/b.yaml", core.DRY_RUN).endswith("-n")


def test_app_runs_many_images_with_the_same_settings():
    pytest.importorskip("paramiko")
    import yaml

    profile = (ROOT / "workflow/profile/slurm/config.yaml").read_bytes()
    ssh = _FakeSSH(
        {"sbatch": "123\n", "#partitions": CLUSTER},
        files={f"{WF}/profile/slurm/config.yaml": profile},
    )
    at = _app(ssh, input="/home/u/data/scan.czi", work_dir="/scratch/run")
    at.run()
    next(r for r in at.radio if r.label == "run mode").set_value(
        core.SLURM_JOB
    ).run()
    next(
        b for b in at.button_group if b.proto.label == "what to run"
    ).set_value("Many images").run()
    assert not at.exception
    assert at.text_area(key="batch_images").value == "/home/u/data/scan.czi"
    launch = next(b for b in at.button if b.label == "Launch")
    at.text_area(key="batch_images").set_value("scan.czi").run()
    launch = next(b for b in at.button if b.label == "Launch")
    assert launch.disabled
    assert any("full path" in w.value for w in at.warning)
    at.text_area(key="batch_images").set_value(
        "ctrl = /d/c*.czi\ndrug = /d/d*.czi"
    ).run()
    next(b for b in at.button if b.label == "Launch").click().run()
    assert not at.exception
    record = json.loads(ssh.files[f"{WF}/{core.REGISTRY}"].decode())
    assert record["kind"] == "batch" and record["work_dir"] == (
        "/scratch/run_batch"
    )
    batch = yaml.safe_load(ssh.files[record["config"]])
    assert batch["config"] in ssh.files  # the settings went up with it
    assert [i["group"] for i in batch["images"]] == ["ctrl", "drug"]
    assert f"scripts/batch.py {record['config']}" in record["inner"]


def test_jobs_tab_shows_a_line_per_image_and_one_in_detail():
    pytest.importorskip("paramiko")

    def image(name, state, error=""):
        return {
            "name": name,
            "group": "ctrl",
            "work_dir": f"/s/b/{name}",
            "state": state,
            "stage": "segmenting 3/9 tiles",
            "objects": {"cells": 12 if state == "done" else None},
            "error": error,
        }

    status = {
        "output": "/s/b",
        "images": [
            image("a", "done"),
            image("b", "failed", "convert: out of memory"),
            image("c", "running"),
            image("d", "waiting"),
        ],
        "compare": None,
    }
    seg = {
        "label_name": "cells",
        "converted": True,
        "batches": 1,
        "batches_done": 1,
        "tiles": 1,
        "tiles_done": 1,
        "merged": True,
        "objects": 12,
        "seams": None,
        "snakemake": None,
        "stage": "done",
    }
    one = {"work_dir": "/s/b/a", "segmentations": [seg], "failures": []}
    job = _job(kind="batch", config=f"{WF}/config/x/batch.yaml")
    ssh = _FakeSSH(
        {
            "scripts/batch.py": json.dumps(status),
            "scripts/status.py": json.dumps(one),
            "squeue": "RUNNING",
        },
        files={f"{WF}/{core.REGISTRY}": core.registry_line(job).encode()},
    )
    at = _app(ssh)
    at.run()
    assert not at.exception
    table = next(d.value for d in at.dataframe if "state" in d.value.columns)
    assert table["state"].tolist() == ["done", "failed", "running", "waiting"]
    assert table[""].tolist()[:3] == [
        "",
        "convert: out of memory",
        "segmenting 3/9 tiles",
    ]
    assert not any("scripts/status.py" in c for c in ssh.commands)
    pick = next(s for s in at.selectbox if s.label == "look at one image")
    assert pick.options == ["a", "b", "c"]
    pick.set_value("a").run()
    assert not at.exception
    assert any(
        "scripts/status.py /s/b/a/config/multi.yaml" in c for c in ssh.commands
    )
    assert any("napari /s/b/a/image.zarr" in c.value for c in at.code)
