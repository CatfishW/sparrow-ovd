import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from sparrow_ovd.remote import (
    RemoteError,
    _remote_launch_lock,
    launch,
    probe,
    render_launch,
)


def test_render_launch_is_bounded_to_data_and_preserves_git(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    config = tmp_path / "configs" / "smoke.yaml"
    config.parent.mkdir()
    config.write_text("name: smoke\n", encoding="utf-8")
    plan = render_launch(local_root=tmp_path, config="configs/smoke.yaml")
    assert plan.remote_root.startswith("/data/")
    assert plan.session == "sparrow-smoke"
    assert "--exclude=.git/" not in plan.rsync_command
    assert "--exclude=.venv*/" in plan.rsync_command
    assert "--exclude=/.remote/" in plan.rsync_command
    assert "--exclude=/.cache/" in plan.rsync_command
    assert "--exclude=/tmp/" in plan.rsync_command
    assert "--exclude=/runs/" in plan.rsync_command
    assert "--exclude=/datasets/" in plan.rsync_command
    assert "--exclude=/artifacts/" in plan.rsync_command
    assert "--exclude=datasets/" not in plan.rsync_command
    assert "torch==2.9.1+cu128" in plan.setup_command[-1]
    assert "preflight configs/smoke.yaml --strict" in plan.preflight_command[-1]
    assert plan.setup_command[-1].startswith("bash -lc '")
    assert plan.config_sha256
    assert "YOLO_AUTOINSTALL=false" in plan.setup_command[-1]
    assert "--extra dev --extra train" in plan.setup_command[-1]
    assert "--prune torch --prune torchvision" in plan.setup_command[-1]
    assert "--no-deps -r -" in plan.setup_command[-1]
    assert ".venv-isolated-cu128/bin/python" in plan.setup_command[-1]
    assert '"source_commit"' in plan.launch_command[-1]


def test_remote_command_keeps_strict_script_as_one_argument(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\n", encoding="utf-8")
    plan = render_launch(local_root=tmp_path, config="smoke.yaml")
    remote_argv = shlex.split(plan.preflight_command[-1])
    assert remote_argv[:2] == ["bash", "-lc"]
    assert len(remote_argv) == 3
    result = subprocess.run(
        ["bash", "-lc", "set -euo pipefail; false; echo should-not-run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "should-not-run" not in result.stdout


def test_render_binds_staged_checks_to_committed_head(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\n", encoding="utf-8")
    for command in (
        ["git", "init", "-q"],
        ["git", "config", "user.name", "Test"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "add", "pyproject.toml", "smoke.yaml"],
        ["git", "commit", "-qm", "test fixture"],
    ):
        subprocess.run(command, cwd=tmp_path, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    plan = render_launch(local_root=tmp_path, config="smoke.yaml")
    assert plan.source_commit == commit
    assert commit in plan.preflight_command[-1]
    assert commit in plan.launch_command[-1]


def test_render_rejects_path_escape(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    with pytest.raises(RemoteError, match="remote_root"):
        render_launch(local_root=tmp_path, remote_root="/home/user/repo")


def test_render_rejects_unsafe_explicit_session(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\n", encoding="utf-8")
    with pytest.raises(RemoteError, match="session name"):
        render_launch(
            local_root=tmp_path,
            config="smoke.yaml",
            session="x'; printf INJECTED; #",
        )


def test_render_forwards_only_validated_remote_weights(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "stage2.yaml"
    config.write_text("name: stage2\n", encoding="utf-8")
    plan = render_launch(
        local_root=tmp_path,
        config="stage2.yaml",
        weights_path="/data/benwulab/runs/stage1/weights/best.pt",
    )
    for command in (plan.preflight_command[-1], plan.launch_command[-1]):
        assert "SPARROW_OBJECTS365_WEIGHTS=" in command
        assert plan.config_sha256 in command
    assert "weights_path" in plan.launch_command[-1]
    with pytest.raises(RemoteError, match="weights_path"):
        render_launch(
            local_root=tmp_path,
            config="stage2.yaml",
            weights_path="/tmp/untrusted.pt",
        )


def test_render_carries_validated_resume_through_both_gates(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\n", encoding="utf-8")
    checkpoint = "/data/benwulab/runs/smoke/weights/last.pt"
    plan = render_launch(local_root=tmp_path, config="smoke.yaml", resume=checkpoint)
    assert f"--resume {checkpoint}" in plan.preflight_command[-1]
    assert f"--resume {checkpoint}" in plan.launch_command[-1]
    assert '"resume"' in plan.launch_command[-1]
    with pytest.raises(RemoteError, match="resume"):
        render_launch(local_root=tmp_path, config="smoke.yaml", resume="/tmp/last.pt")


@patch("sparrow_ovd.remote._run")
def test_probe_parses_hidden_uv(mock_run) -> None:
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "\n".join(
        [
            "hostname=node",
            "user=user",
            "python=/usr/bin/python3",
            "conda_python=/home/user/anaconda3/bin/python",
            "uv=/home/user/.local/bin/uv",
            "tmux=1",
            "flock=1",
            "git=1",
            "rsync=1",
            "sha256sum=1",
            "slurm=0",
            "gpu_count=2",
            "data_writable=1",
            "data_free_kb=1000",
        ]
    )
    result = probe("example-host")
    assert result.uv.endswith("/uv")
    assert result.gpu_count == 2
    assert result.ready_for_staging


def test_no_deps_install_does_not_resolve_ultralytics_torch(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    venv = tmp_path / "venv"
    created = subprocess.run(
        [uv, "venv", "--python", "3.10", str(venv)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert created.returncode == 0, created.stderr
    resolved = subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(venv / "bin" / "python"),
            "--dry-run",
            "--no-deps",
            "ultralytics==8.4.95",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resolved.returncode == 0, resolved.stderr
    resolution = resolved.stdout + resolved.stderr
    assert "torch==" not in resolution
    assert "torchvision==" not in resolution


def test_remote_transaction_lock_rejects_a_concurrent_holder(tmp_path: Path) -> None:
    lock_code = """
import fcntl
import sys

with open(sys.argv[1], "w", encoding="utf-8") as handle:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("BUSY", flush=True)
        raise SystemExit(75)
    print("LOCKED", flush=True)
    sys.stdin.read()
"""
    command = [sys.executable, "-c", lock_code, str(tmp_path / "launch.lock")]
    with (
        patch("sparrow_ovd.remote._ssh_script_command", return_value=command),
        _remote_launch_lock("local", str(tmp_path), timeout=2),
        pytest.raises(RemoteError, match="already active"),
        _remote_launch_lock("local", str(tmp_path), timeout=2),
    ):
        pytest.fail("a second lock holder must never enter")


@patch("sparrow_ovd.remote.probe")
def test_launch_fails_before_mutation_when_probe_not_ready(mock_probe, tmp_path: Path) -> None:
    mock_probe.return_value.ready_for.return_value = False
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\n", encoding="utf-8")
    plan = render_launch(local_root=tmp_path, config="smoke.yaml")
    with pytest.raises(RemoteError, match="lacks"):
        launch(plan)


def test_render_uses_profile_specific_environment(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    config = tmp_path / "smoke.yaml"
    config.write_text("name: smoke\n", encoding="utf-8")
    inherited = render_launch(local_root=tmp_path, config="smoke.yaml", env_mode="inherited-cu128")
    for command in (
        inherited.setup_command[-1],
        inherited.preflight_command[-1],
        inherited.launch_command[-1],
    ):
        assert ".venv-inherited-cu128" in command
        assert ".venv-isolated-cu128" not in command
