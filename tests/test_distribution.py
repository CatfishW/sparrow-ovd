from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required to build artifacts")
def test_wheel_catalog_runs_outside_source_checkout_and_configs_are_packaged(tmp_path) -> None:
    source_configs = {
        path.relative_to(ROOT / "configs").as_posix() for path in (ROOT / "configs").rglob("*.yaml")
    }
    assert source_configs
    artifacts = tmp_path / "artifacts"
    subprocess.run(
        ["uv", "build", "--out-dir", str(artifacts)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(artifacts.glob("*.whl"))
    sdist = next(artifacts.glob("*.tar.gz"))

    with zipfile.ZipFile(wheel) as archive:
        wheel_files = set(archive.namelist())
    assert {
        f"sparrow_ovd/resources/configs/{relative}" for relative in source_configs
    } <= wheel_files

    with tarfile.open(sdist, "r:gz") as archive:
        sdist_files = set(archive.getnames())
    root_name = sdist.name.removesuffix(".tar.gz")
    assert {f"{root_name}/configs/{relative}" for relative in source_configs} <= sdist_files

    installed = tmp_path / "installed"
    subprocess.run(
        ["uv", "pip", "install", "--target", str(installed), "--no-deps", str(wheel)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(installed), *(entry for entry in sys.path if entry)]
    )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; import sparrow_ovd; "
                f"assert Path(sparrow_ovd.__file__).is_relative_to(Path({str(installed)!r}))"
            ),
        ],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr

    command = subprocess.run(
        [str(installed / "bin" / "sparrow"), "catalog", "--compared-by", "YOLO26"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert command.returncode == 0, command.stderr
    assert command.stdout.rstrip().endswith("8 protocol(s)")
