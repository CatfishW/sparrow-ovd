"""Safe, resumable SSH staging and tmux launch helpers."""

from __future__ import annotations

import json
import re
import selectors
import shlex
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .manifest import git_state, sha256_file


class RemoteError(RuntimeError):
    """Raised when remote readiness, staging, or launch fails."""


_HOST_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]*$")
_REMOTE_PATH_PATTERN = re.compile(r"^/data/[A-Za-z0-9._/-]+$")
_SESSION_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
_SAFE_SESSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
SSH_OPTIONS = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=12",
    "-o",
    "ConnectionAttempts=1",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
)


@dataclass(frozen=True)
class RemoteProbe:
    host: str
    hostname: str
    user: str
    python: str
    conda_python: str
    uv: str
    tmux: bool
    flock: bool
    git: bool
    rsync: bool
    sha256sum: bool
    slurm: bool
    gpu_count: int
    data_writable: bool
    data_free_kb: int

    @property
    def ready_for_staging(self) -> bool:
        return self.ready_for("isolated-cu128")

    def ready_for(self, env_mode: str) -> bool:
        """Return whether the tools required by an environment profile are present."""

        interpreter_ready = bool(self.conda_python) if env_mode == "inherited-cu128" else True
        return bool(
            self.uv
            and self.tmux
            and self.flock
            and self.git
            and self.rsync
            and self.sha256sum
            and interpreter_ready
            and self.data_writable
            and self.data_free_kb > 0
        )


@dataclass(frozen=True)
class LaunchPlan:
    host: str
    local_root: str
    remote_root: str
    config: str
    config_sha256: str
    source_commit: str | None
    session: str
    env_mode: str
    weights_path: str | None
    resume: str | None
    session_check_command: list[str]
    session_metadata_command: list[str]
    rsync_command: list[str]
    setup_command: list[str]
    preflight_command: list[str]
    launch_command: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_host(host: str) -> str:
    if not _HOST_PATTERN.fullmatch(host):
        raise RemoteError(f"unsafe SSH host value: {host!r}")
    return host


def _validate_remote_root(remote_root: str) -> str:
    path = PurePosixPath(remote_root)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not _REMOTE_PATH_PATTERN.fullmatch(str(path))
    ):
        raise RemoteError("remote_root must be a shell-safe absolute path below /data")
    return str(path)


def _validate_weights_path(weights_path: str | None) -> str | None:
    if weights_path is None:
        return None
    path = PurePosixPath(weights_path)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not _REMOTE_PATH_PATTERN.fullmatch(str(path))
    ):
        raise RemoteError("weights_path must be an absolute .pt path under /data")
    if path.suffix != ".pt":
        raise RemoteError("weights_path must end in .pt")
    return str(path)


def _validate_resume(resume: str | None) -> str | None:
    if resume in (None, "auto"):
        return resume
    path = PurePosixPath(resume)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not _REMOTE_PATH_PATTERN.fullmatch(str(path))
    ):
        raise RemoteError("resume must be 'auto' or an absolute .pt path under /data")
    if path.suffix != ".pt":
        raise RemoteError("resume checkpoint must end in .pt")
    return str(path)


def _resume_cli(resume: str | None) -> str:
    if resume is None:
        return ""
    if resume == "auto":
        return " --resume"
    return " --resume " + shlex.quote(resume)


def _run(
    command: list[str],
    *,
    timeout: int,
    input_text: str | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            input=input_text,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RemoteError(f"command could not complete: {command[0]}: {error}") from error


def probe(host: str, timeout: int = 15) -> RemoteProbe:
    """Run a bounded, read-only remote readiness probe."""

    host = _validate_host(host)
    script = r"""
set -eu
value() { printf '%s=%s\n' "$1" "$2"; }
value hostname "$(hostname)"
value user "$(id -un)"
value python "$(command -v python3 || true)"
value conda_python "$(test ! -x "$HOME/anaconda3/bin/python" || \
    printf '%s' "$HOME/anaconda3/bin/python")"
value uv "$(command -v uv || test ! -x "$HOME/.local/bin/uv" || printf '%s' "$HOME/.local/bin/uv")"
value tmux "$(command -v tmux >/dev/null 2>&1 && printf 1 || printf 0)"
value flock "$(command -v flock >/dev/null 2>&1 && printf 1 || printf 0)"
value git "$(command -v git >/dev/null 2>&1 && printf 1 || printf 0)"
value rsync "$(command -v rsync >/dev/null 2>&1 && printf 1 || printf 0)"
value sha256sum "$(command -v sha256sum >/dev/null 2>&1 && printf 1 || printf 0)"
value slurm "$(command -v sbatch >/dev/null 2>&1 && printf 1 || printf 0)"
value gpu_count "$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L | wc -l || printf 0)"
value data_writable "$(test -d /data && test -w /data && printf 1 || printf 0)"
value data_free_kb "$(df -Pk /data 2>/dev/null | tail -n 1 | tr -s ' ' | cut -d ' ' -f 4)"
"""
    command = ["ssh", *SSH_OPTIONS, host, "bash", "-s"]
    completed = _run(command, timeout=timeout, input_text=script)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "SSH probe failed"
        if "kex_exchange_identification" in detail or "before authentication" in detail:
            detail = "SSH jump host closed before key exchange"
        raise RemoteError(detail)
    values: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value
    required = {
        "hostname",
        "user",
        "python",
        "conda_python",
        "uv",
        "tmux",
        "flock",
        "git",
        "rsync",
        "sha256sum",
        "slurm",
        "gpu_count",
    }
    if missing := sorted(required - values.keys()):
        raise RemoteError("remote probe returned incomplete data: " + ", ".join(missing))
    return RemoteProbe(
        host=host,
        hostname=values["hostname"],
        user=values["user"],
        python=values["python"],
        conda_python=values["conda_python"],
        uv=values["uv"],
        tmux=values["tmux"] == "1",
        flock=values["flock"] == "1",
        git=values["git"] == "1",
        rsync=values["rsync"] == "1",
        sha256sum=values["sha256sum"] == "1",
        slurm=values["slurm"] == "1",
        gpu_count=int(values["gpu_count"] or 0),
        data_writable=values.get("data_writable") == "1",
        data_free_kb=int(values.get("data_free_kb") or 0),
    )


def _ssh_script_command(host: str, script: str) -> list[str]:
    # OpenSSH joins every argv item after ``host`` into one remote shell string.
    # Supplying bash/-lc/script as separate items would therefore lose the script's
    # argument boundary (and can turn ``bash -lc set; ...`` into an environment dump).
    remote_command = "bash -lc " + shlex.quote(script)
    return ["ssh", *SSH_OPTIONS, host, remote_command]


def _remote_environment(remote_root: str, weights_path: str | None = None) -> str:
    cache = f"{remote_root}/.cache"
    values = [
        f"SPARROW_DATA_ROOT={shlex.quote(remote_root + '/datasets')}",
        f"SPARROW_RUN_ROOT={shlex.quote(remote_root + '/runs')}",
        f"UV_CACHE_DIR={shlex.quote(cache + '/uv')}",
        f"UV_PYTHON_INSTALL_DIR={shlex.quote(cache + '/uv-python')}",
        f"PIP_CACHE_DIR={shlex.quote(cache + '/pip')}",
        f"XDG_CACHE_HOME={shlex.quote(cache + '/xdg')}",
        f"HF_HOME={shlex.quote(cache + '/huggingface')}",
        f"TORCH_HOME={shlex.quote(cache + '/torch')}",
        "SPARROW_MOBILECLIP2_WEIGHTS=" + shlex.quote(remote_root + "/artifacts/mobileclip2_b.ts"),
        f"YOLO_CONFIG_DIR={shlex.quote(cache + '/ultralytics')}",
        f"WANDB_DIR={shlex.quote(remote_root + '/runs/wandb')}",
        f"TMPDIR={shlex.quote(remote_root + '/tmp')}",
        "PYTHONUNBUFFERED=1",
        "YOLO_AUTOINSTALL=false",
    ]
    if weights_path is not None:
        values.append(f"SPARROW_OBJECTS365_WEIGHTS={shlex.quote(weights_path)}")
    return " ".join(values)


def _venv_directory(env_mode: str) -> str:
    if env_mode not in {"inherited-cu128", "isolated-cu128"}:
        raise RemoteError("env_mode must be inherited-cu128 or isolated-cu128")
    return f".venv-{env_mode}"


def _setup_script(remote_root: str, env_mode: str) -> str:
    root = shlex.quote(remote_root)
    environment = _remote_environment(remote_root)
    venv = _venv_directory(env_mode)
    locked_install = (
        '"$UV" export --frozen --extra dev --extra train --no-emit-project '
        "--prune torch --prune torchvision | "
        f'"$UV" pip install --python {venv}/bin/python --no-deps -r - && '
        f'"$UV" pip install --python {venv}/bin/python --no-deps -e .'
    )
    pinned_torch = (
        f'"$UV" pip install --python {venv}/bin/python '
        "--index https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1+cu128 torchvision==0.24.1+cu128"
    )
    if env_mode == "inherited-cu128":
        create = (
            'UV="${UV:-$(command -v uv || printf \'%s\' "$HOME/.local/bin/uv")}"; '
            f'if test ! -x {venv}/bin/python; then "$HOME/anaconda3/bin/python" '
            f"-m venv --system-site-packages {venv}; fi; " + locked_install + "; " + pinned_torch
        )
    elif env_mode == "isolated-cu128":
        create = (
            'UV="${UV:-$(command -v uv || printf \'%s\' "$HOME/.local/bin/uv")}"; '
            f'if test ! -x {venv}/bin/python; then "$UV" venv --python 3.10 {venv}; fi; '
            + locked_install
            + "; "
            + pinned_torch
        )
    else:
        raise RemoteError("env_mode must be inherited-cu128 or isolated-cu128")
    check_code = (
        "import clip, torch, torchvision, ultralytics; "
        'assert ultralytics.__version__ == "8.4.95"; '
        'assert torch.__version__ == "2.9.1+cu128"; '
        'assert torchvision.__version__ == "0.24.1+cu128"; '
        'assert torch.version.cuda == "12.8"; '
        "assert torch.cuda.is_available(); "
        "print(torch.__version__, torchvision.__version__, torch.version.cuda, "
        "torch.cuda.is_available())"
    )
    return (
        "set -euo pipefail; "
        f"cd {root}; mkdir -p .cache/uv .cache/pip .cache/xdg .cache/huggingface "
        ".cache/torch .cache/ultralytics tmp runs/wandb datasets artifacts; "
        f"export {environment}; "
        f"{create}; "
        f"{venv}/bin/python -c {shlex.quote(check_code)}"
    )


def _config_hash_check(config: str, expected_sha256: str) -> str:
    config_path = shlex.quote(config)
    expected = shlex.quote(expected_sha256)
    return (
        f"test \"$(sha256sum {config_path} | cut -d ' ' -f 1)\" = {expected} || "
        "{ echo 'staged config digest mismatch' >&2; exit 1; }; "
    )


def _source_commit_check(expected_commit: str | None) -> str:
    if not expected_commit:
        return "{ echo 'source commit is absent' >&2; exit 1; }; "
    expected = shlex.quote(expected_commit)
    return (
        f'test "$(git rev-parse --verify HEAD)" = {expected} || '
        "{ echo 'staged source commit mismatch' >&2; exit 1; }; "
    )


def _preflight_script(
    remote_root: str,
    config: str,
    config_sha256: str,
    source_commit: str | None,
    env_mode: str,
    weights_path: str | None,
    resume: str | None,
) -> str:
    root = shlex.quote(remote_root)
    config_path = shlex.quote(config)
    environment = _remote_environment(remote_root, weights_path)
    venv = _venv_directory(env_mode)
    return (
        "set -euo pipefail; "
        f"cd {root}; export {environment}; ulimit -n 65536; "
        f"{_source_commit_check(source_commit)}"
        f"{_config_hash_check(config, config_sha256)}"
        f"{venv}/bin/sparrow preflight {config_path} --strict{_resume_cli(resume)}"
    )


def _launch_script(
    remote_root: str,
    config: str,
    config_sha256: str,
    source_commit: str | None,
    session: str,
    env_mode: str,
    weights_path: str | None,
    resume: str | None,
) -> str:
    root = shlex.quote(remote_root)
    environment = _remote_environment(remote_root, weights_path)
    venv = _venv_directory(env_mode)
    session_q = shlex.quote(session)
    log_dir = f"{remote_root}/runs/remote/{session}"
    command = f"{venv}/bin/sparrow train {shlex.quote(config)} --strict{_resume_cli(resume)}"
    launch_metadata = json.dumps(
        {
            "session": session,
            "config": config,
            "config_sha256": config_sha256,
            "source_commit": source_commit,
            "env_mode": env_mode,
            "weights_path": weights_path,
            "resume": resume,
        }
    )
    inner = (
        "set -o pipefail; "
        f"cd {root}; export {environment}; ulimit -n 65536; "
        f"{_source_commit_check(source_commit)}"
        f"{_config_hash_check(config, config_sha256)}"
        f"mkdir -p {shlex.quote(log_dir)}; "
        f"{command} 2>&1 | tee -a {shlex.quote(log_dir + '/train.log')}; "
        "status=${PIPESTATUS[0]}; "
        f'printf \'%s\\n\' "$status" > {shlex.quote(log_dir + "/exit-code")}; exit "$status"'
    )
    return (
        "set -euo pipefail; "
        f"cd {root}; mkdir -p {shlex.quote(log_dir)}; "
        f"if tmux has-session -t {session_q} 2>/dev/null; then "
        f"echo {shlex.quote('unexpected active session: ' + session)} >&2; exit 75; fi; "
        f"printf '%s\\n' {shlex.quote(launch_metadata)} "
        f"> {shlex.quote(log_dir + '/launch.json')}; "
        f"tmux new-session -d -s {session_q} {shlex.quote('bash -lc ' + shlex.quote(inner))}; "
        f"tmux has-session -t {session_q}; echo {shlex.quote('launched: ' + session)}"
    )


def render_launch(
    *,
    host: str = "benwulab-remote",
    local_root: str | Path,
    remote_root: str = "/data/benwulab/sparrow-ovd",
    config: str = "configs/train/00_remote_gpu_smoke.yaml",
    session: str | None = None,
    env_mode: str = "isolated-cu128",
    weights_path: str | None = None,
    resume: str | None = None,
) -> LaunchPlan:
    """Render every command without executing it."""

    host = _validate_host(host)
    root = Path(local_root).expanduser().resolve()
    if not (root / "pyproject.toml").is_file():
        raise RemoteError(f"not a SPARROW checkout: {root}")
    remote_root = _validate_remote_root(remote_root)
    config_path = PurePosixPath(config)
    if config_path.is_absolute() or ".." in config_path.parts:
        raise RemoteError("config must be a relative path inside the checkout")
    if not (root / Path(config)).is_file():
        raise RemoteError(f"configuration does not exist: {root / config}")
    config_digest = sha256_file(root / Path(config))
    source_commit = git_state(root)["commit"]
    weights_path = _validate_weights_path(weights_path)
    resume = _validate_resume(resume)
    base_session = session or _SESSION_PATTERN.sub("-", config_path.stem).strip("-")
    session_name = (
        base_session if base_session.startswith("sparrow-") else f"sparrow-{base_session}"
    )
    if not _SAFE_SESSION_PATTERN.fullmatch(session_name):
        raise RemoteError(
            "session name must start with an alphanumeric and contain only "
            "letters, digits, underscore, dot, or hyphen (maximum 80 characters)"
        )
    rsync = [
        "rsync",
        "-az",
        "--delete",
        "--exclude-from=" + str(root / ".gitignore"),
        "--exclude=.git/config",
        "--exclude=.git/hooks/",
        "--exclude=.git/logs/",
        "--exclude=.venv*/",
        "--exclude=/.remote/",
        "--exclude=/.cache/",
        "--exclude=/tmp/",
        "--exclude=/runs/",
        "--exclude=/datasets/",
        "--exclude=/artifacts/",
        "--exclude=*.pt",
        "--exclude=*.onnx",
        "--exclude=*.engine",
        "-e",
        "ssh " + " ".join(SSH_OPTIONS),
        str(root) + "/",
        f"{host}:{remote_root}/",
    ]
    setup = _ssh_script_command(host, _setup_script(remote_root, env_mode))
    session_check = _ssh_script_command(host, "tmux list-sessions -F '#S' 2>/dev/null || true")
    metadata_path = f"{remote_root}/runs/remote/{session_name}/launch.json"
    session_metadata = _ssh_script_command(
        host, f"cat {shlex.quote(metadata_path)} 2>/dev/null || true"
    )
    preflight = _ssh_script_command(
        host,
        _preflight_script(
            remote_root,
            config,
            config_digest,
            source_commit,
            env_mode,
            weights_path,
            resume,
        ),
    )
    launch_command = _ssh_script_command(
        host,
        _launch_script(
            remote_root,
            config,
            config_digest,
            source_commit,
            session_name,
            env_mode,
            weights_path,
            resume,
        ),
    )
    return LaunchPlan(
        host=host,
        local_root=str(root),
        remote_root=remote_root,
        config=config,
        config_sha256=config_digest,
        source_commit=source_commit,
        session=session_name,
        env_mode=env_mode,
        weights_path=weights_path,
        resume=resume,
        session_check_command=session_check,
        session_metadata_command=session_metadata,
        rsync_command=rsync,
        setup_command=setup,
        preflight_command=preflight,
        launch_command=launch_command,
    )


def _terminate_process(process: subprocess.Popen[str]) -> None:
    """Bound cleanup for a failed SSH lock holder."""

    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@contextmanager
def _remote_launch_lock(host: str, remote_root: str, *, timeout: int = 30):
    """Hold a remote advisory lock across the complete shared-checkout transaction."""

    root = shlex.quote(remote_root)
    lock_path = shlex.quote(f"{remote_root}/.remote/launch.lock")
    script = (
        "set -euo pipefail; "
        f"mkdir -p {root}/.remote; exec 9>{lock_path}; "
        "if ! flock -n 9; then echo BUSY; exit 75; fi; "
        "echo LOCKED; cat >/dev/null"
    )
    command = _ssh_script_command(host, script)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        raise RemoteError(f"could not start remote launch lock: {error}") from error
    assert process.stdout is not None
    selector = selectors.DefaultSelector()
    try:
        selector.register(process.stdout, selectors.EVENT_READ)
        if not selector.select(timeout):
            _terminate_process(process)
            raise RemoteError("timed out acquiring the remote launch lock")
        marker = process.stdout.readline().strip()
        if marker != "LOCKED":
            _terminate_process(process)
            detail = "remote launch transaction is already active" if marker == "BUSY" else marker
            raise RemoteError(detail or "could not acquire the remote launch lock")
        try:
            yield process
        finally:
            if process.stdin is not None:
                process.stdin.close()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _terminate_process(process)
    finally:
        selector.close()


def _validate_local_source(plan: LaunchPlan) -> None:
    root = Path(plan.local_root)
    head = _run(["git", "rev-parse", "--verify", "HEAD"], timeout=10, cwd=root)
    status = _run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        timeout=10,
        cwd=root,
    )
    if (
        head.returncode != 0
        or status.returncode != 0
        or status.stdout.strip()
        or head.stdout.strip() != plan.source_commit
    ):
        raise RemoteError(
            "local checkout must have a committed HEAD and clean tracked/untracked state"
        )


def _validate_remote_lock(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        detail = process.stderr.read().strip() if process.stderr is not None else ""
        raise RemoteError(detail or "remote launch lock was lost")


def launch(plan: LaunchPlan, *, timeout: int = 1800) -> dict[str, Any]:
    """Probe, stage, set up, preflight, and launch in that order."""

    readiness = probe(plan.host)
    if not readiness.ready_for(plan.env_mode):
        raise RemoteError(
            "remote host lacks /data, tmux, flock, git, rsync, sha256sum, uv, "
            "or the selected environment interpreter"
        )
    _validate_local_source(plan)
    with _remote_launch_lock(plan.host, plan.remote_root) as lock_process:
        _validate_remote_lock(lock_process)
        session_check = _run(plan.session_check_command, timeout=15)
        if session_check.returncode != 0:
            raise RemoteError("could not verify existing remote sessions")
        active_sessions = {
            line.strip() for line in session_check.stdout.splitlines() if line.strip()
        }
        if plan.session in active_sessions:
            metadata_result = _run(plan.session_metadata_command, timeout=15)
            try:
                active_metadata = json.loads(metadata_result.stdout)
            except (json.JSONDecodeError, TypeError):
                active_metadata = None
            expected_metadata = {
                "session": plan.session,
                "config": plan.config,
                "config_sha256": plan.config_sha256,
                "source_commit": plan.source_commit,
                "env_mode": plan.env_mode,
                "weights_path": plan.weights_path,
                "resume": plan.resume,
            }
            if metadata_result.returncode != 0 or active_metadata != expected_metadata:
                raise RemoteError("active session metadata does not match the requested launch")
            return {
                "probe": asdict(readiness),
                "session": plan.session,
                "already_active": True,
                "outputs": {"session_check": plan.session},
            }
        other_sparrow_sessions = sorted(
            active for active in active_sessions if active.startswith("sparrow-")
        )
        if other_sparrow_sessions:
            raise RemoteError("remote checkout is in use by: " + ", ".join(other_sparrow_sessions))
        stages = (
            ("rsync", plan.rsync_command, 300),
            ("setup", plan.setup_command, timeout),
            ("preflight", plan.preflight_command, timeout),
            ("launch", plan.launch_command, 60),
        )
        outputs: dict[str, str] = {}
        for name, command, stage_timeout in stages:
            _validate_remote_lock(lock_process)
            completed = _run(command, timeout=stage_timeout)
            if completed.returncode != 0:
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise RemoteError(f"remote {name} failed: {detail}")
            outputs[name] = completed.stdout.strip()
            _validate_remote_lock(lock_process)
            if name == "rsync":
                _validate_local_source(plan)
        return {"probe": asdict(readiness), "session": plan.session, "outputs": outputs}
