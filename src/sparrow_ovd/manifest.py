"""Reproducibility and artifact provenance manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

_REDACT_KEYS = {"token", "secret", "password", "api_key", "apikey", "credential"}


def canonical_sha256(value: Any) -> str:
    """Hash a JSON-compatible value using a stable, whitespace-free encoding."""

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def public_config(spec: dict[str, Any]) -> dict[str, Any]:
    """Return the portable experiment configuration without loader metadata."""

    return {key: value for key, value in spec.items() if not key.startswith("_")}


def config_sha256(spec: dict[str, Any]) -> str:
    """Bind a checkpoint to the exact resolved experiment configuration."""

    return canonical_sha256(public_config(spec))


def resolved_data_sha256(data: Any) -> str:
    """Bind a checkpoint to the exact data mapping handed to the trainer."""

    return canonical_sha256(data)


def collect_data_evidence(spec: dict[str, Any], resolved_data: Any) -> dict[str, Any]:
    """Snapshot validated dataset manifests and nested local descriptor contents."""

    manifest_entries: list[dict[str, Any]] = []
    for item in spec.get("requirements", {}).get("dataset_manifests", []):
        raw_path = item.get("path") if isinstance(item, dict) else item
        path = Path(str(raw_path)).expanduser()
        entry: dict[str, Any] = {"path": str(path), "sha256": None, "content": None}
        if path.is_file():
            entry["sha256"] = sha256_file(path)
            try:
                entry["content"] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                entry["content"] = "<invalid>"
        manifest_entries.append(entry)

    descriptor_entries: list[dict[str, Any]] = []
    visited: set[Path] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and value.endswith((".yaml", ".yml")):
            path = Path(value).expanduser()
            if path.is_file() and path not in visited:
                visited.add(path)
                content = path.read_text(encoding="utf-8")
                try:
                    parsed: Any = yaml.safe_load(content)
                except yaml.YAMLError:
                    parsed = "<invalid>"
                descriptor_entries.append(
                    {"path": str(path), "sha256": sha256_file(path), "content": parsed}
                )

    visit(resolved_data)
    return {
        "schema_version": 1,
        "dataset_manifests": manifest_entries,
        "dataset_descriptors": descriptor_entries,
    }


def data_evidence_sha256(evidence: dict[str, Any]) -> str:
    """Hash the complete dataset evidence snapshot."""

    return canonical_sha256(evidence)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: str | Path, content: str) -> Path:
    """Replace a text file atomically on the same filesystem."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, target)
    return target


def _run(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def git_state(root: Path) -> dict[str, Any]:
    """Capture the immutable Git identity and dirty-file names."""

    commit = _run(["git", "rev-parse", "HEAD"], root)
    status = _run(["git", "status", "--short"], root)
    return {
        "commit": commit,
        "dirty": bool(status),
        "changed_files": status.splitlines() if status else [],
    }


def hardware_state() -> dict[str, Any]:
    """Capture stable compute facts without importing or initializing CUDA."""

    gpu_query = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    return {
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "gpus": gpu_query.splitlines() if gpu_query else [],
        "cuda_compiler": _run(["nvcc", "--version"]),
    }


def package_versions(
    names: tuple[str, ...] = (
        "sparrow-ovd",
        "ultralytics",
        "torch",
        "torchvision",
        "clip",
        "PyYAML",
    ),
) -> dict[str, str | None]:
    """Return installed package versions without importing GPU libraries."""

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def redact(value: Any, key: str = "") -> Any:
    """Redact values whose keys commonly contain credentials."""

    if any(marker in key.lower() for marker in _REDACT_KEYS):
        return "<redacted>"
    if isinstance(value, dict):
        return {name: redact(item, str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def build_manifest(
    spec: dict[str, Any],
    root: Path,
    *,
    resolved_data: Any | None = None,
    data_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable run manifest."""

    visible_env = sorted(
        name
        for name in os.environ
        if name.startswith(("SPARROW_", "CUDA_", "NCCL_", "OMP_", "MKL_"))
    )
    manifest = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": package_versions(),
        "hardware": hardware_state(),
        "git": git_state(root),
        "environment_variable_names": visible_env,
        "config_sha256": config_sha256(spec),
        "config": redact(public_config(spec)),
    }
    if resolved_data is not None:
        manifest["resolved_data_sha256"] = resolved_data_sha256(resolved_data)
        manifest["resolved_data"] = redact(resolved_data)
    if data_evidence is not None:
        manifest["data_evidence_sha256"] = data_evidence_sha256(data_evidence)
        manifest["data_evidence"] = redact(data_evidence)
    return manifest


def write_manifest(
    spec: dict[str, Any],
    output_dir: str | Path,
    root: Path,
    *,
    resolved_data: Any | None = None,
    data_evidence: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write resolved YAML and JSON metadata atomically enough for job startup."""

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(spec, root, resolved_data=resolved_data, data_evidence=data_evidence)
    json_path = target / "run-manifest.json"
    yaml_path = target / "resolved-config.yaml"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    yaml_path.write_text(
        yaml.safe_dump(redact(public_config(spec)), sort_keys=False), encoding="utf-8"
    )
    if resolved_data is not None:
        (target / "resolved-data.yaml").write_text(
            yaml.safe_dump(redact(resolved_data), sort_keys=False), encoding="utf-8"
        )
    if data_evidence is not None:
        (target / "data-evidence.json").write_text(
            json.dumps(redact(data_evidence), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return json_path, yaml_path


def write_checkpoint_provenance(
    checkpoint: Path,
    *,
    spec: dict[str, Any],
    root: Path,
    resolved_data: Any,
    data_evidence: dict[str, Any],
    resume_state: dict[str, Any] | None = None,
) -> Path:
    """Write the sidecar required before a checkpoint can initialize another stage."""

    payload = {
        "schema_version": 2,
        "checkpoint": checkpoint.name,
        "sha256": sha256_file(checkpoint),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": spec["name"],
        "config_sha256": config_sha256(spec),
        "resolved_data_sha256": resolved_data_sha256(resolved_data),
        "data_evidence_sha256": data_evidence_sha256(data_evidence),
        "training_data": spec.get("provenance", {}).get("training_data", []),
        "excluded_data": spec.get("provenance", {}).get("excluded_data", []),
        "implementation": spec.get("provenance", {}).get("implementation", {}),
        "git": git_state(root),
    }
    if resume_state is not None:
        payload["resume"] = resume_state
    path = checkpoint.with_suffix(checkpoint.suffix + ".provenance.json")
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def validate_checkpoint_provenance(
    checkpoint: str | Path,
    *,
    expected_experiment: str | None = None,
    expected_config_sha256: str | None = None,
    expected_data_sha256: str | None = None,
    expected_data_evidence_sha256: str | None = None,
    expected_git_commit: str | None = None,
    required_completed_epochs: int | None = None,
    required_training_data: set[str] | None = None,
    required_excluded_data: set[str] | None = None,
) -> tuple[bool, str]:
    """Validate a checkpoint hash and its immutable producer contract."""

    path = Path(checkpoint)
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    if not path.is_file():
        return False, f"missing checkpoint: {path}"
    if not sidecar.is_file():
        return False, f"missing sidecar: {sidecar}"
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"invalid sidecar {sidecar}: {error}"
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        return False, "checkpoint sidecar must use schema_version 2"
    actual_hash = sha256_file(path)
    if payload.get("sha256") != actual_hash:
        return False, "checkpoint SHA-256 does not match sidecar"
    if expected_experiment is not None and payload.get("experiment") != expected_experiment:
        return False, "producer experiment does not match"
    if (
        expected_config_sha256 is not None
        and payload.get("config_sha256") != expected_config_sha256
    ):
        return False, "resolved configuration digest does not match"
    if (
        expected_data_sha256 is not None
        and payload.get("resolved_data_sha256") != expected_data_sha256
    ):
        return False, "resolved data digest does not match"
    if "data_evidence_sha256" not in payload:
        return False, "checkpoint sidecar lacks dataset evidence"
    if (
        expected_data_evidence_sha256 is not None
        and payload.get("data_evidence_sha256") != expected_data_evidence_sha256
    ):
        return False, "dataset evidence digest does not match"
    training_data = set(payload.get("training_data", []))
    excluded_data = set(payload.get("excluded_data", []))
    if not (required_training_data or set()) <= training_data:
        return False, "required producer training data is absent"
    if not (required_excluded_data or set()) <= excluded_data:
        return False, "required exclusion policy is absent"
    source = payload.get("git")
    if not isinstance(source, dict) or not source.get("commit"):
        return False, "checkpoint sidecar lacks a source commit"
    if source.get("dirty") is not False:
        return False, "checkpoint was produced from a dirty source tree"
    if expected_git_commit is not None and source.get("commit") != expected_git_commit:
        return False, "producer source commit does not match"
    if required_completed_epochs is not None:
        if (
            isinstance(required_completed_epochs, bool)
            or not isinstance(required_completed_epochs, int)
            or required_completed_epochs < 1
        ):
            return False, "required completed epoch count must be positive"
        resume = payload.get("resume")
        completed = (
            isinstance(resume, dict)
            and resume.get("resumable") is False
            and resume.get("epoch") == required_completed_epochs - 1
            and resume.get("total_epochs") == required_completed_epochs
        )
        if not completed:
            return False, f"producer training did not complete {required_completed_epochs} epochs"
    return True, f"verified {path} sha256={actual_hash[:12]}"


def validate_resumable_checkpoint(checkpoint: str | Path, *, total_epochs: int) -> tuple[bool, str]:
    """Validate resume state attested by the provenance-aware trainer."""

    path = Path(checkpoint)
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"checkpoint resume attestation cannot be read: {error}"
    if not isinstance(payload, dict):
        return False, "checkpoint sidecar must be a mapping"
    resume = payload.get("resume")
    if not isinstance(resume, dict):
        return False, "checkpoint sidecar lacks resume-state attestation"
    if resume.get("resumable") is not True:
        reason = str(resume.get("reason") or "trainer marked checkpoint non-resumable")
        return False, reason
    epoch = resume.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        return False, "checkpoint was stripped for inference and cannot be resumed"
    if not isinstance(total_epochs, int) or total_epochs < 1:
        return False, "configured training epochs must be positive"
    if resume.get("total_epochs") != total_epochs:
        return False, "checkpoint resume epoch budget does not match configuration"
    if epoch + 1 >= total_epochs:
        return False, f"checkpoint already reached configured epoch {total_epochs}"
    missing_state = [key for key in ("optimizer", "scaler", "ema") if resume.get(key) is not True]
    if missing_state:
        return False, "checkpoint lacks resumable state: " + ", ".join(missing_state)
    return True, f"resumable after epoch {epoch + 1} of {total_epochs}"
