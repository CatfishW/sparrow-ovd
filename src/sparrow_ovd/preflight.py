"""Fail-fast validation for expensive training jobs."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import load_config, repository_root, resolve_local_reference, unresolved_environment
from .manifest import (
    config_sha256,
    git_state,
    resolved_data_sha256,
    sha256_file,
    validate_checkpoint_provenance,
    validate_resumable_checkpoint,
)


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


@dataclass
class PreflightReport:
    checks: list[Check]

    @property
    def ok(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": [asdict(check) for check in self.checks]}

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2, sort_keys=True)

    def to_text(self) -> str:
        lines = [f"preflight: {'PASS' if self.ok else 'FAIL'}"]
        lines.extend(
            f"[{check.status.upper():4}] {check.name}: {check.detail}" for check in self.checks
        )
        return "\n".join(lines)


def _check_version(expected: str) -> Check:
    try:
        installed = importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        return Check("ultralytics", "fail", f"not installed; expected {expected}")
    status = "pass" if installed == expected else "fail"
    return Check("ultralytics", status, f"installed {installed}; expected {expected}")


def _check_required_modules(requirements: dict[str, Any]) -> list[Check]:
    checks: list[Check] = []
    for module in requirements.get("required_modules", []):
        available = importlib.util.find_spec(str(module)) is not None
        checks.append(
            Check(
                "module:" + str(module),
                "pass" if available else "fail",
                "installed" if available else "missing; install the train extra",
            )
        )
    return checks


def _check_required_files(requirements: dict[str, Any]) -> list[Check]:
    checks: list[Check] = []
    for item in requirements.get("required_files", []):
        path_value = str(item.get("path", ""))
        label = str(item.get("label", path_value or "file"))
        if unresolved := unresolved_environment(path_value):
            checks.append(
                Check(
                    "required-file:" + label,
                    "fail",
                    "unset variables: " + ", ".join(sorted(unresolved)),
                )
            )
            continue
        path = Path(path_value).expanduser()
        expected_name = item.get("filename")
        expected_hash = item.get("sha256")
        valid = path.is_file()
        detail = f"missing: {path}"
        if valid and expected_name and path.name != expected_name:
            valid = False
            detail = f"expected filename {expected_name}; got {path.name}"
        if valid and expected_hash:
            try:
                actual_hash = sha256_file(path)
            except OSError as error:
                checks.append(
                    Check("required-file:" + label, "fail", f"cannot hash {path}: {error}")
                )
                continue
            valid = actual_hash == expected_hash
            detail = (
                f"{path} sha256={actual_hash[:12]}" if valid else f"SHA-256 mismatch for {path}"
            )
        elif valid:
            detail = str(path)
        checks.append(Check("required-file:" + label, "pass" if valid else "fail", detail))
    return checks


def _gpu_rows() -> list[dict[str, int | str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []
    rows: list[dict[str, int | str]] = []
    for raw_line in completed.stdout.splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) != 5:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "memory_total_mb": int(parts[2]),
                "memory_free_mb": int(parts[3]),
                "utilization_percent": int(parts[4]),
            }
        )
    return rows


def _selected_gpu_indices(plan: dict[str, Any] | None) -> list[int] | None:
    if plan is None:
        return None
    device = plan.get("arguments", {}).get("device")
    if device is None:
        return None
    if isinstance(device, int):
        return [device]
    if isinstance(device, (list, tuple)):
        try:
            return [int(index) for index in device]
        except (TypeError, ValueError):
            return None
    value = str(device).strip().lower()
    if value in {"cpu", "mps"}:
        return []
    try:
        return [int(index.strip()) for index in value.split(",") if index.strip()]
    except ValueError:
        return None


def _check_gpus(
    requirements: dict[str, Any],
    *,
    strict: bool,
    plan: dict[str, Any] | None,
) -> list[Check]:
    minimum = int(requirements.get("min_gpus", 0))
    memory_gb = float(requirements.get("min_free_gpu_memory_gb", 0))
    rows = _gpu_rows()
    checks: list[Check] = []
    selected = _selected_gpu_indices(plan)
    if selected is not None:
        if len(selected) < minimum:
            return [
                Check(
                    "gpu-selection",
                    "fail",
                    f"configured {len(selected)} GPU(s); require at least {minimum}",
                )
            ]
        row_by_index = {int(row["index"]): row for row in rows}
        missing = [index for index in selected if index not in row_by_index]
        if missing:
            return [
                Check(
                    "gpu-selection",
                    "fail",
                    "configured GPU indices are unavailable: "
                    + ", ".join(str(index) for index in missing),
                )
            ]
        checks.append(
            Check(
                "gpu-selection",
                "pass",
                "configured indices: "
                + (", ".join(str(index) for index in selected) if selected else "none"),
            )
        )
    if len(rows) < minimum:
        checks.append(Check("gpu-count", "fail", f"found {len(rows)}; require at least {minimum}"))
        return checks
    status = "pass" if rows or minimum == 0 else ("fail" if strict else "warn")
    checks.append(Check("gpu-count", status, f"found {len(rows)}; require at least {minimum}"))
    if rows and memory_gb:
        considered = (
            [row for row in rows if int(row["index"]) in selected] if selected is not None else rows
        )
        qualifying = [row for row in considered if int(row["memory_free_mb"]) >= memory_gb * 1024]
        required_qualifying = len(selected) if selected is not None else minimum
        status = "pass" if len(qualifying) >= required_qualifying else "fail"
        detail = f"{len(qualifying)}/{len(considered)} selected GPUs have >= {memory_gb:g} GiB free"
        checks.append(Check("gpu-memory", status, detail))
    return checks


def _yolo_label_path(image_path: Path) -> Path | None:
    """Mirror Ultralytics' ``images`` to ``labels`` path conversion."""

    raw_image_path = str(image_path)
    images_marker = f"{os.sep}images{os.sep}"
    if images_marker not in raw_image_path:
        return None
    labels_marker = f"{os.sep}labels{os.sep}"
    return Path(labels_marker.join(raw_image_path.rsplit(images_marker, 1))).with_suffix(".txt")


def _check_dataset_paths(requirements: dict[str, Any]) -> list[Check]:
    checks: list[Check] = []
    for raw in requirements.get("dataset_paths", []):
        item = raw if isinstance(raw, dict) else {"path": raw, "kind": "either"}
        path_value = str(item.get("path", ""))
        label = str(item.get("label", path_value or "dataset"))
        if unresolved := unresolved_environment(path_value):
            checks.append(
                Check(
                    "dataset:" + label, "fail", "unset variables: " + ", ".join(sorted(unresolved))
                )
            )
            continue
        path = Path(path_value).expanduser()
        kind = item.get("kind", "either")
        exists = (
            path.is_dir() if kind == "dir" else path.is_file() if kind == "file" else path.exists()
        )
        if not exists:
            checks.append(Check("dataset:" + label, "fail", str(path)))
            continue
        minimum_bytes = int(item.get("min_bytes", 0))
        if path.is_file() and minimum_bytes and path.stat().st_size < minimum_bytes:
            checks.append(
                Check(
                    "dataset:" + label,
                    "fail",
                    f"{path} is {path.stat().st_size} bytes; require {minimum_bytes}",
                )
            )
            continue
        minimum_lines = int(item.get("min_lines", 0))
        index_lines: list[str] = []
        if path.is_file() and (
            minimum_lines or item.get("verify_index_targets") or item.get("verify_yolo_labels")
        ):
            try:
                with path.open(encoding="utf-8") as handle:
                    index_lines = [line.strip() for line in handle if line.strip()]
            except OSError as error:
                checks.append(Check("dataset:" + label, "fail", f"cannot read {path}: {error}"))
                continue
            if len(index_lines) < minimum_lines:
                checks.append(
                    Check(
                        "dataset:" + label,
                        "fail",
                        f"{path} has {len(index_lines)} entries; require {minimum_lines}",
                    )
                )
                continue
        target_root_value = item.get("verify_index_targets")
        if path.is_file() and target_root_value:
            target_root = Path(str(target_root_value)).expanduser()
            index_targets = [
                Path(entry).expanduser()
                if Path(entry).expanduser().is_absolute()
                else target_root / entry.removeprefix("./")
                for entry in index_lines
            ]
            missing_target = next(
                (target for target in index_targets if not target.is_file()), None
            )
            if missing_target is not None:
                checks.append(
                    Check(
                        "dataset:" + label,
                        "fail",
                        f"index target is missing: {missing_target}",
                    )
                )
                continue
            if item.get("verify_yolo_labels"):
                missing_label: tuple[Path, Path | None] | None = next(
                    (
                        (target, candidate)
                        for target in index_targets
                        if (candidate := _yolo_label_path(target)) is None
                        or not candidate.is_file()
                    ),
                    None,
                )
                if missing_label is not None:
                    image_target, label_target = missing_label
                    detail = (
                        f"cannot derive YOLO label from index target: {image_target}"
                        if label_target is None
                        else f"YOLO label is missing for {image_target}: {label_target}"
                    )
                    checks.append(Check("dataset:" + label, "fail", detail))
                    continue
        minimum_entries = int(item.get("min_entries", 0))
        maximum_entries_value = item.get("max_entries")
        maximum_entries = int(maximum_entries_value) if maximum_entries_value is not None else None
        if path.is_dir() and (minimum_entries or maximum_entries is not None):
            pattern = str(item.get("glob", "*"))
            found = 0
            for candidate in path.glob(pattern):
                if candidate.is_file():
                    found += 1
                    if maximum_entries is not None and found > maximum_entries:
                        break
                    if maximum_entries is None and found >= minimum_entries:
                        break
            if found < minimum_entries:
                checks.append(
                    Check(
                        "dataset:" + label,
                        "fail",
                        f"{path} has {found} matching files; require {minimum_entries}",
                    )
                )
                continue
            if maximum_entries is not None and found > maximum_entries:
                checks.append(
                    Check(
                        "dataset:" + label,
                        "fail",
                        f"{path} exceeds {maximum_entries} matching files",
                    )
                )
                continue
        if item.get("sample_yolo_label"):
            # Prepared detection datasets intentionally include empty label files for
            # background-only images. Scan to the first non-empty label instead of
            # making filesystem ordering decide whether strict preflight passes.
            line: str | None = None
            try:
                for candidate in path.glob("**/*.txt"):
                    if not candidate.is_file():
                        continue
                    line = next(
                        (
                            item
                            for item in candidate.read_text(encoding="utf-8").splitlines()
                            if item.strip()
                        ),
                        None,
                    )
                    if line is not None:
                        break
                if line is None:
                    raise StopIteration
                values = [float(value) for value in line.split()]
                valid_label = len(values) >= 5 and all(value >= 0 for value in values)
            except (OSError, StopIteration, ValueError):
                valid_label = False
            if not valid_label:
                checks.append(Check("dataset:" + label, "fail", "no parseable YOLO label found"))
                continue
        checks.append(Check("dataset:" + label, "pass", str(path)))
    return checks


def _nested_value(payload: dict[str, Any], dotted_key: str) -> Any:
    value: Any = payload
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _check_dataset_manifests(requirements: dict[str, Any]) -> list[Check]:
    """Verify curated dataset identities and bind their source artifacts by hash."""

    checks: list[Check] = []
    for raw in requirements.get("dataset_manifests", []):
        item = raw if isinstance(raw, dict) else {"path": raw}
        raw_path = str(item.get("path", ""))
        label = str(item.get("label", raw_path or "manifest"))
        if unresolved := unresolved_environment(raw_path):
            checks.append(
                Check(
                    "dataset-manifest:" + label,
                    "fail",
                    "unset variables: " + ", ".join(sorted(unresolved)),
                )
            )
            continue
        path = Path(raw_path).expanduser()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            checks.append(Check("dataset-manifest:" + label, "fail", f"{path}: {error}"))
            continue
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            checks.append(Check("dataset-manifest:" + label, "fail", "schema_version must equal 1"))
            continue
        mismatch = [
            key
            for key, expected in item.get("required", {}).items()
            if _nested_value(payload, str(key)) != expected
        ]
        for key, bounds in item.get("count_ranges", {}).items():
            actual = _nested_value(payload, str(key))
            lower, upper = bounds
            if not isinstance(actual, int) or actual < int(lower) or actual > int(upper):
                mismatch.append(str(key))
        artifacts = payload.get("artifacts", [])
        artifact_errors: list[str] = []
        if not isinstance(artifacts, list) or not artifacts:
            artifact_errors.append("artifacts must be a nonempty list")
            artifacts = []
        artifact_roles: set[str] = set()
        artifact_paths: dict[str, list[Path]] = {}
        for index, artifact in enumerate(artifacts):
            if (
                not isinstance(artifact, dict)
                or not artifact.get("role")
                or not artifact.get("path")
                or not artifact.get("sha256")
            ):
                artifact_errors.append(f"artifacts[{index}] lacks role, path, or sha256")
                continue
            role = str(artifact["role"])
            artifact_roles.add(role)
            artifact_path = Path(str(artifact["path"])).expanduser()
            if not artifact_path.is_absolute():
                artifact_path = path.parent / artifact_path
            artifact_path = artifact_path.resolve()
            artifact_paths.setdefault(role, []).append(artifact_path)
            try:
                artifact_hash = sha256_file(artifact_path) if artifact_path.is_file() else None
            except OSError:
                artifact_hash = None
            if artifact_hash != artifact["sha256"]:
                artifact_errors.append(f"{role} hash does not match {artifact_path}")
        required_roles = set(item.get("required_artifact_roles", []))
        missing_roles = sorted(required_roles - artifact_roles)
        if missing_roles:
            artifact_errors.append("missing roles: " + ", ".join(missing_roles))

        bindings = item.get("artifact_bindings", {})
        if not isinstance(bindings, dict):
            artifact_errors.append("artifact_bindings must be a role-to-path mapping")
            bindings = {}
        for role, expected_path_value in bindings.items():
            expected_path_text = str(expected_path_value)
            if unresolved := unresolved_environment(expected_path_text):
                artifact_errors.append(
                    f"{role} binding has unset variables: " + ", ".join(sorted(unresolved))
                )
                continue
            expected_path = Path(expected_path_text).expanduser().resolve()
            actual_paths = artifact_paths.get(str(role), [])
            if len(actual_paths) != 1:
                artifact_errors.append(
                    f"{role} binding requires exactly one manifest artifact; "
                    f"found {len(actual_paths)}"
                )
            elif actual_paths[0] != expected_path:
                artifact_errors.append(
                    f"{role} is bound to {actual_paths[0]}; trainer uses {expected_path}"
                )

        if mismatch or artifact_errors:
            detail = "identity/count mismatch: " + ", ".join(mismatch) if mismatch else ""
            if artifact_errors:
                detail = (detail + "; " if detail else "") + "; ".join(artifact_errors)
            checks.append(Check("dataset-manifest:" + label, "fail", detail))
        else:
            checks.append(
                Check(
                    "dataset-manifest:" + label,
                    "pass",
                    f"identity, {len(artifacts)} artifact hash(es), and "
                    f"{len(bindings)} trainer binding(s) verified",
                )
            )
    return checks


def _data_has_download_hook(value: Any, *, visited: set[Path] | None = None) -> bool:
    visited = set() if visited is None else visited
    if isinstance(value, dict):
        if "download" in value:
            return True
        return any(_data_has_download_hook(item, visited=visited) for item in value.values())
    if isinstance(value, list):
        return any(_data_has_download_hook(item, visited=visited) for item in value)
    if isinstance(value, str) and value.endswith((".yaml", ".yml")):
        path = Path(value).expanduser()
        if path.is_file() and path not in visited:
            visited.add(path)
            try:
                loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                return True
            return _data_has_download_hook(loaded, visited=visited)
    return False


def _check_data_policy(
    spec: dict[str, Any], requirements: dict[str, Any], plan: dict[str, Any] | None
) -> Check:
    if not requirements.get("forbid_auto_download", False):
        return Check("data-download-policy", "pass", "automatic downloads explicitly allowed")
    data = plan["arguments"]["data"] if plan is not None else spec["data"]
    if isinstance(data, str) and not Path(data).expanduser().is_file():
        return Check(
            "data-download-policy",
            "fail",
            f"bare Ultralytics dataset asset is forbidden: {data}",
        )
    if _data_has_download_hook(data):
        return Check("data-download-policy", "fail", "dataset includes a download hook")
    return Check("data-download-policy", "pass", "local descriptors contain no download hooks")


def _check_weights(spec: dict[str, Any]) -> list[Check]:
    model = spec["model"]
    weights = model.get("weights")
    required = bool(model.get("weights_required", False))
    if not weights:
        return [Check("initial-weights", "fail" if required else "pass", "not configured")]
    if unresolved := unresolved_environment(weights):
        return [
            Check("initial-weights", "fail", "unset variables: " + ", ".join(sorted(unresolved)))
        ]
    path = Path(str(weights)).expanduser()
    if not path.is_absolute():
        resolved = resolve_local_reference(str(weights), source=spec["_source"])
        if resolved is None:
            # A bare model asset name is resolved and downloaded by Ultralytics.
            return [Check("initial-weights", "pass", f"Ultralytics asset: {weights}")]
        path = resolved
    if not path.is_file():
        return [Check("initial-weights", "fail", f"missing: {path}")]
    checks = [Check("initial-weights", "pass", f"{path} sha256={sha256_file(path)[:12]}")]
    if model.get("provenance_required"):
        sidecar = path.with_suffix(path.suffix + ".provenance.json")
        if not sidecar.is_file():
            checks.append(Check("weight-provenance", "fail", f"missing sidecar: {sidecar}"))
        else:
            expected_config: str | None = None
            expected_data: str | None = None
            expected_evidence: str | None = None
            required_completed_epochs: int | None = None
            producer_config = model.get("required_producer_config")
            if producer_config:
                producer_path = resolve_local_reference(
                    str(producer_config), source=spec["_source"]
                )
                if producer_path is None or not producer_path.is_file():
                    checks.append(
                        Check(
                            "weight-provenance",
                            "fail",
                            f"producer config is missing: {producer_config}",
                        )
                    )
                    return checks
                from .training import build_plan

                producer_spec = load_config(producer_path)
                producer_plan = build_plan(producer_spec)
                expected_config = producer_plan["config_sha256"]
                expected_data = producer_plan["resolved_data_sha256"]
                expected_evidence = producer_plan["data_evidence_sha256"]
                if model.get("required_producer_completed"):
                    required_completed_epochs = int(producer_spec["train"].get("epochs", 0))
            if model.get("required_producer_completed") and required_completed_epochs is None:
                checks.append(
                    Check(
                        "weight-provenance",
                        "fail",
                        "producer completion requires required_producer_config",
                    )
                )
                return checks
            valid, detail = validate_checkpoint_provenance(
                path,
                expected_experiment=model.get("required_producer_experiment"),
                expected_config_sha256=expected_config,
                expected_data_sha256=expected_data,
                expected_data_evidence_sha256=expected_evidence,
                expected_git_commit=git_state(repository_root()).get("commit"),
                required_completed_epochs=required_completed_epochs,
                required_training_data=set(model.get("required_training_data", [])),
                required_excluded_data=set(model.get("required_excluded_data", [])),
            )
            checks.append(Check("weight-provenance", "pass" if valid else "fail", detail))
    return checks


def run_preflight(
    spec: dict[str, Any],
    *,
    strict: bool = False,
    plan: dict[str, Any] | None = None,
) -> PreflightReport:
    """Validate package, data, checkpoint, disk, and GPU requirements."""

    requirements = spec.get("requirements", {})
    expected_version = str(requirements.get("ultralytics_version", "8.4.95"))
    checks = [
        Check("python", "pass" if sys.version_info >= (3, 10) else "fail", sys.version.split()[0]),
        _check_version(expected_version),
    ]
    unresolved = unresolved_environment(spec)
    checks.append(
        Check(
            "environment",
            "fail" if unresolved else "pass",
            "unset variables: " + ", ".join(sorted(unresolved))
            if unresolved
            else "all variables resolved",
        )
    )
    checks.extend(_check_weights(spec))
    checks.extend(_check_required_modules(requirements))
    checks.extend(_check_required_files(requirements))
    checks.extend(_check_dataset_paths(requirements))
    checks.extend(_check_dataset_manifests(requirements))
    checks.append(_check_data_policy(spec, requirements, plan))
    if plan is not None and plan.get("resume"):
        valid, detail = validate_checkpoint_provenance(
            plan["resume"],
            expected_experiment=spec["name"],
            expected_config_sha256=config_sha256(spec),
            expected_data_sha256=resolved_data_sha256(plan["arguments"]["data"]),
            expected_data_evidence_sha256=plan.get("data_evidence_sha256"),
            expected_git_commit=git_state(repository_root()).get("commit"),
        )
        checks.append(Check("resume-provenance", "pass" if valid else "fail", detail))
        if valid:
            resumable, resume_detail = validate_resumable_checkpoint(
                plan["resume"], total_epochs=int(spec["train"].get("epochs", 0))
            )
            checks.append(Check("resume-state", "pass" if resumable else "fail", resume_detail))
    run_root = Path(str(requirements.get("run_root", repository_root() / "runs"))).expanduser()
    disk_probe = run_root if run_root.exists() else run_root.parent
    while not disk_probe.exists() and disk_probe != disk_probe.parent:
        disk_probe = disk_probe.parent
    free_gb = shutil.disk_usage(disk_probe).free / 1024**3
    needed_gb = float(requirements.get("min_free_disk_gb", 1))
    checks.append(
        Check(
            "free-disk",
            "pass" if free_gb >= needed_gb else "fail",
            f"{free_gb:.1f} GiB free at {disk_probe}; require {needed_gb:g} GiB",
        )
    )
    checks.extend(_check_gpus(requirements, strict=strict, plan=plan))
    if strict and os.environ.get("SPARROW_ALLOW_DIRTY") != "1":
        completed = subprocess.run(
            ["git", "status", "--short"],
            cwd=repository_root(),
            check=False,
            capture_output=True,
            text=True,
        )
        checks.append(
            Check(
                "git-clean",
                "pass" if completed.returncode == 0 and not completed.stdout.strip() else "fail",
                "clean" if not completed.stdout.strip() else "working tree has uncommitted changes",
            )
        )
    return PreflightReport(checks)
