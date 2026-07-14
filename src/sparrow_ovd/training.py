"""Pinned Ultralytics training integration with reproducible staging."""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .config import expand_environment, repository_root, resolve_local_reference
from .manifest import (
    atomic_write_text,
    collect_data_evidence,
    config_sha256,
    data_evidence_sha256,
    git_state,
    public_config,
    resolved_data_sha256,
    sha256_file,
    validate_checkpoint_provenance,
    validate_resumable_checkpoint,
    write_checkpoint_provenance,
    write_manifest,
)

TRAINER_NAMES = {
    "YOLOEPEFreeTrainer",
    "YOLOEPESegTrainer",
    "YOLOEPETrainer",
    "YOLOESegTrainer",
    "YOLOESegTrainerFromScratch",
    "YOLOESegVPTrainer",
    "YOLOETrainer",
    "YOLOETrainerFromScratch",
    "YOLOEVPTrainer",
}


class TrainingError(RuntimeError):
    """Raised when a run cannot be constructed safely."""


def _resolve_project(spec: dict[str, Any]) -> Path:
    configured = spec["train"].get("project")
    project = Path(str(configured)).expanduser() if configured else repository_root() / "runs"
    if not project.is_absolute():
        project = repository_root() / project
    return project.resolve()


def _resolve_nested_dataset_references(value: Any, *, source_dir: Path) -> Any:
    """Make nested YOLO dataset YAML references independent of the working directory."""

    if isinstance(value, list):
        return [_resolve_nested_dataset_references(item, source_dir=source_dir) for item in value]
    if not isinstance(value, dict):
        return value
    resolved: dict[str, Any] = {}
    for key, item in value.items():
        if key == "yolo_data" and isinstance(item, list):
            references: list[Any] = []
            for reference in item:
                if not isinstance(reference, str):
                    references.append(reference)
                    continue
                candidate = Path(reference).expanduser()
                if not candidate.is_absolute():
                    candidate = (source_dir / candidate).resolve()
                references.append(str(candidate) if candidate.is_file() else reference)
            resolved[key] = references
        else:
            resolved[key] = _resolve_nested_dataset_references(item, source_dir=source_dir)
    return resolved


def _load_data(spec: dict[str, Any]) -> str | dict[str, Any]:
    data = spec["data"]
    if isinstance(data, dict):
        return expand_environment(copy.deepcopy(data))
    if not isinstance(data, str):
        raise TrainingError("data must be an Ultralytics asset name, YAML path, or mapping")
    resolved = resolve_local_reference(data, source=spec["_source"])
    if resolved is None or not resolved.is_file():
        return data
    if spec["family"] == "yolo":
        # DetectionTrainer requires a YAML path; it does not accept an already-loaded
        # mapping. The descriptor itself is hashed into the data-evidence snapshot.
        return str(resolved)
    loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TrainingError(f"dataset YAML must contain a mapping: {resolved}")
    expanded = expand_environment(loaded)
    return _resolve_nested_dataset_references(expanded, source_dir=resolved.parent)


def discover_resume_checkpoint(
    spec: dict[str, Any], resolved_data: str | dict[str, Any] | None = None
) -> Path | None:
    """Find the newest provenance-valid last checkpoint for this exact experiment."""

    project = _resolve_project(spec)
    data = _load_data(spec) if resolved_data is None else resolved_data
    evidence = collect_data_evidence(spec, data)
    source = git_state(repository_root())
    if not source.get("commit") or source.get("dirty"):
        return None
    candidates = sorted(
        project.glob(f"{spec['name']}*/weights/last.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for checkpoint in candidates:
        valid, _ = validate_checkpoint_provenance(
            checkpoint,
            expected_experiment=spec["name"],
            expected_config_sha256=config_sha256(spec),
            expected_data_sha256=resolved_data_sha256(data),
            expected_data_evidence_sha256=data_evidence_sha256(evidence),
            expected_git_commit=str(source["commit"]),
        )
        if valid:
            resumable, _ = validate_resumable_checkpoint(
                checkpoint, total_epochs=int(spec["train"].get("epochs", 0))
            )
            if resumable:
                return checkpoint
    return None


def _resolve_resume(
    spec: dict[str, Any],
    resume: str | None,
    *,
    resolved_data: str | dict[str, Any],
) -> Path | None:
    if resume is None:
        return None
    if resume == "auto":
        checkpoint = discover_resume_checkpoint(spec, resolved_data)
        if checkpoint is None:
            raise TrainingError(
                f"no provenance-valid last.pt found for exact experiment {spec['name']!r}"
            )
        return checkpoint
    checkpoint = Path(resume).expanduser().resolve()
    if not checkpoint.is_file():
        raise TrainingError(f"resume checkpoint does not exist: {checkpoint}")
    source = git_state(repository_root())
    if not source.get("commit") or source.get("dirty"):
        raise TrainingError("resume requires a clean, committed source tree")
    valid, detail = validate_checkpoint_provenance(
        checkpoint,
        expected_experiment=spec["name"],
        expected_config_sha256=config_sha256(spec),
        expected_data_sha256=resolved_data_sha256(resolved_data),
        expected_data_evidence_sha256=data_evidence_sha256(
            collect_data_evidence(spec, resolved_data)
        ),
        expected_git_commit=str(source["commit"]),
    )
    if not valid:
        raise TrainingError(f"resume checkpoint rejected: {detail}")
    resumable, detail = validate_resumable_checkpoint(
        checkpoint, total_epochs=int(spec["train"].get("epochs", 0))
    )
    if not resumable:
        raise TrainingError(f"resume checkpoint rejected: {detail}")
    return checkpoint


def build_plan(spec: dict[str, Any], *, resume: str | None = None) -> dict[str, Any]:
    """Resolve a run without importing Ultralytics or touching a GPU."""

    model_spec = spec["model"]
    trainer = model_spec.get("trainer")
    if trainer is not None and trainer not in TRAINER_NAMES:
        raise TrainingError(f"unsupported YOLOE trainer: {trainer}")
    resolved_data = _load_data(spec)
    evidence = collect_data_evidence(spec, resolved_data)
    checkpoint = _resolve_resume(spec, resume, resolved_data=resolved_data)
    args = copy.deepcopy(spec["train"])
    # Resume is accepted only through the validated CLI/API path above. Never let a
    # trainer-native resume value bypass the checkpoint sidecar policy.
    args.pop("resume", None)
    project = _resolve_project(spec)
    args["project"] = str(project)
    args.setdefault("name", spec["name"])
    args.setdefault("seed", 0)
    args.setdefault("deterministic", True)
    args.setdefault("amp", True)
    args.setdefault("save", True)
    args["data"] = resolved_data
    if checkpoint is not None:
        args["resume"] = str(checkpoint)
    return {
        "name": spec["name"],
        "family": spec["family"],
        "architecture": model_spec["architecture"],
        "weights": model_spec.get("weights"),
        "trainer": trainer,
        "resume": str(checkpoint) if checkpoint else None,
        "config_sha256": config_sha256(spec),
        "resolved_data_sha256": resolved_data_sha256(resolved_data),
        "data_evidence_sha256": data_evidence_sha256(evidence),
        "data_evidence": evidence,
        "arguments": args,
    }


def _resolve_trainer(name: str | None, family: str) -> Any:
    from .trainers import get_trainer

    try:
        return get_trainer(name, family)
    except (AttributeError, ValueError) as error:
        raise TrainingError(f"trainer is unavailable in pinned Ultralytics: {name}") from error


def _write_checkpoint_contract(
    path: Path,
    *,
    spec: dict[str, Any],
    resolved_data: Any,
    data_evidence: dict[str, Any],
) -> Path:
    payload = {
        "schema_version": 1,
        "repository_root": str(repository_root()),
        "spec": public_config(spec),
        "resolved_data": resolved_data,
        "data_evidence": data_evidence,
    }
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _matching_checkpoint_sidecar(
    checkpoint: Path,
    *,
    spec: dict[str, Any],
    resolved_data: Any,
    data_evidence: dict[str, Any],
) -> Path | None:
    """Return a child-written sidecar only when it still binds the final checkpoint."""

    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".provenance.json")
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected = {
        "schema_version": 2,
        "sha256": sha256_file(checkpoint),
        "experiment": spec["name"],
        "config_sha256": config_sha256(spec),
        "resolved_data_sha256": resolved_data_sha256(resolved_data),
        "data_evidence_sha256": data_evidence_sha256(data_evidence),
    }
    if not isinstance(payload, dict) or any(
        payload.get(key) != value for key, value in expected.items()
    ):
        return None
    return sidecar if isinstance(payload.get("resume"), dict) else None


def _uses_multiple_devices(device: Any) -> bool:
    if isinstance(device, (list, tuple)):
        return len(device) > 1
    if isinstance(device, str):
        return len([part for part in device.split(",") if part.strip()]) > 1
    return False


def _configure_ultralytics(spec: dict[str, Any], provenance_dir: Path) -> None:
    # Import-time settings are isolated per run instead of modifying ~/.config/Ultralytics.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    config_dir = provenance_dir / "ultralytics-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    data_root = os.environ.get("SPARROW_DATA_ROOT")
    mobileclip_weights = os.environ.get("SPARROW_MOBILECLIP2_WEIGHTS")
    if data_root or mobileclip_weights:
        from ultralytics import settings
        from ultralytics import utils as ultralytics_utils

        updates: dict[str, str] = {}
        if data_root:
            resolved_data_root = Path(data_root).expanduser().resolve()
            updates["datasets_dir"] = str(resolved_data_root)
            # Ultralytics snapshots SETTINGS["datasets_dir"] into module globals at
            # import time. Update those globals before any trainer class is imported.
            ultralytics_utils.DATASETS_DIR = resolved_data_root
            from ultralytics.data import utils as ultralytics_data_utils

            ultralytics_data_utils.DATASETS_DIR = resolved_data_root
        if mobileclip_weights:
            updates["weights_dir"] = str(Path(mobileclip_weights).expanduser().resolve().parent)
        settings.update(updates)


def run_training(
    spec: dict[str, Any],
    *,
    resume: str | None = None,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a training stage and attach manifests to its checkpoints."""

    if plan is None:
        plan = build_plan(spec, resume=resume)
    elif resume is not None:
        raise TrainingError("pass either a resolved plan or resume, not both")
    if plan.get("config_sha256") != config_sha256(spec):
        raise TrainingError("training plan no longer matches the resolved configuration")
    resolved_data = plan["arguments"]["data"]
    if plan.get("resolved_data_sha256") != resolved_data_sha256(resolved_data):
        raise TrainingError("training plan data digest is invalid")
    current_evidence = collect_data_evidence(spec, resolved_data)
    if plan.get("data_evidence_sha256") != data_evidence_sha256(current_evidence):
        raise TrainingError("dataset evidence changed after the plan was resolved")
    data_evidence = plan["data_evidence"]
    project = Path(plan["arguments"]["project"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    provenance_dir = project / ".provenance" / f"{spec['name']}-{stamp}"
    write_manifest(
        spec,
        provenance_dir,
        repository_root(),
        resolved_data=resolved_data,
        data_evidence=data_evidence,
    )
    contract_path = _write_checkpoint_contract(
        provenance_dir / "checkpoint-contract.json",
        spec=spec,
        resolved_data=resolved_data,
        data_evidence=data_evidence,
    )
    _configure_ultralytics(spec, provenance_dir)

    from ultralytics import YOLO, YOLOE

    model_class = YOLOE if spec["family"] == "yoloe" else YOLO
    resume_path = plan["resume"]
    if resume_path:
        model = model_class(resume_path)
    else:
        model = model_class(plan["architecture"])
        if plan["weights"]:
            model.load(plan["weights"])

    arguments = copy.deepcopy(plan["arguments"])
    arguments["trainer"] = _resolve_trainer(plan["trainer"], spec["family"])
    previous_contract = os.environ.get("SPARROW_PROVENANCE_CONTRACT")
    os.environ["SPARROW_PROVENANCE_CONTRACT"] = str(contract_path)
    try:
        results = model.train(**arguments)
    finally:
        if previous_contract is None:
            os.environ.pop("SPARROW_PROVENANCE_CONTRACT", None)
        else:
            os.environ["SPARROW_PROVENANCE_CONTRACT"] = previous_contract
    trainer_state = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer_state, "save_dir", project / spec["name"])).resolve()
    final_manifest, resolved_config = write_manifest(
        spec,
        save_dir,
        repository_root(),
        resolved_data=resolved_data,
        data_evidence=data_evidence,
    )
    checkpoint_sidecars: list[str] = []
    for checkpoint_name in ("best.pt", "last.pt"):
        checkpoint = save_dir / "weights" / checkpoint_name
        if checkpoint.is_file():
            sidecar = _matching_checkpoint_sidecar(
                checkpoint,
                spec=spec,
                resolved_data=resolved_data,
                data_evidence=data_evidence,
            )
            if sidecar is None:
                parent_epoch = getattr(trainer_state, "epoch", None)
                if parent_epoch is None and _uses_multiple_devices(plan["arguments"].get("device")):
                    raise TrainingError(
                        "DDP child did not produce a provenance sidecar for " + str(checkpoint)
                    )
                sidecar = write_checkpoint_provenance(
                    checkpoint,
                    spec=spec,
                    root=repository_root(),
                    resolved_data=resolved_data,
                    data_evidence=data_evidence,
                    resume_state={
                        "resumable": False,
                        "reason": "training finalized and checkpoint stripped for inference",
                        "epoch": int(parent_epoch if parent_epoch is not None else -1),
                        "total_epochs": int(spec["train"].get("epochs", 0)),
                        "optimizer": False,
                        "scaler": False,
                        "ema": False,
                    },
                )
            checkpoint_sidecars.append(str(sidecar))
    summary = {
        "save_dir": str(save_dir),
        "manifest": str(final_manifest),
        "resolved_config": str(resolved_config),
        "checkpoint_sidecars": checkpoint_sidecars,
        "results_type": type(results).__name__,
    }
    (save_dir / "sparrow-result.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
