"""Importable provenance-aware trainers that survive Ultralytics DDP spawning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ultralytics.models.yolo import yoloe
from ultralytics.models.yolo.detect import DetectionTrainer

from .manifest import write_checkpoint_provenance

CONTRACT_ENV = "SPARROW_PROVENANCE_CONTRACT"


def checkpoint_resume_state(trainer: Any, *, allow_resume: bool) -> dict[str, Any]:
    """Attest trainer state without deserializing the pickle checkpoint later."""

    epoch = int(getattr(trainer, "epoch", -1))
    total_epochs = int(getattr(trainer, "epochs", 0))
    state = {
        "epoch": epoch,
        "total_epochs": total_epochs,
        "optimizer": getattr(trainer, "optimizer", None) is not None,
        "scaler": getattr(trainer, "scaler", None) is not None,
        "ema": getattr(trainer, "ema", None) is not None,
    }
    if not allow_resume:
        state.update({"optimizer": False, "scaler": False, "ema": False})
    complete = epoch < 0 or total_epochs < 1 or epoch + 1 >= total_epochs
    missing = [key for key in ("optimizer", "scaler", "ema") if not state[key]]
    state["resumable"] = bool(allow_resume and not complete and not missing)
    if not allow_resume:
        state["reason"] = "training finalized and checkpoint stripped for inference"
    elif complete:
        state["reason"] = "checkpoint already reached the configured training budget"
    elif missing:
        state["reason"] = "checkpoint lacks trainer state: " + ", ".join(missing)
    else:
        state["reason"] = "checkpoint contains complete trainer state"
    return state


def refresh_checkpoint_sidecars(trainer: Any, *, allow_resume: bool = True) -> list[Path]:
    """Refresh sidecars immediately after rank zero writes a checkpoint."""

    contract_path = os.environ.get(CONTRACT_ENV)
    if not contract_path:
        raise RuntimeError(f"{CONTRACT_ENV} is required by SPARROW trainers")
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    if contract.get("schema_version") != 1:
        raise RuntimeError("invalid SPARROW checkpoint contract")
    written: list[Path] = []
    for attribute in ("last", "best"):
        checkpoint = Path(getattr(trainer, attribute, ""))
        if checkpoint.is_file():
            written.append(
                write_checkpoint_provenance(
                    checkpoint,
                    spec=contract["spec"],
                    root=Path(contract["repository_root"]),
                    resolved_data=contract["resolved_data"],
                    data_evidence=contract["data_evidence"],
                    resume_state=checkpoint_resume_state(trainer, allow_resume=allow_resume),
                )
            )
    return written


class ProvenanceCheckpointMixin:
    """Write a hash-bound sidecar as part of every successful model save."""

    def save_model(self):
        saved = super().save_model()
        if saved:
            refresh_checkpoint_sidecars(self, allow_resume=True)
        return saved

    def final_eval(self):
        try:
            return super().final_eval()
        finally:
            refresh_checkpoint_sidecars(self, allow_resume=False)


class SparrowDetectionTrainer(ProvenanceCheckpointMixin, DetectionTrainer):
    """Detection trainer with atomic per-checkpoint provenance."""


_YOLOE_BASE_NAMES = (
    "YOLOEPEFreeTrainer",
    "YOLOEPESegTrainer",
    "YOLOEPETrainer",
    "YOLOESegTrainer",
    "YOLOESegTrainerFromScratch",
    "YOLOESegVPTrainer",
    "YOLOETrainer",
    "YOLOETrainerFromScratch",
    "YOLOEVPTrainer",
)

TRAINERS: dict[str, type] = {}
for _base_name in _YOLOE_BASE_NAMES:
    _class_name = "Sparrow" + _base_name
    _trainer = type(
        _class_name,
        (ProvenanceCheckpointMixin, getattr(yoloe, _base_name)),
        {"__module__": __name__, "__doc__": "YOLOE trainer with checkpoint provenance."},
    )
    globals()[_class_name] = _trainer
    TRAINERS[_base_name] = _trainer


def get_trainer(name: str | None, family: str) -> type:
    """Return the importable trainer class for a resolved experiment."""

    if family == "yolo" and name is None:
        return SparrowDetectionTrainer
    if family == "yoloe" and name in TRAINERS:
        return TRAINERS[name]
    raise ValueError(f"unsupported provenance trainer: family={family!r}, name={name!r}")


__all__ = [
    "CONTRACT_ENV",
    "SparrowDetectionTrainer",
    "checkpoint_resume_state",
    "get_trainer",
    "refresh_checkpoint_sidecars",
]
