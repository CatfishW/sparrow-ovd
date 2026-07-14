"""Importable provenance-aware trainers that survive Ultralytics DDP spawning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ultralytics.data import GroundingDataset, YOLOConcatDataset, build_yolo_dataset
from ultralytics.models.yolo import yoloe
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .manifest import sha256_file, write_checkpoint_provenance

CONTRACT_ENV = "SPARROW_PROVENANCE_CONTRACT"

_OFFICIAL_GROUNDING_ANNOTATIONS = {
    "final_mixed_train_no_coco.json": {
        "sha256": "3097d08cdbe7469bdc07a7d71bfe4cc8ec230d7b5488c3609d93acdfb3a8a3a2",
        "instances": 3_681_344,
    },
    "final_flickr_separateGT_train.json": {
        "sha256": "00805253492afd77c066b7132612f8c5fb6a4d0f8bff6d593cbfec23e1aac173",
        "instances": 640_704,
    },
}


class SparrowGroundingDataset(GroundingDataset):
    """Grounding dataset with identities fixed to the reviewed public annotations."""

    def verify_labels(self, labels: list[dict[str, Any]]) -> None:
        """Verify official annotation identity before accepting its instance count.

        Ultralytics 8.4.95 expects 3,681,235 instances for the public GQA filename,
        while the reviewed GLIP artifact contains 3,681,344 after the package's own
        filtering. Binding the corrected count to the full file digest keeps this
        compatibility shim fail-closed instead of disabling upstream verification.
        """

        filename = Path(self.json_file).name
        expected = _OFFICIAL_GROUNDING_ANNOTATIONS.get(filename)
        if expected is None:
            super().verify_labels(labels)
            return

        actual_hash = sha256_file(self.json_file)
        if actual_hash != expected["sha256"]:
            raise AssertionError(
                f"'{self.json_file}' has SHA-256 {actual_hash}, expected {expected['sha256']}"
            )
        instance_count = sum(label["bboxes"].shape[0] for label in labels)
        if instance_count != expected["instances"]:
            raise AssertionError(
                f"'{self.json_file}' has {instance_count} instances, "
                f"expected {expected['instances']}."
            )


def _build_sparrow_grounding(
    cfg: Any,
    img_path: str,
    json_file: str,
    batch: int,
    *,
    stride: int,
    max_samples: int,
) -> SparrowGroundingDataset:
    """Build the pinned grounding dataset without changing Ultralytics globally."""

    return SparrowGroundingDataset(
        img_path=img_path,
        json_file=json_file,
        max_samples=max_samples,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=True,
        hyp=cfg,
        rect=cfg.rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=0.0,
        prefix=colorstr("train: "),
        task=cfg.task,
        classes=cfg.classes,
        fraction=cfg.fraction,
    )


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


class SparrowYOLOETrainerFromScratch(
    ProvenanceCheckpointMixin, yoloe.YOLOETrainerFromScratch
):
    """YOLOE trainer using hash-bound public grounding annotations."""

    def build_dataset(
        self,
        img_path: list[str | dict[str, str]] | str,
        mode: str = "train",
        batch: int | None = None,
    ) -> Any:
        """Build mixed training data with :class:`SparrowGroundingDataset`."""

        gs = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        if mode != "train":
            return build_yolo_dataset(
                self.args,
                img_path,
                batch,
                self.data,
                mode=mode,
                rect=False,
                stride=gs,
            )
        if isinstance(img_path, str):
            sources: list[str | dict[str, str]] = [img_path]
        else:
            sources = img_path
        resolved_batch = int(batch if batch is not None else self.args.batch)
        datasets = [
            build_yolo_dataset(
                self.args,
                source,
                resolved_batch,
                self.training_data[source],
                stride=gs,
                multi_modal=True,
            )
            if isinstance(source, str)
            else _build_sparrow_grounding(
                self.args,
                source["img_path"],
                source["json_file"],
                resolved_batch,
                stride=gs,
                max_samples=self.data["nc"],
            )
            for source in sources
        ]
        self.set_text_embeddings(datasets, resolved_batch)
        return YOLOConcatDataset(datasets) if len(datasets) > 1 else datasets[0]


_YOLOE_BASE_NAMES = (
    "YOLOEPEFreeTrainer",
    "YOLOEPESegTrainer",
    "YOLOEPETrainer",
    "YOLOESegTrainer",
    "YOLOESegTrainerFromScratch",
    "YOLOESegVPTrainer",
    "YOLOETrainer",
    "YOLOEVPTrainer",
)

TRAINERS: dict[str, type] = {
    "YOLOETrainerFromScratch": SparrowYOLOETrainerFromScratch,
}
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
    "SparrowGroundingDataset",
    "SparrowYOLOETrainerFromScratch",
    "checkpoint_resume_state",
    "get_trainer",
    "refresh_checkpoint_sidecars",
]
