import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from sparrow_ovd.config import load_config
from sparrow_ovd.manifest import collect_data_evidence, write_checkpoint_provenance
from sparrow_ovd.training import (
    TrainingError,
    build_plan,
    discover_resume_checkpoint,
    run_training,
)

ROOT = Path(__file__).resolve().parents[1]


def _resume_state(*, resumable: bool = True) -> dict:
    return {
        "resumable": resumable,
        "reason": "complete trainer state" if resumable else "checkpoint stripped for inference",
        "epoch": 0 if resumable else -1,
        "total_epochs": 2,
        "optimizer": resumable,
        "scaler": resumable,
        "ema": resumable,
    }


def _write_config(path: Path, project: Path) -> Path:
    payload = {
        "name": "smoke",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"epochs": 1, "project": str(project)},
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_build_plan_has_reproducible_defaults(tmp_path: Path) -> None:
    spec = load_config(_write_config(tmp_path / "config.yaml", tmp_path / "runs"))
    plan = build_plan(spec)
    assert plan["family"] == "yolo"
    assert plan["arguments"]["seed"] == 0
    assert plan["arguments"]["deterministic"] is True
    assert plan["arguments"]["data"] == "coco8.yaml"


def test_resume_discovers_newest_checkpoint(tmp_path: Path) -> None:
    spec = load_config(_write_config(tmp_path / "config.yaml", tmp_path / "runs"))
    spec["train"]["epochs"] = 2
    first = tmp_path / "runs" / "smoke" / "weights" / "last.pt"
    second = tmp_path / "runs" / "smoke2" / "weights" / "last.pt"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"old")
    second.write_bytes(b"new")
    data = build_plan(spec)["arguments"]["data"]
    evidence = collect_data_evidence(spec, data)
    source = {"commit": "test-commit", "dirty": False, "changed_files": []}
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        patch("sparrow_ovd.manifest.git_state", return_value=source),
    ):
        monkeypatch.setattr("sparrow_ovd.training.git_state", lambda _root: source)
        write_checkpoint_provenance(
            first,
            spec=spec,
            root=tmp_path,
            resolved_data=data,
            data_evidence=evidence,
            resume_state=_resume_state(),
        )
        invalid_spec = dict(spec, name="different-experiment")
        write_checkpoint_provenance(
            second,
            spec=invalid_spec,
            root=tmp_path,
            resolved_data=data,
            data_evidence=evidence,
            resume_state=_resume_state(),
        )
        assert discover_resume_checkpoint(spec) == first
        with pytest.raises(TrainingError, match="producer experiment"):
            build_plan(spec, resume=str(second))


def test_resume_rejects_completed_stripped_checkpoint(tmp_path: Path) -> None:
    spec = load_config(_write_config(tmp_path / "config.yaml", tmp_path / "runs"))
    spec["train"]["epochs"] = 2
    checkpoint = tmp_path / "runs" / "smoke" / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"stripped")
    data = build_plan(spec)["arguments"]["data"]
    evidence = collect_data_evidence(spec, data)
    source = {"commit": "test-commit", "dirty": False, "changed_files": []}
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        patch("sparrow_ovd.manifest.git_state", return_value=source),
    ):
        monkeypatch.setattr("sparrow_ovd.training.git_state", lambda _root: source)
        write_checkpoint_provenance(
            checkpoint,
            spec=spec,
            root=tmp_path,
            resolved_data=data,
            data_evidence=evidence,
            resume_state=_resume_state(resumable=False),
        )
        assert discover_resume_checkpoint(spec) is None
        with pytest.raises(TrainingError, match="stripped"):
            build_plan(spec, resume=str(checkpoint))


def test_local_yolo_descriptor_remains_a_path(tmp_path: Path) -> None:
    descriptor = tmp_path / "dataset.yaml"
    descriptor.write_text("path: data\ntrain: images/train\nval: images/val\nnames: [thing]\n")
    config = _write_config(tmp_path / "config.yaml", tmp_path / "runs")
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["data"] = "dataset.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    plan = build_plan(load_config(config))
    assert plan["arguments"]["data"] == str(descriptor.resolve())
    assert plan["data_evidence"]["dataset_descriptors"][0]["sha256"]


def test_pinned_ultralytics_resolves_both_stages_under_configured_data_root(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "datasets"
    for relative in (
        "Objects365-v1/images/train",
        "Objects365-v1/images/val",
        "Objects365-v1/labels/train",
        "Objects365-v1/labels/val",
        "lvis",
    ):
        (data_root / relative).mkdir(parents=True)
    for name in ("train.txt", "val.txt", "minival.txt"):
        (data_root / "lvis" / name).write_text("placeholder.jpg\n", encoding="utf-8")
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "SPARROW_DATA_ROOT": str(data_root),
            "SPARROW_RUN_ROOT": str(tmp_path / "runs"),
            "SPARROW_OBJECTS365_WEIGHTS": str(tmp_path / "best.pt"),
            "SPARROW_MOBILECLIP2_WEIGHTS": str(tmp_path / "mobileclip2_b.ts"),
        }
    )
    code = f"""
from pathlib import Path
from sparrow_ovd.config import load_config
from sparrow_ovd.training import _configure_ultralytics, build_plan

root = Path({str(ROOT)!r})
stage1 = load_config(root / 'configs/train/01_yolo26s_objects365.yaml')
plan1 = build_plan(stage1)
_configure_ultralytics(stage1, Path({str(tmp_path / "provenance")!r}))
from ultralytics.data.utils import check_det_dataset
data1 = check_det_dataset(plan1['arguments']['data'], autodownload=False)
assert data1['path'] == Path({str(data_root / "Objects365-v1")!r})

stage2 = load_config(root / 'configs/train/02_yoloe26s_text.yaml')
plan2 = build_plan(stage2)
for reference in plan2['arguments']['data']['train']['yolo_data']:
    checked = check_det_dataset(reference, autodownload=False)
    assert checked['path'] == Path({str(data_root / "Objects365-v1")!r})
for reference in plan2['arguments']['data']['val']['yolo_data']:
    checked = check_det_dataset(reference, autodownload=False)
    assert checked['path'] == Path({str(data_root / "lvis")!r})
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr


def test_run_training_writes_bound_checkpoint_sidecars(tmp_path: Path, monkeypatch) -> None:
    spec = load_config(_write_config(tmp_path / "config.yaml", tmp_path / "runs"))

    class FakeModel:
        def __init__(self, _source):
            self.trainer = None

        def load(self, _weights):
            return self

        def train(self, **arguments):
            save_dir = Path(arguments["project"]) / arguments["name"]
            weights = save_dir / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"best")
            (weights / "last.pt").write_bytes(b"last")
            self.trainer = types.SimpleNamespace(save_dir=save_dir)
            return types.SimpleNamespace()

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeModel
    fake_ultralytics.YOLOE = FakeModel
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    monkeypatch.setattr("sparrow_ovd.training._resolve_trainer", lambda _name, _family: object)
    monkeypatch.delenv("SPARROW_DATA_ROOT", raising=False)
    monkeypatch.delenv("SPARROW_MOBILECLIP2_WEIGHTS", raising=False)
    summary = run_training(spec, plan=build_plan(spec))
    sidecar = Path(summary["checkpoint_sidecars"][0])
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["config_sha256"]
    assert payload["resolved_data_sha256"]
    assert payload["data_evidence_sha256"]
    assert payload["resume"]["resumable"] is False


def test_run_training_preserves_ddp_child_completion_attestation(
    tmp_path: Path, monkeypatch
) -> None:
    spec = load_config(_write_config(tmp_path / "config.yaml", tmp_path / "runs"))
    spec["train"].update({"epochs": 2, "device": "0,1"})
    plan = build_plan(spec)

    class FakeDDPModel:
        def __init__(self, _source):
            self.trainer = None

        def load(self, _weights):
            return self

        def train(self, **arguments):
            save_dir = Path(arguments["project"]) / arguments["name"]
            weights = save_dir / "weights"
            weights.mkdir(parents=True)
            for name in ("best.pt", "last.pt"):
                checkpoint = weights / name
                checkpoint.write_bytes(name.encode())
                write_checkpoint_provenance(
                    checkpoint,
                    spec=spec,
                    root=ROOT,
                    resolved_data=plan["arguments"]["data"],
                    data_evidence=plan["data_evidence"],
                    resume_state={
                        "resumable": False,
                        "reason": "training finalized in rank zero",
                        "epoch": 1,
                        "total_epochs": 2,
                        "optimizer": False,
                        "scaler": False,
                        "ema": False,
                    },
                )
            # Ultralytics' parent DDP trainer has a save_dir but no child epoch.
            self.trainer = types.SimpleNamespace(save_dir=save_dir)
            return types.SimpleNamespace()

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeDDPModel
    fake_ultralytics.YOLOE = FakeDDPModel
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    monkeypatch.setattr("sparrow_ovd.training._resolve_trainer", lambda _name, _family: object)
    monkeypatch.delenv("SPARROW_DATA_ROOT", raising=False)
    monkeypatch.delenv("SPARROW_MOBILECLIP2_WEIGHTS", raising=False)
    summary = run_training(spec, plan=plan)
    payload = json.loads(Path(summary["checkpoint_sidecars"][0]).read_text(encoding="utf-8"))
    assert payload["resume"]["epoch"] == 1
    assert payload["resume"]["reason"] == "training finalized in rank zero"


def test_checkpoint_sidecar_is_written_inside_save_path_before_interruption(
    tmp_path: Path, monkeypatch
) -> None:
    from sparrow_ovd.trainers import CONTRACT_ENV, ProvenanceCheckpointMixin

    spec = load_config(_write_config(tmp_path / "config.yaml", tmp_path / "runs"))
    spec["train"]["epochs"] = 2
    plan = build_plan(spec)
    evidence = collect_data_evidence(spec, plan["arguments"]["data"])
    contract = {
        "schema_version": 1,
        "repository_root": str(ROOT),
        "spec": {key: value for key, value in spec.items() if not key.startswith("_")},
        "resolved_data": plan["arguments"]["data"],
        "data_evidence": evidence,
    }
    contract_path = tmp_path / "checkpoint-contract.json"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    monkeypatch.setenv(CONTRACT_ENV, str(contract_path))

    class FakeBaseTrainer:
        last = tmp_path / "weights" / "last.pt"
        best = tmp_path / "weights" / "best.pt"
        epoch = 0
        epochs = 2
        optimizer = object()
        scaler = object()
        ema = object()

        def save_model(self):
            self.last.parent.mkdir(parents=True)
            self.last.write_bytes(b"resumable")
            return True

        def final_eval(self):
            return None

    class FakeTrainer(ProvenanceCheckpointMixin, FakeBaseTrainer):
        pass

    trainer = FakeTrainer()
    trainer.save_model()
    sidecar = FakeBaseTrainer.last.with_suffix(".pt.provenance.json")
    assert sidecar.is_file()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["sha256"]
    assert payload["resume"]["resumable"] is True
    trainer.final_eval()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["resume"]["resumable"] is False
    assert payload["resume"]["optimizer"] is False
    assert not list(sidecar.parent.glob(".*.tmp-*"))


def test_yoloe_provenance_trainer_is_importable_by_ddp_worker() -> None:
    from sparrow_ovd.trainers import TRAINERS, SparrowYOLOETrainerFromScratch

    trainer = TRAINERS["YOLOETrainerFromScratch"]
    assert trainer is SparrowYOLOETrainerFromScratch
    module = importlib.import_module(trainer.__module__)
    assert getattr(module, trainer.__name__) is trainer


def test_yoloe_from_scratch_uses_hash_bound_grounding_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sparrow_ovd.trainers as trainer_module

    trainer = object.__new__(trainer_module.SparrowYOLOETrainerFromScratch)
    trainer.model = None
    trainer.args = types.SimpleNamespace(batch=8)
    trainer.data = {"nc": 1_203}
    trainer.training_data = {"objects": {"names": {0: "object"}}}
    embedded: list[tuple[list[object], int]] = []
    trainer.set_text_embeddings = lambda datasets, batch: embedded.append((datasets, batch))

    monkeypatch.setattr(
        trainer_module,
        "build_yolo_dataset",
        lambda _args, source, _batch, _data, **_kwargs: ("yolo", source),
    )
    monkeypatch.setattr(
        trainer_module,
        "_build_sparrow_grounding",
        lambda _args, images, annotations, _batch, **_kwargs: (
            "grounding",
            images,
            annotations,
        ),
    )
    monkeypatch.setattr(trainer_module, "YOLOConcatDataset", lambda datasets: datasets)

    datasets = trainer.build_dataset(
        [
            "objects",
            {"img_path": "gqa/images", "json_file": "gqa/annotations.json"},
        ],
        batch=8,
    )
    assert datasets == [
        ("yolo", "objects"),
        ("grounding", "gqa/images", "gqa/annotations.json"),
    ]
    assert embedded == [(datasets, 8)]


@pytest.mark.parametrize(
    ("filename", "expected_hash", "expected_count", "upstream_count"),
    [
        (
            "final_mixed_train_no_coco.json",
            "3097d08cdbe7469bdc07a7d71bfe4cc8ec230d7b5488c3609d93acdfb3a8a3a2",
            3_681_344,
            3_681_235,
        ),
        (
            "final_flickr_separateGT_train.json",
            "00805253492afd77c066b7132612f8c5fb6a4d0f8bff6d593cbfec23e1aac173",
            640_704,
            640_704,
        ),
    ],
)
def test_grounding_dataset_binds_corrected_counts_to_official_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    expected_hash: str,
    expected_count: int,
    upstream_count: int,
) -> None:
    from ultralytics.data import GroundingDataset

    from sparrow_ovd.trainers import SparrowGroundingDataset

    class Boxes:
        shape = (expected_count, 4)

    labels = [{"bboxes": Boxes()}]
    annotation = tmp_path / filename
    annotation.write_text("reviewed fixture", encoding="utf-8")
    dataset = SparrowGroundingDataset.__new__(SparrowGroundingDataset)
    dataset.json_file = str(annotation)
    monkeypatch.setattr("sparrow_ovd.trainers.sha256_file", lambda _path: expected_hash)
    dataset.verify_labels(labels)

    if expected_count != upstream_count:
        upstream = GroundingDataset.__new__(GroundingDataset)
        upstream.json_file = str(annotation)
        with pytest.raises(AssertionError, match=str(upstream_count)):
            upstream.verify_labels(labels)


@pytest.mark.parametrize(
    ("filename", "expected_hash", "expected_count"),
    [
        (
            "final_mixed_train_no_coco.json",
            "3097d08cdbe7469bdc07a7d71bfe4cc8ec230d7b5488c3609d93acdfb3a8a3a2",
            3_681_344,
        ),
        (
            "final_flickr_separateGT_train.json",
            "00805253492afd77c066b7132612f8c5fb6a4d0f8bff6d593cbfec23e1aac173",
            640_704,
        ),
    ],
)
def test_grounding_dataset_rejects_wrong_hash_or_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    expected_hash: str,
    expected_count: int,
) -> None:
    from sparrow_ovd.trainers import SparrowGroundingDataset

    class CorrectBoxes:
        shape = (expected_count, 4)

    class WrongBoxes:
        shape = (expected_count - 1, 4)

    annotation = tmp_path / filename
    annotation.write_text("wrong fixture", encoding="utf-8")
    dataset = SparrowGroundingDataset.__new__(SparrowGroundingDataset)
    dataset.json_file = str(annotation)

    monkeypatch.setattr("sparrow_ovd.trainers.sha256_file", lambda _path: "0" * 64)
    with pytest.raises(AssertionError, match="SHA-256"):
        dataset.verify_labels([{"bboxes": CorrectBoxes()}])

    monkeypatch.setattr("sparrow_ovd.trainers.sha256_file", lambda _path: expected_hash)
    with pytest.raises(AssertionError, match=f"expected {expected_count}"):
        dataset.verify_labels([{"bboxes": WrongBoxes()}])
