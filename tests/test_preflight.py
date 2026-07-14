import json
from pathlib import Path
from unittest.mock import patch

import yaml

from sparrow_ovd.config import apply_overrides, load_config
from sparrow_ovd.manifest import (
    collect_data_evidence,
    sha256_file,
    write_checkpoint_provenance,
)
from sparrow_ovd.preflight import run_preflight
from sparrow_ovd.training import build_plan


def test_preflight_reports_missing_dataset(tmp_path: Path) -> None:
    spec = {
        "name": "test",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {},
        "requirements": {
            "dataset_paths": [{"label": "missing", "path": str(tmp_path / "nope")}],
            "min_gpus": 0,
            "run_root": str(tmp_path),
            "ultralytics_version": "8.4.95",
        },
        "_source": str(tmp_path / "config.yaml"),
    }
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        report = run_preflight(spec)
    assert not report.ok
    assert any(
        check.name == "dataset:missing" and check.status == "fail" for check in report.checks
    )


def test_preflight_rejects_dataset_tree_above_maximum_count(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    for index in range(3):
        (image_root / f"{index}.jpg").write_bytes(b"image")
    spec = {
        "name": "dataset-maximum",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"device": "cpu", "project": str(tmp_path / "runs")},
        "requirements": {
            "dataset_paths": [
                {
                    "label": "bounded images",
                    "path": str(image_root),
                    "kind": "dir",
                    "min_entries": 1,
                    "max_entries": 2,
                    "glob": "**/*",
                }
            ],
            "min_gpus": 0,
            "run_root": str(tmp_path),
            "ultralytics_version": "8.4.95",
        },
        "_source": str(tmp_path / "config.yaml"),
    }
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        report = run_preflight(spec, plan=build_plan(spec))
    assert not report.ok
    assert any(
        check.name == "dataset:bounded images"
        and check.status == "fail"
        and "exceeds 2" in check.detail
        for check in report.checks
    )


def test_preflight_samples_first_nonempty_yolo_label(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "000-empty.txt").write_text("", encoding="utf-8")
    (labels / "001-object.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    spec = {
        "name": "background-labels",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"device": "cpu", "project": str(tmp_path / "runs")},
        "requirements": {
            "dataset_paths": [
                {
                    "label": "labels with backgrounds",
                    "path": str(labels),
                    "kind": "dir",
                    "min_entries": 2,
                    "glob": "**/*.txt",
                    "sample_yolo_label": True,
                }
            ],
            "min_gpus": 0,
            "run_root": str(tmp_path),
            "ultralytics_version": "8.4.95",
        },
        "_source": str(tmp_path / "config.yaml"),
    }
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        report = run_preflight(spec, plan=build_plan(spec))
    check = next(item for item in report.checks if item.name == "dataset:labels with backgrounds")
    assert check.status == "pass"


def test_preflight_checks_the_configured_gpu_indices() -> None:
    spec = {
        "name": "gpu-test",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"device": "1"},
        "requirements": {
            "min_gpus": 1,
            "min_free_gpu_memory_gb": 4,
            "run_root": "/tmp",
            "ultralytics_version": "8.4.95",
        },
        "_source": "/tmp/config.yaml",
    }
    rows = [
        {
            "index": 0,
            "name": "GPU0",
            "memory_total_mb": 48000,
            "memory_free_mb": 47000,
            "utilization_percent": 0,
        },
        {
            "index": 1,
            "name": "GPU1",
            "memory_total_mb": 48000,
            "memory_free_mb": 1000,
            "utilization_percent": 100,
        },
    ]
    with (
        patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"),
        patch("sparrow_ovd.preflight._gpu_rows", return_value=rows),
    ):
        report = run_preflight(spec, plan=build_plan(spec))
    assert not report.ok
    assert any(check.name == "gpu-memory" and check.status == "fail" for check in report.checks)


def test_consumer_rejects_checkpoint_from_overridden_producer_config(tmp_path: Path) -> None:
    producer_path = tmp_path / "producer.yaml"
    producer_payload = {
        "name": "producer",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"epochs": 10, "project": str(tmp_path / "runs")},
        "provenance": {"training_data": ["objects"], "excluded_data": ["COCO"]},
    }
    producer_path.write_text(yaml.safe_dump(producer_payload), encoding="utf-8")
    canonical = load_config(producer_path)
    undertrained = apply_overrides(canonical, ["train.epochs=1"])
    producer_plan = build_plan(undertrained)
    checkpoint = tmp_path / "undertrained.pt"
    checkpoint.write_bytes(b"checkpoint")
    write_checkpoint_provenance(
        checkpoint,
        spec=undertrained,
        root=tmp_path,
        resolved_data=producer_plan["arguments"]["data"],
        data_evidence=collect_data_evidence(undertrained, producer_plan["arguments"]["data"]),
    )
    consumer_path = tmp_path / "consumer.yaml"
    consumer_payload = {
        "name": "consumer",
        "family": "yolo",
        "model": {
            "architecture": "yolo26n.yaml",
            "weights": str(checkpoint),
            "weights_required": True,
            "provenance_required": True,
            "required_producer_experiment": "producer",
            "required_producer_config": "producer.yaml",
            "required_training_data": ["objects"],
            "required_excluded_data": ["COCO"],
        },
        "data": "coco8.yaml",
        "train": {"project": str(tmp_path / "consumer-runs")},
        "requirements": {
            "min_gpus": 0,
            "run_root": str(tmp_path),
            "ultralytics_version": "8.4.95",
        },
    }
    consumer_path.write_text(yaml.safe_dump(consumer_payload), encoding="utf-8")
    consumer = load_config(consumer_path)
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        report = run_preflight(consumer, plan=build_plan(consumer))
    assert not report.ok
    assert any(
        check.name == "weight-provenance"
        and check.status == "fail"
        and "configuration" in check.detail
        for check in report.checks
    )


def test_consumer_rejects_incomplete_canonical_producer(tmp_path: Path) -> None:
    producer_path = tmp_path / "producer.yaml"
    producer_path.write_text(
        yaml.safe_dump(
            {
                "name": "producer",
                "family": "yolo",
                "model": {"architecture": "yolo26n.yaml"},
                "data": "coco8.yaml",
                "train": {"epochs": 2, "project": str(tmp_path / "runs")},
            }
        ),
        encoding="utf-8",
    )
    producer = load_config(producer_path)
    producer_plan = build_plan(producer)
    checkpoint = tmp_path / "incomplete.pt"
    checkpoint.write_bytes(b"checkpoint")
    source = {"commit": "test-commit", "dirty": False, "changed_files": []}
    with patch("sparrow_ovd.manifest.git_state", return_value=source):
        write_checkpoint_provenance(
            checkpoint,
            spec=producer,
            root=tmp_path,
            resolved_data=producer_plan["arguments"]["data"],
            data_evidence=collect_data_evidence(producer, producer_plan["arguments"]["data"]),
            resume_state={
                "resumable": True,
                "reason": "mid-run checkpoint",
                "epoch": 0,
                "total_epochs": 2,
                "optimizer": True,
                "scaler": True,
                "ema": True,
            },
        )
    consumer_path = tmp_path / "consumer.yaml"
    consumer_path.write_text(
        yaml.safe_dump(
            {
                "name": "consumer",
                "family": "yolo",
                "model": {
                    "architecture": "yolo26n.yaml",
                    "weights": str(checkpoint),
                    "weights_required": True,
                    "provenance_required": True,
                    "required_producer_experiment": "producer",
                    "required_producer_config": "producer.yaml",
                    "required_producer_completed": True,
                },
                "data": "coco8.yaml",
                "train": {"project": str(tmp_path / "consumer-runs")},
                "requirements": {
                    "min_gpus": 0,
                    "run_root": str(tmp_path),
                    "ultralytics_version": "8.4.95",
                },
            }
        ),
        encoding="utf-8",
    )
    consumer = load_config(consumer_path)
    with (
        patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"),
        patch("sparrow_ovd.preflight.git_state", return_value=source),
    ):
        report = run_preflight(consumer, plan=build_plan(consumer))
    assert not report.ok
    assert any(
        check.name == "weight-provenance"
        and check.status == "fail"
        and "did not complete 2 epochs" in check.detail
        for check in report.checks
    )


def test_index_target_gate_requires_corresponding_yolo_labels(tmp_path: Path) -> None:
    data_root = tmp_path / "lvis"
    image = data_root / "images" / "val2017" / "0001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    index = data_root / "val.txt"
    index.write_text("images/val2017/0001.jpg\n", encoding="utf-8")
    spec = {
        "name": "lvis-label-gate",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"device": "cpu", "project": str(tmp_path / "runs")},
        "requirements": {
            "dataset_paths": [
                {
                    "label": "LVIS validation index",
                    "path": str(index),
                    "kind": "file",
                    "min_lines": 1,
                    "verify_index_targets": str(data_root),
                    "verify_yolo_labels": True,
                }
            ],
            "min_gpus": 0,
            "run_root": str(tmp_path),
            "ultralytics_version": "8.4.95",
        },
        "_source": str(tmp_path / "config.yaml"),
    }
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        missing_report = run_preflight(spec, plan=build_plan(spec))
    assert not missing_report.ok
    assert any(
        check.name == "dataset:LVIS validation index"
        and check.status == "fail"
        and "YOLO label is missing" in check.detail
        for check in missing_report.checks
    )

    label = data_root / "labels" / "val2017" / "0001.txt"
    label.parent.mkdir(parents=True)
    label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        complete_report = run_preflight(spec, plan=build_plan(spec))
    assert complete_report.ok


def test_manifest_artifact_must_be_the_file_consumed_by_trainer(tmp_path: Path) -> None:
    declared = tmp_path / "declared-no-coco.json"
    consumed = tmp_path / "consumed.json"
    declared.write_text('{"images": []}\n', encoding="utf-8")
    consumed.write_text('{"images": [{"source": "COCO"}]}\n', encoding="utf-8")
    manifest = tmp_path / "gqa.json"

    def write_manifest(artifact: Path) -> None:
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "dataset_id": "GQA",
                    "coco_images_excluded": True,
                    "artifacts": [
                        {
                            "role": "train_annotations",
                            "path": str(artifact),
                            "sha256": sha256_file(artifact),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    write_manifest(declared)
    spec = {
        "name": "artifact-binding",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {"device": "cpu", "project": str(tmp_path / "runs")},
        "requirements": {
            "dataset_manifests": [
                {
                    "label": "GQA",
                    "path": str(manifest),
                    "required": {"dataset_id": "GQA", "coco_images_excluded": True},
                    "required_artifact_roles": ["train_annotations"],
                    "artifact_bindings": {"train_annotations": str(consumed)},
                }
            ],
            "min_gpus": 0,
            "run_root": str(tmp_path),
            "ultralytics_version": "8.4.95",
        },
        "_source": str(tmp_path / "config.yaml"),
    }
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        mismatched_report = run_preflight(spec, plan=build_plan(spec))
    assert not mismatched_report.ok
    assert any(
        check.name == "dataset-manifest:GQA"
        and check.status == "fail"
        and "trainer uses" in check.detail
        for check in mismatched_report.checks
    )

    write_manifest(consumed)
    with patch("sparrow_ovd.preflight.importlib.metadata.version", return_value="8.4.95"):
        matched_report = run_preflight(spec, plan=build_plan(spec))
    assert matched_report.ok
