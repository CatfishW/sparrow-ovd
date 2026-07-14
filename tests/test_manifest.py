import json
from pathlib import Path
from unittest.mock import patch

from sparrow_ovd.manifest import (
    collect_data_evidence,
    validate_checkpoint_provenance,
    validate_resumable_checkpoint,
    write_checkpoint_provenance,
)


def _spec() -> dict:
    return {
        "name": "producer",
        "family": "yolo",
        "model": {"architecture": "yolo26n.yaml"},
        "data": "coco8.yaml",
        "train": {},
    }


def test_checkpoint_provenance_requires_clean_matching_source_commit(tmp_path: Path) -> None:
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint")
    spec = _spec()
    evidence = collect_data_evidence(spec, spec["data"])
    source = {"commit": "abc123", "dirty": False, "changed_files": []}
    with patch("sparrow_ovd.manifest.git_state", return_value=source):
        sidecar = write_checkpoint_provenance(
            checkpoint,
            spec=spec,
            root=tmp_path,
            resolved_data=spec["data"],
            data_evidence=evidence,
        )

    valid, _ = validate_checkpoint_provenance(checkpoint, expected_git_commit="abc123")
    assert valid
    valid, detail = validate_checkpoint_provenance(checkpoint, expected_git_commit="different")
    assert not valid
    assert "source commit" in detail

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["git"]["dirty"] = True
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    valid, detail = validate_checkpoint_provenance(checkpoint)
    assert not valid
    assert "dirty source tree" in detail


def test_resume_state_rejects_checkpoint_at_final_configured_epoch(tmp_path: Path) -> None:
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint")
    spec = _spec()
    evidence = collect_data_evidence(spec, spec["data"])
    source = {"commit": "abc123", "dirty": False, "changed_files": []}
    with patch("sparrow_ovd.manifest.git_state", return_value=source):
        write_checkpoint_provenance(
            checkpoint,
            spec=spec,
            root=tmp_path,
            resolved_data=spec["data"],
            data_evidence=evidence,
            resume_state={
                "resumable": True,
                "reason": "complete trainer state",
                "epoch": 1,
                "total_epochs": 2,
                "optimizer": True,
                "scaler": True,
                "ema": True,
            },
        )
    valid, detail = validate_resumable_checkpoint(checkpoint, total_epochs=2)
    assert not valid
    assert "already reached" in detail
    valid, detail = validate_checkpoint_provenance(checkpoint, required_completed_epochs=2)
    assert not valid
    assert "did not complete" in detail

    sidecar = checkpoint.with_suffix(".pt.provenance.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["resume"]["resumable"] = False
    payload["resume"]["reason"] = "training finalized"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    valid, _ = validate_checkpoint_provenance(checkpoint, required_completed_epochs=2)
    assert valid
