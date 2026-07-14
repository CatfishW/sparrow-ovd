from pathlib import Path

import pytest

from sparrow_ovd.config import ConfigError, apply_overrides, expand_environment, load_config

BASE_CONFIG = """
name: test-run
family: yolo
model:
  architecture: yolo26n.yaml
data: coco8.yaml
train:
  epochs: 1
"""


def test_environment_expansion_preserves_missing() -> None:
    value = {"a": "${FOUND}/x", "b": "${MISSING}", "c": "${MISSING:-fallback}"}
    assert expand_environment(value, {"FOUND": "/data"}) == {
        "a": "/data/x",
        "b": "${MISSING}",
        "c": "fallback",
    }


def test_load_and_override(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(BASE_CONFIG, encoding="utf-8")
    spec = apply_overrides(load_config(path), ["train.epochs=2", "train.amp=false"])
    assert spec["train"]["epochs"] == 2
    assert spec["train"]["amp"] is False


def test_invalid_config_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("name: missing-everything\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing required keys"):
        load_config(path)


def test_data_and_provenance_overrides_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(BASE_CONFIG, encoding="utf-8")
    spec = load_config(path)
    with pytest.raises(ConfigError, match="protected"):
        apply_overrides(spec, ["data=coco.yaml"])
    with pytest.raises(ConfigError, match="protected"):
        apply_overrides(spec, ["provenance.excluded_data=[COCO]"])
    for unsafe in (
        "train.resume=/tmp/arbitrary.pt",
        "train.pretrained=/tmp/coco.pt",
        "train.data=coco.yaml",
        "train.model=coco.pt",
        "train.project=/tmp/unchecked",
        "train.device=0",
    ):
        with pytest.raises(ConfigError, match="protected"):
            apply_overrides(spec, [unsafe])
