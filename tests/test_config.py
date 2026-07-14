from pathlib import Path

import pytest

from sparrow_ovd.config import ConfigError, apply_overrides, expand_environment, load_config

ROOT = Path(__file__).resolve().parents[1]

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


def test_one_gpu_full_configs_bind_nano_producer_and_safe_device() -> None:
    stage1 = load_config(
        ROOT / "configs/train/01_yolo26n_objects365_1gpu_full.yaml", expand_env=False
    )
    stage2 = load_config(
        ROOT / "configs/train/02_yoloe26n_text_1gpu_full.yaml", expand_env=False
    )

    assert stage1["model"]["architecture"] == "yolo26n.yaml"
    assert stage1["train"]["epochs"] == 150
    assert stage1["train"]["batch"] == 8
    assert stage1["train"]["device"] == "1"
    assert stage1["requirements"]["min_gpus"] == 1
    assert stage2["model"]["architecture"] == "yoloe-26n.yaml"
    assert stage2["model"]["required_producer_experiment"] == stage1["name"]
    assert stage2["model"]["required_producer_config"].endswith(
        "01_yolo26n_objects365_1gpu_full.yaml"
    )
    assert stage2["train"]["epochs"] == 30
    assert stage2["train"]["batch"] == 8
    assert stage2["train"]["device"] == "1"
