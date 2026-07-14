from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from sparrow_ovd.catalog import (
    CatalogError,
    aggregate_components,
    filter_protocols,
    get_protocol,
    load_catalog,
    validate_catalog,
)
from sparrow_ovd.cli import build_parser


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def test_catalog_covers_comparison_families_and_tasks(catalog):
    assert len(catalog["protocols"]) == 46
    assert len(filter_protocols(catalog, compared_by="Grounding-DINO")) == 13
    assert len(filter_protocols(catalog, compared_by="DINO-X")) == 25
    assert len(filter_protocols(catalog, compared_by="YOLO26")) == 8

    dinox_tasks = {item["task"] for item in filter_protocols(catalog, compared_by="DINO-X")}
    assert {
        "object_detection",
        "instance_segmentation",
        "visual_prompt_counting",
        "human_pose",
        "hand_pose",
        "region_recognition",
        "region_captioning",
    } <= dinox_tasks


def test_protocol_distinctions_and_limitations_are_explicit(catalog):
    yolo_ids = {item["id"] for item in filter_protocols(catalog, compared_by="YOLOE-26")}
    assert {
        "yoloe26-lvis-v1-minival-box-text-e2e-fixed-ap",
        "yoloe26-lvis-v1-minival-box-text-nms-fixed-ap",
        "yoloe26-lvis-v1-minival-box-visual-e2e-fixed-ap",
        "yoloe26-lvis-v1-minival-box-visual-nms-fixed-ap",
        "yoloe26-lvis-v1-minival-box-prompt-free-e2e-fixed-ap",
        "yoloe26-lvis-v1-minival-box-prompt-free-nms-fixed-ap",
        "yoloe26-lvis-v1-val-mask-text-standard-ap",
        "yoloe26-lvis-v1-val-mask-visual-standard-ap",
    } == yolo_ids

    mask = get_protocol(catalog, "yoloe26-lvis-v1-val-mask-text-standard-ap")
    assert mask["evaluation"]["inference_path"] == "source_not_specified_e2e_or_nms"
    assert mask["support"]["protocol_reproducibility"] == "partial"

    few_shot = get_protocol(catalog, "gdino15-odinw-unspecified-box-1-shot")
    assert few_shot["dataset"]["name"] == "ODinW-unspecified"
    assert few_shot["evaluation"]["seed_values"] is None
    assert few_shot["support"]["protocol_reproducibility"] == "unreproducible"


@pytest.mark.parametrize(
    ("protocol_id", "expected_count"),
    [
        ("gdino15-odinw35-box-zero-shot", 35),
        ("gdino15-odinw13-box-zero-shot", 13),
        ("dinox-pro-sginw25-mask-zero-shot", 25),
    ],
)
def test_component_suites_require_exact_membership(catalog, protocol_id, expected_count):
    protocol = get_protocol(catalog, protocol_id)
    aggregation = protocol["evaluation"]["aggregation"]
    components = aggregation["components"]
    assert aggregation["require_complete"] is True
    assert len(components) == expected_count

    scores = {
        component: {aggregation["input_metric"]: float(index)}
        for index, component in enumerate(components)
    }
    assert aggregate_components(protocol, scores) == pytest.approx((expected_count - 1) / 2)

    scores.pop(components[-1])
    with pytest.raises(CatalogError, match="incomplete component results"):
        aggregate_components(protocol, scores)


def test_odinw35_uses_manifest_membership_not_directory_listing(catalog):
    protocol = get_protocol(catalog, "gdino15-odinw35-box-zero-shot")
    components = set(protocol["evaluation"]["aggregation"]["components"])
    assert "plantdoc_416x416" in components
    assert "plantdoc_100x100" not in components
    assert "Raccoon_Raccoon.v2-raw.coco" in components

    scores = {component: 1.0 for component in components}
    scores["not-a-component"] = 1.0
    with pytest.raises(CatalogError, match="unexpected component results"):
        aggregate_components(protocol, scores)


def test_filter_combines_alias_task_dataset_and_support(catalog):
    records = filter_protocols(
        catalog,
        compared_by="dino x",
        task="region-captioning",
        dataset="visual_genome",
        support="not-implemented",
    )
    assert {record["id"] for record in records} == {
        "dinox-pro-visual-genome-region-caption-zero-shot",
        "dinox-pro-visual-genome-region-caption-finetuned",
    }


def test_validation_rejects_unknown_keys_and_duplicate_ids(catalog):
    unknown = deepcopy(catalog)
    unknown["protocols"][0]["typo"] = True
    with pytest.raises(CatalogError, match="unknown keys: typo"):
        validate_catalog(unknown)

    duplicate = deepcopy(catalog)
    duplicate["protocols"][1]["id"] = duplicate["protocols"][0]["id"]
    with pytest.raises(CatalogError, match="duplicate protocol id"):
        validate_catalog(duplicate)


def test_loader_rejects_duplicate_yaml_keys(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("schema_version: 1\nschema_version: 1\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="duplicate key"):
        load_catalog(path)


def test_original_benchmark_matrix_entry_point_remains_compatible():
    root = Path(__file__).resolve().parents[1]
    catalog = load_catalog(root / "configs/datasets/benchmark_matrix.yaml")
    assert len(catalog["protocols"]) == 46
    args = build_parser().parse_args(["catalog", "--compared_by", "DINO-X"])
    assert args.compared_by == "DINO-X"


def test_get_protocol_rejects_unknown_id(catalog):
    with pytest.raises(CatalogError, match="unknown benchmark protocol"):
        get_protocol(catalog, "does-not-exist")
