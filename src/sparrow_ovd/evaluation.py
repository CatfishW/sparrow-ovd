"""Auditable bounding-box inference with official COCO and LVIS Fixed AP evaluation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import io
import json
import math
import platform
import re
import socket
import time
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import yaml

from .config import repository_root
from .manifest import (
    atomic_write_text,
    canonical_sha256,
    config_sha256,
    git_state,
    package_versions,
    sha256_file,
    validate_checkpoint_provenance,
)


class EvaluationError(RuntimeError):
    """Raised when an evaluation would be incomplete or non-comparable."""


@dataclass(frozen=True)
class PromptCategory:
    """One ordered model class mapped to an official dataset category id."""

    id: int
    name: str
    prompt: str


@dataclass(frozen=True)
class BBoxEvaluationRequest:
    """All inputs that affect a bounding-box evaluation run."""

    checkpoint: Path
    config: Path
    images: Path
    annotations: Path
    prompts: Path
    output: Path
    protocol: str | None = None
    protocol_manifest: Path | None = None
    inference_path: str = ""
    mobileclip2: Path | None = None
    mobileclip2_sha256: str = ""
    evaluator: str = ""
    imgsz: int = 640
    batch: int = 8
    device: str = "0"
    conf: float = 0.001
    iou: float = 0.7
    max_det: int | None = None
    half: bool = False
    overwrite: bool = False
    lvis_split: str | None = None


_COCO_STAT_NAMES = (
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR_1",
    "AR_10",
    "AR_100",
    "AR_small",
    "AR_medium",
    "AR_large",
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_COCO_IMAGE_SPLITS = {"train2017", "val2017", "test2017"}
_FIXED_AP_DETECTIONS_PER_CATEGORY = 10_000
_PINNED_LVIS_DATASET_YAML_SHA256 = (
    "c6fdd95728aa4c19ba5cbe5ca5a218b9b431b21e9e57bc8724f0ff2274878870"
)
_CLIP_REFERENCE = {
    "repository": "https://github.com/ultralytics/CLIP",
    "commit": "0fa238b2ba553fe76dc158348d8e34625e3e2470",
}
_LVIS_API_REFERENCE = {
    "repository": "https://github.com/lvis-dataset/lvis-api",
    "commit": "7d7f07def11da91f8b2710ce352c62a78fd5a7ad",
    "path": "lvis/eval.py",
    "source_sha256": "3c291e60e6b917d25060d00bc45a3e31d28a381566411ccdfddb583c6726d524",
}
_FIXED_AP_REFERENCE = {
    "repository": "https://github.com/achalddave/large-vocab-devil",
    "commit": "87dcb5e072914bce47c8c795312950e75c14d4cf",
    "path": "scripts/evaluate_ap_fixed.py",
    "source_sha256": "698dcae1ad4c78eaa4e274c3b6f8f522eb8a0dacd8f8264921090b6f0911cac8",
}
_YOLOE_FIXED_AP_REFERENCE = {
    "repository": "https://github.com/THU-MIG/yoloe",
    "commit": "40cd606cabdbe2b566d6f14a6b162c89206e9a1b",
    "path": "tools/eval_fixed_ap.py",
    "source_sha256": "1d671b9a54460650e22935243142b8086af84c8eabf16184ffd25cf6360ad69e",
}

_OFFICIAL_DATASET_IDENTITIES: dict[str, dict[str, Any]] = {
    "coco-val2017": {
        "dataset": {"name": "COCO", "version": "2017", "split": "val2017"},
        "evaluator": "coco",
        "lvis_split": None,
        "annotation_sha256": (
            "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
        ),
        "image_count": 5_000,
        "annotation_count": 36_781,
        "category_count": 80,
        "image_ids_sha256": (
            "da6fc732d63651c32997a20b8f1197813a923613f059986297c5ddd5c6325190"
        ),
        "category_ids_sha256": (
            "d4834f6228bfbd023e9fa80dec51cac27141fd4dee771bd799f10bdcfecb0a74"
        ),
        "prompt_protocol": "exact-annotation-category-names",
    },
    "lvis-v1-minival": {
        "dataset": {"name": "LVIS", "version": "v1", "split": "minival"},
        "evaluator": "lvis-fixed",
        "lvis_split": "v1-minival",
        "annotation_sha256": (
            "02301f6ccd89d1ee3d35112cb57d000c3396f34e4073066c90b2c1fbf47b55ce"
        ),
        "image_count": 4_809,
        "annotation_count": 50_672,
        "category_count": 1_203,
        "image_ids_sha256": (
            "f17d1b187b0e7261bf8fb02010d72610751112d9792ad2efa77f9846c0b6685c"
        ),
        "category_ids_sha256": (
            "b5ef0dd7759d73d8f239f13d4eccb252c6b89c43854775718f079ae3f53b331b"
        ),
        "prompt_protocol": "yoloe-lvis-v1-synonyms",
    },
    "lvis-v1-val": {
        "dataset": {"name": "LVIS", "version": "v1", "split": "val"},
        "evaluator": "lvis-fixed",
        "lvis_split": "v1-val",
        "annotation_sha256": (
            "2bf946b92c3037f53c172d80017f5b74ea035f00a21b20e0766b3b638b2363f9"
        ),
        "image_count": 19_809,
        "annotation_count": 244_707,
        "category_count": 1_203,
        "image_ids_sha256": (
            "0ab3b933062e140ef1999114827b234382e92459d33115ef8c0944347d8b8dfd"
        ),
        "category_ids_sha256": (
            "b5ef0dd7759d73d8f239f13d4eccb252c6b89c43854775718f079ae3f53b331b"
        ),
        "prompt_protocol": "yoloe-lvis-v1-synonyms",
    },
}

_BUILTIN_PROTOCOLS: dict[str, tuple[str, str]] = {
    "yoloe26-coco-val2017-box-text-e2e": ("coco-val2017", "e2e"),
    "yoloe26-coco-val2017-box-text-nms": ("coco-val2017", "nms"),
    "yoloe26-lvis-v1-minival-box-text-e2e-fixed-ap": ("lvis-v1-minival", "e2e"),
    "yoloe26-lvis-v1-minival-box-text-nms-fixed-ap": ("lvis-v1-minival", "nms"),
    "sparrow-yoloe26-lvis-v1-val-box-text-e2e-fixed-ap": ("lvis-v1-val", "e2e"),
    "sparrow-yoloe26-lvis-v1-val-box-text-nms-fixed-ap": ("lvis-v1-val", "nms"),
}


def _integer_id_digest(records: list[Any], *, label: str) -> str:
    ids: list[int] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise EvaluationError(f"annotation {label} {index} must be an object")
        value = record.get("id")
        if isinstance(value, bool) or not isinstance(value, int):
            raise EvaluationError(f"annotation {label} {index} id must be an integer")
        ids.append(value)
    if len(ids) != len(set(ids)):
        raise EvaluationError(f"annotation {label} ids must be unique")
    return canonical_sha256(sorted(ids))


def _annotation_identity(path: Path, annotations: dict[str, Any]) -> dict[str, Any]:
    return {
        "annotation_sha256": sha256_file(path),
        "image_count": len(annotations["images"]),
        "annotation_count": len(annotations["annotations"]),
        "category_count": len(annotations["categories"]),
        "image_ids_sha256": _integer_id_digest(annotations["images"], label="image"),
        "category_ids_sha256": _integer_id_digest(
            annotations["categories"], label="category"
        ),
    }


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise EvaluationError(f"{label} must be 64 lowercase hexadecimal characters")
    return value


def _load_custom_protocol_manifest(path: Path) -> dict[str, Any]:
    source = _require_file(path, "custom/ODinW benchmark protocol manifest")
    payload = _read_json(source, "custom/ODinW benchmark protocol manifest")
    if not isinstance(payload, dict):
        raise EvaluationError("custom/ODinW benchmark protocol manifest must be an object")
    required = {
        "schema_version",
        "protocol_id",
        "protocol_kind",
        "official_full_split",
        "dataset",
        "evaluation",
        "annotation_identity",
    }
    unknown = set(payload) - required
    missing = required - set(payload)
    if missing or unknown:
        raise EvaluationError(
            "custom/ODinW benchmark protocol manifest keys do not match schema; "
            f"missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    if payload.get("schema_version") != 1:
        raise EvaluationError("custom/ODinW benchmark protocol manifest schema_version must be 1")
    protocol_id = payload.get("protocol_id")
    if (
        not isinstance(protocol_id, str)
        or re.fullmatch(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", protocol_id) is None
    ):
        raise EvaluationError("custom/ODinW protocol_id must be a lowercase stable identifier")
    if payload.get("protocol_kind") not in {"custom", "odinw"}:
        raise EvaluationError("custom protocol_kind must be 'custom' or 'odinw'")
    if payload.get("official_full_split") is not False:
        raise EvaluationError(
            "custom/ODinW manifests cannot claim an official full split; use a pinned "
            "built-in official protocol"
        )

    dataset = payload.get("dataset")
    if not isinstance(dataset, dict) or set(dataset) != {"name", "version", "split"}:
        raise EvaluationError("custom protocol dataset must contain name, version, and split")
    if not all(isinstance(dataset[key], str) and dataset[key] for key in dataset):
        raise EvaluationError("custom protocol dataset fields must be non-empty strings")

    evaluation = payload.get("evaluation")
    evaluation_keys = {"evaluator", "inference_path", "max_detections", "prompt_protocol"}
    if not isinstance(evaluation, dict) or set(evaluation) != evaluation_keys:
        raise EvaluationError(
            "custom protocol evaluation must contain evaluator, inference_path, "
            "max_detections, and prompt_protocol"
        )
    if evaluation.get("evaluator") != "coco":
        raise EvaluationError("custom/ODinW manifests currently support only COCOeval bbox")
    if evaluation.get("inference_path") not in {"e2e", "nms"}:
        raise EvaluationError("custom protocol inference_path must be e2e or nms")
    max_detections = evaluation.get("max_detections")
    if (
        isinstance(max_detections, bool)
        or not isinstance(max_detections, int)
        or max_detections < 1
    ):
        raise EvaluationError("custom protocol max_detections must be a positive integer")
    prompt_protocol = evaluation.get("prompt_protocol")
    if not isinstance(prompt_protocol, str) or not prompt_protocol.strip():
        raise EvaluationError("custom protocol prompt_protocol must be a non-empty string")

    identity = payload.get("annotation_identity")
    identity_keys = {
        "annotation_sha256",
        "image_count",
        "annotation_count",
        "category_count",
        "image_ids_sha256",
        "category_ids_sha256",
    }
    if not isinstance(identity, dict) or set(identity) != identity_keys:
        raise EvaluationError(
            "custom protocol annotation_identity must bind hashes and all three counts"
        )
    for key in ("annotation_sha256", "image_ids_sha256", "category_ids_sha256"):
        _require_sha256(identity.get(key), f"custom protocol {key}")
    for key in ("image_count", "annotation_count", "category_count"):
        value = identity.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise EvaluationError(f"custom protocol {key} must be a non-negative integer")
    if identity["image_count"] < 1 or identity["category_count"] < 1:
        raise EvaluationError("custom protocol must contain at least one image and category")

    return {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "source": "custom-manifest",
        "protocol_manifest": str(source),
        "protocol_manifest_sha256": sha256_file(source),
        "protocol_kind": payload["protocol_kind"],
        "official_full_split": False,
        "dataset": dict(dataset),
        "evaluator": "coco",
        "lvis_split": None,
        "inference_path": evaluation["inference_path"],
        "max_detections": max_detections,
        "prompt_protocol": prompt_protocol,
        "annotation_identity": dict(identity),
    }


def _resolve_benchmark_protocol(request: BBoxEvaluationRequest) -> dict[str, Any]:
    if (request.protocol is None) == (request.protocol_manifest is None):
        raise EvaluationError(
            "select exactly one named --protocol or a bound --protocol-manifest"
        )
    if request.inference_path not in {"e2e", "nms"}:
        raise EvaluationError("--inference-path must be e2e or nms")
    if request.protocol_manifest is not None:
        protocol = _load_custom_protocol_manifest(request.protocol_manifest)
    else:
        protocol_id = str(request.protocol)
        definition = _BUILTIN_PROTOCOLS.get(protocol_id)
        if definition is None:
            raise EvaluationError(
                "unknown official YOLOE-26 benchmark protocol: " + protocol_id
            )
        dataset_id, inference_path = definition
        dataset_identity = _OFFICIAL_DATASET_IDENTITIES[dataset_id]
        protocol = {
            "schema_version": 1,
            "protocol_id": protocol_id,
            "source": "built-in-official",
            "protocol_manifest": None,
            "protocol_manifest_sha256": None,
            "protocol_kind": "official-yoloe26",
            "official_full_split": True,
            "dataset": dict(dataset_identity["dataset"]),
            "evaluator": dataset_identity["evaluator"],
            "lvis_split": dataset_identity["lvis_split"],
            "inference_path": inference_path,
            "max_detections": 300,
            "prompt_protocol": dataset_identity["prompt_protocol"],
            "annotation_identity": {
                key: dataset_identity[key]
                for key in (
                    "annotation_sha256",
                    "image_count",
                    "annotation_count",
                    "category_count",
                    "image_ids_sha256",
                    "category_ids_sha256",
                )
            },
        }
    if request.inference_path != protocol["inference_path"]:
        raise EvaluationError(
            f"--inference-path {request.inference_path!r} does not match protocol "
            f"{protocol['inference_path']!r}"
        )
    if request.max_det is not None and request.max_det != protocol["max_detections"]:
        raise EvaluationError(
            f"--max-det {request.max_det} does not match protocol-bound value "
            f"{protocol['max_detections']}"
        )
    protocol["identity_sha256"] = canonical_sha256(
        {key: value for key, value in protocol.items() if key != "protocol_manifest"}
    )
    return protocol


def _verify_annotation_protocol_identity(
    actual: dict[str, Any], protocol: dict[str, Any]
) -> None:
    expected = protocol["annotation_identity"]
    mismatches = {
        key: {"expected": expected[key], "actual": actual.get(key)}
        for key in expected
        if actual.get(key) != expected[key]
    }
    if mismatches:
        raise EvaluationError(
            f"annotation JSON does not match benchmark protocol {protocol['protocol_id']}: "
            + json.dumps(mismatches, sort_keys=True)
        )


def _artifact_names(evaluator: str) -> tuple[str, str, str]:
    if evaluator == "coco":
        return "predictions.coco.json", "metrics.coco.json", "evaluation-manifest.json"
    if evaluator == "lvis-fixed":
        return "predictions.lvis.json", "metrics.lvis-fixed.json", "evaluation-manifest.json"
    raise EvaluationError(f"unknown bbox evaluator: {evaluator}")


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise EvaluationError(f"could not read {label} {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise EvaluationError(f"{label} is not valid JSON: {path}: {error}") from error


def _require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise EvaluationError(f"{label} does not exist: {resolved}")
    return resolved


def _load_prompt_manifest_document(
    path: str | Path, *, expected_annotation_sha256: str | None = None
) -> tuple[list[PromptCategory], dict[str, Any] | None]:
    """Load a strict ordered category-to-prompt mapping."""

    source = _require_file(Path(path), "prompt manifest")
    payload = _read_json(source, "prompt manifest")
    if not isinstance(payload, dict):
        raise EvaluationError("prompt manifest must be a JSON object")
    unknown = set(payload) - {"schema_version", "categories", "description", "source"}
    if unknown:
        raise EvaluationError(
            "prompt manifest has unknown keys: " + ", ".join(sorted(unknown))
        )
    if payload.get("schema_version") != 1:
        raise EvaluationError("prompt manifest schema_version must be 1")
    records = payload.get("categories")
    if not isinstance(records, list) or not records:
        raise EvaluationError("prompt manifest categories must be a non-empty ordered list")

    source_metadata = payload.get("source")
    if source_metadata is not None:
        if not isinstance(source_metadata, dict):
            raise EvaluationError("prompt manifest source must be an object")
        source_unknown = set(source_metadata) - {
            "annotation_sha256",
            "category_count",
            "category_order",
            "dataset_yaml_sha256",
            "generator",
            "metadata_commit",
            "metadata_manifest_sha256",
            "prompt_protocol",
        }
        if source_unknown:
            raise EvaluationError(
                "prompt manifest source has unknown keys: "
                + ", ".join(sorted(source_unknown))
            )
        annotation_sha256 = source_metadata.get("annotation_sha256")
        if not isinstance(annotation_sha256, str) or not _SHA256_PATTERN.fullmatch(
            annotation_sha256
        ):
            raise EvaluationError("prompt manifest source annotation_sha256 is invalid")
        if source_metadata.get("category_count") != len(records):
            raise EvaluationError("prompt manifest source category_count does not match categories")
        if source_metadata.get("category_order") != "annotation-json-order":
            raise EvaluationError("prompt manifest source category_order is unsupported")
        generator = source_metadata.get("generator")
        if generator not in {
            "sparrow data-prepare-odinw35",
            "sparrow prompts-from-annotations",
            "sparrow prompts-from-dataset-yaml",
            "manual-reviewed",
        }:
            raise EvaluationError("prompt manifest source generator is unsupported")
        prompt_protocol = source_metadata.get("prompt_protocol")
        if prompt_protocol is not None and (
            not isinstance(prompt_protocol, str) or not prompt_protocol.strip()
        ):
            raise EvaluationError("prompt manifest source prompt_protocol is invalid")
        dataset_yaml_sha256 = source_metadata.get("dataset_yaml_sha256")
        if dataset_yaml_sha256 is not None and (
            not isinstance(dataset_yaml_sha256, str)
            or _SHA256_PATTERN.fullmatch(dataset_yaml_sha256) is None
        ):
            raise EvaluationError("prompt manifest source dataset_yaml_sha256 is invalid")
        metadata_commit = source_metadata.get("metadata_commit")
        metadata_manifest_sha256 = source_metadata.get("metadata_manifest_sha256")
        if generator == "sparrow data-prepare-odinw35":
            if (
                not isinstance(metadata_commit, str)
                or re.fullmatch(r"[0-9a-f]{40}", metadata_commit) is None
                or not isinstance(metadata_manifest_sha256, str)
                or _SHA256_PATTERN.fullmatch(metadata_manifest_sha256) is None
                or dataset_yaml_sha256 is None
            ):
                raise EvaluationError(
                    "ODinW prompt manifests must bind the metadata commit, _all.json, "
                    "and component YAML hashes"
                )
        elif metadata_commit is not None or metadata_manifest_sha256 is not None:
            raise EvaluationError(
                "prompt metadata commit fields require the ODinW preparation generator"
            )
        if (
            expected_annotation_sha256 is not None
            and annotation_sha256 != expected_annotation_sha256
        ):
            raise EvaluationError(
                "prompt manifest source hash does not match the evaluation annotation JSON"
            )

    allow_glip_whitespace = (
        isinstance(source_metadata, dict)
        and source_metadata.get("generator") == "sparrow data-prepare-odinw35"
    )
    categories: list[PromptCategory] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise EvaluationError(f"prompt category {index} must be an object")
        unknown = set(record) - {"id", "name", "prompt"}
        if unknown:
            raise EvaluationError(
                f"prompt category {index} has unknown keys: " + ", ".join(sorted(unknown))
            )
        category_id = record.get("id")
        name = record.get("name")
        prompt = record.get("prompt", name)
        if isinstance(category_id, bool) or not isinstance(category_id, int):
            raise EvaluationError(f"prompt category {index} id must be an integer")
        if not isinstance(name, str) or not name or (
            not allow_glip_whitespace and name.strip() != name
        ):
            raise EvaluationError(f"prompt category {index} name must be a trimmed string")
        if not isinstance(prompt, str) or not prompt or (
            not allow_glip_whitespace and prompt.strip() != prompt
        ):
            raise EvaluationError(f"prompt category {index} prompt must be a trimmed string")
        categories.append(PromptCategory(category_id, name, prompt))

    ids = [category.id for category in categories]
    names = [category.name for category in categories]
    prompts = [category.prompt for category in categories]
    if len(ids) != len(set(ids)):
        raise EvaluationError("prompt category ids must be unique")
    if len(names) != len(set(names)):
        raise EvaluationError("prompt category names must be unique")
    if len(prompts) != len(set(prompts)):
        raise EvaluationError("model prompt strings must be unique")
    return categories, source_metadata


def load_prompt_manifest(
    path: str | Path, *, expected_annotation_sha256: str | None = None
) -> list[PromptCategory]:
    """Load the ordered categories while preserving the original public helper API."""

    categories, _ = _load_prompt_manifest_document(
        path, expected_annotation_sha256=expected_annotation_sha256
    )
    return categories


def _load_annotations(path: Path) -> dict[str, Any]:
    payload = _read_json(path, "annotation JSON")
    if not isinstance(payload, dict):
        raise EvaluationError("annotation JSON must be an object")
    for key in ("images", "annotations", "categories"):
        if not isinstance(payload.get(key), list):
            raise EvaluationError(f"annotation JSON {key!r} must be a list")
    if not payload["images"]:
        raise EvaluationError("annotation JSON contains no images")
    if not payload["categories"]:
        raise EvaluationError("annotation JSON contains no categories")
    return payload


def prompts_from_annotations(
    annotations_path: str | Path,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write an ordered schema-v1 prompt manifest from annotation category names."""

    annotations_source = _require_file(Path(annotations_path), "annotation JSON")
    annotations = _load_annotations(annotations_source)
    categories: list[PromptCategory] = []
    for index, record in enumerate(annotations["categories"]):
        if not isinstance(record, dict):
            raise EvaluationError(f"annotation category {index} must be an object")
        category_id = record.get("id")
        name = record.get("name")
        if isinstance(category_id, bool) or not isinstance(category_id, int):
            raise EvaluationError(f"annotation category {index} id must be an integer")
        if not isinstance(name, str) or not name or name.strip() != name:
            raise EvaluationError(f"annotation category {index} name must be a trimmed string")
        categories.append(PromptCategory(category_id, name, name))
    _validate_prompt_categories(categories, annotations)
    if len({category.name for category in categories}) != len(categories):
        raise EvaluationError("annotation category names must be unique model prompts")
    prompts = [asdict(category) for category in categories]
    prompt_protocol = (
        "lvis-exact-annotation-names-ablation"
        if _looks_like_lvis(annotations)
        else "exact-annotation-category-names"
    )
    payload = {
        "schema_version": 1,
        "description": "Exact annotation category names in source JSON order.",
        "source": {
            "annotation_sha256": sha256_file(annotations_source),
            "category_count": len(prompts),
            "category_order": "annotation-json-order",
            "generator": "sparrow prompts-from-annotations",
            "prompt_protocol": prompt_protocol,
        },
        "categories": prompts,
    }
    output = Path(output_path).expanduser().resolve()
    if output.exists() and not overwrite:
        raise EvaluationError(f"prompt manifest already exists; use --overwrite: {output}")
    if output.exists() and not output.is_file():
        raise EvaluationError(f"prompt manifest output is not a file: {output}")
    atomic_write_text(output, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return {
        "prompt_manifest": str(output),
        "prompt_manifest_sha256": sha256_file(output),
        "annotation_sha256": payload["source"]["annotation_sha256"],
        "category_count": len(prompts),
        "prompt_protocol": payload["source"]["prompt_protocol"],
    }


def prompts_from_dataset_yaml(
    annotations_path: str | Path,
    dataset_yaml_path: str | Path,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate the pinned YOLOE LVIS synonym prompts from its dataset YAML."""

    annotations_source = _require_file(Path(annotations_path), "annotation JSON")
    annotations = _load_annotations(annotations_source)
    dataset_yaml = _require_file(Path(dataset_yaml_path), "pinned YOLOE LVIS dataset YAML")
    dataset_yaml_sha256 = sha256_file(dataset_yaml)
    if dataset_yaml_sha256 != _PINNED_LVIS_DATASET_YAML_SHA256:
        raise EvaluationError(
            "dataset YAML does not match the pinned YOLOE LVIS synonym mapping"
        )
    try:
        dataset_payload = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise EvaluationError(f"could not parse pinned dataset YAML: {error}") from error
    names = dataset_payload.get("names") if isinstance(dataset_payload, dict) else None
    expected_keys = set(range(1_203))
    if (
        not isinstance(names, dict)
        or set(names) != expected_keys
        or any(not isinstance(value, str) or not value.strip() for value in names.values())
    ):
        raise EvaluationError("pinned YOLOE LVIS dataset YAML names are incomplete")
    if not _looks_like_lvis(annotations):
        raise EvaluationError("YOLOE LVIS synonym prompts require LVIS federated annotations")

    categories: list[PromptCategory] = []
    for index, record in enumerate(annotations["categories"]):
        if not isinstance(record, dict):
            raise EvaluationError(f"annotation category {index} must be an object")
        category_id = record.get("id")
        name = record.get("name")
        if (
            isinstance(category_id, bool)
            or not isinstance(category_id, int)
            or category_id not in range(1, 1_204)
        ):
            raise EvaluationError("YOLOE LVIS prompt generation requires category ids 1..1203")
        if not isinstance(name, str) or not name or name.strip() != name:
            raise EvaluationError(f"annotation category {index} name must be a trimmed string")
        categories.append(PromptCategory(category_id, name, names[category_id - 1]))
    if len(categories) != 1_203 or {category.id for category in categories} != set(
        range(1, 1_204)
    ):
        raise EvaluationError("YOLOE LVIS prompt generation requires all 1203 categories")
    _validate_prompt_categories(categories, annotations)
    if len({category.prompt for category in categories}) != len(categories):
        raise EvaluationError("pinned YOLOE LVIS prompt strings must be unique")

    payload = {
        "schema_version": 1,
        "description": "Pinned YOLOE LVIS v1 synonym prompts in annotation JSON order.",
        "source": {
            "annotation_sha256": sha256_file(annotations_source),
            "category_count": len(categories),
            "category_order": "annotation-json-order",
            "dataset_yaml_sha256": dataset_yaml_sha256,
            "generator": "sparrow prompts-from-dataset-yaml",
            "prompt_protocol": "yoloe-lvis-v1-synonyms",
        },
        "categories": [asdict(category) for category in categories],
    }
    output = Path(output_path).expanduser().resolve()
    if output.exists() and not overwrite:
        raise EvaluationError(f"prompt manifest already exists; use --overwrite: {output}")
    if output.exists() and not output.is_file():
        raise EvaluationError(f"prompt manifest output is not a file: {output}")
    atomic_write_text(output, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return {
        "prompt_manifest": str(output),
        "prompt_manifest_sha256": sha256_file(output),
        "annotation_sha256": payload["source"]["annotation_sha256"],
        "dataset_yaml_sha256": dataset_yaml_sha256,
        "category_count": len(categories),
        "prompt_protocol": payload["source"]["prompt_protocol"],
    }


def _looks_like_lvis(annotations: dict[str, Any]) -> bool:
    return any(
        isinstance(category, dict) and {"frequency", "synonyms"} & set(category)
        for category in annotations["categories"]
    ) or any(
        isinstance(image, dict)
        and {"neg_category_ids", "not_exhaustive_category_ids"} & set(image)
        for image in annotations["images"]
    )


def _validate_prompt_categories(
    prompts: list[PromptCategory], annotations: dict[str, Any]
) -> None:
    annotation_names: dict[int, str] = {}
    for index, record in enumerate(annotations["categories"]):
        if not isinstance(record, dict):
            raise EvaluationError(f"annotation category {index} must be an object")
        category_id = record.get("id")
        name = record.get("name")
        if isinstance(category_id, bool) or not isinstance(category_id, int):
            raise EvaluationError(f"annotation category {index} id must be an integer")
        if not isinstance(name, str) or not name:
            raise EvaluationError(f"annotation category {index} name must be a string")
        if category_id in annotation_names:
            raise EvaluationError(f"duplicate annotation category id: {category_id}")
        annotation_names[category_id] = name

    prompt_names = {category.id: category.name for category in prompts}
    missing = sorted(set(annotation_names) - set(prompt_names))
    unexpected = sorted(set(prompt_names) - set(annotation_names))
    if missing or unexpected:
        raise EvaluationError(
            "prompt categories must exactly cover annotation category ids; "
            f"missing={missing}, unexpected={unexpected}"
        )
    mismatched = [
        category_id
        for category_id, name in annotation_names.items()
        if prompt_names[category_id] != name
    ]
    if mismatched:
        details = ", ".join(
            f"{category_id}: annotation={annotation_names[category_id]!r}, "
            f"prompt={prompt_names[category_id]!r}"
            for category_id in mismatched[:10]
        )
        raise EvaluationError(f"prompt category names do not match annotations: {details}")


def _annotation_image_candidates(root: Path, record: dict[str, Any]) -> list[Path]:
    candidates: list[Path] = []
    file_name = record.get("file_name")
    if isinstance(file_name, str) and file_name:
        candidates.append(root / file_name)

    coco_url = record.get("coco_url")
    if isinstance(coco_url, str) and coco_url:
        url_path = PurePosixPath(urlsplit(coco_url).path)
        split = next((part for part in url_path.parts if part in _COCO_IMAGE_SPLITS), None)
        basename = url_path.name
        if split is not None and basename.lower().endswith((".jpg", ".jpeg")):
            candidates.extend(
                (
                    root / split / basename,
                    root / "images" / split / basename,
                    root / basename,
                )
            )
    return list(dict.fromkeys(candidate.resolve() for candidate in candidates))


def _verified_image_dimensions(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as error:  # pragma: no cover - required through Ultralytics
        raise EvaluationError("Pillow is required to verify evaluation images") from error
    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
    except (OSError, UnidentifiedImageError) as error:
        raise EvaluationError(
            f"evaluation image is unreadable or corrupt: {path}: {error}"
        ) from error
    if width < 1 or height < 1:
        raise EvaluationError(f"evaluation image has invalid dimensions: {path}")
    return int(width), int(height)


def _resolve_images(image_root: Path, annotations: dict[str, Any]) -> list[dict[str, Any]]:
    root = image_root.expanduser().resolve()
    if not root.is_dir():
        raise EvaluationError(f"image root does not exist: {root}")
    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    seen_paths: set[Path] = set()
    for index, record in enumerate(annotations["images"]):
        if not isinstance(record, dict):
            raise EvaluationError(f"annotation image {index} must be an object")
        image_id = record.get("id")
        file_name = record.get("file_name")
        expected_width = record.get("width")
        expected_height = record.get("height")
        if isinstance(image_id, bool) or not isinstance(image_id, int):
            raise EvaluationError(f"annotation image {index} id must be an integer")
        if (
            isinstance(expected_width, bool)
            or not isinstance(expected_width, int)
            or expected_width < 1
            or isinstance(expected_height, bool)
            or not isinstance(expected_height, int)
            or expected_height < 1
        ):
            raise EvaluationError(
                f"annotation image {image_id} must declare positive integer width and height"
            )
        candidates = _annotation_image_candidates(root, record)
        if not candidates:
            raise EvaluationError(
                f"annotation image {image_id} has neither a usable file_name nor COCO URL"
            )
        for candidate in candidates:
            try:
                candidate.relative_to(root)
            except ValueError as error:
                raise EvaluationError(
                    f"annotation image escapes the explicit image root: {file_name}"
                ) from error
        image_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if image_path is None:
            attempted = ", ".join(str(candidate) for candidate in candidates)
            raise EvaluationError(
                f"annotation image {image_id} does not exist below the image root; tried: "
                + attempted
            )
        actual_width, actual_height = _verified_image_dimensions(image_path)
        if (actual_width, actual_height) != (expected_width, expected_height):
            raise EvaluationError(
                f"annotation/image dimension mismatch for image {image_id}: annotation="
                f"{expected_width}x{expected_height}, file={actual_width}x{actual_height}"
            )
        if image_id in seen_ids:
            raise EvaluationError(f"duplicate annotation image id: {image_id}")
        if image_path in seen_paths:
            raise EvaluationError(f"duplicate resolved annotation image path: {image_path}")
        seen_ids.add(image_id)
        seen_paths.add(image_path)
        records.append(
            {
                "id": image_id,
                "file_name": file_name,
                "path": image_path,
                "relative_path": image_path.relative_to(root).as_posix(),
                "width": actual_width,
                "height": actual_height,
                "sha256": sha256_file(image_path),
            }
        )
    return records


def _image_index_identity(images: list[dict[str, Any]]) -> dict[str, Any]:
    entries = [
        {
            "id": record["id"],
            "relative_path": record["relative_path"],
            "width": record["width"],
            "height": record["height"],
            "sha256": record["sha256"],
        }
        for record in sorted(images, key=lambda item: item["id"])
    ]
    return {
        "policy": "all-images-content-sha256-plus-path-and-dimensions",
        "image_count": len(entries),
        "canonical_sha256": canonical_sha256(entries),
    }


def _load_yoloe(checkpoint: Path) -> Any:
    try:
        from ultralytics import YOLOE
    except ImportError as error:  # pragma: no cover - installed as a required dependency
        raise EvaluationError("Ultralytics is required for bbox inference") from error
    return YOLOE(str(checkpoint))


def _load_torch_for_hardware() -> Any:
    import torch

    return torch


def _cuda_device_index(selected_device: str, torch: Any) -> int:
    value = selected_device.strip().lower()
    if value.startswith("cuda:"):
        value = value.removeprefix("cuda:")
    first = value.split(",", 1)[0]
    if first.isdigit():
        return int(first)
    return int(torch.cuda.current_device())


def _hardware_identity(selected_device: str) -> dict[str, Any]:
    """Collect selected-device identity without querying unrelated GPU processes."""

    identity: dict[str, Any] = {
        "selected_device_argument": selected_device,
        "cuda_available": False,
        "cuda_runtime_version": None,
        "torch_version": None,
        "selected_gpu": None,
    }
    try:
        torch = _load_torch_for_hardware()
    except ImportError:
        return identity
    identity["torch_version"] = str(getattr(torch, "__version__", "unknown"))
    identity["cuda_runtime_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    cuda_available = bool(torch.cuda.is_available())
    identity["cuda_available"] = cuda_available
    if not cuda_available or selected_device.strip().lower() in {"cpu", "mps"}:
        return identity
    try:
        logical_index = _cuda_device_index(selected_device, torch)
        properties = torch.cuda.get_device_properties(logical_index)
    except (AssertionError, RuntimeError, ValueError):
        return identity
    uuid = getattr(properties, "uuid", None)
    identity["selected_gpu"] = {
        "logical_index": logical_index,
        "name": str(properties.name),
        "uuid": str(uuid) if uuid is not None else None,
        "total_memory_bytes": int(properties.total_memory),
        "compute_capability": [int(properties.major), int(properties.minor)],
    }
    return identity


def _ordered_model_names(model: Any) -> list[str]:
    names = getattr(getattr(model, "model", None), "names", None)
    if isinstance(names, dict):
        try:
            return [str(names[key]) for key in sorted(names, key=int)]
        except (TypeError, ValueError) as error:
            raise EvaluationError("YOLOE model class-name keys are not integer-like") from error
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    raise EvaluationError("YOLOE did not expose its configured class order")


def _distribution_commit(name: str) -> str | None:
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    raw = distribution.read_text("direct_url.json")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    commit = payload.get("vcs_info", {}).get("commit_id")
    return commit if isinstance(commit, str) else None


def _tensor_identity(tensor: Any) -> dict[str, Any]:
    try:
        import torch

        value = tensor.detach().contiguous().cpu()
        shape = [int(item) for item in value.shape]
        dtype = str(value.dtype)
        byte_tensor = value.view(torch.uint8)
        payload = byte_tensor.numpy().tobytes(order="C")
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise EvaluationError(f"could not serialize prompt tensor identity: {error}") from error
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {"shape": shape, "dtype": dtype}, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    digest.update(b"\0")
    digest.update(payload)
    return {
        "shape": shape,
        "dtype": dtype,
        "content_sha256": digest.hexdigest(),
    }


def _build_local_mobileclip2(path: Path, device: Any) -> tuple[Any, dict[str, Any]]:
    """Load MobileCLIP2 from one verified local path with asset downloads disabled."""

    try:
        import clip
    except ImportError as error:
        raise EvaluationError(
            "the pinned Ultralytics CLIP tokenizer package must be installed; "
            "automatic installation is disabled"
        ) from error
    clip_commit = _distribution_commit("clip")
    if clip_commit != _CLIP_REFERENCE["commit"]:
        raise EvaluationError("installed CLIP tokenizer is not the pinned Git commit")
    try:
        from ultralytics.nn.text_model import MobileCLIPTS
        from ultralytics.utils import downloads
    except ImportError as error:  # pragma: no cover - pinned dependency
        raise EvaluationError("pinned Ultralytics MobileCLIP2 support is unavailable") from error

    original_resolver = downloads.attempt_download_asset

    def local_only_resolver(weight: str | Path, *_args: Any, **_kwargs: Any) -> str:
        candidate = Path(weight).expanduser().resolve()
        if candidate != path or not candidate.is_file():
            raise EvaluationError(
                "MobileCLIP2 attempted to resolve an unverified asset; network downloads "
                "are disabled"
            )
        return str(candidate)

    downloads.attempt_download_asset = local_only_resolver
    try:
        encoder = MobileCLIPTS(device=device, weight=str(path))
    except (OSError, RuntimeError, ValueError) as error:
        raise EvaluationError(f"could not load verified local MobileCLIP2: {error}") from error
    finally:
        downloads.attempt_download_asset = original_resolver

    tokenizer_source = inspect.getsourcefile(clip.clip.tokenize)
    encoder_source = inspect.getsourcefile(MobileCLIPTS)
    if (
        tokenizer_source is None
        or not Path(tokenizer_source).is_file()
        or encoder_source is None
        or not Path(encoder_source).is_file()
    ):
        raise EvaluationError("could not locate encoder/tokenizer sources for provenance")
    return encoder, {
        "variant": "mobileclip2:b",
        "weights_path": str(path),
        "weights_sha256": sha256_file(path),
        "auto_download_disabled": True,
        "implementation": "ultralytics.nn.text_model.MobileCLIPTS",
        "implementation_source_sha256": sha256_file(encoder_source),
        "tokenizer": "clip.clip.tokenize",
        "tokenizer_package": "clip",
        "tokenizer_package_version": importlib.metadata.version("clip"),
        "tokenizer_commit": clip_commit,
        "tokenizer_source_sha256": sha256_file(tokenizer_source),
    }


def _set_model_prompts(
    model: Any, prompts: list[PromptCategory], mobileclip2: Path
) -> dict[str, Any]:
    """Compute and install the exact prompt tensor through the pinned lower-level API."""

    prompt_texts = [category.prompt for category in prompts]
    core = getattr(model, "model", None)
    core_model = getattr(core, "model", None)
    if core is None or core_model is None or not callable(getattr(core, "set_classes", None)):
        raise EvaluationError("checkpoint did not load as a text-prompt-capable YOLOE model")
    if getattr(core, "text_model", None) != "mobileclip2:b":
        raise EvaluationError(
            "checkpoint text_model must be exactly mobileclip2:b for this benchmark protocol"
        )
    try:
        device = next(core_model.parameters()).device
        head = core_model[-1]
    except (AttributeError, IndexError, StopIteration, TypeError) as error:
        raise EvaluationError("YOLOE core model does not expose a usable prompt head") from error
    if not callable(getattr(head, "get_tpe", None)):
        raise EvaluationError("YOLOE checkpoint prompt head does not expose get_tpe")

    encoder, encoder_identity = _build_local_mobileclip2(mobileclip2, device)
    try:
        import torch

        with torch.inference_mode():
            tokens = encoder.tokenize(prompt_texts)
            encoded_batches = [
                encoder.encode_text(batch).detach() for batch in tokens.split(80)
            ]
            raw_embeddings = (
                encoded_batches[0]
                if len(encoded_batches) == 1
                else torch.cat(encoded_batches, dim=0)
            )
            raw_embeddings = raw_embeddings.reshape(
                -1, len(prompt_texts), raw_embeddings.shape[-1]
            )
            embeddings = head.get_tpe(raw_embeddings)
            core.set_classes(prompt_texts, embeddings)
    except (AssertionError, AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise EvaluationError(
            "checkpoint or local MobileCLIP2 rejected prompt configuration"
        ) from error

    actual_names = _ordered_model_names(model)
    if actual_names != prompt_texts:
        raise EvaluationError(
            "YOLOE did not preserve the explicit prompt order; refusing category-id mapping"
        )
    installed = getattr(core, "pe", None)
    expected_identity = _tensor_identity(embeddings)
    installed_identity = _tensor_identity(installed)
    if installed_identity != expected_identity:
        raise EvaluationError("YOLOE did not install the freshly computed prompt tensor")
    if getattr(head, "nc", None) != len(prompt_texts):
        raise EvaluationError("YOLOE prompt head class count does not match installed prompts")
    predictor = getattr(model, "predictor", None)
    if predictor is not None and getattr(predictor, "model", None) is not None:
        predictor.model.names = core.names
    return {
        **encoder_identity,
        "token_tensor": _tensor_identity(tokens),
        "raw_text_embedding_tensor": _tensor_identity(raw_embeddings),
        "installed_prompt_embedding_tensor": installed_identity,
        "installed_prompt_count": len(prompt_texts),
        "installed_state_api": "YOLOEModel.pe",
    }


def _as_list(value: Any, label: str) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        try:
            value = list(value)
        except TypeError as error:
            raise EvaluationError(f"model result {label} is not array-like") from error
    return value


def _prediction_rows(
    result: Any, image_id: int, prompts: list[PromptCategory]
) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = _as_list(getattr(boxes, "xyxy", None), "boxes.xyxy")
    scores = _as_list(getattr(boxes, "conf", None), "boxes.conf")
    classes = _as_list(getattr(boxes, "cls", None), "boxes.cls")
    if not (len(xyxy) == len(scores) == len(classes)):
        raise EvaluationError("model result box, score, and class lengths differ")

    rows: list[dict[str, Any]] = []
    for box, score_value, class_value in zip(xyxy, scores, classes, strict=True):
        if not isinstance(box, list) or len(box) != 4:
            raise EvaluationError("model result boxes.xyxy must have shape N x 4")
        coordinates = [float(value) for value in box]
        score = float(score_value)
        class_number = float(class_value)
        if not all(math.isfinite(value) for value in (*coordinates, score, class_number)):
            raise EvaluationError("model result contains a non-finite value")
        class_index = int(class_number)
        if class_number != class_index or not 0 <= class_index < len(prompts):
            raise EvaluationError(f"model result has invalid class index: {class_number}")
        if not 0.0 <= score <= 1.0:
            raise EvaluationError(f"model result has invalid confidence: {score}")
        x1, y1, x2, y2 = coordinates
        if x2 < x1 or y2 < y1:
            raise EvaluationError(f"model result has inverted xyxy box: {coordinates}")
        rows.append(
            {
                "image_id": image_id,
                "category_id": prompts[class_index].id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": score,
            }
        )
    return rows


def _set_inference_path(model: Any, inference_path: str) -> None:
    core = getattr(model, "model", None)
    if core is None or not hasattr(core, "end2end"):
        raise EvaluationError("YOLOE checkpoint does not expose an end2end head selector")
    expected = inference_path == "e2e"
    try:
        core.end2end = expected
    except (AttributeError, RuntimeError, ValueError) as error:
        raise EvaluationError(f"could not select YOLOE inference path: {error}") from error
    if bool(getattr(core, "end2end", not expected)) is not expected:
        raise EvaluationError(
            f"checkpoint does not support requested {inference_path} inference path"
        )


def _assert_inference_path(model: Any, inference_path: str) -> None:
    expected = inference_path == "e2e"
    states: list[tuple[str, bool]] = []
    core = getattr(model, "model", None)
    if core is not None and hasattr(core, "end2end"):
        states.append(("YOLOEModel", bool(core.end2end)))
    predictor_model = getattr(getattr(model, "predictor", None), "model", None)
    if predictor_model is not None and hasattr(predictor_model, "end2end"):
        states.append(("predictor AutoBackend", bool(predictor_model.end2end)))
    if not states or any(state != expected for _, state in states):
        detail = ", ".join(f"{name}={state}" for name, state in states) or "unavailable"
        raise EvaluationError(
            f"actual YOLOE inference head does not match {inference_path}: {detail}"
        )


def _postprocess_identity(request: BBoxEvaluationRequest) -> dict[str, Any]:
    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError as error:  # pragma: no cover - pinned dependency
        raise EvaluationError("could not import pinned Ultralytics postprocessing") from error
    source = inspect.getsourcefile(non_max_suppression)
    if source is None or not Path(source).is_file():
        raise EvaluationError("could not locate Ultralytics NMS source for provenance")
    nms_ran = request.inference_path == "nms"
    return {
        "inference_path": request.inference_path,
        "end2end_argument": request.inference_path == "e2e",
        "nms_ran": nms_ran,
        "implementation": "ultralytics.utils.nms.non_max_suppression",
        "implementation_source_sha256": sha256_file(source),
        "ultralytics_version": importlib.metadata.version("ultralytics"),
        "torchvision_version": importlib.metadata.version("torchvision"),
        "requested_iou": request.iou,
        "effective_nms_iou": request.iou if nms_ran else None,
        "iou_ignored_by_e2e_bypass": not nms_ran,
    }


def _predict(
    model: Any,
    images: list[dict[str, Any]],
    prompts: list[PromptCategory],
    request: BBoxEvaluationRequest,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    if request.max_det is None:
        raise EvaluationError("internal error: protocol max_det was not resolved")
    records_by_path = {record["path"]: record for record in images}
    seen_paths: set[Path] = set()
    predictions: list[dict[str, Any]] = []
    speed_totals: dict[str, float] = {}
    results = model.predict(
        source=[str(record["path"]) for record in images],
        stream=True,
        imgsz=request.imgsz,
        batch=request.batch,
        device=request.device,
        conf=request.conf,
        iou=request.iou,
        max_det=request.max_det,
        end2end=request.inference_path == "e2e",
        half=request.half,
        verbose=False,
    )
    for result in results:
        raw_path = getattr(result, "path", None)
        if not isinstance(raw_path, (str, Path)) or not str(raw_path):
            raise EvaluationError("model result is missing its source image path")
        result_path = Path(raw_path).expanduser().resolve()
        record = records_by_path.get(result_path)
        if record is None:
            raise EvaluationError(f"model returned an unexpected image: {result_path}")
        if result_path in seen_paths:
            raise EvaluationError(f"model returned an image more than once: {result_path}")
        seen_paths.add(result_path)
        image_predictions = _prediction_rows(result, record["id"], prompts)
        if len(image_predictions) > request.max_det:
            raise EvaluationError(
                f"model returned {len(image_predictions)} detections for image {record['id']}; "
                f"configured max_det is {request.max_det}"
            )
        predictions.extend(image_predictions)
        speed = getattr(result, "speed", None)
        if isinstance(speed, dict):
            for name, value in speed.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    speed_totals[str(name)] = speed_totals.get(str(name), 0.0) + float(value)

    missing = [str(path) for path in records_by_path if path not in seen_paths]
    if missing:
        preview = ", ".join(missing[:3])
        raise EvaluationError(
            f"model returned {len(seen_paths)} of {len(images)} images; missing: {preview}"
        )
    speed_averages = {
        f"mean_{name}_ms_per_image": total / len(images)
        for name, total in sorted(speed_totals.items())
    }
    _assert_inference_path(model, request.inference_path)
    return predictions, speed_averages, _postprocess_identity(request)


def _empty_coco_results(coco_gt: Any, coco_class: type) -> Any:
    coco_dt = coco_class()
    coco_dt.dataset = {
        "images": list(coco_gt.dataset["images"]),
        "categories": list(coco_gt.dataset["categories"]),
        "annotations": [],
    }
    coco_dt.createIndex()
    return coco_dt


def _evaluate_coco(
    annotations_path: Path,
    predictions_path: Path,
    *,
    image_ids: list[int],
    category_ids: list[int],
    prediction_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from pycocotools import _mask as compiled_mask
        from pycocotools import mask as mask_utils
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:  # pragma: no cover - installed as a required dependency
        raise EvaluationError("pycocotools==2.0.11 is required for COCO evaluation") from error

    output = io.StringIO()
    with redirect_stdout(output):
        coco_gt = COCO(str(annotations_path))
        coco_dt = (
            coco_gt.loadRes(str(predictions_path))
            if prediction_count
            else _empty_coco_results(coco_gt, COCO)
        )
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = list(image_ids)
        evaluator.params.catIds = list(category_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    stats = [float(value) for value in evaluator.stats]
    if len(stats) != len(_COCO_STAT_NAMES):
        raise EvaluationError(f"COCOeval returned {len(stats)} stats instead of 12")
    source_files = {
        "pycocotools.cocoeval": inspect.getsourcefile(COCOeval),
        "pycocotools.coco": inspect.getsourcefile(COCO),
        "pycocotools.mask": getattr(mask_utils, "__file__", None),
        "pycocotools._mask": getattr(compiled_mask, "__file__", None),
    }
    if any(source is None or not Path(source).is_file() for source in source_files.values()):
        raise EvaluationError("could not locate complete pycocotools sources for provenance")
    pycocotools_version = importlib.metadata.version("pycocotools")
    if pycocotools_version != "2.0.11":
        raise EvaluationError("COCOeval requires the pinned pycocotools==2.0.11")
    identity = {
        "name": "pycocotools.cocoeval.COCOeval",
        "package": "pycocotools",
        "package_version": pycocotools_version,
        "source_sha256": sha256_file(str(source_files["pycocotools.cocoeval"])),
        "dependency_sources_sha256": {
            name: sha256_file(str(source)) for name, source in source_files.items()
        },
        "numerical_dependencies": {
            "numpy": importlib.metadata.version("numpy"),
            "pycocotools": pycocotools_version,
        },
        "runner_sha256": sha256_file(__file__),
        "parameters": {
            "iou_type": "bbox",
            "iou_thresholds": [float(value) for value in evaluator.params.iouThrs],
            "recall_threshold_count": len(evaluator.params.recThrs),
            "area_labels": list(evaluator.params.areaRngLbl),
            "max_detections": list(evaluator.params.maxDets),
            "use_categories": bool(evaluator.params.useCats),
        },
    }
    identity["identity_sha256"] = canonical_sha256(identity)
    metrics = {
        "schema_version": 1,
        "evaluator": identity["name"],
        "iou_type": "bbox",
        "metrics": dict(zip(_COCO_STAT_NAMES, stats, strict=True)),
        "official_summary": output.getvalue(),
    }
    return metrics, identity


def _fixed_ap_topk(
    predictions: list[dict[str, Any]],
    category_ids: list[int],
    *,
    detections_per_category: int = _FIXED_AP_DETECTIONS_PER_CATEGORY,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Apply Fixed AP's dataset-wide per-category top-K selection."""

    if detections_per_category <= 0:
        raise EvaluationError("Fixed AP detections_per_category must be positive")
    allowed = set(category_ids)
    by_category: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            raise EvaluationError(f"LVIS prediction {index} must be an object")
        category_id = prediction.get("category_id")
        score = prediction.get("score")
        if isinstance(category_id, bool) or not isinstance(category_id, int):
            raise EvaluationError(f"LVIS prediction {index} category_id must be an integer")
        if category_id not in allowed:
            raise EvaluationError(
                f"LVIS prediction {index} has unexpected category id {category_id}"
            )
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            raise EvaluationError(f"LVIS prediction {index} score must be finite")
        by_category[category_id].append(prediction)

    selected: list[dict[str, Any]] = []
    below_fixed_k: list[int] = []
    for category_id in category_ids:
        category_predictions = by_category.get(category_id, [])
        if len(category_predictions) < detections_per_category:
            below_fixed_k.append(category_id)
        selected.extend(
            sorted(category_predictions, key=lambda prediction: prediction["score"], reverse=True)[
                :detections_per_category
            ]
        )
    return selected, below_fixed_k


def _empty_lvis_results(lvis_gt: Any, lvis_results_class: type) -> Any:
    """Build the official result container for zero detections (unsupported upstream)."""

    lvis_dt = lvis_results_class.__new__(lvis_results_class)
    lvis_dt.dataset = deepcopy(lvis_gt.dataset)
    lvis_dt.dataset["annotations"] = []
    lvis_dt.logger = getattr(lvis_gt, "logger", None)
    lvis_dt._create_index()
    return lvis_dt


def _evaluate_lvis_fixed(
    annotations_path: Path,
    predictions_path: Path,
    *,
    image_ids: list[int],
    category_ids: list[int],
    prediction_count: int,
    split: str,
    inference_max_dets_per_image: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from lvis import LVIS, LVISEval, LVISResults
        from pycocotools import _mask as compiled_mask
        from pycocotools import mask as mask_utils
    except ImportError as error:  # pragma: no cover - installed as a required dependency
        raise EvaluationError("lvis==0.5.3 is required for LVIS Fixed AP") from error

    raw_predictions = _read_json(predictions_path, "LVIS predictions")
    if not isinstance(raw_predictions, list):
        raise EvaluationError("LVIS predictions must be a JSON list")
    if len(raw_predictions) != prediction_count:
        raise EvaluationError(
            "LVIS prediction artifact count changed between inference and evaluation"
        )
    per_image_counts: dict[int, int] = defaultdict(int)
    for index, prediction in enumerate(raw_predictions):
        if not isinstance(prediction, dict):
            raise EvaluationError(f"LVIS prediction {index} must be an object")
        image_id = prediction.get("image_id")
        if isinstance(image_id, bool) or not isinstance(image_id, int):
            raise EvaluationError(f"LVIS prediction {index} image_id must be an integer")
        per_image_counts[image_id] += 1
    if over_limit := sorted(
        image_id
        for image_id, count in per_image_counts.items()
        if count > inference_max_dets_per_image
    ):
        raise EvaluationError(
            "LVIS Fixed AP input exceeds the 300-detection inference cap for image ids: "
            + ", ".join(str(image_id) for image_id in over_limit[:10])
        )

    fixed_predictions, below_fixed_k = _fixed_ap_topk(raw_predictions, category_ids)
    output = io.StringIO()
    with redirect_stdout(output):
        lvis_gt = LVIS(str(annotations_path))
        lvis_dt = (
            LVISResults(lvis_gt, fixed_predictions, max_dets=-1)
            if fixed_predictions
            else _empty_lvis_results(lvis_gt, LVISResults)
        )
        evaluator = LVISEval(lvis_gt, lvis_dt, "bbox")
        evaluator.params.img_ids = list(image_ids)
        evaluator.params.cat_ids = list(category_ids)
        evaluator.params.use_cats = 1
        evaluator.params.max_dets = -1
        evaluator.run()
        evaluator.print_results()

    if evaluator.params.max_dets != -1:
        raise EvaluationError("Fixed AP evaluator unexpectedly applied a per-image limit")
    required_metrics = {"AP", "APr", "APc", "APf"}
    if not required_metrics <= evaluator.results.keys():
        missing = sorted(required_metrics - evaluator.results.keys())
        raise EvaluationError("LVIS evaluator omitted required metrics: " + ", ".join(missing))
    ap_metrics = {
        name: float(value) for name, value in evaluator.results.items() if name.startswith("AP")
    }
    source_files = {
        "lvis.eval": inspect.getsourcefile(LVISEval),
        "lvis.results": inspect.getsourcefile(LVISResults),
        "lvis.lvis": inspect.getsourcefile(LVIS),
        "pycocotools.mask": getattr(mask_utils, "__file__", None),
        "pycocotools._mask": getattr(compiled_mask, "__file__", None),
    }
    if any(source is None or not Path(source).is_file() for source in source_files.values()):
        raise EvaluationError("could not locate complete LVIS dependency sources")
    installed_source_sha256 = sha256_file(str(source_files["lvis.eval"]))
    if installed_source_sha256 != _LVIS_API_REFERENCE["source_sha256"]:
        raise EvaluationError("installed LVISEval source does not match the pinned official API")
    distribution = importlib.metadata.distribution("lvis")
    direct_url_raw = distribution.read_text("direct_url.json")
    try:
        direct_url = json.loads(direct_url_raw) if direct_url_raw else None
    except json.JSONDecodeError as error:
        raise EvaluationError("installed lvis direct_url.json is invalid") from error
    installed_commit = (
        direct_url.get("vcs_info", {}).get("commit_id") if isinstance(direct_url, dict) else None
    )
    if installed_commit != _LVIS_API_REFERENCE["commit"]:
        raise EvaluationError("installed lvis package is not the pinned official Git commit")
    identity = {
        "name": "LVIS v1 Fixed AP",
        "package": "lvis",
        "package_version": importlib.metadata.version("lvis"),
        "installed_lvis_eval_source_sha256": installed_source_sha256,
        "dependency_sources_sha256": {
            name: sha256_file(str(source)) for name, source in source_files.items()
        },
        "numerical_dependencies": {
            "numpy": importlib.metadata.version("numpy"),
            "lvis": importlib.metadata.version("lvis"),
            "pycocotools": importlib.metadata.version("pycocotools"),
        },
        "installed_lvis_commit": installed_commit,
        "runner_sha256": sha256_file(__file__),
        "official_lvis_api_reference": dict(_LVIS_API_REFERENCE),
        "fixed_ap_reference": dict(_FIXED_AP_REFERENCE),
        "yoloe_fixed_ap_reference": dict(_YOLOE_FIXED_AP_REFERENCE),
        "parameters": {
            "dataset": "LVIS v1",
            "split": split,
            "iou_type": "bbox",
            "iou_thresholds": [float(value) for value in evaluator.params.iou_thrs],
            "recall_threshold_count": len(evaluator.params.rec_thrs),
            "frequency_groups": list(evaluator.params.img_count_lbl),
            "inference_max_detections_per_image": inference_max_dets_per_image,
            "fixed_ap_detections_per_category": _FIXED_AP_DETECTIONS_PER_CATEGORY,
            "evaluator_max_detections_per_image": evaluator.params.max_dets,
            "standard_lvis_ap": False,
        },
    }
    identity["identity_sha256"] = canonical_sha256(identity)
    metrics = {
        "schema_version": 1,
        "evaluator": identity["name"],
        "protocol": "lvis-v1-fixed-ap",
        "split": split,
        "iou_type": "bbox",
        "metrics": ap_metrics,
        "official_summary": output.getvalue(),
        "fixed_ap_input_prediction_count": len(raw_predictions),
        "fixed_ap_evaluated_prediction_count": len(fixed_predictions),
        "categories_below_10000_detections": below_fixed_k,
    }
    return metrics, identity


def _validate_checkpoint_and_config(checkpoint: Path, config: Path) -> dict[str, Any]:
    try:
        resolved_config = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise EvaluationError(f"resolved training config is invalid: {error}") from error
    if not isinstance(resolved_config, dict):
        raise EvaluationError("resolved training config must be a YAML mapping")
    experiment = resolved_config.get("name")
    train = resolved_config.get("train")
    epochs = train.get("epochs") if isinstance(train, dict) else None
    if not isinstance(experiment, str) or not experiment:
        raise EvaluationError("resolved training config must contain producer name")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise EvaluationError("resolved training config must contain positive train.epochs")
    semantic_config_sha256 = config_sha256(resolved_config)
    valid, detail = validate_checkpoint_provenance(
        checkpoint,
        expected_experiment=experiment,
        expected_config_sha256=semantic_config_sha256,
        required_completed_epochs=epochs,
    )
    if not valid:
        raise EvaluationError("checkpoint provenance validation failed: " + detail)
    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".provenance.json")
    payload = _read_json(sidecar, "checkpoint provenance sidecar")
    if not isinstance(payload, dict):
        raise EvaluationError("checkpoint provenance sidecar must be an object")
    return {
        "sidecar": str(sidecar.resolve()),
        "sidecar_sha256": sha256_file(sidecar),
        "schema_version": payload.get("schema_version"),
        "producer_experiment": payload.get("experiment"),
        "producer_config_sha256": payload.get("config_sha256"),
        "producer_data_sha256": payload.get("resolved_data_sha256"),
        "producer_data_evidence_sha256": payload.get("data_evidence_sha256"),
        "training_data": payload.get("training_data"),
        "excluded_data": payload.get("excluded_data"),
        "implementation": payload.get("implementation"),
        "producer_git": payload.get("git"),
        "completion": payload.get("resume"),
        "validated_completed_epochs": epochs,
        "resolved_config_semantic_sha256": semantic_config_sha256,
    }


def _validate_request(
    request: BBoxEvaluationRequest,
) -> tuple[BBoxEvaluationRequest, dict[str, Any], dict[str, Any]]:
    protocol = _resolve_benchmark_protocol(request)
    if request.evaluator and request.evaluator != protocol["evaluator"]:
        raise EvaluationError("request evaluator conflicts with the selected protocol")
    if request.lvis_split is not None and request.lvis_split != protocol["lvis_split"]:
        raise EvaluationError("request LVIS split conflicts with the selected protocol")
    if request.imgsz <= 0 or request.batch <= 0:
        raise EvaluationError("imgsz, batch, and max_det must be positive")
    if not 0.0 <= request.conf <= 1.0 or not 0.0 <= request.iou <= 1.0:
        raise EvaluationError("conf and iou must be in [0, 1]")
    expected_mobileclip_sha256 = _require_sha256(
        request.mobileclip2_sha256, "--mobileclip2-sha256"
    )
    if request.mobileclip2 is None:
        raise EvaluationError("--mobileclip2 is required; automatic encoder downloads are disabled")
    mobileclip2 = _require_file(request.mobileclip2, "local MobileCLIP2 weights")
    actual_mobileclip_sha256 = sha256_file(mobileclip2)
    if actual_mobileclip_sha256 != expected_mobileclip_sha256:
        raise EvaluationError(
            "local MobileCLIP2 SHA-256 does not match --mobileclip2-sha256"
        )
    checkpoint = _require_file(request.checkpoint, "checkpoint")
    config = _require_file(request.config, "resolved/training config")
    checkpoint_provenance = _validate_checkpoint_and_config(checkpoint, config)
    validated = BBoxEvaluationRequest(
        checkpoint=checkpoint,
        config=config,
        images=request.images.expanduser().resolve(),
        annotations=_require_file(request.annotations, "annotation JSON"),
        prompts=_require_file(request.prompts, "prompt manifest"),
        output=request.output.expanduser().resolve(),
        protocol=request.protocol,
        protocol_manifest=(
            request.protocol_manifest.expanduser().resolve()
            if request.protocol_manifest is not None
            else None
        ),
        inference_path=request.inference_path,
        mobileclip2=mobileclip2,
        mobileclip2_sha256=expected_mobileclip_sha256,
        evaluator=protocol["evaluator"],
        imgsz=request.imgsz,
        batch=request.batch,
        device=request.device,
        conf=request.conf,
        iou=request.iou,
        max_det=protocol["max_detections"],
        half=request.half,
        overwrite=request.overwrite,
        lvis_split=protocol["lvis_split"],
    )
    return validated, protocol, checkpoint_provenance


def _prepare_output(path: Path, overwrite: bool, artifact_names: tuple[str, str, str]) -> None:
    if path.exists() and not path.is_dir():
        raise EvaluationError(f"evaluation output is not a directory: {path}")
    known_names = set(artifact_names)
    known_names.update(_artifact_names("coco"))
    known_names.update(_artifact_names("lvis-fixed"))
    existing = [name for name in sorted(known_names) if (path / name).exists()]
    if existing and not overwrite:
        raise EvaluationError(
            "evaluation artifacts already exist; use --overwrite to replace: "
            + ", ".join(existing)
        )
    path.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for name in existing:
            (path / name).unlink()


def run_bbox_evaluation(request: BBoxEvaluationRequest) -> dict[str, Any]:
    """Run protocol-bound YOLOE inference followed by official bbox scoring."""

    started = time.perf_counter()
    request, protocol, checkpoint_provenance = _validate_request(request)
    prediction_name, metrics_name, manifest_name = _artifact_names(request.evaluator)
    annotations = _load_annotations(request.annotations)
    annotation_identity = _annotation_identity(request.annotations, annotations)
    _verify_annotation_protocol_identity(annotation_identity, protocol)
    is_lvis = _looks_like_lvis(annotations)
    if request.evaluator == "coco" and is_lvis:
        raise EvaluationError(
            "annotation JSON has LVIS federated fields; refusing invalid COCOeval scoring. "
            "Select a named LVIS Fixed AP benchmark protocol."
        )
    if request.evaluator == "lvis-fixed" and not is_lvis:
        raise EvaluationError(
            "LVIS Fixed AP requires LVIS federated category and image fields; refusing a "
            "standard COCO annotation JSON"
        )
    prompts, prompt_source = _load_prompt_manifest_document(
        request.prompts, expected_annotation_sha256=sha256_file(request.annotations)
    )
    if prompt_source is None:
        raise EvaluationError(
            "evaluation prompt manifest must bind its annotation hash and prompt protocol"
        )
    if prompt_source.get("prompt_protocol") != protocol["prompt_protocol"]:
        raise EvaluationError(
            f"prompt protocol {prompt_source.get('prompt_protocol')!r} does not match "
            f"benchmark protocol {protocol['prompt_protocol']!r}"
        )
    if protocol["prompt_protocol"] == "yoloe-lvis-v1-synonyms" and (
        prompt_source.get("dataset_yaml_sha256") != _PINNED_LVIS_DATASET_YAML_SHA256
    ):
        raise EvaluationError(
            "official YOLOE LVIS evaluation requires prompts from the pinned dataset YAML"
        )
    _validate_prompt_categories(prompts, annotations)
    images = _resolve_images(request.images, annotations)
    image_index_identity = _image_index_identity(images)
    _prepare_output(
        request.output, request.overwrite, (prediction_name, metrics_name, manifest_name)
    )

    model_started = time.perf_counter()
    model = _load_yoloe(request.checkpoint)
    _set_inference_path(model, request.inference_path)
    model_seconds = time.perf_counter() - model_started

    prompt_started = time.perf_counter()
    if request.mobileclip2 is None:  # guarded by validation; narrows the type
        raise EvaluationError("internal error: MobileCLIP2 path was not resolved")
    prompt_encoder_identity = _set_model_prompts(model, prompts, request.mobileclip2)
    if prompt_encoder_identity.get("weights_sha256") != request.mobileclip2_sha256:
        raise EvaluationError("MobileCLIP2 weights changed during prompt setup")
    prompt_seconds = time.perf_counter() - prompt_started

    inference_started = time.perf_counter()
    predictions, model_speed, postprocess_identity = _predict(
        model, images, prompts, request
    )
    installed_after_inference = _tensor_identity(getattr(model.model, "pe", None))
    if installed_after_inference != prompt_encoder_identity[
        "installed_prompt_embedding_tensor"
    ]:
        raise EvaluationError("YOLOE prompt tensor changed during predictor setup or inference")
    prompt_encoder_identity["installed_after_inference"] = installed_after_inference
    inference_seconds = time.perf_counter() - inference_started
    hardware = _hardware_identity(request.device)

    predictions_path = request.output / prediction_name
    prediction_write_started = time.perf_counter()
    atomic_write_text(
        predictions_path,
        json.dumps(predictions, ensure_ascii=False, separators=(",", ":")) + "\n",
    )
    prediction_write_seconds = time.perf_counter() - prediction_write_started

    evaluator_started = time.perf_counter()
    evaluator_arguments = {
        "image_ids": [record["id"] for record in images],
        "category_ids": [category.id for category in prompts],
        "prediction_count": len(predictions),
    }
    if request.evaluator == "coco":
        metrics, evaluator_identity = _evaluate_coco(
            request.annotations, predictions_path, **evaluator_arguments
        )
    else:
        metrics, evaluator_identity = _evaluate_lvis_fixed(
            request.annotations,
            predictions_path,
            **evaluator_arguments,
            split=str(request.lvis_split),
            inference_max_dets_per_image=request.max_det,
        )
    evaluator_seconds = time.perf_counter() - evaluator_started
    metrics.update(
        {
            "image_count": len(images),
            "category_count": len(prompts),
            "prediction_count": len(predictions),
            "benchmark_protocol_id": protocol["protocol_id"],
            "official_full_split": protocol["official_full_split"],
            "annotation_identity": annotation_identity,
            "image_index_identity": image_index_identity,
            "timing_seconds": {
                "model_load": model_seconds,
                "prompt_encoding_and_setup": prompt_seconds,
                "inference": inference_seconds,
                "evaluator": evaluator_seconds,
            },
            "model_reported_speed": model_speed,
        }
    )
    metrics_path = request.output / metrics_name
    metrics_write_started = time.perf_counter()
    atomic_write_text(
        metrics_path, json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    metrics_write_seconds = time.perf_counter() - metrics_write_started

    prompt_payload = [asdict(category) for category in prompts]
    timing = {
        "model_load": model_seconds,
        "prompt_encoding_and_setup": prompt_seconds,
        "inference": inference_seconds,
        "prediction_write": prediction_write_seconds,
        "evaluator": evaluator_seconds,
        "metrics_write": metrics_write_seconds,
        "through_metrics": time.perf_counter() - started,
    }
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "packages": package_versions(
            (
                "sparrow-ovd",
                "ultralytics",
                "torch",
                "torchvision",
                "clip",
                "numpy",
                "Pillow",
                "pycocotools",
                "lvis",
            )
        ),
        "hardware": hardware,
        "git": git_state(repository_root()),
        "inputs": {
            "checkpoint": str(request.checkpoint),
            "config": str(request.config),
            "image_root": str(request.images),
            "annotations": str(request.annotations),
            "prompt_manifest": str(request.prompts),
            "checkpoint_provenance": checkpoint_provenance["sidecar"],
            "mobileclip2": str(request.mobileclip2),
            "protocol": protocol["protocol_id"],
            "protocol_manifest": protocol["protocol_manifest"],
        },
        "hashes": {
            "checkpoint_sha256": sha256_file(request.checkpoint),
            "checkpoint_provenance_sha256": checkpoint_provenance["sidecar_sha256"],
            "config_file_sha256": sha256_file(request.config),
            "config_semantic_sha256": checkpoint_provenance[
                "resolved_config_semantic_sha256"
            ],
            "annotations_sha256": sha256_file(request.annotations),
            "prompt_manifest_sha256": sha256_file(request.prompts),
            "resolved_prompts_sha256": canonical_sha256(prompt_payload),
            "mobileclip2_sha256": request.mobileclip2_sha256,
            "installed_prompt_embedding_sha256": prompt_encoder_identity[
                "installed_prompt_embedding_tensor"
            ]["content_sha256"],
            "benchmark_protocol_identity_sha256": protocol["identity_sha256"],
            "image_ids_sha256": annotation_identity["image_ids_sha256"],
            "image_index_sha256": image_index_identity["canonical_sha256"],
            "evaluator_identity_sha256": evaluator_identity["identity_sha256"],
            "predictions_sha256": sha256_file(predictions_path),
            "metrics_sha256": sha256_file(metrics_path),
        },
        "prompts_in_model_class_order": prompt_payload,
        "prompt_manifest_source": prompt_source,
        "prompt_encoder": prompt_encoder_identity,
        "checkpoint_provenance": checkpoint_provenance,
        "benchmark_protocol": protocol,
        "annotation_identity": annotation_identity,
        "image_index_identity": image_index_identity,
        "evaluator": evaluator_identity,
        "postprocess": postprocess_identity,
        "inference": {
            "imgsz": request.imgsz,
            "batch": request.batch,
            "device": request.device,
            "conf": request.conf,
            "iou": request.iou,
            "max_det": request.max_det,
            "half": request.half,
            "inference_path": request.inference_path,
            "annotation_json_complete": True,
            "official_full_split": protocol["official_full_split"],
            "split_identity_verified": True,
        },
        "counts": {
            "images": len(images),
            "categories": len(prompts),
            "predictions": len(predictions),
        },
        "timing_seconds": timing,
        "artifacts": {
            "predictions": str(predictions_path),
            "metrics": str(metrics_path),
        },
    }
    manifest_path = request.output / manifest_name
    atomic_write_text(
        manifest_path, json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    return {
        "predictions": str(predictions_path),
        "metrics": str(metrics_path),
        "manifest": str(manifest_path),
        "image_count": len(images),
        "prediction_count": len(predictions),
        "metrics_summary": metrics["metrics"],
    }
