from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from sparrow_ovd.cli import build_parser
from sparrow_ovd.config import repository_root
from sparrow_ovd.evaluation import (
    _OFFICIAL_DATASET_IDENTITIES,
    BBoxEvaluationRequest,
    EvaluationError,
    PromptCategory,
    _annotation_identity,
    _evaluate_coco,
    _evaluate_lvis_fixed,
    _fixed_ap_topk,
    _hardware_identity,
    _load_custom_protocol_manifest,
    _postprocess_identity,
    _resolve_benchmark_protocol,
    _resolve_images,
    _set_model_prompts,
    _tensor_identity,
    load_prompt_manifest,
    prompts_from_annotations,
    prompts_from_dataset_yaml,
    run_bbox_evaluation,
)
from sparrow_ovd.manifest import canonical_sha256, config_sha256, sha256_file


def _write_inputs(tmp_path: Path, *, lvis: bool = False) -> dict[str, Path]:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    config_payload = {
        "name": "evaluated-run",
        "family": "yoloe",
        "model": {"architecture": "yoloe-26n.yaml"},
        "data": "fixture.yaml",
        "train": {"epochs": 1},
        "provenance": {"training_data": ["fixture"], "excluded_data": ["eval"]},
    }
    config = tmp_path / "resolved-config.yaml"
    config.write_text(yaml.safe_dump(config_payload, sort_keys=False), encoding="utf-8")
    checkpoint.with_suffix(".pt.provenance.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "checkpoint": checkpoint.name,
                "sha256": sha256_file(checkpoint),
                "experiment": config_payload["name"],
                "config_sha256": config_sha256(config_payload),
                "resolved_data_sha256": "a" * 64,
                "data_evidence_sha256": "b" * 64,
                "training_data": ["fixture"],
                "excluded_data": ["eval"],
                "implementation": {"name": "fixture"},
                "git": {"commit": "test-commit", "dirty": False, "changed_files": []},
                "resume": {
                    "resumable": False,
                    "reason": "training finalized",
                    "epoch": 0,
                    "total_epochs": 1,
                    "optimizer": False,
                    "scaler": False,
                    "ema": False,
                },
            }
        ),
        encoding="utf-8",
    )
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (32, 24), "red").save(images / "one.jpg")
    (images / "nested").mkdir()
    Image.new("RGB", (40, 30), "blue").save(images / "nested" / "two.jpg")
    categories = [
        {"id": 3, "name": "car"},
        {"id": 9, "name": "boat"},
    ]
    image_records = [
        {"id": 101, "file_name": "one.jpg", "width": 32, "height": 24},
        {"id": 205, "file_name": "nested/two.jpg", "width": 40, "height": 30},
    ]
    if lvis:
        categories[0]["frequency"] = "f"
        image_records[0]["neg_category_ids"] = [9]
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "info": {},
                "images": image_records,
                "annotations": [],
                "categories": categories,
            }
        ),
        encoding="utf-8",
    )
    prompts = tmp_path / "prompts.json"
    prompts.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": {
                    "annotation_sha256": sha256_file(annotations),
                    "category_count": 2,
                    "category_order": "annotation-json-order",
                    "generator": "manual-reviewed",
                    "prompt_protocol": "fixture-aliases",
                },
                "categories": [
                    {"id": 9, "name": "boat", "prompt": "watercraft"},
                    {"id": 3, "name": "car", "prompt": "automobile"},
                ],
            }
        ),
        encoding="utf-8",
    )
    annotation_payload = json.loads(annotations.read_text(encoding="utf-8"))
    identity = _annotation_identity(annotations, annotation_payload)
    protocol_manifest = tmp_path / "fixture-protocol.json"
    protocol_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_id": "fixture-custom-nms",
                "protocol_kind": "custom",
                "official_full_split": False,
                "dataset": {"name": "Fixture", "version": "1", "split": "test"},
                "evaluation": {
                    "evaluator": "coco",
                    "inference_path": "nms",
                    "max_detections": 300,
                    "prompt_protocol": "fixture-aliases",
                },
                "annotation_identity": identity,
            }
        ),
        encoding="utf-8",
    )
    mobileclip2 = tmp_path / "mobileclip2_b.ts"
    mobileclip2.write_bytes(b"fixture-mobileclip2")
    return {
        "checkpoint": checkpoint,
        "config": config,
        "images": images,
        "annotations": annotations,
        "prompts": prompts,
        "output": tmp_path / "output",
        "protocol_manifest": protocol_manifest,
        "inference_path": "nms",
        "mobileclip2": mobileclip2,
        "mobileclip2_sha256": sha256_file(mobileclip2),
    }


class _FakeBoxes:
    def __init__(self, xyxy, conf, classes):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = classes

    def __len__(self):
        return len(self.conf)


class _FakeModel:
    def __init__(self, image_root: Path):
        self.image_root = image_root
        self.model = SimpleNamespace(names={0: "old"}, end2end=False)
        self.embedding_input = None
        self.set_input = None
        self.predict_kwargs = None

    def get_text_pe(self, prompts):
        self.embedding_input = list(prompts)
        return "embeddings"

    def set_classes(self, prompts, embeddings):
        self.set_input = (list(prompts), embeddings)
        self.model.names = dict(enumerate(prompts))

    def predict(self, **kwargs):
        self.predict_kwargs = kwargs
        self.model.end2end = kwargs["end2end"]
        yield SimpleNamespace(
            path=str(self.image_root / "nested" / "two.jpg"),
            boxes=_FakeBoxes([[1.0, 2.0, 11.0, 22.0]], [0.8], [0.0]),
            speed={"inference": 2.0},
        )
        yield SimpleNamespace(
            path=str(self.image_root / "one.jpg"),
            boxes=_FakeBoxes([[2.0, 4.0, 8.0, 14.0]], [0.5], [1.0]),
            speed={"inference": 4.0},
        )


def test_prompt_manifest_preserves_explicit_order(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)
    categories = load_prompt_manifest(paths["prompts"])
    assert [(category.id, category.prompt) for category in categories] == [
        (9, "watercraft"),
        (3, "automobile"),
    ]


def test_glip_prompt_whitespace_requires_complete_metadata_binding(tmp_path: Path) -> None:
    path = tmp_path / "odinw-prompts.json"
    payload = {
        "schema_version": 1,
        "source": {
            "annotation_sha256": "a" * 64,
            "category_count": 1,
            "category_order": "annotation-json-order",
            "dataset_yaml_sha256": "b" * 64,
            "generator": "sparrow data-prepare-odinw35",
            "metadata_commit": "c" * 40,
            "metadata_manifest_sha256": "d" * 64,
            "prompt_protocol": "glip-fixture",
        },
        "categories": [{"id": 1, "name": "o ", "prompt": " "}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_prompt_manifest(path) == [PromptCategory(1, "o ", " ")]

    del payload["source"]["metadata_manifest_sha256"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvaluationError, match="must bind the metadata commit"):
        load_prompt_manifest(path)

    payload["source"]["generator"] = "manual-reviewed"
    del payload["source"]["metadata_commit"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvaluationError, match="trimmed string"):
        load_prompt_manifest(path)


def test_bbox_run_writes_raw_metrics_and_hashed_manifest(tmp_path: Path, monkeypatch) -> None:
    paths = _write_inputs(tmp_path)
    model = _FakeModel(paths["images"])
    monkeypatch.setattr("sparrow_ovd.evaluation._load_yoloe", lambda _: model)
    hardware = {
        "selected_device_argument": "cpu",
        "cuda_available": False,
        "cuda_runtime_version": None,
        "torch_version": "test",
        "selected_gpu": None,
    }
    monkeypatch.setattr("sparrow_ovd.evaluation._hardware_identity", lambda _: hardware)

    def fake_prompt_setup(fake_model, prompts, encoder_path):
        import torch

        prompt_texts = [category.prompt for category in prompts]
        fake_model.embedding_input = prompt_texts
        fake_model.set_input = (prompt_texts, str(encoder_path))
        fake_model.model.names = dict(enumerate(prompt_texts))
        fake_model.model.pe = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
        return {
            "variant": "mobileclip2:b",
            "weights_path": str(encoder_path),
            "weights_sha256": sha256_file(encoder_path),
            "auto_download_disabled": True,
            "installed_prompt_embedding_tensor": _tensor_identity(fake_model.model.pe),
        }

    monkeypatch.setattr("sparrow_ovd.evaluation._set_model_prompts", fake_prompt_setup)

    evaluator_identity = {
        "name": "pycocotools.cocoeval.COCOeval",
        "package": "pycocotools",
        "package_version": "2.0.11",
        "source_sha256": "a" * 64,
        "runner_sha256": "b" * 64,
        "parameters": {"max_detections": [1, 10, 100]},
    }
    evaluator_identity["identity_sha256"] = canonical_sha256(evaluator_identity)

    def fake_evaluate(*args, **kwargs):
        assert kwargs["image_ids"] == [101, 205]
        assert kwargs["category_ids"] == [9, 3]
        assert kwargs["prediction_count"] == 2
        return (
            {
                "schema_version": 1,
                "evaluator": evaluator_identity["name"],
                "iou_type": "bbox",
                "metrics": {"AP": 0.25},
                "official_summary": "summary",
            },
            evaluator_identity,
        )

    monkeypatch.setattr("sparrow_ovd.evaluation._evaluate_coco", fake_evaluate)
    request = BBoxEvaluationRequest(**paths, device="cpu", batch=2)
    summary = run_bbox_evaluation(request)

    raw = json.loads(Path(summary["predictions"]).read_text(encoding="utf-8"))
    assert raw == [
        {
            "image_id": 205,
            "category_id": 9,
            "bbox": [1.0, 2.0, 10.0, 20.0],
            "score": 0.8,
        },
        {
            "image_id": 101,
            "category_id": 3,
            "bbox": [2.0, 4.0, 6.0, 10.0],
            "score": 0.5,
        },
    ]
    assert model.embedding_input == ["watercraft", "automobile"]
    assert model.set_input == (
        ["watercraft", "automobile"],
        str(paths["mobileclip2"]),
    )
    assert model.predict_kwargs["source"] == [
        str(paths["images"] / "one.jpg"),
        str(paths["images"] / "nested" / "two.jpg"),
    ]
    assert model.predict_kwargs["conf"] == 0.001
    assert model.predict_kwargs["max_det"] == 300
    assert model.predict_kwargs["end2end"] is False

    metrics = json.loads(Path(summary["metrics"]).read_text(encoding="utf-8"))
    assert metrics["metrics"]["AP"] == 0.25
    assert metrics["model_reported_speed"]["mean_inference_ms_per_image"] == 3.0
    manifest_path = Path(summary["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["prompts_in_model_class_order"][0] == {
        "id": 9,
        "name": "boat",
        "prompt": "watercraft",
    }
    assert manifest["hashes"]["checkpoint_sha256"] == sha256_file(paths["checkpoint"])
    assert manifest["hashes"]["config_file_sha256"] == sha256_file(paths["config"])
    assert manifest["hashes"]["prompt_manifest_sha256"] == sha256_file(paths["prompts"])
    assert manifest["hashes"]["evaluator_identity_sha256"] == evaluator_identity[
        "identity_sha256"
    ]
    assert manifest["hashes"]["predictions_sha256"] == sha256_file(summary["predictions"])
    assert manifest["hashes"]["metrics_sha256"] == sha256_file(summary["metrics"])
    assert manifest["inference"]["annotation_json_complete"] is True
    assert manifest["inference"]["official_full_split"] is False
    assert manifest["postprocess"]["nms_ran"] is True
    assert manifest["postprocess"]["effective_nms_iou"] == 0.7
    assert len(manifest["hashes"]["installed_prompt_embedding_sha256"]) == 64
    assert manifest["image_index_identity"]["image_count"] == 2
    assert len(manifest["hashes"]["image_index_sha256"]) == 64
    assert manifest["benchmark_protocol"]["protocol_id"] == "fixture-custom-nms"
    assert manifest["counts"] == {"categories": 2, "images": 2, "predictions": 2}
    assert manifest["hardware"] == hardware


def test_named_official_protocol_rejects_tiny_json_before_model_load(
    tmp_path: Path, monkeypatch
) -> None:
    paths = _write_inputs(tmp_path)
    paths.pop("protocol_manifest")
    paths["protocol"] = "yoloe26-coco-val2017-box-text-nms"

    def unexpected_model_load(_):
        raise AssertionError("model must not load before official split identity verifies")

    monkeypatch.setattr("sparrow_ovd.evaluation._load_yoloe", unexpected_model_load)
    with pytest.raises(EvaluationError, match="does not match benchmark protocol"):
        run_bbox_evaluation(BBoxEvaluationRequest(**paths))


def test_official_split_identities_bind_counts_and_canonical_id_digests() -> None:
    coco = _OFFICIAL_DATASET_IDENTITIES["coco-val2017"]
    minival = _OFFICIAL_DATASET_IDENTITIES["lvis-v1-minival"]
    val = _OFFICIAL_DATASET_IDENTITIES["lvis-v1-val"]
    assert (coco["image_count"], coco["annotation_count"], coco["category_count"]) == (
        5_000,
        36_781,
        80,
    )
    assert (
        minival["image_count"],
        minival["annotation_count"],
        minival["category_count"],
    ) == (4_809, 50_672, 1_203)
    assert (val["image_count"], val["annotation_count"], val["category_count"]) == (
        19_809,
        244_707,
        1_203,
    )
    assert coco["image_ids_sha256"] == (
        "da6fc732d63651c32997a20b8f1197813a923613f059986297c5ddd5c6325190"
    )
    assert minival["image_ids_sha256"] == (
        "f17d1b187b0e7261bf8fb02010d72610751112d9792ad2efa77f9846c0b6685c"
    )
    assert val["image_ids_sha256"] == (
        "0ab3b933062e140ef1999114827b234382e92459d33115ef8c0944347d8b8dfd"
    )

    for inference_path in ("e2e", "nms"):
        protocol = _resolve_benchmark_protocol(
            BBoxEvaluationRequest(
                checkpoint=Path("unused"),
                config=Path("unused"),
                images=Path("unused"),
                annotations=Path("unused"),
                prompts=Path("unused"),
                output=Path("unused"),
                protocol=f"yoloe26-coco-val2017-box-text-{inference_path}",
                inference_path=inference_path,
            )
        )
        assert protocol["max_detections"] == 300


def test_postprocess_identity_distinguishes_e2e_from_nms() -> None:
    base = {
        "checkpoint": Path("unused"),
        "config": Path("unused"),
        "images": Path("unused"),
        "annotations": Path("unused"),
        "prompts": Path("unused"),
        "output": Path("unused"),
        "iou": 0.63,
    }
    e2e = _postprocess_identity(BBoxEvaluationRequest(**base, inference_path="e2e"))
    nms = _postprocess_identity(BBoxEvaluationRequest(**base, inference_path="nms"))
    assert e2e["nms_ran"] is False
    assert e2e["effective_nms_iou"] is None
    assert e2e["iou_ignored_by_e2e_bypass"] is True
    assert nms["nms_ran"] is True
    assert nms["effective_nms_iou"] == 0.63
    assert nms["ultralytics_version"] == "8.4.95"
    assert len(nms["implementation_source_sha256"]) == 64


def test_protocol_binds_inference_path_and_max_detections(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)
    with pytest.raises(EvaluationError, match="does not match protocol"):
        run_bbox_evaluation(
            BBoxEvaluationRequest(**{**paths, "inference_path": "e2e"})
        )
    with pytest.raises(EvaluationError, match="protocol-bound value 300"):
        run_bbox_evaluation(BBoxEvaluationRequest(**paths, max_det=100))


def test_custom_protocol_cannot_claim_official_full_split(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)
    protocol = json.loads(paths["protocol_manifest"].read_text(encoding="utf-8"))
    protocol["official_full_split"] = True
    paths["protocol_manifest"].write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(EvaluationError, match="cannot claim an official full split"):
        _load_custom_protocol_manifest(paths["protocol_manifest"])


def test_incomplete_checkpoint_producer_is_rejected_before_model_load(
    tmp_path: Path, monkeypatch
) -> None:
    paths = _write_inputs(tmp_path)
    sidecar = paths["checkpoint"].with_suffix(".pt.provenance.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["resume"]["epoch"] = -1
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    def unexpected_model_load(_):
        raise AssertionError("model must not load before producer completion verifies")

    monkeypatch.setattr("sparrow_ovd.evaluation._load_yoloe", unexpected_model_load)
    with pytest.raises(EvaluationError, match="producer training did not complete"):
        run_bbox_evaluation(BBoxEvaluationRequest(**paths))


def test_prompts_from_annotations_uses_source_order_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    paths = _write_inputs(tmp_path)
    output = tmp_path / "generated" / "prompts.json"
    summary = prompts_from_annotations(paths["annotations"], output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["categories"] == [
        {"id": 3, "name": "car", "prompt": "car"},
        {"id": 9, "name": "boat", "prompt": "boat"},
    ]
    assert payload["source"] == {
        "annotation_sha256": sha256_file(paths["annotations"]),
        "category_count": 2,
        "category_order": "annotation-json-order",
        "generator": "sparrow prompts-from-annotations",
        "prompt_protocol": "exact-annotation-category-names",
    }
    assert summary["prompt_manifest_sha256"] == sha256_file(output)
    assert [category.prompt for category in load_prompt_manifest(output)] == ["car", "boat"]
    with pytest.raises(EvaluationError, match="source hash does not match"):
        load_prompt_manifest(output, expected_annotation_sha256="0" * 64)
    with pytest.raises(EvaluationError, match="already exists"):
        prompts_from_annotations(paths["annotations"], output)

    lvis_root = tmp_path / "lvis-exact-ablation"
    lvis_root.mkdir()
    lvis_paths = _write_inputs(lvis_root, lvis=True)
    lvis_output = lvis_root / "exact-prompts.json"
    prompts_from_annotations(lvis_paths["annotations"], lvis_output)
    lvis_payload = json.loads(lvis_output.read_text(encoding="utf-8"))
    assert lvis_payload["source"]["prompt_protocol"] == (
        "lvis-exact-annotation-names-ablation"
    )


def test_pinned_dataset_yaml_generates_yoloe_lvis_synonym_protocol(tmp_path: Path) -> None:
    annotations = tmp_path / "lvis.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "unused.jpg",
                        "width": 1,
                        "height": 1,
                        "neg_category_ids": [],
                        "not_exhaustive_category_ids": [],
                    }
                ],
                "annotations": [],
                "categories": [
                    {
                        "id": category_id,
                        "name": f"canonical_{category_id}",
                        "frequency": "f",
                        "synonyms": [f"canonical_{category_id}"],
                    }
                    for category_id in range(1, 1_204)
                ],
            }
        ),
        encoding="utf-8",
    )
    dataset_yaml = repository_root() / "configs/datasets/lvis_v1_local.yaml"
    output = tmp_path / "prompts.json"
    summary = prompts_from_dataset_yaml(annotations, dataset_yaml, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["categories"][0] == {
        "id": 1,
        "name": "canonical_1",
        "prompt": "aerosol can/spray can",
    }
    assert payload["categories"][-1]["prompt"] == "zucchini/courgette"
    assert payload["source"]["prompt_protocol"] == "yoloe-lvis-v1-synonyms"
    assert payload["source"]["dataset_yaml_sha256"] == (
        "c6fdd95728aa4c19ba5cbe5ca5a218b9b431b21e9e57bc8724f0ff2274878870"
    )
    assert summary["category_count"] == 1_203


@pytest.mark.parametrize("prefix", [Path(), Path("images")])
def test_official_lvis_image_with_null_file_name_resolves_from_coco_url(
    tmp_path: Path, prefix: Path
) -> None:
    image_root = tmp_path / "dataset"
    image = image_root / prefix / "val2017" / "000000397133.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (64, 48), "green").save(image)
    annotations = {
        "images": [
            {
                "id": 397133,
                "file_name": None,
                "width": 64,
                "height": 48,
                "coco_url": (
                    "http://images.cocodataset.org/val2017/000000397133.jpg"
                ),
            }
        ]
    }

    records = _resolve_images(image_root, annotations)

    assert records == [
        {
            "id": 397133,
            "file_name": None,
            "path": image.resolve(),
            "relative_path": (prefix / "val2017" / image.name).as_posix(),
            "width": 64,
            "height": 48,
            "sha256": sha256_file(image),
        }
    ]


def test_image_dimension_mismatch_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "images"
    root.mkdir()
    image = root / "one.jpg"
    Image.new("RGB", (10, 20)).save(image)
    with pytest.raises(EvaluationError, match="dimension mismatch"):
        _resolve_images(
            root,
            {
                "images": [
                    {"id": 1, "file_name": "one.jpg", "width": 10, "height": 21}
                ]
            },
        )


def test_fixed_ap_topk_is_per_category_and_stable() -> None:
    predictions = [
        {"category_id": 3, "score": 0.2, "tag": "three-low"},
        {"category_id": 9, "score": 0.9, "tag": "nine-high"},
        {"category_id": 3, "score": 0.8, "tag": "three-high"},
        {"category_id": 9, "score": 0.1, "tag": "nine-low"},
        {"category_id": 3, "score": 0.5, "tag": "three-mid"},
    ]
    selected, below = _fixed_ap_topk(predictions, [9, 3], detections_per_category=2)
    assert [prediction["tag"] for prediction in selected] == [
        "nine-high",
        "nine-low",
        "three-high",
        "three-mid",
    ]
    assert below == []


def test_hardware_identity_reports_only_selected_gpu(monkeypatch) -> None:
    properties = SimpleNamespace(
        name="RTX Test",
        uuid="GPU-test-uuid",
        total_memory=48 * 1024**3,
        major=8,
        minor=9,
    )
    fake_torch = SimpleNamespace(
        __version__="2.test",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_properties=lambda index: properties,
        ),
    )
    monkeypatch.setattr(
        "sparrow_ovd.evaluation._load_torch_for_hardware", lambda: fake_torch
    )
    identity = _hardware_identity("cuda:1")
    assert identity == {
        "selected_device_argument": "cuda:1",
        "cuda_available": True,
        "cuda_runtime_version": "12.8",
        "torch_version": "2.test",
        "selected_gpu": {
            "logical_index": 1,
            "name": "RTX Test",
            "uuid": "GPU-test-uuid",
            "total_memory_bytes": 48 * 1024**3,
            "compute_capability": [8, 9],
        },
    }


def test_prompt_setup_installs_and_hashes_fresh_lower_level_tensor(
    tmp_path: Path, monkeypatch
) -> None:
    import torch

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 4, bias=False)
            self.nc = 0

        def get_tpe(self, value):
            return self.projection(value)

    class ModelSequence:
        def __init__(self):
            self.parameter = torch.nn.Parameter(torch.zeros(1))
            self.head = Head()

        def parameters(self):
            yield self.parameter

        def __getitem__(self, index):
            assert index == -1
            return self.head

    class Core:
        def __init__(self):
            self.model = ModelSequence()
            self.text_model = "mobileclip2:b"
            self.names = {0: "stale"}
            self.pe = None

        def set_classes(self, names, embeddings):
            self.names = dict(enumerate(names))
            self.pe = embeddings.clone()
            self.model.head.nc = len(names)

    class Encoder:
        @staticmethod
        def tokenize(texts):
            return torch.arange(len(texts) * 3).reshape(len(texts), 3)

        @staticmethod
        def encode_text(tokens):
            with torch.inference_mode():
                return torch.stack(
                    [
                        tokens[:, 0].float(),
                        tokens[:, 1].float(),
                        tokens[:, 2].float(),
                        tokens[:, 0].float() + 1,
                    ],
                    dim=1,
                )

    core = Core()
    wrapper = SimpleNamespace(model=core, predictor=None)
    encoder_path = tmp_path / "mobileclip2_b.ts"
    encoder_path.write_bytes(b"encoder")
    monkeypatch.setattr(
        "sparrow_ovd.evaluation._build_local_mobileclip2",
        lambda path, device: (
            Encoder(),
            {
                "variant": "mobileclip2:b",
                "weights_path": str(path),
                "weights_sha256": sha256_file(path),
                "auto_download_disabled": True,
            },
        ),
    )

    identity = _set_model_prompts(
        wrapper,
        [PromptCategory(1, "one", "first"), PromptCategory(2, "two", "second")],
        encoder_path,
    )

    assert core.names == {0: "first", 1: "second"}
    assert identity["installed_prompt_count"] == 2
    assert identity["installed_prompt_embedding_tensor"]["shape"] == [1, 2, 4]
    assert len(identity["installed_prompt_embedding_tensor"]["content_sha256"]) == 64


def test_official_cocoeval_backend_and_standard_parameters(tmp_path: Path) -> None:
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "info": {},
                "images": [{"id": 1, "file_name": "unused.jpg", "width": 20, "height": 20}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 7,
                        "bbox": [1, 2, 10, 10],
                        "area": 100,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 7, "name": "object"}],
            }
        ),
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps([{"image_id": 1, "category_id": 7, "bbox": [1, 2, 10, 10], "score": 1.0}]),
        encoding="utf-8",
    )
    metrics, identity = _evaluate_coco(
        annotations,
        predictions,
        image_ids=[1],
        category_ids=[7],
        prediction_count=1,
    )
    assert metrics["metrics"]["AP"] == pytest.approx(1.0)
    assert metrics["metrics"]["AP50"] == pytest.approx(1.0)
    assert identity["package_version"] == "2.0.11"
    assert identity["numerical_dependencies"]["numpy"]
    assert set(identity["dependency_sources_sha256"]) == {
        "pycocotools.cocoeval",
        "pycocotools.coco",
        "pycocotools.mask",
        "pycocotools._mask",
    }
    assert identity["parameters"]["max_detections"] == [1, 10, 100]
    assert len(identity["identity_sha256"]) == 64

    predictions.write_text("[]\n", encoding="utf-8")
    empty_metrics, _ = _evaluate_coco(
        annotations,
        predictions,
        image_ids=[1],
        category_ids=[7],
        prediction_count=0,
    )
    assert empty_metrics["metrics"]["AP"] == pytest.approx(0.0)


def _write_tiny_lvis(tmp_path: Path) -> tuple[Path, Path]:
    annotations = tmp_path / "lvis-v1.json"
    categories = [
        {"id": 1, "name": "rare", "frequency": "r", "synonyms": ["rare"]},
        {"id": 2, "name": "common", "frequency": "c", "synonyms": ["common"]},
        {"id": 3, "name": "frequent", "frequency": "f", "synonyms": ["frequent"]},
    ]
    annotations.write_text(
        json.dumps(
            {
                "info": {},
                "images": [
                    {
                        "id": 10,
                        "file_name": "unused.jpg",
                        "width": 100,
                        "height": 100,
                        "neg_category_ids": [],
                        "not_exhaustive_category_ids": [],
                    }
                ],
                "annotations": [
                    {
                        "id": category["id"],
                        "image_id": 10,
                        "category_id": category["id"],
                        "bbox": [category["id"] * 20, 1, 10, 10],
                        "area": 100,
                    }
                    for category in categories
                ],
                "categories": categories,
            }
        ),
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.lvis.json"
    predictions.write_text(
        json.dumps(
            [
                {
                    "image_id": 10,
                    "category_id": category["id"],
                    "bbox": [category["id"] * 20, 1, 10, 10],
                    "score": 1.0,
                }
                for category in categories
            ]
        ),
        encoding="utf-8",
    )
    return annotations, predictions


@pytest.mark.parametrize("split", ["v1-minival", "v1-val"])
def test_official_lvis_fixed_ap_backend_and_parameterization(
    tmp_path: Path, split: str
) -> None:
    annotations, predictions = _write_tiny_lvis(tmp_path)
    metrics, identity = _evaluate_lvis_fixed(
        annotations,
        predictions,
        image_ids=[10],
        category_ids=[1, 2, 3],
        prediction_count=3,
        split=split,
        inference_max_dets_per_image=300,
    )
    assert metrics["protocol"] == "lvis-v1-fixed-ap"
    assert metrics["metrics"]["AP"] == pytest.approx(1.0)
    assert metrics["metrics"]["APr"] == pytest.approx(1.0)
    assert metrics["metrics"]["APc"] == pytest.approx(1.0)
    assert metrics["metrics"]["APf"] == pytest.approx(1.0)
    assert metrics["categories_below_10000_detections"] == [1, 2, 3]
    parameters = identity["parameters"]
    assert parameters["split"] == split
    assert parameters["inference_max_detections_per_image"] == 300
    assert parameters["fixed_ap_detections_per_category"] == 10_000
    assert parameters["evaluator_max_detections_per_image"] == -1
    assert parameters["standard_lvis_ap"] is False
    assert identity["package_version"] == "0.5.3"
    assert identity["numerical_dependencies"]["numpy"]
    assert {"lvis.eval", "lvis.results", "lvis.lvis"} <= set(
        identity["dependency_sources_sha256"]
    )
    assert identity["fixed_ap_reference"]["commit"] == (
        "87dcb5e072914bce47c8c795312950e75c14d4cf"
    )
    assert len(identity["identity_sha256"]) == 64


def test_cli_exposes_all_provenance_inputs() -> None:
    args = build_parser().parse_args(
        [
            "eval-bbox",
            "best.pt",
            "--config",
            "resolved.yaml",
            "--images",
            "images",
            "--annotations",
            "instances.json",
            "--prompts",
            "prompts.json",
            "--output",
            "eval",
            "--protocol",
            "yoloe26-coco-val2017-box-text-nms",
            "--inference-path",
            "nms",
            "--mobileclip2",
            "mobileclip2_b.ts",
            "--mobileclip2-sha256",
            "a" * 64,
        ]
    )
    assert args.checkpoint == Path("best.pt")
    assert args.config == Path("resolved.yaml")
    assert args.images == Path("images")
    assert args.annotations == Path("instances.json")
    assert args.prompts == Path("prompts.json")
    assert args.protocol == "yoloe26-coco-val2017-box-text-nms"
    assert args.inference_path == "nms"
    assert args.mobileclip2 == Path("mobileclip2_b.ts")
    assert args.max_det is None

    fixed_args = build_parser().parse_args(
        [
            "eval-bbox",
            "best.pt",
            "--config",
            "resolved.yaml",
            "--images",
            "images",
            "--annotations",
            "lvis.json",
            "--prompts",
            "prompts.json",
            "--output",
            "eval",
            "--protocol",
            "yoloe26-lvis-v1-minival-box-text-e2e-fixed-ap",
            "--inference-path",
            "e2e",
            "--mobileclip2",
            "mobileclip2_b.ts",
            "--mobileclip2-sha256",
            "a" * 64,
        ]
    )
    assert fixed_args.inference_path == "e2e"

    prompt_args = build_parser().parse_args(
        [
            "prompts-from-annotations",
            "--annotations",
            "lvis.json",
            "--output",
            "prompts.json",
        ]
    )
    assert prompt_args.annotations == Path("lvis.json")
    assert prompt_args.output == Path("prompts.json")

    yaml_prompt_args = build_parser().parse_args(
        [
            "prompts-from-dataset-yaml",
            "--annotations",
            "lvis.json",
            "--dataset-yaml",
            "configs/datasets/lvis_v1_local.yaml",
            "--output",
            "prompts.json",
        ]
    )
    assert yaml_prompt_args.dataset_yaml == Path("configs/datasets/lvis_v1_local.yaml")
