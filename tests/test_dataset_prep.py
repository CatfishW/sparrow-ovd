import io
import json
import os
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image

from sparrow_ovd.cli import main
from sparrow_ovd.dataset_prep import (
    ArchiveIdentity,
    DatasetPreparationError,
    parse_key_values,
    prepare_lvis,
    prepare_objects365_v1,
    safe_extract_archive,
    verify_archive,
    write_dataset_manifest,
)
from sparrow_ovd.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def _archive_identity(path: Path, *, with_hash: bool = True) -> ArchiveIdentity:
    return ArchiveIdentity(
        path=path,
        expected_bytes=path.stat().st_size,
        expected_sha256=sha256_file(path) if with_hash else None,
    )


def test_archive_verification_and_safe_zip_extraction(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("train2017/one.jpg", b"one")
        handle.writestr("train2017/two.jpg", b"two")

    verification = verify_archive(_archive_identity(archive))
    assert verification == {
        "path": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": sha256_file(archive),
    }

    output = tmp_path / "coco"
    summary = safe_extract_archive(_archive_identity(archive), output)
    assert summary["format"] == "zip"
    assert summary["members"] == 2
    assert (output / "train2017" / "one.jpg").read_bytes() == b"one"

    with pytest.raises(DatasetPreparationError, match="overwrite"):
        safe_extract_archive(_archive_identity(archive), output)


def test_archive_identity_rejects_wrong_size_or_digest(tmp_path: Path) -> None:
    archive = tmp_path / "artifact.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("data.txt", "content")

    with pytest.raises(DatasetPreparationError, match="size mismatch"):
        verify_archive(ArchiveIdentity(archive, archive.stat().st_size + 1))
    with pytest.raises(DatasetPreparationError, match="SHA-256 mismatch"):
        verify_archive(ArchiveIdentity(archive, archive.stat().st_size, "0" * 64))


def test_safe_zip_extraction_rejects_traversal_and_links(tmp_path: Path) -> None:
    traversal = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal, "w") as handle:
        handle.writestr("../escape.txt", "blocked")
    with pytest.raises(DatasetPreparationError, match="unsafe archive member"):
        safe_extract_archive(_archive_identity(traversal, with_hash=False), tmp_path / "output")
    assert not (tmp_path / "escape.txt").exists()
    assert not (tmp_path / "output").exists()

    links = tmp_path / "links.zip"
    info = zipfile.ZipInfo("images/link.jpg")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(links, "w") as handle:
        handle.writestr(info, "../../outside")
    with pytest.raises(DatasetPreparationError, match="symbolic link"):
        safe_extract_archive(_archive_identity(links), tmp_path / "link-output")

    conflicting = tmp_path / "conflicting.zip"
    with zipfile.ZipFile(conflicting, "w") as handle:
        handle.writestr("images", "file")
        handle.writestr("images/one.jpg", "nested")
    with pytest.raises(DatasetPreparationError, match="nested below a file"):
        safe_extract_archive(_archive_identity(conflicting), tmp_path / "conflict-output")


def test_safe_tar_extraction_rejects_links(tmp_path: Path) -> None:
    archive = tmp_path / "images.tar"
    with tarfile.open(archive, "w") as handle:
        regular = tarfile.TarInfo("val2017/one.jpg")
        regular.size = 3
        handle.addfile(regular, io.BytesIO(b"one"))
        link = tarfile.TarInfo("val2017/link.jpg")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        handle.addfile(link)

    with pytest.raises(DatasetPreparationError, match="link or special file"):
        safe_extract_archive(_archive_identity(archive), tmp_path / "output")
    assert not (tmp_path / "output").exists()


def _write_lvis_fixture(tmp_path: Path) -> dict[str, Path]:
    coco = tmp_path / "coco"
    for split, names in {"train2017": ("one.jpg", "two.jpg"), "val2017": ("three.jpg",)}.items():
        for name in names:
            path = coco / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
    annotations = {
        "images": [
            {
                "id": 1,
                "file_name": "COCO_train2017_prefixed-name.jpg",
                "coco_url": "http://images.cocodataset.org/train2017/one.jpg",
            },
            {
                "id": 2,
                "file_name": "two.jpg",
                "coco_url": "http://images.cocodataset.org/train2017/two.jpg",
            },
            {
                "id": 3,
                "file_name": "three.jpg",
                "coco_url": "http://images.cocodataset.org/val2017/three.jpg",
            },
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10},
            {"id": 2, "image_id": 2, "category_id": 20},
            {"id": 3, "image_id": 3, "category_id": 10},
        ],
        "categories": [{"id": 10, "name": "one"}, {"id": 20, "name": "two"}],
    }
    val_json = tmp_path / "downloaded" / "lvis_v1_val.json"
    val_json.parent.mkdir()
    val_json.write_text(json.dumps(annotations), encoding="utf-8")
    minival = tmp_path / "downloaded" / "minival.txt"
    minival.write_text("./images/train2017/one.jpg\n./images/val2017/three.jpg\n", encoding="utf-8")
    val_index = tmp_path / "downloaded" / "val.txt"
    val_index.write_text(
        "./images/train2017/one.jpg\n./images/train2017/two.jpg\n./images/val2017/three.jpg\n",
        encoding="utf-8",
    )
    return {
        "coco": coco,
        "val_json": val_json,
        "val_index": val_index,
        "minival": minival,
    }


@pytest.mark.parametrize("mode", ["symlink", "hardlink", "copy"])
def test_prepare_lvis_materializes_validates_and_manifests(tmp_path: Path, mode: str) -> None:
    inputs = _write_lvis_fixture(tmp_path)
    data_root = tmp_path / "datasets"
    lvis = data_root / "lvis"
    manifest_path = data_root / "manifests" / "lvis-v1.json"
    for split, names in {
        "train2017": ("one.txt", "two.txt"),
        "val2017": ("three.txt",),
    }.items():
        for name in names:
            label = lvis / "labels" / split / name
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("0 0.5 0.5 1 1\n", encoding="utf-8")
    # Match the empty image placeholders created by the pinned label archive.
    (lvis / "images" / "train2017").mkdir(parents=True)
    (lvis / "images" / "val2017").mkdir()

    summary = prepare_lvis(
        coco_root=inputs["coco"],
        lvis_root=lvis,
        val_annotations=inputs["val_json"],
        val_index=inputs["val_index"],
        minival_index=inputs["minival"],
        manifest=manifest_path,
        mode=mode,
        expected_coco_train_images=2,
        expected_coco_val_images=1,
        expected_lvis_val_images=3,
        expected_lvis_val_annotations=3,
        expected_lvis_categories=2,
        expected_val_index_images=3,
        expected_minival_images=2,
    )

    assert summary["counts"] == {
        "categories": 2,
        "minival_images": 2,
        "train2017_images": 2,
        "val2017_images": 1,
        "val_annotations": 3,
        "val_images": 3,
        "val_index_images": 3,
    }
    assert (lvis / "images" / "train2017").is_symlink() is (mode == "symlink")
    assert (lvis / "images" / "train2017" / "one.jpg").is_file()
    if mode == "hardlink":
        assert (
            os.stat(inputs["coco"] / "train2017" / "one.jpg").st_ino
            == os.stat(lvis / "images" / "train2017" / "one.jpg").st_ino
        )
    assert (lvis / "val.txt").read_text(encoding="utf-8").splitlines() == [
        "./images/train2017/one.jpg",
        "./images/train2017/two.jpg",
        "./images/val2017/three.jpg",
    ]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["dataset_id"] == "LVIS"
    assert manifest["version"] == "v1"
    assert manifest["preparation"]["image_materialization"] == mode
    assert {entry["role"] for entry in manifest["artifacts"]} == {
        "minival_index",
        "val_annotations",
        "val_index",
    }
    assert {entry["path"] for entry in manifest["artifacts"]} == {
        "../lvis/annotations/lvis_v1_val.json",
        "../lvis/minival.txt",
        "../lvis/val.txt",
    }

    # Preparation is intentionally idempotent when all identities still match.
    prepare_lvis(
        coco_root=inputs["coco"],
        lvis_root=lvis,
        val_annotations=inputs["val_json"],
        val_index=inputs["val_index"],
        minival_index=inputs["minival"],
        manifest=manifest_path,
        mode=mode,
        expected_coco_train_images=2,
        expected_coco_val_images=1,
        expected_lvis_val_images=3,
        expected_lvis_val_annotations=3,
        expected_lvis_categories=2,
        expected_val_index_images=3,
        expected_minival_images=2,
    )


def test_prepare_lvis_rejects_incorrect_official_counts(tmp_path: Path) -> None:
    inputs = _write_lvis_fixture(tmp_path)
    with pytest.raises(DatasetPreparationError, match="LVIS images count mismatch"):
        prepare_lvis(
            coco_root=inputs["coco"],
            lvis_root=tmp_path / "lvis",
            val_annotations=inputs["val_json"],
            val_index=inputs["val_index"],
            minival_index=inputs["minival"],
            manifest=tmp_path / "manifests" / "lvis-v1.json",
            expected_coco_train_images=2,
            expected_coco_val_images=1,
            expected_lvis_val_images=4,
            expected_lvis_val_annotations=3,
            expected_lvis_categories=2,
            expected_val_index_images=3,
            expected_minival_images=2,
        )


def test_generic_manifest_supports_grounding_dataset_identity_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    annotations = tmp_path / "gqa" / "annotations" / "train.json"
    annotations.parent.mkdir(parents=True)
    annotations.write_text("{}\n", encoding="utf-8")
    fields = parse_key_values(
        [
            "refinement=raw-public",
            "coco_images_excluded=true",
            "preparation.annotation_format=grounding-json",
        ]
    )
    manifest = write_dataset_manifest(
        tmp_path / "manifests" / "gqa.json",
        dataset_id="GQA",
        artifacts={"train_annotations": annotations},
        counts={"train_images": 100},
        fields=fields,
    )
    assert manifest["refinement"] == "raw-public"
    assert manifest["coco_images_excluded"] is True
    assert manifest["preparation"] == {"annotation_format": "grounding-json"}

    cli_output = tmp_path / "manifests" / "flickr30k.json"
    assert (
        main(
            [
                "data-manifest",
                str(cli_output),
                "--dataset-id",
                "Flickr30k",
                "--field",
                "refinement=raw-public",
                "--count",
                "train_images=1",
                "--artifact",
                f"train_annotations={annotations}",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["dataset_id"] == "Flickr30k"
    assert json.loads(cli_output.read_text(encoding="utf-8"))["counts"] == {"train_images": 1}


def _write_jpeg(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def _write_objects365_fixture(tmp_path: Path) -> dict[str, Path]:
    descriptor = ROOT / "configs" / "datasets" / "objects365v1_local.yaml"
    descriptor_payload = yaml.safe_load(descriptor.read_text(encoding="utf-8"))
    names = descriptor_payload["names"]
    categories = [
        {"id": category_id, "name": names[category_id - 1]} for category_id in range(1, 366)
    ]

    train_images = tmp_path / "raw" / "train"
    val_images = tmp_path / "raw" / "val-images"
    _write_jpeg(train_images / "images/v1/patch0/a.jpg", (10, 8), (255, 0, 0))
    _write_jpeg(train_images / "images/v1/patch0/b.jpeg", (7, 9), (0, 255, 0))
    # The val root is already the image container. The converter supports both source layouts.
    _write_jpeg(val_images / "v1/patch1/c.jpg", (12, 6), (0, 0, 255))

    train_payload = {
        "categories": categories,
        "images": [
            {
                "id": 1,
                "file_name": "images/v1/patch0/a.jpg",
                "width": 10,
                "height": 8,
            },
            {
                "id": 2,
                "file_name": "images/v1/patch0/b.jpeg",
                "width": 7,
                "height": 9,
            },
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [-2, 1, 8, 8]},
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [1, 1, 2, 2],
                "iscrowd": 1,
            },
            {"id": 3, "image_id": 2, "category_id": 3, "bbox": [5, 5, 0, 1]},
            {"id": 4, "image_id": 2, "category_id": 4, "bbox": [20, 1, 2, 2]},
        ],
    }
    val_payload = {
        "categories": categories,
        "images": [
            {
                "id": 3,
                "file_name": "images/v1/patch1/c.jpg",
                "width": 12,
                "height": 6,
            }
        ],
        "annotations": [{"id": 5, "image_id": 3, "category_id": 365, "bbox": [3, 1, 4, 2]}],
    }
    annotations = tmp_path / "raw" / "annotations"
    annotations.mkdir()
    train_json = annotations / "objects365_train.json"
    val_json = annotations / "objects365_val.json"
    train_json.write_text(json.dumps(train_payload), encoding="utf-8")
    val_json.write_text(json.dumps(val_payload), encoding="utf-8")
    return {
        "descriptor": descriptor,
        "train_images": train_images,
        "val_images": val_images,
        "train_json": train_json,
        "val_json": val_json,
    }


def _prepare_objects365_fixture(
    tmp_path: Path, inputs: dict[str, Path], mode: str = "symlink"
) -> tuple[dict[str, object], Path, Path]:
    root = tmp_path / "datasets" / "Objects365-v1"
    manifest = tmp_path / "datasets" / "manifests" / "objects365-v1.json"
    summary = prepare_objects365_v1(
        train_annotations=inputs["train_json"],
        val_annotations=inputs["val_json"],
        train_image_root=inputs["train_images"],
        val_image_root=inputs["val_images"],
        descriptor=inputs["descriptor"],
        objects365_root=root,
        manifest=manifest,
        mode=mode,
    )
    return summary, root, manifest


@pytest.mark.parametrize("mode", ["symlink", "hardlink", "copy"])
def test_prepare_objects365_v1_converts_materializes_and_manifests(
    tmp_path: Path, mode: str
) -> None:
    inputs = _write_objects365_fixture(tmp_path)
    train_hash = sha256_file(inputs["train_json"])
    val_hash = sha256_file(inputs["val_json"])
    summary, root, manifest_path = _prepare_objects365_fixture(tmp_path, inputs, mode)

    expected_counts = {
        "categories": 365,
        "train_annotations": 4,
        "train_boxes": 1,
        "train_crowd_skipped": 1,
        "train_degenerate_skipped": 2,
        "train_empty_labels": 1,
        "train_images": 2,
        "val_annotations": 1,
        "val_boxes": 1,
        "val_crowd_skipped": 0,
        "val_degenerate_skipped": 0,
        "val_empty_labels": 0,
        "val_images": 1,
    }
    assert summary["counts"] == expected_counts
    assert sha256_file(inputs["train_json"]) == train_hash
    assert sha256_file(inputs["val_json"]) == val_hash
    assert (root / "annotations/train.json").read_bytes() == inputs["train_json"].read_bytes()
    assert (root / "annotations/val.json").read_bytes() == inputs["val_json"].read_bytes()

    materialized = root / "images/train/v1/patch0/a.jpg"
    source = inputs["train_images"] / "images/v1/patch0/a.jpg"
    assert materialized.is_file()
    assert materialized.is_symlink() is (mode == "symlink")
    if mode == "hardlink":
        assert materialized.samefile(source)
    elif mode == "copy":
        assert not materialized.samefile(source)
        assert materialized.read_bytes() == source.read_bytes()

    clipped_label = (root / "labels/train/v1/patch0/a.txt").read_text(encoding="utf-8")
    class_id, *coordinates = clipped_label.split()
    assert class_id == "0"
    assert [float(value) for value in coordinates] == pytest.approx([0.3, 0.5625, 0.6, 0.875])
    empty_label = root / "labels/train/v1/patch0/b.txt"
    assert empty_label.is_file()
    assert empty_label.read_text(encoding="utf-8") == ""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["dataset_id"] == "Objects365"
    assert manifest["version"] == "v1"
    assert manifest["preparation"] == {
        "annotation_format": "coco-to-yolo",
        "class_count": 365,
        "image_materialization": mode,
    }
    assert manifest["counts"] == expected_counts
    artifacts = {entry["role"]: entry for entry in manifest["artifacts"]}
    assert set(artifacts) == {"descriptor", "train_annotations", "val_annotations"}
    assert artifacts["train_annotations"]["sha256"] == train_hash
    assert artifacts["val_annotations"]["sha256"] == val_hash
    assert artifacts["descriptor"]["sha256"] == sha256_file(inputs["descriptor"])

    with pytest.raises(DatasetPreparationError, match="destination already exists"):
        _prepare_objects365_fixture(tmp_path, inputs, mode)


def test_prepare_objects365_v1_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _write_objects365_fixture(tmp_path)
    root = tmp_path / "prepared" / "Objects365-v1"
    manifest = tmp_path / "prepared" / "manifests" / "objects365-v1.json"

    assert (
        main(
            [
                "data-prepare-objects365-v1",
                "--train-annotations",
                str(inputs["train_json"]),
                "--val-annotations",
                str(inputs["val_json"]),
                "--train-image-root",
                str(inputs["train_images"]),
                "--val-image-root",
                str(inputs["val_images"]),
                "--descriptor",
                str(inputs["descriptor"]),
                "--objects365-root",
                str(root),
                "--manifest",
                str(manifest),
                "--mode",
                "copy",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["objects365_root"] == str(root)
    assert summary["counts"]["categories"] == 365
    assert (root / "labels/train/v1/patch0/a.txt").is_file()
    assert manifest.is_file()


@pytest.mark.parametrize(
    ("case", "error_match"),
    [
        ("category_name", "name mismatch"),
        ("category_count", "categories count mismatch"),
        ("duplicate_category", "category ids must be unique"),
        ("duplicate_image", "image ids must be unique"),
        ("unsafe_path", "unsafe archive member path"),
        ("missing_media", "image is missing"),
        ("wrong_dimensions", "dimensions mismatch"),
        ("unknown_image", "unknown image id"),
        ("unknown_category", "unknown category id"),
        ("duplicate_annotation", "annotation ids must be unique"),
        ("nonfinite_bbox", "non-finite"),
        ("invalid_crowd", "iscrowd must be 0 or 1"),
        ("invalid_val_reference", "unknown image id"),
    ],
)
def test_prepare_objects365_v1_rejects_adversarial_inputs_atomically(
    tmp_path: Path, case: str, error_match: str
) -> None:
    inputs = _write_objects365_fixture(tmp_path)
    annotation_path = (
        inputs["val_json"] if case == "invalid_val_reference" else inputs["train_json"]
    )
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    if case == "category_name":
        payload["categories"][0]["name"] = "not Person"
    elif case == "category_count":
        payload["categories"].pop()
    elif case == "duplicate_category":
        payload["categories"][-1]["id"] = 1
    elif case == "duplicate_image":
        payload["images"][1]["id"] = 1
    elif case == "unsafe_path":
        payload["images"][0]["file_name"] = "../escape.jpg"
    elif case == "missing_media":
        payload["images"][0]["file_name"] = "images/v1/patch0/missing.jpg"
    elif case == "wrong_dimensions":
        payload["images"][0]["width"] += 1
    elif case == "unknown_image":
        payload["annotations"][0]["image_id"] = 999
    elif case == "unknown_category":
        payload["annotations"][0]["category_id"] = 999
    elif case == "duplicate_annotation":
        payload["annotations"][1]["id"] = 1
    elif case == "nonfinite_bbox":
        payload["annotations"][0]["bbox"][0] = float("nan")
    elif case == "invalid_crowd":
        payload["annotations"][0]["iscrowd"] = 2
    elif case == "invalid_val_reference":
        payload["annotations"][0]["image_id"] = 999
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")

    root = tmp_path / "datasets" / "Objects365-v1"
    manifest = tmp_path / "datasets" / "manifests" / "objects365-v1.json"
    with pytest.raises(DatasetPreparationError, match=error_match):
        _prepare_objects365_fixture(tmp_path, inputs)
    assert not root.exists()
    assert not manifest.exists()
    assert not list(root.parent.glob(".Objects365-v1.prepare-*"))


def test_prepare_objects365_v1_rejects_ambiguous_and_escaping_media(tmp_path: Path) -> None:
    inputs = _write_objects365_fixture(tmp_path)
    duplicate = inputs["train_images"] / "v1/patch0/a.jpg"
    _write_jpeg(duplicate, (10, 8), (255, 0, 0))
    with pytest.raises(DatasetPreparationError, match="ambiguous"):
        _prepare_objects365_fixture(tmp_path, inputs)

    duplicate.unlink()
    outside = tmp_path / "outside.jpg"
    _write_jpeg(outside, (10, 8), (255, 0, 0))
    original = inputs["train_images"] / "images/v1/patch0/a.jpg"
    original.unlink()
    original.symlink_to(outside)
    with pytest.raises(DatasetPreparationError, match="escapes its source root"):
        _prepare_objects365_fixture(tmp_path, inputs)
