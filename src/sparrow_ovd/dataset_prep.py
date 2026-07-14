"""Auditable, fail-closed preparation of local detection datasets."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, TextIO

import yaml
from PIL import Image, UnidentifiedImageError
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode
from yaml.resolver import BaseResolver

from .catalog import get_protocol, load_catalog
from .manifest import atomic_write_text, canonical_sha256, sha256_file

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_COCO_SPLITS = ("train2017", "val2017")
_RESERVED_MANIFEST_FIELDS = {"schema_version", "dataset_id", "counts", "artifacts"}
GLIP_ODINW35_COMMIT = "9dda9558c1ef59bb6cdc8e896e2bcab775a68ff0"
GLIP_ODINW35_ALL_SHA256 = (
    "fe0641ef5540cf0e0e0ef9622afa319f3aed8aad948bce0709ef5689434c3dbb"
)
_GLIP_ODINW35_ALL_PATH = PurePosixPath("configs/odinw_35/_all.json")
_ODINW35_CATALOG_PROTOCOL = "gdino15-odinw35-box-zero-shot"
_GLIP_REPOSITORY = "https://github.com/microsoft/GLIP"
_ODINW_DIMENSION_NORMALIZATION_RULES: dict[str, dict[str, Any]] = {
    "ChessPieces_Chess_Pieces.v23-raw.coco": {
        "glip_commit": GLIP_ODINW35_COMMIT,
        "annotation_sha256": (
            "de6465d255172f0d516fd935f6d0d4c88212bf2cb1d752d68759311f60b6b4a8"
        ),
        "change_count": 58,
        "image_ids_sha256": (
            "27cf88f5e481388c273a55dbe71afcabc65f186025f0925611943a825687b66f"
        ),
        "declared_dimensions": [2048, 1372],
        "actual_dimensions": [2048, 1371],
        "normalized_annotation_sha256": (
            "7676711c54484c8dcd613e02ca27a7d479c226b3581e0b5effc63c88727a3774"
        ),
    },
    "selfdrivingCar_fixedLarge_export_": {
        "glip_commit": GLIP_ODINW35_COMMIT,
        "annotation_sha256": (
            "a47663f3964c1ff91ee811f8ca1f54eb04346b943cbf5eff9ac1b8b16155a699"
        ),
        "change_count": 175,
        "image_ids_sha256": (
            "78343a2328ba90ae68ec0f100507ff04f7cd9392a77300e58f56dd988d0893ef"
        ),
        "declared_dimensions": [0, 0],
        "actual_dimensions": [1920, 1200],
        "normalized_annotation_sha256": (
            "5fdbf28734c62c786d7a40836dbe7855a4229fa2fa3dc910a65c8c8439dd2026"
        ),
    },
}


class DatasetPreparationError(RuntimeError):
    """Raised when a dataset artifact cannot be prepared without ambiguity."""


class _OdinWMetadataLoader(yaml.SafeLoader):
    """Safe GLIP YAML loader that rejects ambiguous duplicate mapping keys."""


def _construct_unique_odinw_mapping(
    loader: _OdinWMetadataLoader, node: MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as error:
            raise ConstructorError(
                "while constructing GLIP metadata",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from error
        if duplicate:
            raise ConstructorError(
                "while constructing GLIP metadata",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_OdinWMetadataLoader.add_constructor(
    BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_odinw_mapping,
)


@dataclass(frozen=True)
class ArchiveIdentity:
    """Expected identity of one already-downloaded archive."""

    path: Path
    expected_bytes: int
    expected_sha256: str | None = None


@dataclass(frozen=True)
class _Objects365Image:
    width: int
    height: int
    label_path: Path


def verify_archive(identity: ArchiveIdentity) -> dict[str, Any]:
    """Verify exact archive size and, when supplied, its SHA-256 digest."""

    path = identity.path.expanduser()
    if identity.expected_bytes < 0:
        raise DatasetPreparationError("expected archive byte size must be non-negative")
    if not path.is_file():
        raise DatasetPreparationError(f"archive is not a regular file: {path}")
    actual_bytes = path.stat().st_size
    if actual_bytes != identity.expected_bytes:
        raise DatasetPreparationError(
            f"archive size mismatch for {path}: found {actual_bytes}, "
            f"expected {identity.expected_bytes}"
        )

    expected_hash = identity.expected_sha256
    actual_hash: str | None = None
    if expected_hash is not None:
        expected_hash = expected_hash.lower()
        if _SHA256_RE.fullmatch(expected_hash) is None:
            raise DatasetPreparationError("expected SHA-256 must be 64 lowercase hex characters")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise DatasetPreparationError(
                f"archive SHA-256 mismatch for {path}: found {actual_hash}, "
                f"expected {expected_hash}"
            )
    return {"path": str(path), "bytes": actual_bytes, "sha256": actual_hash}


def _safe_member_path(raw_name: str) -> PurePosixPath:
    if not raw_name or "\x00" in raw_name:
        raise DatasetPreparationError("archive contains an empty or NUL-containing member name")
    normalized = raw_name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise DatasetPreparationError(f"unsafe archive member path: {raw_name!r}")
    if path.parts and path.parts[0].endswith(":"):
        raise DatasetPreparationError(f"unsafe archive member drive path: {raw_name!r}")
    clean_parts = tuple(part for part in path.parts if part not in ("", "."))
    if not clean_parts:
        raise DatasetPreparationError(f"archive member has no usable path: {raw_name!r}")
    return PurePosixPath(*clean_parts)


def _copy_stream(source: BinaryIO, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)


def _validate_member_layout(members: Iterable[tuple[PurePosixPath, bool]]) -> None:
    entries = list(members)
    files = {path for path, is_directory in entries if not is_directory}
    for path, _ in entries:
        if any(parent in files for parent in path.parents if parent != PurePosixPath(".")):
            raise DatasetPreparationError(f"archive member is nested below a file member: {path}")


def _extract_zip(archive: Path, staging: Path) -> int:
    with zipfile.ZipFile(archive) as source:
        members: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        seen: set[PurePosixPath] = set()
        for info in source.infolist():
            member = _safe_member_path(info.filename)
            if member in seen:
                raise DatasetPreparationError(f"archive contains duplicate member: {member}")
            seen.add(member)
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if file_type == stat.S_IFLNK:
                raise DatasetPreparationError(f"archive contains a symbolic link: {member}")
            if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise DatasetPreparationError(f"archive contains a special file: {member}")
            members.append((info, member))
        if not members:
            raise DatasetPreparationError(f"archive is empty: {archive}")
        _validate_member_layout((member, info.is_dir()) for info, member in members)
        for info, member in members:
            target = staging.joinpath(*member.parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                with source.open(info, "r") as handle:
                    _copy_stream(handle, target)
        return len(members)


def _extract_tar(archive: Path, staging: Path) -> int:
    with tarfile.open(archive, mode="r:*") as source:
        members: list[tuple[tarfile.TarInfo, PurePosixPath]] = []
        seen: set[PurePosixPath] = set()
        for info in source.getmembers():
            member = _safe_member_path(info.name)
            if member in seen:
                raise DatasetPreparationError(f"archive contains duplicate member: {member}")
            seen.add(member)
            if not (info.isdir() or info.isfile()):
                raise DatasetPreparationError(
                    f"archive contains a link or special file: {member} ({info.type!r})"
                )
            members.append((info, member))
        if not members:
            raise DatasetPreparationError(f"archive is empty: {archive}")
        _validate_member_layout((member, info.isdir()) for info, member in members)
        for info, member in members:
            target = staging.joinpath(*member.parts)
            if info.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            handle = source.extractfile(info)
            if handle is None:
                raise DatasetPreparationError(f"cannot read archive member: {member}")
            with handle:
                _copy_stream(handle, target)
        return len(members)


def safe_extract_archive(
    identity: ArchiveIdentity,
    destination: str | Path,
) -> dict[str, Any]:
    """Verify and safely extract a ZIP or TAR archive without overwriting files."""

    verification = verify_archive(identity)
    archive = identity.path.expanduser()
    target = Path(destination).expanduser().absolute()
    if target.is_symlink():
        raise DatasetPreparationError(f"extraction destination must not be a symlink: {target}")
    if target.exists() and not target.is_dir():
        raise DatasetPreparationError(f"extraction destination is not a directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.extract-", dir=target.parent))
    moved = False
    try:
        if zipfile.is_zipfile(archive):
            member_count = _extract_zip(archive, staging)
            archive_format = "zip"
        elif tarfile.is_tarfile(archive):
            member_count = _extract_tar(archive, staging)
            archive_format = "tar"
        else:
            raise DatasetPreparationError(f"unsupported archive format: {archive}")

        top_level = sorted(staging.iterdir(), key=lambda item: item.name)
        collisions = [target / item.name for item in top_level if (target / item.name).exists()]
        if collisions:
            raise DatasetPreparationError(
                "refusing to overwrite extracted destination(s): "
                + ", ".join(str(item) for item in collisions[:3])
            )
        if target.exists():
            for item in top_level:
                os.replace(item, target / item.name)
            moved = True
        else:
            os.replace(staging, target)
            moved = True
        return {
            **verification,
            "destination": str(target),
            "format": archive_format,
            "members": member_count,
        }
    finally:
        if not moved or staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _relative_image_files(root: Path) -> list[Path]:
    return sorted(
        (
            candidate.relative_to(root)
            for candidate in root.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in {".jpg", ".jpeg"}
        ),
        key=lambda item: item.as_posix(),
    )


def _materialize_image_tree(source: Path, target: Path, mode: str, expected: int) -> int:
    if not source.is_dir():
        raise DatasetPreparationError(f"COCO image directory is missing: {source}")
    images = _relative_image_files(source)
    if len(images) != expected:
        raise DatasetPreparationError(
            f"image count mismatch for {source}: found {len(images)}, expected {expected}"
        )

    if target.is_symlink():
        if mode == "symlink" and target.resolve() == source.resolve():
            return len(images)
        raise DatasetPreparationError(
            f"existing image target does not match requested mode: {target}"
        )
    # The pinned Ultralytics LVIS label archive creates empty image split
    # directories as placeholders. Replacing a verified-empty placeholder is safe
    # for every materialization mode.
    if target.is_dir() and next(target.iterdir(), None) is None:
        target.rmdir()
    if target.exists():
        if mode == "symlink":
            raise DatasetPreparationError(
                f"existing image target is not an empty directory: {target}"
            )
        else:
            if not target.is_dir() or _relative_image_files(target) != images:
                raise DatasetPreparationError(
                    f"existing image target differs from COCO source: {target}"
                )
            if mode == "hardlink" and any(
                not os.path.samefile(source / relative, target / relative) for relative in images
            ):
                raise DatasetPreparationError(
                    f"existing image target contains files that are not hard links: {target}"
                )
            if mode == "copy" and any(
                (source / relative).stat().st_size != (target / relative).stat().st_size
                or (target / relative).is_symlink()
                for relative in images
            ):
                raise DatasetPreparationError(
                    f"existing copied image target differs in size or type: {target}"
                )
            return len(images)

    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        relative_source = os.path.relpath(source.resolve(), target.parent.resolve())
        target.symlink_to(relative_source, target_is_directory=True)
        return len(images)

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.materialize-", dir=target.parent))
    try:
        for relative in images:
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if mode == "hardlink":
                os.link(source / relative, destination)
            elif mode == "copy":
                shutil.copy2(source / relative, destination)
            else:
                raise DatasetPreparationError(f"unknown image materialization mode: {mode}")
        os.replace(staging, target)
    except OSError as error:
        raise DatasetPreparationError(
            f"cannot {mode} COCO images from {source} to {target}: {error}"
        ) from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return len(images)


def materialize_coco_images(
    coco_root: str | Path,
    lvis_root: str | Path,
    *,
    mode: str = "symlink",
    expected_train_images: int = 118_287,
    expected_val_images: int = 5_000,
) -> dict[str, int]:
    """Link, hard-link, or copy official COCO image splits into the LVIS layout."""

    if mode not in {"symlink", "hardlink", "copy"}:
        raise DatasetPreparationError(
            "image materialization mode must be symlink, hardlink, or copy"
        )
    source_root = Path(coco_root).expanduser().absolute()
    destination_root = Path(lvis_root).expanduser().absolute() / "images"
    return {
        "train2017": _materialize_image_tree(
            source_root / "train2017",
            destination_root / "train2017",
            mode,
            expected_train_images,
        ),
        "val2017": _materialize_image_tree(
            source_root / "val2017",
            destination_root / "val2017",
            mode,
            expected_val_images,
        ),
    }


def _copy_bound_artifact(source: Path, target: Path) -> Path:
    source = source.expanduser().absolute()
    target = target.expanduser().absolute()
    if not source.is_file():
        raise DatasetPreparationError(f"required artifact is missing: {source}")
    if source == target:
        return target
    if target.exists():
        if target.is_file() and sha256_file(target) == sha256_file(source):
            return target
        raise DatasetPreparationError(f"refusing to replace a different artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _lvis_image_path(image: Mapping[str, Any]) -> str:
    file_name = str(image.get("file_name", "")).replace("\\", "/")
    coco_url = str(image.get("coco_url", "")).replace("\\", "/")
    for candidate in (coco_url.split("?", 1)[0], file_name):
        parts = PurePosixPath(candidate).parts
        split = next((name for name in _COCO_SPLITS if name in parts), None)
        basename = PurePosixPath(candidate).name
        if split and basename.lower().endswith(".jpg"):
            return f"images/{split}/{basename}"
    raise DatasetPreparationError(
        f"LVIS image {image.get('id')!r} does not identify a valid COCO 2017 JPEG"
    )


def _load_lvis_annotations(
    path: Path,
    *,
    expected_images: int,
    expected_annotations: int,
    expected_categories: int,
) -> tuple[dict[str, Any], list[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetPreparationError(f"invalid LVIS annotation JSON {path}: {error}") from error
    if not isinstance(payload, dict):
        raise DatasetPreparationError("LVIS annotation JSON must contain an object")
    collections: dict[str, list[Any]] = {}
    for key, expected in (
        ("images", expected_images),
        ("annotations", expected_annotations),
        ("categories", expected_categories),
    ):
        value = payload.get(key)
        if not isinstance(value, list) or len(value) != expected:
            actual = len(value) if isinstance(value, list) else "non-list"
            raise DatasetPreparationError(
                f"LVIS {key} count mismatch: found {actual}, expected {expected}"
            )
        collections[key] = value

    image_ids = [image.get("id") for image in collections["images"] if isinstance(image, dict)]
    category_ids = [
        category.get("id") for category in collections["categories"] if isinstance(category, dict)
    ]
    annotation_ids = [
        annotation.get("id")
        for annotation in collections["annotations"]
        if isinstance(annotation, dict)
    ]
    if (
        len(image_ids) != expected_images
        or any(isinstance(value, bool) or not isinstance(value, int) for value in image_ids)
        or len(set(image_ids)) != expected_images
    ):
        raise DatasetPreparationError("LVIS images must have unique ids")
    if (
        len(category_ids) != expected_categories
        or any(isinstance(value, bool) or not isinstance(value, int) for value in category_ids)
        or len(set(category_ids)) != expected_categories
    ):
        raise DatasetPreparationError("LVIS categories must have unique ids")
    if (
        len(annotation_ids) != expected_annotations
        or any(isinstance(value, bool) or not isinstance(value, int) for value in annotation_ids)
        or len(set(annotation_ids)) != expected_annotations
    ):
        raise DatasetPreparationError("LVIS annotations must have unique ids")
    image_id_set = set(image_ids)
    category_id_set = set(category_ids)
    for annotation in collections["annotations"]:
        if not isinstance(annotation, dict):
            raise DatasetPreparationError("LVIS annotations must contain objects")
        if annotation.get("image_id") not in image_id_set:
            raise DatasetPreparationError("LVIS annotation references an unknown image id")
        if annotation.get("category_id") not in category_id_set:
            raise DatasetPreparationError("LVIS annotation references an unknown category id")

    paths = [_lvis_image_path(image) for image in collections["images"]]
    if len(set(paths)) != len(paths):
        raise DatasetPreparationError("LVIS images resolve to duplicate COCO paths")
    return payload, paths


def _read_lvis_index(
    path: Path,
    lvis_root: Path,
    val_paths: set[str],
    expected: int,
    *,
    label: str,
) -> list[str]:
    try:
        raw_lines = [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    except OSError as error:
        raise DatasetPreparationError(f"cannot read LVIS {label} index {path}: {error}") from error
    if len(raw_lines) != expected:
        raise DatasetPreparationError(
            f"LVIS {label} count mismatch: found {len(raw_lines)}, expected {expected}"
        )
    normalized: list[str] = []
    for raw in raw_lines:
        candidate = raw.replace("\\", "/").removeprefix("./")
        member = _safe_member_path(candidate)
        text = member.as_posix()
        if not text.startswith("images/") or text not in val_paths:
            raise DatasetPreparationError(f"{label} entry is not an LVIS val image: {raw!r}")
        if not (lvis_root / text).is_file():
            raise DatasetPreparationError(f"{label} image is missing: {lvis_root / text}")
        label_path = lvis_root / Path(text.replace("images/", "labels/", 1)).with_suffix(".txt")
        if not label_path.is_file():
            raise DatasetPreparationError(f"{label} YOLO label is missing: {label_path}")
        normalized.append(text)
    if len(set(normalized)) != len(normalized):
        raise DatasetPreparationError(f"LVIS {label} index contains duplicate images")
    return normalized


def _relative_artifact_path(path: Path, manifest_parent: Path) -> str:
    try:
        return os.path.relpath(path, manifest_parent)
    except ValueError:
        return str(path)


def write_dataset_manifest(
    output: str | Path,
    *,
    dataset_id: str,
    artifacts: Mapping[str, str | Path],
    counts: Mapping[str, int] | None = None,
    fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a schema-v1 dataset manifest with role-bound artifact hashes."""

    if not dataset_id.strip():
        raise DatasetPreparationError("dataset_id must not be empty")
    target = Path(output).expanduser().absolute()
    extra = dict(fields or {})
    collision = _RESERVED_MANIFEST_FIELDS & extra.keys()
    if collision:
        raise DatasetPreparationError(
            "custom manifest fields use reserved names: " + ", ".join(sorted(collision))
        )
    if not artifacts:
        raise DatasetPreparationError("at least one manifest artifact is required")
    try:
        json.dumps(extra)
    except (TypeError, ValueError) as error:
        raise DatasetPreparationError(
            f"custom manifest fields must be JSON-serializable: {error}"
        ) from error
    normalized_counts: dict[str, int] = {}
    for key, value in (counts or {}).items():
        if not key or isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise DatasetPreparationError(f"manifest count {key!r} must be a non-negative integer")
        normalized_counts[key] = value
    entries: list[dict[str, Any]] = []
    for role, raw_path in sorted(artifacts.items()):
        path = Path(raw_path).expanduser().absolute()
        if not role or not path.is_file():
            raise DatasetPreparationError(f"manifest artifact is missing for role {role!r}: {path}")
        entries.append(
            {
                "role": role,
                "path": _relative_artifact_path(path, target.parent),
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        **extra,
        "counts": dict(sorted(normalized_counts.items())),
        "artifacts": entries,
    }
    atomic_write_text(target, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def parse_key_values(items: Iterable[str], *, require_integer: bool = False) -> dict[str, Any]:
    """Parse repeatable CLI ``KEY=VALUE`` inputs with dotted nested keys."""

    result: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise DatasetPreparationError(f"expected KEY=VALUE, received {item!r}")
        key, raw_value = item.split("=", 1)
        parts = key.split(".")
        if not key or any(not part for part in parts):
            raise DatasetPreparationError(f"invalid manifest field name: {key!r}")
        try:
            value = int(raw_value) if require_integer else yaml.safe_load(raw_value)
        except (TypeError, ValueError, yaml.YAMLError) as error:
            raise DatasetPreparationError(f"invalid value for {key!r}: {raw_value!r}") from error
        cursor = result
        for part in parts[:-1]:
            existing = cursor.setdefault(part, {})
            if not isinstance(existing, dict):
                raise DatasetPreparationError(f"manifest field conflict at {key!r}")
            cursor = existing
        if parts[-1] in cursor:
            raise DatasetPreparationError(f"duplicate manifest field: {key!r}")
        cursor[parts[-1]] = value
    return result


def parse_artifacts(items: Iterable[str]) -> dict[str, Path]:
    """Parse repeatable CLI ``ROLE=PATH`` artifact bindings."""

    parsed: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise DatasetPreparationError(f"expected ROLE=PATH, received {item!r}")
        role, raw_path = item.split("=", 1)
        if not role or not raw_path or role in parsed:
            raise DatasetPreparationError(f"invalid or duplicate artifact binding: {item!r}")
        parsed[role] = Path(raw_path)
    return parsed


def prepare_lvis(
    *,
    coco_root: str | Path,
    lvis_root: str | Path,
    val_annotations: str | Path,
    val_index: str | Path,
    minival_index: str | Path,
    manifest: str | Path,
    mode: str = "symlink",
    expected_coco_train_images: int = 118_287,
    expected_coco_val_images: int = 5_000,
    expected_lvis_val_images: int = 19_809,
    expected_lvis_val_annotations: int = 244_707,
    expected_lvis_categories: int = 1_203,
    expected_val_index_images: int = 19_626,
    expected_minival_images: int = 4_752,
) -> dict[str, Any]:
    """Prepare and audit LVIS v1 validation assets from local COCO/LVIS files."""

    root = Path(lvis_root).expanduser().absolute()
    image_counts = materialize_coco_images(
        coco_root,
        root,
        mode=mode,
        expected_train_images=expected_coco_train_images,
        expected_val_images=expected_coco_val_images,
    )
    bound_annotations = _copy_bound_artifact(
        Path(val_annotations), root / "annotations" / "lvis_v1_val.json"
    )
    bound_val = _copy_bound_artifact(Path(val_index), root / "val.txt")
    bound_minival = _copy_bound_artifact(Path(minival_index), root / "minival.txt")
    payload, val_paths = _load_lvis_annotations(
        bound_annotations,
        expected_images=expected_lvis_val_images,
        expected_annotations=expected_lvis_val_annotations,
        expected_categories=expected_lvis_categories,
    )
    missing = next((root / path for path in val_paths if not (root / path).is_file()), None)
    if missing is not None:
        raise DatasetPreparationError(
            f"LVIS val image is missing from COCO materialization: {missing}"
        )
    val_index_paths = _read_lvis_index(
        bound_val,
        root,
        set(val_paths),
        expected_val_index_images,
        label="val",
    )
    minival_paths = _read_lvis_index(
        bound_minival,
        root,
        set(val_paths),
        expected_minival_images,
        label="minival",
    )

    counts = {
        "categories": len(payload["categories"]),
        "minival_images": len(minival_paths),
        "train2017_images": image_counts["train2017"],
        "val2017_images": image_counts["val2017"],
        "val_annotations": len(payload["annotations"]),
        "val_images": len(payload["images"]),
        "val_index_images": len(val_index_paths),
    }
    manifest_payload = write_dataset_manifest(
        manifest,
        dataset_id="LVIS",
        fields={
            "version": "v1",
            "preparation": {
                "annotation_format": "lvis-v1",
                "image_materialization": mode,
            },
        },
        counts=counts,
        artifacts={
            "minival_index": bound_minival,
            "val_annotations": bound_annotations,
            "val_index": bound_val,
        },
    )
    return {
        "lvis_root": str(root),
        "manifest": str(Path(manifest).expanduser().absolute()),
        "counts": counts,
        "artifacts": manifest_payload["artifacts"],
    }


def _objects365_source_file(path: str | Path, label: str) -> Path:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise DatasetPreparationError(f"{label} is missing: {candidate}") from error
    if not resolved.is_file():
        raise DatasetPreparationError(f"{label} is not a regular file: {candidate}")
    return resolved


def _objects365_source_root(path: str | Path, split: str) -> Path:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise DatasetPreparationError(
            f"Objects365 {split} image root is missing: {candidate}"
        ) from error
    if not resolved.is_dir():
        raise DatasetPreparationError(
            f"Objects365 {split} image root is not a directory: {candidate}"
        )
    return resolved


def _load_objects365_json(path: Path, split: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetPreparationError(
            f"cannot read Objects365 {split} annotation JSON {path}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise DatasetPreparationError(f"Objects365 {split} annotation JSON must contain an object")
    for key in ("categories", "images", "annotations"):
        if not isinstance(payload.get(key), list):
            raise DatasetPreparationError(
                f"Objects365 {split} annotation JSON field {key!r} must be a list"
            )
    return payload


def _load_objects365_names(path: Path) -> tuple[str, ...]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise DatasetPreparationError(
            f"cannot read Objects365 descriptor {path}: {error}"
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("names"), dict):
        raise DatasetPreparationError("Objects365 descriptor names must be a mapping")
    names = payload["names"]
    if (
        len(names) != 365
        or any(isinstance(key, bool) or not isinstance(key, int) for key in names)
        or set(names) != set(range(365))
        or any(not isinstance(value, str) or not value for value in names.values())
    ):
        raise DatasetPreparationError(
            "Objects365 descriptor names must map every integer id from 0 through 364 "
            "to a nonempty string"
        )
    return tuple(names[index] for index in range(365))


def _validate_objects365_categories(
    categories: list[Any], names: tuple[str, ...], split: str
) -> None:
    if len(categories) != 365:
        raise DatasetPreparationError(
            f"Objects365 {split} categories count mismatch: found {len(categories)}, expected 365"
        )
    seen: set[int] = set()
    for category in categories:
        if not isinstance(category, dict):
            raise DatasetPreparationError(f"Objects365 {split} categories must contain objects")
        category_id = category.get("id")
        if (
            isinstance(category_id, bool)
            or not isinstance(category_id, int)
            or not 1 <= category_id <= 365
            or category_id in seen
        ):
            raise DatasetPreparationError(
                f"Objects365 {split} category ids must be unique integers from 1 through 365"
            )
        seen.add(category_id)
        expected_name = names[category_id - 1]
        if category.get("name") != expected_name:
            raise DatasetPreparationError(
                f"Objects365 {split} category {category_id} name mismatch: "
                f"found {category.get('name')!r}, expected {expected_name!r}"
            )
    if seen != set(range(1, 366)):
        raise DatasetPreparationError(
            f"Objects365 {split} category ids must exactly cover 1 through 365"
        )


def _objects365_relative_paths(raw_name: Any, split: str) -> tuple[PurePosixPath, PurePosixPath]:
    if not isinstance(raw_name, str):
        raise DatasetPreparationError(f"Objects365 {split} image file_name must be a string")
    source_relative = _safe_member_path(raw_name)
    if source_relative.suffix.lower() not in {".jpg", ".jpeg"}:
        raise DatasetPreparationError(f"Objects365 {split} image is not a JPEG path: {raw_name!r}")
    output_parts = source_relative.parts
    if output_parts[0].lower() == "images":
        output_parts = output_parts[1:]
    if not output_parts or any(part.lower() in {"images", "labels"} for part in output_parts):
        raise DatasetPreparationError(
            f"Objects365 {split} image path cannot be mirrored safely: {raw_name!r}"
        )
    return source_relative, PurePosixPath(*output_parts)


def _resolve_objects365_image(
    source_root: Path, source_relative: PurePosixPath, split: str
) -> Path:
    relative_options = [source_relative]
    if source_relative.parts[0].lower() == "images" and len(source_relative.parts) > 1:
        relative_options.append(PurePosixPath(*source_relative.parts[1:]))

    matches: list[Path] = []
    for relative in relative_options:
        candidate = source_root.joinpath(*relative.parts)
        if not candidate.exists():
            continue
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(source_root)
        except (OSError, ValueError) as error:
            raise DatasetPreparationError(
                f"Objects365 {split} image escapes its source root: {candidate}"
            ) from error
        if not resolved.is_file():
            raise DatasetPreparationError(
                f"Objects365 {split} image is not a regular file: {candidate}"
            )
        if resolved not in matches:
            matches.append(resolved)
    if not matches:
        raise DatasetPreparationError(
            f"Objects365 {split} image is missing below {source_root}: {source_relative}"
        )
    if len(matches) != 1:
        raise DatasetPreparationError(
            f"Objects365 {split} image path is ambiguous below {source_root}: {source_relative}"
        )
    return matches[0]


def _materialize_objects365_image(
    source: Path,
    staging_destination: Path,
    final_destination: Path,
    mode: str,
) -> None:
    staging_destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "symlink":
            target = os.path.relpath(source, final_destination.parent)
            staging_destination.symlink_to(target)
        elif mode == "hardlink":
            os.link(source, staging_destination)
        else:
            shutil.copy2(source, staging_destination)
    except OSError as error:
        raise DatasetPreparationError(
            f"cannot materialize Objects365 image {source} as {final_destination}: {error}"
        ) from error


class _LabelWriterCache:
    def __init__(self, maximum_open_files: int = 128) -> None:
        self.maximum_open_files = maximum_open_files
        self.handles: OrderedDict[Path, TextIO] = OrderedDict()

    def write(self, path: Path, line: str) -> None:
        handle = self.handles.pop(path, None)
        if handle is None:
            if len(self.handles) >= self.maximum_open_files:
                _, oldest = self.handles.popitem(last=False)
                oldest.close()
            handle = path.open("a", encoding="utf-8")
        self.handles[path] = handle
        handle.write(line)

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()


def _objects365_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DatasetPreparationError(f"{label} must be a positive integer")
    return value


def _objects365_bbox(value: Any, split: str, annotation_id: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != 4:
        raise DatasetPreparationError(
            f"Objects365 {split} annotation {annotation_id} bbox must contain four numbers"
        )
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise DatasetPreparationError(
            f"Objects365 {split} annotation {annotation_id} bbox must contain four numbers"
        )
    numbers = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in numbers):
        raise DatasetPreparationError(
            f"Objects365 {split} annotation {annotation_id} bbox contains a non-finite value"
        )
    return numbers


def _prepare_objects365_split(
    *,
    payload: dict[str, Any],
    split: str,
    source_root: Path,
    staging_root: Path,
    final_root: Path,
    mode: str,
) -> dict[str, int]:
    image_records: dict[int, _Objects365Image] = {}
    output_image_paths: set[PurePosixPath] = set()
    output_label_paths: set[PurePosixPath] = set()
    source_paths: set[Path] = set()
    images = payload["images"]
    if not images:
        raise DatasetPreparationError(f"Objects365 {split} images must not be empty")

    for image in images:
        if not isinstance(image, dict):
            raise DatasetPreparationError(f"Objects365 {split} images must contain objects")
        image_id = _objects365_positive_int(image.get("id"), f"Objects365 {split} image id")
        if image_id in image_records:
            raise DatasetPreparationError(f"Objects365 {split} image ids must be unique")
        width = _objects365_positive_int(
            image.get("width"), f"Objects365 {split} image {image_id} width"
        )
        height = _objects365_positive_int(
            image.get("height"), f"Objects365 {split} image {image_id} height"
        )
        source_relative, output_relative = _objects365_relative_paths(image.get("file_name"), split)
        label_relative = output_relative.with_suffix(".txt")
        if output_relative in output_image_paths or label_relative in output_label_paths:
            raise DatasetPreparationError(
                f"Objects365 {split} images resolve to duplicate output paths: {output_relative}"
            )
        source = _resolve_objects365_image(source_root, source_relative, split)
        if source in source_paths:
            raise DatasetPreparationError(
                f"Objects365 {split} images resolve to duplicate source media: {source}"
            )
        try:
            with Image.open(source) as decoded:
                actual_size = decoded.size
                image_format = decoded.format
                decoded.verify()
        except (
            Image.DecompressionBombError,
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            ValueError,
        ) as error:
            raise DatasetPreparationError(
                f"Objects365 {split} image cannot be decoded: {source}: {error}"
            ) from error
        if image_format != "JPEG":
            raise DatasetPreparationError(
                f"Objects365 {split} image media is not JPEG: {source} ({image_format!r})"
            )
        if actual_size != (width, height):
            raise DatasetPreparationError(
                f"Objects365 {split} image dimensions mismatch for {source}: "
                f"JSON {(width, height)}, media {actual_size}"
            )

        image_path = staging_root / "images" / split / Path(*output_relative.parts)
        final_image_path = final_root / "images" / split / Path(*output_relative.parts)
        label_path = staging_root / "labels" / split / Path(*label_relative.parts)
        _materialize_objects365_image(source, image_path, final_image_path, mode)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.touch(exist_ok=False)
        image_records[image_id] = _Objects365Image(width, height, label_path)
        output_image_paths.add(output_relative)
        output_label_paths.add(label_relative)
        source_paths.add(source)

    annotations = payload["annotations"]
    seen_annotation_ids: set[int] = set()
    nonempty_image_ids: set[int] = set()
    crowd_skipped = 0
    degenerate_skipped = 0
    box_count = 0
    writers = _LabelWriterCache()
    try:
        for annotation in annotations:
            if not isinstance(annotation, dict):
                raise DatasetPreparationError(
                    f"Objects365 {split} annotations must contain objects"
                )
            annotation_id = _objects365_positive_int(
                annotation.get("id"), f"Objects365 {split} annotation id"
            )
            if annotation_id in seen_annotation_ids:
                raise DatasetPreparationError(f"Objects365 {split} annotation ids must be unique")
            seen_annotation_ids.add(annotation_id)
            image_id = _objects365_positive_int(
                annotation.get("image_id"),
                f"Objects365 {split} annotation {annotation_id} image_id",
            )
            image_record = image_records.get(image_id)
            if image_record is None:
                raise DatasetPreparationError(
                    f"Objects365 {split} annotation {annotation_id} references "
                    f"unknown image id {image_id}"
                )
            category_id = _objects365_positive_int(
                annotation.get("category_id"),
                f"Objects365 {split} annotation {annotation_id} category_id",
            )
            if category_id > 365:
                raise DatasetPreparationError(
                    f"Objects365 {split} annotation {annotation_id} references "
                    f"unknown category id {category_id}"
                )
            crowd = annotation.get("iscrowd", 0)
            if isinstance(crowd, bool):
                crowd = int(crowd)
            elif not isinstance(crowd, int) or crowd not in (0, 1):
                raise DatasetPreparationError(
                    f"Objects365 {split} annotation {annotation_id} iscrowd must be 0 or 1"
                )
            x, y, box_width, box_height = _objects365_bbox(
                annotation.get("bbox"), split, annotation_id
            )
            if crowd:
                crowd_skipped += 1
                continue
            if box_width <= 0 or box_height <= 0:
                degenerate_skipped += 1
                continue
            x2 = x + box_width
            y2 = y + box_height
            if not math.isfinite(x2) or not math.isfinite(y2):
                raise DatasetPreparationError(
                    f"Objects365 {split} annotation {annotation_id} bbox overflows"
                )
            x1_clipped = min(max(x, 0.0), float(image_record.width))
            y1_clipped = min(max(y, 0.0), float(image_record.height))
            x2_clipped = min(max(x2, 0.0), float(image_record.width))
            y2_clipped = min(max(y2, 0.0), float(image_record.height))
            clipped_width = x2_clipped - x1_clipped
            clipped_height = y2_clipped - y1_clipped
            if clipped_width <= 0 or clipped_height <= 0:
                degenerate_skipped += 1
                continue
            center_x = (x1_clipped + x2_clipped) / (2 * image_record.width)
            center_y = (y1_clipped + y2_clipped) / (2 * image_record.height)
            normalized_width = clipped_width / image_record.width
            normalized_height = clipped_height / image_record.height
            writers.write(
                image_record.label_path,
                f"{category_id - 1} {center_x:.10g} {center_y:.10g} "
                f"{normalized_width:.10g} {normalized_height:.10g}\n",
            )
            nonempty_image_ids.add(image_id)
            box_count += 1
    finally:
        writers.close()

    return {
        f"{split}_images": len(image_records),
        f"{split}_annotations": len(annotations),
        f"{split}_boxes": box_count,
        f"{split}_crowd_skipped": crowd_skipped,
        f"{split}_degenerate_skipped": degenerate_skipped,
        f"{split}_empty_labels": len(image_records) - len(nonempty_image_ids),
    }


def _publish_objects365_manifest(
    output: Path,
    *,
    artifacts: Mapping[str, Path],
    counts: Mapping[str, int],
    mode: str,
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.publish-", dir=output.parent
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        payload = write_dataset_manifest(
            temporary,
            dataset_id="Objects365",
            fields={
                "version": "v1",
                "preparation": {
                    "annotation_format": "coco-to-yolo",
                    "class_count": 365,
                    "image_materialization": mode,
                },
            },
            counts=counts,
            artifacts=artifacts,
        )
        try:
            os.link(temporary, output)
        except FileExistsError as error:
            raise DatasetPreparationError(
                f"Objects365 manifest already exists; refusing to overwrite: {output}"
            ) from error
        except OSError as error:
            raise DatasetPreparationError(
                f"cannot publish Objects365 manifest {output}: {error}"
            ) from error
        return payload
    finally:
        temporary.unlink(missing_ok=True)


def prepare_objects365_v1(
    *,
    train_annotations: str | Path,
    val_annotations: str | Path,
    train_image_root: str | Path,
    val_image_root: str | Path,
    descriptor: str | Path,
    objects365_root: str | Path,
    manifest: str | Path,
    mode: str = "symlink",
) -> dict[str, Any]:
    """Validate and atomically prepare Objects365-v1 COCO JSON as mirrored YOLO data."""

    if mode not in {"symlink", "hardlink", "copy"}:
        raise DatasetPreparationError(
            f"unsupported Objects365 image materialization mode: {mode!r}"
        )
    requested_root = Path(objects365_root).expanduser().absolute()
    requested_root.parent.mkdir(parents=True, exist_ok=True)
    root = requested_root.parent.resolve() / requested_root.name
    manifest_path = Path(manifest).expanduser().resolve(strict=False)
    if root.exists() or root.is_symlink():
        raise DatasetPreparationError(
            f"Objects365 destination already exists; refusing to overwrite: {root}"
        )
    if manifest_path.exists() or manifest_path.is_symlink():
        raise DatasetPreparationError(
            f"Objects365 manifest already exists; refusing to overwrite: {manifest_path}"
        )
    try:
        manifest_path.relative_to(root)
    except ValueError:
        pass
    else:
        raise DatasetPreparationError("Objects365 manifest must be outside the dataset root")

    train_source = _objects365_source_file(train_annotations, "train annotation JSON")
    val_source = _objects365_source_file(val_annotations, "val annotation JSON")
    if train_source == val_source:
        raise DatasetPreparationError("Objects365 train and val annotation JSONs must differ")
    descriptor_source = _objects365_source_file(descriptor, "Objects365 descriptor")
    source_roots = {
        "train": _objects365_source_root(train_image_root, "train"),
        "val": _objects365_source_root(val_image_root, "val"),
    }

    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.prepare-", dir=root.parent))
    published = False
    try:
        staged_descriptor = staging / "annotations" / "descriptor.yaml"
        with descriptor_source.open("rb") as source_handle:
            _copy_stream(source_handle, staged_descriptor)
        names = _load_objects365_names(staged_descriptor)
        counts: dict[str, int] = {"categories": len(names)}

        annotation_sources = {"train": train_source, "val": val_source}
        for split in ("train", "val"):
            staged_annotations = staging / "annotations" / f"{split}.json"
            with annotation_sources[split].open("rb") as source_handle:
                _copy_stream(source_handle, staged_annotations)
            payload = _load_objects365_json(staged_annotations, split)
            _validate_objects365_categories(payload["categories"], names, split)
            counts.update(
                _prepare_objects365_split(
                    payload=payload,
                    split=split,
                    source_root=source_roots[split],
                    staging_root=staging,
                    final_root=root,
                    mode=mode,
                )
            )
            del payload

        if root.exists() or root.is_symlink():
            raise DatasetPreparationError(
                f"Objects365 destination appeared during preparation: {root}"
            )
        try:
            os.replace(staging, root)
        except OSError as error:
            raise DatasetPreparationError(
                f"cannot publish Objects365 destination {root}: {error}"
            ) from error
        published = True
        manifest_payload = _publish_objects365_manifest(
            manifest_path,
            artifacts={
                "descriptor": root / "annotations" / "descriptor.yaml",
                "train_annotations": root / "annotations" / "train.json",
                "val_annotations": root / "annotations" / "val.json",
            },
            counts=counts,
            mode=mode,
        )
        return {
            "objects365_root": str(root),
            "manifest": str(manifest_path),
            "counts": counts,
            "artifacts": manifest_payload["artifacts"],
        }
    except DatasetPreparationError:
        if published:
            shutil.rmtree(root, ignore_errors=True)
        raise
    except OSError as error:
        if published:
            shutil.rmtree(root, ignore_errors=True)
        raise DatasetPreparationError(f"Objects365 preparation failed: {error}") from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _run_git(root: Path, arguments: list[str], label: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DatasetPreparationError(f"cannot inspect pinned GLIP metadata: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "git failed"
        raise DatasetPreparationError(f"cannot {label} in GLIP metadata checkout: {detail}")
    return completed.stdout.strip()


def _verify_glip_checkout(root: Path, expected_commit: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", expected_commit) is None:
        raise DatasetPreparationError("expected GLIP commit must be 40 lowercase hex characters")
    try:
        resolved = root.expanduser().resolve(strict=True)
    except OSError as error:
        raise DatasetPreparationError(f"GLIP metadata root is missing: {root}") from error
    if not resolved.is_dir():
        raise DatasetPreparationError(f"GLIP metadata root is not a directory: {resolved}")
    actual_commit = _run_git(resolved, ["rev-parse", "HEAD"], "resolve HEAD")
    if actual_commit != expected_commit:
        raise DatasetPreparationError(
            f"GLIP metadata commit mismatch: found {actual_commit}, expected {expected_commit}"
        )
    return str(resolved)


def _canonical_odinw35_components() -> tuple[str, ...]:
    protocol = get_protocol(load_catalog(), _ODINW35_CATALOG_PROTOCOL)
    aggregation = protocol.get("evaluation", {}).get("aggregation", {})
    components = aggregation.get("components")
    if (
        not isinstance(components, list)
        or len(components) != 35
        or len(set(components)) != 35
        or any(
            not isinstance(component, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", component) is None
            for component in components
        )
    ):
        raise DatasetPreparationError(
            "benchmark catalog does not contain 35 safe, unique ODinW component ids"
        )
    return tuple(components)


def _load_odinw35_metadata_membership(
    glip_root: Path, *, expected_commit: str
) -> tuple[Path, str, tuple[str, ...], tuple[Path, ...]]:
    all_json = glip_root / Path(*_GLIP_ODINW35_ALL_PATH.parts)
    if not all_json.is_file():
        raise DatasetPreparationError(f"pinned GLIP ODinW35 _all.json is missing: {all_json}")
    all_sha256 = sha256_file(all_json)
    if expected_commit == GLIP_ODINW35_COMMIT and all_sha256 != GLIP_ODINW35_ALL_SHA256:
        raise DatasetPreparationError(
            "GLIP ODinW35 _all.json does not match its pinned commit identity"
        )
    try:
        payload = json.loads(all_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetPreparationError(f"cannot read GLIP ODinW35 _all.json: {error}") from error
    if not isinstance(payload, list) or any(not isinstance(item, str) for item in payload):
        raise DatasetPreparationError("GLIP ODinW35 _all.json must contain a list of config paths")

    components = _canonical_odinw35_components()
    expected_paths = tuple(f"configs/odinw_35/{component}.yaml" for component in components)
    actual_paths = tuple(payload)
    if actual_paths != expected_paths:
        missing = sorted(set(expected_paths) - set(actual_paths))
        unexpected = sorted(set(actual_paths) - set(expected_paths))
        order_only = not missing and not unexpected
        raise DatasetPreparationError(
            "GLIP ODinW35 _all.json does not exactly match canonical catalog membership; "
            f"missing={missing}, unexpected={unexpected}, order_mismatch={order_only}"
        )

    config_paths: list[Path] = []
    for relative in expected_paths:
        config = (glip_root / relative).resolve(strict=False)
        try:
            config.relative_to(glip_root)
        except ValueError as error:
            raise DatasetPreparationError(
                f"GLIP component config escapes metadata root: {relative}"
            ) from error
        if not config.is_file():
            raise DatasetPreparationError(f"GLIP component config is missing: {config}")
        config_paths.append(config)

    status = _run_git(
        glip_root,
        ["status", "--porcelain=v1", "--untracked-files=no", "--", *expected_paths],
        "check component config status",
    )
    all_status = _run_git(
        glip_root,
        [
            "status",
            "--porcelain=v1",
            "--untracked-files=no",
            "--",
            _GLIP_ODINW35_ALL_PATH.as_posix(),
        ],
        "check _all.json status",
    )
    if status or all_status:
        changes = "\n".join(item for item in (all_status, status) if item)
        raise DatasetPreparationError(
            "pinned GLIP ODinW35 metadata has tracked local modifications:\n" + changes
        )
    return all_json, all_sha256, components, tuple(config_paths)


def _load_glip_component_config(path: Path, component: str) -> dict[str, Any]:
    try:
        payload = yaml.load(
            path.read_text(encoding="utf-8"), Loader=_OdinWMetadataLoader
        )
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise DatasetPreparationError(
            f"cannot read GLIP config for {component}: {error}"
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("DATASETS"), dict):
        raise DatasetPreparationError(f"GLIP config {component} has no DATASETS mapping")
    return payload


def _parse_glip_sequence(value: Any, label: str) -> list[Any] | tuple[Any, ...]:
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError) as error:
                raise DatasetPreparationError(f"{label} is not a serialized sequence") from error
    if not isinstance(parsed, (list, tuple)):
        raise DatasetPreparationError(f"{label} must be a list or tuple")
    return parsed


def _component_eval_registration(
    config: dict[str, Any], component: str
) -> tuple[str, str, str, list[Any], list[Any] | None]:
    datasets = config["DATASETS"]
    selected = _parse_glip_sequence(datasets.get("TEST"), f"{component} DATASETS.TEST")
    if len(selected) != 1 or not isinstance(selected[0], str) or not selected[0]:
        raise DatasetPreparationError(
            f"{component} DATASETS.TEST must select exactly one named evaluation split"
        )
    split = selected[0]
    registrations = datasets.get("REGISTER")
    if not isinstance(registrations, dict) or split not in registrations:
        raise DatasetPreparationError(
            f"{component} evaluation split {split!r} has no explicit registration"
        )
    registration = registrations[split]
    if not isinstance(registration, dict) or set(registration) != {"ann_file", "img_dir"}:
        raise DatasetPreparationError(
            f"{component} evaluation registration must contain only ann_file and img_dir"
        )
    ann_file = registration.get("ann_file")
    img_dir = registration.get("img_dir")
    if not isinstance(ann_file, str) or not ann_file or not isinstance(img_dir, str) or not img_dir:
        raise DatasetPreparationError(
            f"{component} evaluation registration paths must be non-empty strings"
        )

    override = _parse_glip_sequence(
        datasets.get("OVERRIDE_CATEGORY"), f"{component} DATASETS.OVERRIDE_CATEGORY"
    )
    caption_raw = datasets.get("CAPTION_PROMPT")
    caption = (
        _parse_glip_sequence(caption_raw, f"{component} DATASETS.CAPTION_PROMPT")
        if caption_raw is not None
        else None
    )
    return (
        split,
        ann_file,
        img_dir,
        list(override),
        list(caption) if caption is not None else None,
    )


def _resolve_logical_odinw_path(
    odinw_root: Path, raw_path: str, *, label: str, require_directory: bool
) -> Path:
    if "\\" in raw_path or "\x00" in raw_path:
        raise DatasetPreparationError(f"{label} is not a safe POSIX path: {raw_path!r}")
    normalized = raw_path.rstrip("/")
    parts = normalized.split("/")
    if (
        not normalized
        or any(part in {"", ".", ".."} for part in parts)
        or parts[0] != "odinw"
    ):
        raise DatasetPreparationError(
            f"{label} must be an explicit safe path below GLIP's logical odinw/ root: "
            f"{raw_path!r}"
        )
    candidate = odinw_root.joinpath(*parts[1:])
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise DatasetPreparationError(f"{label} is missing: {candidate}") from error
    try:
        resolved.relative_to(odinw_root)
    except ValueError as error:
        raise DatasetPreparationError(
            f"{label} escapes the extracted ODinW root: {candidate}"
        ) from error
    expected_type = resolved.is_dir() if require_directory else resolved.is_file()
    if not expected_type:
        kind = "directory" if require_directory else "regular file"
        raise DatasetPreparationError(f"{label} is not a {kind}: {resolved}")
    return resolved


def _unique_integer_ids(records: list[Any], label: str) -> list[int]:
    ids: list[int] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DatasetPreparationError(f"ODinW {label} {index} must be an object")
        value = record.get("id")
        if isinstance(value, bool) or not isinstance(value, int):
            raise DatasetPreparationError(f"ODinW {label} {index} id must be an integer")
        ids.append(value)
    if len(ids) != len(set(ids)):
        raise DatasetPreparationError(f"ODinW {label} ids must be unique")
    return ids


def _audit_odinw_annotations(
    annotations_path: Path,
    image_root: Path,
    component: str,
    *,
    glip_commit: str,
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    try:
        payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetPreparationError(
            f"cannot read ODinW annotations for {component}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise DatasetPreparationError(f"ODinW annotations for {component} must be an object")
    for key in ("images", "annotations", "categories"):
        if not isinstance(payload.get(key), list):
            raise DatasetPreparationError(
                f"ODinW annotations for {component} field {key!r} must be a list"
            )
    if not payload["images"] or not payload["categories"]:
        raise DatasetPreparationError(
            f"ODinW annotations for {component} must contain images and categories"
        )

    image_ids = _unique_integer_ids(payload["images"], "image")
    category_ids = _unique_integer_ids(payload["categories"], "category")
    _unique_integer_ids(payload["annotations"], "annotation")
    image_id_set = set(image_ids)
    category_id_set = set(category_ids)

    category_names: list[str] = []
    for index, record in enumerate(payload["categories"]):
        name = record.get("name")
        if not isinstance(name, str) or not name:
            raise DatasetPreparationError(
                f"ODinW category {index} for {component} must have a non-empty name"
            )
        category_names.append(name)
    if len(category_names) != len(set(category_names)):
        raise DatasetPreparationError(
            f"ODinW annotation category names for {component} must be unique exactly as stored"
        )

    source_annotation_sha256 = sha256_file(annotations_path)
    seen_image_paths: set[Path] = set()
    pending_dimension_changes: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index, record in enumerate(payload["images"]):
        file_name = record.get("file_name")
        width = record.get("width")
        height = record.get("height")
        if not isinstance(file_name, str) or not file_name or "\\" in file_name:
            raise DatasetPreparationError(
                f"ODinW image {index} for {component} has an invalid file_name"
            )
        relative = _safe_member_path(file_name)
        if relative.as_posix() != file_name:
            raise DatasetPreparationError(
                f"ODinW image path for {component} is not an exact safe POSIX path: {file_name!r}"
            )
        candidate = image_root.joinpath(*relative.parts)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as error:
            raise DatasetPreparationError(
                f"ODinW image is missing for {component}: {candidate}"
            ) from error
        try:
            resolved.relative_to(image_root)
        except ValueError as error:
            raise DatasetPreparationError(
                f"ODinW image escapes its registered root for {component}: {candidate}"
            ) from error
        if not resolved.is_file() or resolved in seen_image_paths:
            raise DatasetPreparationError(
                f"ODinW image path is missing or ambiguous for {component}: {resolved}"
            )
        seen_image_paths.add(resolved)
        try:
            with Image.open(resolved) as image:
                actual_dimensions = image.size
                image.verify()
        except (OSError, UnidentifiedImageError) as error:
            raise DatasetPreparationError(
                f"ODinW image is unreadable for {component}: {resolved}: {error}"
            ) from error
        if actual_dimensions != (width, height):
            pending_dimension_changes.append(
                (
                    record,
                    {
                        "image_id": record["id"],
                        "file_name": file_name,
                        "old_dimensions": [width, height],
                        "new_dimensions": [actual_dimensions[0], actual_dimensions[1]],
                    },
                )
            )

    for index, record in enumerate(payload["annotations"]):
        if record.get("image_id") not in image_id_set:
            raise DatasetPreparationError(
                f"ODinW annotation {index} for {component} references an unknown image id"
            )
        if record.get("category_id") not in category_id_set:
            raise DatasetPreparationError(
                f"ODinW annotation {index} for {component} references an unknown category id"
            )
        bbox = record.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in bbox
            )
        ):
            raise DatasetPreparationError(
                f"ODinW annotation {index} for {component} has an invalid bbox"
            )

    normalization: dict[str, Any] | None = None
    if pending_dimension_changes:
        rule = _ODINW_DIMENSION_NORMALIZATION_RULES.get(component)
        changes = [change for _, change in pending_dimension_changes]
        changed_ids_sha256 = canonical_sha256(
            sorted(change["image_id"] for change in changes)
        )
        rule_matches = (
            isinstance(rule, dict)
            and rule.get("glip_commit") == glip_commit
            and rule.get("annotation_sha256") == source_annotation_sha256
            and rule.get("change_count") == len(changes)
            and rule.get("image_ids_sha256") == changed_ids_sha256
            and all(
                change["old_dimensions"] == rule.get("declared_dimensions")
                and change["new_dimensions"] == rule.get("actual_dimensions")
                for change in changes
            )
        )
        if not rule_matches:
            sample = changes[0]
            raise DatasetPreparationError(
                f"ODinW image dimensions mismatch for {component} is not an exact pinned "
                f"normalization rule; image_id={sample['image_id']}, "
                f"annotation={sample['old_dimensions']}, file={sample['new_dimensions']}"
            )
        for record, change in pending_dimension_changes:
            record["width"], record["height"] = change["new_dimensions"]
        normalized_text = (
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
        normalized_sha256 = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
        if normalized_sha256 != rule.get("normalized_annotation_sha256"):
            raise DatasetPreparationError(
                f"normalized ODinW annotation identity changed unexpectedly for {component}"
            )
        normalization = {
            "policy": "pinned-known-media-dimensions-v1",
            "source_annotation_sha256": source_annotation_sha256,
            "normalized_annotation_sha256": normalized_sha256,
            "change_count": len(changes),
            "image_ids_sha256": changed_ids_sha256,
            "changes": changes,
        }

    return payload, source_annotation_sha256, normalization


def _odinw_annotation_identity(path: Path, annotations: dict[str, Any]) -> dict[str, Any]:
    image_ids = _unique_integer_ids(annotations["images"], "image")
    category_ids = _unique_integer_ids(annotations["categories"], "category")
    annotation_ids = _unique_integer_ids(annotations["annotations"], "annotation")
    return {
        "annotation_sha256": sha256_file(path),
        "image_count": len(image_ids),
        "annotation_count": len(annotation_ids),
        "category_count": len(category_ids),
        "image_ids_sha256": canonical_sha256(sorted(image_ids)),
        "category_ids_sha256": canonical_sha256(sorted(category_ids)),
    }


def _glip_clean_name(value: str) -> str:
    cleaned = re.sub(r"\(.*\)", "", value)
    cleaned = re.sub(r"_", " ", cleaned)
    return re.sub(r"  ", " ", cleaned)


def _odinw_prompt_records(
    annotations: dict[str, Any],
    override: list[Any],
    caption: list[Any] | None,
    component: str,
) -> list[dict[str, Any]]:
    categories = annotations["categories"]
    if len(override) != len(categories):
        raise DatasetPreparationError(
            f"GLIP override category count does not match {component} annotations"
        )
    if caption is not None and len(caption) != len(categories):
        raise DatasetPreparationError(
            f"GLIP caption prompt count does not match {component} annotations"
        )

    records: list[dict[str, Any]] = []
    for index, (annotation, metadata) in enumerate(zip(categories, override, strict=True)):
        if not isinstance(metadata, dict):
            raise DatasetPreparationError(
                f"GLIP override category {index} for {component} must be an object"
            )
        metadata_id = metadata.get("id")
        metadata_name = metadata.get("name")
        if (
            isinstance(metadata_id, bool)
            or not isinstance(metadata_id, int)
            or not isinstance(metadata_name, str)
            or not metadata_name
        ):
            raise DatasetPreparationError(
                f"GLIP override category {index} for {component} has invalid id or name"
            )
        if metadata_id != annotation["id"]:
            raise DatasetPreparationError(
                f"GLIP category order/id does not match {component} annotations at index {index}"
            )

        if caption is None:
            prompt = _glip_clean_name(metadata_name)
        else:
            caption_record = caption[index]
            if not isinstance(caption_record, dict) or set(caption_record) != {
                "prefix",
                "name",
                "suffix",
            }:
                raise DatasetPreparationError(
                    f"GLIP caption prompt {index} for {component} must contain prefix/name/suffix"
                )
            if any(not isinstance(caption_record[key], str) for key in caption_record):
                raise DatasetPreparationError(
                    f"GLIP caption prompt {index} for {component} contains a non-string field"
                )
            prompt = (
                caption_record["prefix"]
                + caption_record["name"]
                + caption_record["suffix"]
            )
        if not prompt:
            raise DatasetPreparationError(
                f"GLIP resolved an empty prompt for {component} category {metadata_id}"
            )
        records.append(
            {"id": annotation["id"], "name": annotation["name"], "prompt": prompt}
        )
    prompts = [record["prompt"] for record in records]
    if len(prompts) != len(set(prompts)):
        raise DatasetPreparationError(
            f"GLIP resolved duplicate exact prompt strings for {component}"
        )
    return records


def _odinw_protocol_id(component: str, inference_path: str, commit: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", component.casefold()).strip("-")
    return f"odinw35-{slug}-{inference_path}-{commit[:12]}"


def prepare_odinw35_evaluation(
    *,
    glip_root: str | Path,
    odinw_root: str | Path,
    output: str | Path,
    inference_path: str,
    expected_glip_commit: str = GLIP_ODINW35_COMMIT,
) -> dict[str, Any]:
    """Audit all canonical ODinW35 eval splits and emit bound evaluation manifests."""

    if inference_path not in {"e2e", "nms"}:
        raise DatasetPreparationError("ODinW35 inference path must be e2e or nms")
    glip = Path(_verify_glip_checkout(Path(glip_root), expected_glip_commit))
    try:
        data = Path(odinw_root).expanduser().resolve(strict=True)
    except OSError as error:
        raise DatasetPreparationError(f"extracted ODinW root is missing: {odinw_root}") from error
    if not data.is_dir():
        raise DatasetPreparationError(f"extracted ODinW root is not a directory: {data}")

    requested_output = Path(output).expanduser().absolute()
    requested_output.parent.mkdir(parents=True, exist_ok=True)
    destination = requested_output.parent.resolve() / requested_output.name
    if destination.exists() or destination.is_symlink():
        raise DatasetPreparationError(
            f"ODinW35 evaluation preparation output already exists: {destination}"
        )

    all_json, all_sha256, components, config_paths = _load_odinw35_metadata_membership(
        glip, expected_commit=expected_glip_commit
    )
    prompt_protocol = (
        "glip-odinw35-category-and-caption-prompts-" + expected_glip_commit[:12]
    )
    maximum_detections = 100
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.prepare-", dir=destination.parent)
    )
    published = False
    component_entries: list[dict[str, Any]] = []
    config_identities: list[dict[str, str]] = []
    protocol_ids: set[str] = set()
    try:
        (staging / "protocols").mkdir()
        (staging / "prompts").mkdir()
        for component, config_path in zip(components, config_paths, strict=True):
            config = _load_glip_component_config(config_path, component)
            split, ann_raw, images_raw, override, caption = _component_eval_registration(
                config, component
            )
            annotations_path = _resolve_logical_odinw_path(
                data,
                ann_raw,
                label=f"{component} evaluation annotation",
                require_directory=False,
            )
            image_root = _resolve_logical_odinw_path(
                data,
                images_raw,
                label=f"{component} evaluation image root",
                require_directory=True,
            )
            annotations, source_annotation_sha256, normalization = _audit_odinw_annotations(
                annotations_path,
                image_root,
                component,
                glip_commit=expected_glip_commit,
            )
            normalized_relative: Path | None = None
            if normalization is not None:
                normalized_relative = Path("annotations") / f"{component}.json"
                normalized_path = staging / normalized_relative
                normalized_path.parent.mkdir(exist_ok=True)
                normalized_path.write_text(
                    json.dumps(annotations, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                if sha256_file(normalized_path) != normalization[
                    "normalized_annotation_sha256"
                ]:
                    raise DatasetPreparationError(
                        f"normalized annotation changed while writing {component}"
                    )
                evaluation_annotations_path = normalized_path
                published_annotations_path = destination / normalized_relative
            else:
                evaluation_annotations_path = annotations_path
                published_annotations_path = annotations_path
            annotation_identity = _odinw_annotation_identity(
                evaluation_annotations_path, annotations
            )
            prompts = _odinw_prompt_records(
                annotations, override, caption, component
            )
            config_relative = config_path.relative_to(glip).as_posix()
            config_sha256 = sha256_file(config_path)
            config_identities.append(
                {
                    "component_id": component,
                    "path": config_relative,
                    "sha256": config_sha256,
                }
            )

            protocol_id = _odinw_protocol_id(
                component, inference_path, expected_glip_commit
            )
            if protocol_id in protocol_ids:
                raise DatasetPreparationError(
                    f"ODinW35 component ids collide after protocol normalization: {component}"
                )
            protocol_ids.add(protocol_id)
            protocol_payload = {
                "schema_version": 1,
                "protocol_id": protocol_id,
                "protocol_kind": "odinw",
                "official_full_split": False,
                "dataset": {
                    "name": component,
                    "version": f"GLIP {expected_glip_commit}",
                    "split": split,
                },
                "evaluation": {
                    "evaluator": "coco",
                    "inference_path": inference_path,
                    "max_detections": maximum_detections,
                    "prompt_protocol": prompt_protocol,
                },
                "annotation_identity": annotation_identity,
            }
            prompt_payload = {
                "schema_version": 1,
                "description": (
                    "Pinned GLIP ODinW35 OVERRIDE_CATEGORY/CAPTION_PROMPT strings in "
                    "annotation JSON order. Whitespace is preserved exactly."
                ),
                "source": {
                    "annotation_sha256": annotation_identity["annotation_sha256"],
                    "category_count": len(prompts),
                    "category_order": "annotation-json-order",
                    "dataset_yaml_sha256": config_sha256,
                    "generator": "sparrow data-prepare-odinw35",
                    "metadata_commit": expected_glip_commit,
                    "metadata_manifest_sha256": all_sha256,
                    "prompt_protocol": prompt_protocol,
                },
                "categories": prompts,
            }
            protocol_relative = Path("protocols") / f"{component}.json"
            prompt_relative = Path("prompts") / f"{component}.json"
            protocol_path = staging / protocol_relative
            prompt_path = staging / prompt_relative
            protocol_path.write_text(
                json.dumps(protocol_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            prompt_path.write_text(
                json.dumps(prompt_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            component_entries.append(
                {
                    "component_id": component,
                    "evaluation_split": split,
                    "annotation_path": str(published_annotations_path),
                    "image_root": str(image_root),
                    "source_annotation": {
                        "path": str(annotations_path),
                        "sha256": source_annotation_sha256,
                    },
                    "evaluation_annotation": {
                        "path": str(published_annotations_path),
                        "sha256": annotation_identity["annotation_sha256"],
                        "normalized": normalization is not None,
                    },
                    "dimension_normalization": normalization,
                    "annotation_identity": annotation_identity,
                    "glip_config": config_identities[-1],
                    "protocol_manifest": protocol_relative.as_posix(),
                    "protocol_manifest_sha256": sha256_file(protocol_path),
                    "prompt_manifest": prompt_relative.as_posix(),
                    "prompt_manifest_sha256": sha256_file(prompt_path),
                }
            )

        index_payload = {
            "schema_version": 1,
            "suite_id": _ODINW35_CATALOG_PROTOCOL,
            "official_full_split": False,
            "component_count": len(component_entries),
            "normalized_annotation_count": sum(
                entry["dimension_normalization"] is not None
                for entry in component_entries
            ),
            "inference_path": inference_path,
            "max_detections": maximum_detections,
            "prompt_protocol": prompt_protocol,
            "glip": {
                "repository": _GLIP_REPOSITORY,
                "commit": expected_glip_commit,
                "metadata_root": str(glip),
                "all_json_path": all_json.relative_to(glip).as_posix(),
                "all_json_sha256": all_sha256,
                "config_set_sha256": canonical_sha256(config_identities),
            },
            "odinw_root": str(data),
            "components": component_entries,
        }
        index_path = staging / "odinw35-evaluation-preparation.json"
        index_path.write_text(
            json.dumps(index_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if destination.exists() or destination.is_symlink():
            raise DatasetPreparationError(
                f"ODinW35 evaluation output appeared during preparation: {destination}"
            )
        os.replace(staging, destination)
        published = True
        return {
            "output": str(destination),
            "index": str(destination / index_path.name),
            "index_sha256": sha256_file(destination / index_path.name),
            "component_count": len(component_entries),
            "normalized_annotation_count": sum(
                entry["dimension_normalization"] is not None
                for entry in component_entries
            ),
            "components": list(components),
            "official_full_split": False,
            "inference_path": inference_path,
            "max_detections": maximum_detections,
            "glip_commit": expected_glip_commit,
            "glip_all_json_sha256": all_sha256,
        }
    except DatasetPreparationError:
        if published:
            shutil.rmtree(destination, ignore_errors=True)
        raise
    except OSError as error:
        if published:
            shutil.rmtree(destination, ignore_errors=True)
        raise DatasetPreparationError(f"ODinW35 evaluation preparation failed: {error}") from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)
