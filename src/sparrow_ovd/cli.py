"""Command-line interface for SPARROW-OVD."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import ConfigError, apply_overrides, load_config, repository_root
from .preflight import run_preflight
from .training import TrainingError, build_plan, run_training


def _config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    spec = load_config(args.config)
    return apply_overrides(spec, args.set or [])


def _catalog_command(args: argparse.Namespace) -> int:
    from .catalog import filter_protocols, load_catalog

    catalog = load_catalog(args.catalog)
    protocols = filter_protocols(
        catalog,
        compared_by=args.compared_by,
        task=args.task,
        dataset=args.dataset,
        support=args.support,
    )
    if args.json:
        print(json.dumps(protocols, indent=2, sort_keys=True))
    else:
        for protocol in protocols:
            comparisons = ",".join(protocol.get("compared_by", []))
            dataset = protocol["dataset"]
            if isinstance(dataset, dict):
                dataset_label = "/".join(
                    str(dataset[key]) for key in ("name", "version", "split") if dataset.get(key)
                )
            else:
                dataset_label = str(dataset)
            print(f"{protocol['id']:<44} {protocol['task']:<20} {dataset_label:<28} {comparisons}")
        print(f"{len(protocols)} protocol(s)")
    return 0


def _preflight_command(args: argparse.Namespace) -> int:
    spec = _config_from_args(args)
    plan = build_plan(spec, resume=args.resume)
    report = run_preflight(spec, strict=args.strict, plan=plan)
    print(report.to_json() if args.json else report.to_text())
    return 0 if report.ok else 2


def _train_command(args: argparse.Namespace) -> int:
    spec = _config_from_args(args)
    plan = build_plan(spec, resume=args.resume)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    report = run_preflight(spec, strict=args.strict, plan=plan)
    if not report.ok:
        print(report.to_text(), file=sys.stderr)
        return 2
    summary = run_training(spec, plan=plan)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _remote_probe_command(args: argparse.Namespace) -> int:
    from .remote import probe

    print(json.dumps(asdict(probe(args.host, timeout=args.timeout)), indent=2, sort_keys=True))
    return 0


def _remote_launch_command(args: argparse.Namespace) -> int:
    from .remote import launch, render_launch

    plan = render_launch(
        host=args.host,
        local_root=repository_root(),
        remote_root=args.remote_root,
        config=str(args.config),
        session=args.session,
        env_mode=args.env_mode,
        weights_path=args.weights,
        resume=args.resume,
    )
    if args.dry_run:
        print(json.dumps(plan.as_dict(), indent=2, sort_keys=True))
        return 0
    print(json.dumps(launch(plan, timeout=args.timeout), indent=2, sort_keys=True))
    return 0


def _eval_bbox_command(args: argparse.Namespace) -> int:
    from .evaluation import BBoxEvaluationRequest, run_bbox_evaluation

    summary = run_bbox_evaluation(
        BBoxEvaluationRequest(
            checkpoint=args.checkpoint,
            config=args.config,
            images=args.images,
            annotations=args.annotations,
            prompts=args.prompts,
            output=args.output,
            protocol=args.protocol,
            protocol_manifest=args.protocol_manifest,
            inference_path=args.inference_path,
            mobileclip2=args.mobileclip2,
            mobileclip2_sha256=args.mobileclip2_sha256,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            half=args.half,
            overwrite=args.overwrite,
        )
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _prompts_from_annotations_command(args: argparse.Namespace) -> int:
    from .evaluation import prompts_from_annotations

    summary = prompts_from_annotations(
        args.annotations,
        args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _prompts_from_dataset_yaml_command(args: argparse.Namespace) -> int:
    from .evaluation import prompts_from_dataset_yaml

    summary = prompts_from_dataset_yaml(
        args.annotations,
        args.dataset_yaml,
        args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _data_verify_command(args: argparse.Namespace) -> int:
    from .dataset_prep import ArchiveIdentity, verify_archive

    summary = verify_archive(
        ArchiveIdentity(args.archive, args.expected_bytes, args.sha256)
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _data_extract_command(args: argparse.Namespace) -> int:
    from .dataset_prep import ArchiveIdentity, safe_extract_archive

    summary = safe_extract_archive(
        ArchiveIdentity(args.archive, args.expected_bytes, args.sha256), args.destination
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _data_manifest_command(args: argparse.Namespace) -> int:
    from .dataset_prep import parse_artifacts, parse_key_values, write_dataset_manifest

    summary = write_dataset_manifest(
        args.output,
        dataset_id=args.dataset_id,
        artifacts=parse_artifacts(args.artifact),
        counts=parse_key_values(args.count, require_integer=True),
        fields=parse_key_values(args.field),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _data_prepare_lvis_command(args: argparse.Namespace) -> int:
    from .dataset_prep import prepare_lvis

    summary = prepare_lvis(
        coco_root=args.coco_root,
        lvis_root=args.lvis_root,
        val_annotations=args.val_annotations,
        val_index=args.val_index,
        minival_index=args.minival_index,
        manifest=args.manifest,
        mode=args.mode,
        expected_coco_train_images=args.expected_coco_train_images,
        expected_coco_val_images=args.expected_coco_val_images,
        expected_lvis_val_images=args.expected_lvis_val_images,
        expected_lvis_val_annotations=args.expected_lvis_val_annotations,
        expected_lvis_categories=args.expected_lvis_categories,
        expected_val_index_images=args.expected_val_index_images,
        expected_minival_images=args.expected_minival_images,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _data_prepare_objects365_v1_command(args: argparse.Namespace) -> int:
    from .dataset_prep import prepare_objects365_v1

    summary = prepare_objects365_v1(
        train_annotations=args.train_annotations,
        val_annotations=args.val_annotations,
        train_image_root=args.train_image_root,
        val_image_root=args.val_image_root,
        descriptor=args.descriptor,
        objects365_root=args.objects365_root,
        manifest=args.manifest,
        mode=args.mode,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _data_prepare_odinw35_eval_command(args: argparse.Namespace) -> int:
    from .dataset_prep import prepare_odinw35_evaluation

    summary = prepare_odinw35_evaluation(
        glip_root=args.glip_root,
        odinw_root=args.odinw_root,
        output=args.output,
        inference_path=args.inference_path,
        expected_glip_commit=args.glip_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sparrow", description="SPARROW-OVD research harness")
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog = subparsers.add_parser("catalog", help="list benchmark protocols")
    catalog.add_argument("--catalog", type=Path)
    catalog.add_argument("--compared-by", "--compared_by", dest="compared_by")
    catalog.add_argument("--task")
    catalog.add_argument("--dataset")
    catalog.add_argument("--support")
    catalog.add_argument("--json", action="store_true")
    catalog.set_defaults(handler=_catalog_command)

    preflight = subparsers.add_parser("preflight", help="validate a run before allocating compute")
    preflight.add_argument("config", type=Path)
    preflight.add_argument("--strict", action="store_true")
    preflight.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    preflight.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    preflight.add_argument("--json", action="store_true")
    preflight.set_defaults(handler=_preflight_command)

    train = subparsers.add_parser("train", help="run or resume a training stage")
    train.add_argument("config", type=Path)
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--strict", action="store_true")
    train.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    train.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    train.set_defaults(handler=_train_command)

    remote_probe = subparsers.add_parser("remote-probe", help="read-only remote readiness probe")
    remote_probe.add_argument("--host", default="benwulab-remote")
    remote_probe.add_argument("--timeout", type=int, default=15)
    remote_probe.set_defaults(handler=_remote_probe_command)

    remote_launch = subparsers.add_parser(
        "remote-launch", help="stage, preflight, and launch a persistent remote run"
    )
    remote_launch.add_argument("config", type=Path)
    remote_launch.add_argument("--host", default="benwulab-remote")
    remote_launch.add_argument("--remote-root", default="/data/benwulab/sparrow-ovd")
    remote_launch.add_argument(
        "--env-mode",
        choices=("isolated-cu128", "inherited-cu128"),
        default="isolated-cu128",
    )
    remote_launch.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    remote_launch.add_argument("--session")
    remote_launch.add_argument(
        "--weights",
        help="validated stage-1 .pt path under remote /data (forwarded to preflight and train)",
    )
    remote_launch.add_argument("--timeout", type=int, default=1800)
    remote_launch.add_argument("--dry-run", action="store_true")
    remote_launch.set_defaults(handler=_remote_launch_command)

    eval_bbox = subparsers.add_parser(
        "eval-bbox", help="run YOLOE inference and official bbox evaluation"
    )
    eval_bbox.add_argument("checkpoint", type=Path)
    eval_bbox.add_argument("--config", type=Path, required=True)
    eval_bbox.add_argument("--images", type=Path, required=True)
    eval_bbox.add_argument("--annotations", type=Path, required=True)
    eval_bbox.add_argument("--prompts", type=Path, required=True)
    eval_bbox.add_argument("--output", type=Path, required=True)
    protocol = eval_bbox.add_mutually_exclusive_group(required=True)
    protocol.add_argument(
        "--protocol",
        choices=(
            "yoloe26-coco-val2017-box-text-e2e",
            "yoloe26-coco-val2017-box-text-nms",
            "yoloe26-lvis-v1-minival-box-text-e2e-fixed-ap",
            "yoloe26-lvis-v1-minival-box-text-nms-fixed-ap",
            "sparrow-yoloe26-lvis-v1-val-box-text-e2e-fixed-ap",
            "sparrow-yoloe26-lvis-v1-val-box-text-nms-fixed-ap",
        ),
    )
    protocol.add_argument(
        "--protocol-manifest",
        type=Path,
        help="strict schema-v1 custom/ODinW protocol manifest (never an official claim)",
    )
    eval_bbox.add_argument("--inference-path", choices=("e2e", "nms"), required=True)
    eval_bbox.add_argument("--mobileclip2", type=Path, required=True)
    eval_bbox.add_argument("--mobileclip2-sha256", required=True)
    eval_bbox.add_argument("--imgsz", type=int, default=640)
    eval_bbox.add_argument("--batch", type=int, default=8)
    eval_bbox.add_argument("--device", default="0")
    eval_bbox.add_argument("--conf", type=float, default=0.001)
    eval_bbox.add_argument("--iou", type=float, default=0.7)
    eval_bbox.add_argument(
        "--max-det",
        type=int,
        help="optional assertion; the selected protocol supplies the actual inference cap",
    )
    eval_bbox.add_argument("--half", action="store_true")
    eval_bbox.add_argument("--overwrite", action="store_true")
    eval_bbox.set_defaults(handler=_eval_bbox_command)

    prompts = subparsers.add_parser(
        "prompts-from-annotations",
        help="write ordered exact-name prompts from COCO/LVIS annotations",
    )
    prompts.add_argument("--annotations", type=Path, required=True)
    prompts.add_argument("--output", type=Path, required=True)
    prompts.add_argument("--overwrite", action="store_true")
    prompts.set_defaults(handler=_prompts_from_annotations_command)

    yaml_prompts = subparsers.add_parser(
        "prompts-from-dataset-yaml",
        help="write pinned YOLOE LVIS synonym prompts from its dataset YAML",
    )
    yaml_prompts.add_argument("--annotations", type=Path, required=True)
    yaml_prompts.add_argument("--dataset-yaml", type=Path, required=True)
    yaml_prompts.add_argument("--output", type=Path, required=True)
    yaml_prompts.add_argument("--overwrite", action="store_true")
    yaml_prompts.set_defaults(handler=_prompts_from_dataset_yaml_command)

    data_verify = subparsers.add_parser(
        "data-verify", help="verify an already-downloaded dataset archive"
    )
    data_verify.add_argument("archive", type=Path)
    data_verify.add_argument("--expected-bytes", type=int, required=True)
    data_verify.add_argument("--sha256")
    data_verify.set_defaults(handler=_data_verify_command)

    data_extract = subparsers.add_parser(
        "data-extract", help="verify and safely extract a dataset archive"
    )
    data_extract.add_argument("archive", type=Path)
    data_extract.add_argument("destination", type=Path)
    data_extract.add_argument("--expected-bytes", type=int, required=True)
    data_extract.add_argument("--sha256")
    data_extract.set_defaults(handler=_data_extract_command)

    data_manifest = subparsers.add_parser(
        "data-manifest", help="hash prepared dataset artifacts into a schema-v1 manifest"
    )
    data_manifest.add_argument("output", type=Path)
    data_manifest.add_argument("--dataset-id", required=True)
    data_manifest.add_argument("--artifact", action="append", default=[], metavar="ROLE=PATH")
    data_manifest.add_argument("--count", action="append", default=[], metavar="KEY=INTEGER")
    data_manifest.add_argument("--field", action="append", default=[], metavar="KEY=VALUE")
    data_manifest.set_defaults(handler=_data_manifest_command)

    data_prepare_lvis = subparsers.add_parser(
        "data-prepare-lvis", help="materialize and audit local COCO/LVIS v1 validation assets"
    )
    data_prepare_lvis.add_argument("--coco-root", type=Path, required=True)
    data_prepare_lvis.add_argument("--lvis-root", type=Path, required=True)
    data_prepare_lvis.add_argument("--val-annotations", type=Path, required=True)
    data_prepare_lvis.add_argument("--val-index", type=Path, required=True)
    data_prepare_lvis.add_argument("--minival-index", type=Path, required=True)
    data_prepare_lvis.add_argument("--manifest", type=Path, required=True)
    data_prepare_lvis.add_argument(
        "--mode", choices=("symlink", "hardlink", "copy"), default="symlink"
    )
    data_prepare_lvis.add_argument("--expected-coco-train-images", type=int, default=118_287)
    data_prepare_lvis.add_argument("--expected-coco-val-images", type=int, default=5_000)
    data_prepare_lvis.add_argument("--expected-lvis-val-images", type=int, default=19_809)
    data_prepare_lvis.add_argument(
        "--expected-lvis-val-annotations", type=int, default=244_707
    )
    data_prepare_lvis.add_argument("--expected-lvis-categories", type=int, default=1_203)
    data_prepare_lvis.add_argument("--expected-val-index-images", type=int, default=19_626)
    data_prepare_lvis.add_argument("--expected-minival-images", type=int, default=4_752)
    data_prepare_lvis.set_defaults(handler=_data_prepare_lvis_command)

    data_prepare_objects365 = subparsers.add_parser(
        "data-prepare-objects365-v1",
        help="validate and atomically convert Objects365-v1 COCO data to YOLO format",
    )
    data_prepare_objects365.add_argument("--train-annotations", type=Path, required=True)
    data_prepare_objects365.add_argument("--val-annotations", type=Path, required=True)
    data_prepare_objects365.add_argument("--train-image-root", type=Path, required=True)
    data_prepare_objects365.add_argument("--val-image-root", type=Path, required=True)
    data_prepare_objects365.add_argument("--descriptor", type=Path, required=True)
    data_prepare_objects365.add_argument("--objects365-root", type=Path, required=True)
    data_prepare_objects365.add_argument("--manifest", type=Path, required=True)
    data_prepare_objects365.add_argument(
        "--mode", choices=("symlink", "hardlink", "copy"), default="symlink"
    )
    data_prepare_objects365.set_defaults(handler=_data_prepare_objects365_v1_command)

    data_prepare_odinw35 = subparsers.add_parser(
        "data-prepare-odinw35-eval",
        help="audit pinned GLIP ODinW35 eval assets and emit bound manifests",
    )
    data_prepare_odinw35.add_argument("--glip-root", type=Path, required=True)
    data_prepare_odinw35.add_argument(
        "--glip-commit",
        required=True,
        help="exact 40-character commit expected at --glip-root",
    )
    data_prepare_odinw35.add_argument(
        "--odinw-root",
        type=Path,
        required=True,
        help="extracted directory corresponding to GLIP's logical odinw/ root",
    )
    data_prepare_odinw35.add_argument("--output", type=Path, required=True)
    data_prepare_odinw35.add_argument(
        "--inference-path", choices=("e2e", "nms"), required=True
    )
    data_prepare_odinw35.set_defaults(handler=_data_prepare_odinw35_eval_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ConfigError, TrainingError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
