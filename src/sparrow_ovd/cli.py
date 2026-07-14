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
