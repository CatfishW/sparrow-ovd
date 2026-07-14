"""Strict benchmark protocol registry helpers.

The catalog is data, not an evaluator.  It records enough protocol metadata to keep
results from different prompt modes, inference heads, splits, and aggregation rules
separate.  In particular, suite averages are only produced from complete component
sets unless a future catalog explicitly opts into partial aggregation.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from statistics import fmean
from typing import Any, NoReturn

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode
from yaml.resolver import BaseResolver

DEFAULT_CATALOG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "benchmarks" / "catalog.yaml"
)
DEFAULT_CATALOG_RESOURCE = "resources/configs/benchmarks/catalog.yaml"

_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
_REPRODUCIBILITY = {"reproducible", "partial", "unreproducible"}
_EVALUATOR_SUPPORT = {"external", "internal", "not_implemented"}
_CAPABILITY_SUPPORT = {
    "supported",
    "prediction_only",
    "hosted_api_only",
    "not_implemented",
}


class CatalogError(ValueError):
    """Raised when catalog data or submitted component results are invalid."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _fail(path: str, message: str) -> NoReturn:
    raise CatalogError(f"{path}: {message}")


def _as_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(path, "must be a mapping")
    if not all(isinstance(key, str) for key in value):
        _fail(path, "mapping keys must be strings")
    return value


def _as_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        _fail(path, "must be a list")
    return value


def _as_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    return value


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, "must be a boolean")
    return value


def _as_positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        _fail(path, "must be a positive integer")
    return value


def _check_keys(
    value: Mapping[str, Any],
    path: str,
    *,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = sorted(required - value.keys())
    unknown = sorted(value.keys() - required - optional)
    if missing:
        _fail(path, f"missing required keys: {', '.join(missing)}")
    if unknown:
        _fail(path, f"unknown keys: {', '.join(unknown)}")


def _string_list(
    value: Any,
    path: str,
    *,
    minimum: int = 0,
    unique: bool = False,
) -> list[str]:
    items = _as_list(value, path)
    if len(items) < minimum:
        _fail(path, f"must contain at least {minimum} item(s)")
    result = [_as_string(item, f"{path}[{index}]") for index, item in enumerate(items)]
    if unique and len({_normalise(item) for item in result}) != len(result):
        _fail(path, "items must be unique (case and punctuation insensitive)")
    return result


def _normalise(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _validate_metric(value: Any, path: str) -> str:
    metric = _as_mapping(value, path)
    _check_keys(
        metric,
        path,
        required={"name", "unit", "primary"},
        optional={"description"},
    )
    name = _as_string(metric["name"], f"{path}.name")
    if not _ID_PATTERN.fullmatch(name):
        _fail(f"{path}.name", "must use lowercase identifier syntax")
    _as_string(metric["unit"], f"{path}.unit")
    _as_bool(metric["primary"], f"{path}.primary")
    if "description" in metric:
        _as_string(metric["description"], f"{path}.description")
    return name


def _validate_aggregation(
    value: Any,
    path: str,
    *,
    metric_names: set[str],
) -> None:
    aggregation = _as_mapping(value, path)
    _check_keys(
        aggregation,
        path,
        required={
            "method",
            "input_metric",
            "output_metric",
            "components",
            "require_complete",
        },
    )
    method = _as_string(aggregation["method"], f"{path}.method")
    if method != "arithmetic_mean":
        _fail(f"{path}.method", "only arithmetic_mean is supported")
    input_metric = _as_string(aggregation["input_metric"], f"{path}.input_metric")
    output_metric = _as_string(aggregation["output_metric"], f"{path}.output_metric")
    if input_metric not in metric_names:
        _fail(f"{path}.input_metric", "must name a declared metric")
    if output_metric not in metric_names:
        _fail(f"{path}.output_metric", "must name a declared metric")
    _string_list(aggregation["components"], f"{path}.components", minimum=2, unique=True)
    _as_bool(aggregation["require_complete"], f"{path}.require_complete")


def _validate_dataset(value: Any, path: str) -> None:
    dataset = _as_mapping(value, path)
    _check_keys(
        dataset,
        path,
        required={"name", "version", "split"},
        optional={"annotation_format", "notes"},
    )
    for key in ("name", "version", "split"):
        _as_string(dataset[key], f"{path}.{key}")
    if "annotation_format" in dataset:
        _as_string(dataset["annotation_format"], f"{path}.annotation_format")
    if "notes" in dataset:
        _string_list(dataset["notes"], f"{path}.notes")


def _validate_evaluation(value: Any, path: str) -> None:
    evaluation = _as_mapping(value, path)
    _check_keys(
        evaluation,
        path,
        required={
            "regime",
            "prompt",
            "prediction",
            "evaluator",
            "inference_path",
            "metrics",
        },
        optional={
            "aggregation",
            "category_handling",
            "image_size",
            "max_detections",
            "notes",
            "repeat_count",
            "seed_values",
            "shot_count",
            "training_data",
        },
    )
    for key in ("regime", "prompt", "prediction", "evaluator", "inference_path"):
        _as_string(evaluation[key], f"{path}.{key}")
    for key in ("category_handling", "image_size"):
        if key in evaluation:
            _as_string(evaluation[key], f"{path}.{key}")
    for key in ("max_detections", "repeat_count", "shot_count"):
        if key in evaluation:
            _as_positive_int(evaluation[key], f"{path}.{key}")
    for key in ("notes", "training_data"):
        if key in evaluation:
            _string_list(evaluation[key], f"{path}.{key}")
    if "seed_values" in evaluation:
        seeds = evaluation["seed_values"]
        if seeds is not None:
            seed_items = _as_list(seeds, f"{path}.seed_values")
            if not seed_items:
                _fail(f"{path}.seed_values", "must not be empty when provided")
            for index, seed in enumerate(seed_items):
                _as_positive_int(seed, f"{path}.seed_values[{index}]")
            if len(set(seed_items)) != len(seed_items):
                _fail(f"{path}.seed_values", "must contain unique seeds")

    metrics = _as_list(evaluation["metrics"], f"{path}.metrics")
    if not metrics:
        _fail(f"{path}.metrics", "must contain at least one metric")
    metric_names: list[str] = []
    primary_count = 0
    for index, metric in enumerate(metrics):
        metric_path = f"{path}.metrics[{index}]"
        metric_names.append(_validate_metric(metric, metric_path))
        if _as_mapping(metric, metric_path)["primary"] is True:
            primary_count += 1
    if len(set(metric_names)) != len(metric_names):
        _fail(f"{path}.metrics", "metric names must be unique")
    if primary_count == 0:
        _fail(f"{path}.metrics", "at least one metric must be primary")
    if "aggregation" in evaluation:
        _validate_aggregation(
            evaluation["aggregation"],
            f"{path}.aggregation",
            metric_names=set(metric_names),
        )


def _validate_support(value: Any, path: str) -> None:
    support = _as_mapping(value, path)
    _check_keys(
        support,
        path,
        required={
            "evaluator",
            "capability",
            "protocol_reproducibility",
            "reference_reproducibility",
            "limitations",
        },
    )
    evaluator = _as_string(support["evaluator"], f"{path}.evaluator")
    capability = _as_string(support["capability"], f"{path}.capability")
    protocol_status = _as_string(
        support["protocol_reproducibility"], f"{path}.protocol_reproducibility"
    )
    reference_status = _as_string(
        support["reference_reproducibility"], f"{path}.reference_reproducibility"
    )
    if evaluator not in _EVALUATOR_SUPPORT:
        _fail(f"{path}.evaluator", f"must be one of {sorted(_EVALUATOR_SUPPORT)}")
    if capability not in _CAPABILITY_SUPPORT:
        _fail(f"{path}.capability", f"must be one of {sorted(_CAPABILITY_SUPPORT)}")
    if protocol_status not in _REPRODUCIBILITY:
        _fail(f"{path}.protocol_reproducibility", f"must be one of {sorted(_REPRODUCIBILITY)}")
    if reference_status not in _REPRODUCIBILITY:
        _fail(f"{path}.reference_reproducibility", f"must be one of {sorted(_REPRODUCIBILITY)}")
    limitations = _string_list(support["limitations"], f"{path}.limitations")
    if (
        evaluator != "internal"
        or capability != "supported"
        or protocol_status != "reproducible"
        or reference_status != "reproducible"
    ) and not limitations:
        _fail(f"{path}.limitations", "must explain non-internal or non-reproducible support")


def _validate_source(value: Any, path: str) -> None:
    source = _as_mapping(value, path)
    _check_keys(
        source,
        path,
        required={"kind", "url", "locator"},
        optional={"accessed", "note"},
    )
    kind = _as_string(source["kind"], f"{path}.kind")
    if kind not in {"official_evaluator", "official_repository", "paper"}:
        _fail(
            f"{path}.kind",
            "must be official_evaluator, official_repository, or paper",
        )
    url = _as_string(source["url"], f"{path}.url")
    if not url.startswith("https://"):
        _fail(f"{path}.url", "must be an https URL")
    _as_string(source["locator"], f"{path}.locator")
    for key in ("accessed", "note"):
        if key in source:
            _as_string(source[key], f"{path}.{key}")


def _validate_protocol(value: Any, path: str) -> tuple[str, list[str]]:
    protocol = _as_mapping(value, path)
    _check_keys(
        protocol,
        path,
        required={
            "id",
            "title",
            "compared_by",
            "task",
            "dataset",
            "evaluation",
            "support",
            "sources",
        },
    )
    identifier = _as_string(protocol["id"], f"{path}.id")
    if not _ID_PATTERN.fullmatch(identifier):
        _fail(f"{path}.id", "must use lowercase identifier syntax")
    _as_string(protocol["title"], f"{path}.title")
    compared_by = _string_list(
        protocol["compared_by"], f"{path}.compared_by", minimum=1, unique=True
    )
    _as_string(protocol["task"], f"{path}.task")
    _validate_dataset(protocol["dataset"], f"{path}.dataset")
    _validate_evaluation(protocol["evaluation"], f"{path}.evaluation")
    _validate_support(protocol["support"], f"{path}.support")
    sources = _as_list(protocol["sources"], f"{path}.sources")
    if not sources:
        _fail(f"{path}.sources", "must contain at least one source")
    for index, source in enumerate(sources):
        _validate_source(source, f"{path}.sources[{index}]")
    return identifier, compared_by


def validate_catalog(catalog: Any) -> dict[str, Any]:
    """Validate and return a benchmark catalog.

    Validation is deliberately strict: unknown keys, duplicate identifiers, malformed
    source records, incomplete aggregation contracts, and ambiguous aliases are errors.
    """

    root = _as_mapping(catalog, "catalog")
    _check_keys(
        root,
        "catalog",
        required={"schema_version", "catalog", "aliases", "protocols"},
    )
    if isinstance(root["schema_version"], bool) or root["schema_version"] != 1:
        _fail("catalog.schema_version", "must equal integer 1")

    metadata = _as_mapping(root["catalog"], "catalog.catalog")
    _check_keys(
        metadata,
        "catalog.catalog",
        required={"name", "revision", "description"},
    )
    _as_string(metadata["name"], "catalog.catalog.name")
    _as_positive_int(metadata["revision"], "catalog.catalog.revision")
    _as_string(metadata["description"], "catalog.catalog.description")

    aliases = _as_mapping(root["aliases"], "catalog.aliases")
    normalised_aliases: set[str] = set()
    for alias, target in aliases.items():
        _as_string(alias, f"catalog.aliases[{alias!r}]")
        _as_string(target, f"catalog.aliases[{alias!r}]")
        normalised = _normalise(alias)
        if not normalised:
            _fail(f"catalog.aliases[{alias!r}]", "alias must contain letters or digits")
        if normalised in normalised_aliases:
            _fail("catalog.aliases", f"normalised alias collision for {alias!r}")
        normalised_aliases.add(normalised)

    protocols = _as_list(root["protocols"], "catalog.protocols")
    if not protocols:
        _fail("catalog.protocols", "must contain at least one protocol")
    identifiers: set[str] = set()
    canonical_comparisons: set[str] = set()
    for index, protocol in enumerate(protocols):
        identifier, compared_by = _validate_protocol(protocol, f"catalog.protocols[{index}]")
        if identifier in identifiers:
            _fail("catalog.protocols", f"duplicate protocol id {identifier!r}")
        identifiers.add(identifier)
        canonical_comparisons.update(compared_by)

    normalised_comparisons = {_normalise(value) for value in canonical_comparisons}
    for alias, target in aliases.items():
        if _normalise(target) not in normalised_comparisons:
            _fail(f"catalog.aliases[{alias!r}]", f"unknown comparison target {target!r}")

    # SafeLoader yields dict/list primitives, but accepting Mapping in the public API is
    # useful for tests and callers.  Return a normal dict without silently coercing nested
    # custom values.
    return dict(root)


def _read_packaged_catalog() -> str:
    selected = resources.files("sparrow_ovd")
    for component in DEFAULT_CATALOG_RESOURCE.split("/"):
        selected = selected.joinpath(component)
    try:
        return selected.read_text(encoding="utf-8")
    except OSError as exc:
        raise CatalogError(
            f"cannot read packaged benchmark catalog {DEFAULT_CATALOG_RESOURCE}: {exc}"
        ) from exc


def load_catalog(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load a YAML catalog with duplicate-key detection and strict schema validation.

    An explicit path or ``SPARROW_BENCHMARK_CATALOG`` always takes precedence. The
    source-checkout path is used while developing, and installed wheels fall back to
    the catalog bundled under the package's resource tree.
    """

    configured = path if path is not None else os.environ.get("SPARROW_BENCHMARK_CATALOG")
    source_label = DEFAULT_CATALOG_RESOURCE
    selected: Path | None = None
    if configured is not None:
        selected = Path(configured)
        source_label = str(selected)
        try:
            text = selected.read_text(encoding="utf-8")
        except OSError as exc:
            raise CatalogError(f"cannot read benchmark catalog {selected}: {exc}") from exc
    elif DEFAULT_CATALOG_PATH.is_file():
        selected = DEFAULT_CATALOG_PATH
        source_label = str(selected)
        text = DEFAULT_CATALOG_PATH.read_text(encoding="utf-8")
    else:
        text = _read_packaged_catalog()
    try:
        loaded = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise CatalogError(f"invalid YAML in benchmark catalog {source_label}: {exc}") from exc
    if isinstance(loaded, Mapping) and set(loaded) == {"include"}:
        if selected is None:
            raise CatalogError("packaged catalog redirects are not supported")
        include = loaded["include"]
        if not isinstance(include, str) or not include.strip():
            raise CatalogError(f"{source_label}: include must be a non-empty path")
        target = (selected.parent / include).resolve()
        try:
            included_text = target.read_text(encoding="utf-8")
            loaded = yaml.load(included_text, Loader=_UniqueKeyLoader)
        except (OSError, yaml.YAMLError) as exc:
            raise CatalogError(f"cannot load included benchmark catalog {target}: {exc}") from exc
        if isinstance(loaded, Mapping) and set(loaded) == {"include"}:
            raise CatalogError("nested benchmark catalog redirects are not supported")
    return validate_catalog(loaded)


def _resolved_comparison(catalog: Mapping[str, Any], value: str) -> str:
    normalised = _normalise(_as_string(value, "compared_by"))
    aliases = _as_mapping(catalog["aliases"], "catalog.aliases")
    for alias, target in aliases.items():
        if _normalise(alias) == normalised:
            return _normalise(_as_string(target, f"catalog.aliases[{alias!r}]"))
    return normalised


def filter_protocols(
    catalog: Any,
    *,
    compared_by: str | None = None,
    task: str | None = None,
    dataset: str | None = None,
    support: str | None = None,
) -> list[dict[str, Any]]:
    """Return protocols matching all supplied filters.

    String comparisons are case and punctuation insensitive.  ``compared_by`` also
    resolves catalog aliases, so ``YOLO26`` selects the canonical ``YOLOE-26`` records.
    ``support`` matches the capability field (for example ``not_implemented``).
    """

    validated = validate_catalog(catalog)
    comparison = _resolved_comparison(validated, compared_by) if compared_by is not None else None
    task_filter = _normalise(task) if task is not None else None
    dataset_filter = _normalise(dataset) if dataset is not None else None
    support_filter = _normalise(support) if support is not None else None
    result: list[dict[str, Any]] = []
    for raw_protocol in validated["protocols"]:
        protocol = _as_mapping(raw_protocol, "protocol")
        if comparison is not None and comparison not in {
            _normalise(item) for item in protocol["compared_by"]
        }:
            continue
        if task_filter is not None and _normalise(protocol["task"]) != task_filter:
            continue
        protocol_dataset = _as_mapping(protocol["dataset"], "protocol.dataset")
        if dataset_filter is not None and _normalise(protocol_dataset["name"]) != dataset_filter:
            continue
        protocol_support = _as_mapping(protocol["support"], "protocol.support")
        if (
            support_filter is not None
            and _normalise(protocol_support["capability"]) != support_filter
        ):
            continue
        result.append(dict(protocol))
    return result


def get_protocol(catalog: Any, protocol_id: str) -> dict[str, Any]:
    """Return one protocol by exact identifier."""

    validated = validate_catalog(catalog)
    identifier = _as_string(protocol_id, "protocol_id")
    for raw_protocol in validated["protocols"]:
        protocol = _as_mapping(raw_protocol, "protocol")
        if protocol["id"] == identifier:
            return dict(protocol)
    raise CatalogError(f"unknown benchmark protocol {identifier!r}")


def aggregate_components(
    protocol: Mapping[str, Any],
    scores: Mapping[str, float | Mapping[str, float]],
    *,
    metric: str | None = None,
) -> float:
    """Aggregate a component suite according to a protocol's declared contract.

    ``scores`` may map each component directly to a scalar or to a metric mapping.  For
    nested values, ``metric`` defaults to the aggregation's ``input_metric``.  Missing
    components are rejected when ``require_complete`` is true; unexpected components
    are always rejected to catch naming and version mistakes.
    """

    protocol_map = _as_mapping(protocol, "protocol")
    evaluation = _as_mapping(protocol_map.get("evaluation"), "protocol.evaluation")
    if "aggregation" not in evaluation:
        _fail("protocol.evaluation", "does not declare component aggregation")
    aggregation = _as_mapping(evaluation["aggregation"], "protocol.evaluation.aggregation")
    if aggregation.get("method") != "arithmetic_mean":
        _fail("protocol.evaluation.aggregation.method", "only arithmetic_mean is supported")
    components = _string_list(
        aggregation.get("components"),
        "protocol.evaluation.aggregation.components",
        minimum=2,
        unique=True,
    )
    require_complete = _as_bool(
        aggregation.get("require_complete"),
        "protocol.evaluation.aggregation.require_complete",
    )
    score_map = _as_mapping(scores, "scores")
    required = set(components)
    actual = set(score_map)
    missing = sorted(required - actual)
    unexpected = sorted(actual - required)
    if missing and require_complete:
        raise CatalogError(f"incomplete component results; missing: {', '.join(missing)}")
    if unexpected:
        raise CatalogError(f"unexpected component results: {', '.join(unexpected)}")
    selected_components = [component for component in components if component in score_map]
    if not selected_components:
        raise CatalogError("no component results were supplied")

    metric_name = metric or _as_string(
        aggregation.get("input_metric"),
        "protocol.evaluation.aggregation.input_metric",
    )
    values: list[float] = []
    for component in selected_components:
        raw_value: Any = score_map[component]
        if isinstance(raw_value, Mapping):
            if metric_name not in raw_value:
                raise CatalogError(f"component {component!r} is missing metric {metric_name!r}")
            raw_value = raw_value[metric_name]
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise CatalogError(f"component {component!r} score must be numeric")
        numeric = float(raw_value)
        if not math.isfinite(numeric):
            raise CatalogError(f"component {component!r} score must be finite")
        values.append(numeric)
    return fmean(values)


__all__ = [
    "DEFAULT_CATALOG_PATH",
    "DEFAULT_CATALOG_RESOURCE",
    "CatalogError",
    "aggregate_components",
    "filter_protocols",
    "get_protocol",
    "load_catalog",
    "validate_catalog",
]
