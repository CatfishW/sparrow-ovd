"""Configuration loading with explicit environment and override handling."""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_TRAIN_OVERRIDES = {
    "amp",
    "batch",
    "bgr",
    "box",
    "cache",
    "close_mosaic",
    "copy_paste",
    "cos_lr",
    "degrees",
    "deterministic",
    "dfl",
    "epochs",
    "fliplr",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "imgsz",
    "lr0",
    "lrf",
    "max_det",
    "mixup",
    "momentum",
    "mosaic",
    "nbs",
    "optimizer",
    "patience",
    "plots",
    "save",
    "scale",
    "seed",
    "shear",
    "translate",
    "val",
    "verbose",
    "warmup_bias_lr",
    "warmup_epochs",
    "warmup_momentum",
    "weight_decay",
    "workers",
}


def repository_root() -> Path:
    """Return the source checkout root."""

    return Path(__file__).resolve().parents[2]


def _expand_string(value: str, env: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        key, default = match.group(1), match.group(2)
        if key in env:
            return env[key]
        if default is not None:
            return default
        return match.group(0)

    return _ENV_PATTERN.sub(replace, value)


def expand_environment(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ``${NAME}`` and ``${NAME:-default}`` strings."""

    environment = os.environ if env is None else env
    if isinstance(value, str):
        return _expand_string(value, environment)
    if isinstance(value, list):
        return [expand_environment(item, environment) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_environment(item, environment) for item in value)
    if isinstance(value, dict):
        return {key: expand_environment(item, environment) for key, item in value.items()}
    return value


def unresolved_environment(value: Any) -> set[str]:
    """Return unresolved variable names without exposing environment values."""

    unresolved: set[str] = set()
    if isinstance(value, str):
        unresolved.update(match.group(1) for match in _ENV_PATTERN.finditer(value))
    elif isinstance(value, (list, tuple)):
        for item in value:
            unresolved.update(unresolved_environment(item))
    elif isinstance(value, dict):
        for item in value.values():
            unresolved.update(unresolved_environment(item))
    return unresolved


def _validate(spec: dict[str, Any], source: Path) -> None:
    required = {"name", "family", "model", "data", "train"}
    missing = sorted(required - spec.keys())
    if missing:
        raise ConfigError(f"{source}: missing required keys: {', '.join(missing)}")
    if not isinstance(spec["name"], str) or not _NAME_PATTERN.fullmatch(spec["name"]):
        raise ConfigError(f"{source}: name must be filesystem-safe")
    if spec["family"] not in {"yolo", "yoloe"}:
        raise ConfigError(f"{source}: family must be 'yolo' or 'yoloe'")
    if not isinstance(spec["model"], dict) or not spec["model"].get("architecture"):
        raise ConfigError(f"{source}: model.architecture is required")
    if not isinstance(spec["train"], dict):
        raise ConfigError(f"{source}: train must be a mapping")
    if "requirements" in spec and not isinstance(spec["requirements"], dict):
        raise ConfigError(f"{source}: requirements must be a mapping")
    if "provenance" in spec and not isinstance(spec["provenance"], dict):
        raise ConfigError(f"{source}: provenance must be a mapping")


def load_config(
    path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
    expand_env: bool = True,
) -> dict[str, Any]:
    """Load and validate an experiment YAML file."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ConfigError(f"configuration does not exist: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ConfigError(f"{source}: top-level YAML value must be a mapping")
    spec = expand_environment(loaded, env) if expand_env else loaded
    spec["_source"] = str(source)
    _validate(spec, source)
    return spec


def apply_overrides(spec: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply safe training-only overrides, parsing values as YAML scalars.

    Dataset, model, provenance, and preflight requirements are intentionally immutable
    from the CLI. Changing those fields requires a reviewed configuration commit.
    """

    result = copy.deepcopy(spec)
    for override in overrides:
        if "=" not in override:
            raise ConfigError(f"override must use key=value syntax: {override!r}")
        dotted_key, raw_value = override.split("=", 1)
        keys = [part for part in dotted_key.split(".") if part]
        if not keys or any(part.startswith("_") for part in keys):
            raise ConfigError(f"invalid override key: {dotted_key!r}")
        if len(keys) != 2 or keys[0] != "train" or keys[1] not in _SAFE_TRAIN_OVERRIDES:
            raise ConfigError(
                f"override {dotted_key!r} is protected; only allowlisted hyperparameters "
                "may be overridden"
            )
        cursor: dict[str, Any] = result
        for key in keys[:-1]:
            current = cursor.get(key)
            if current is None:
                current = {}
                cursor[key] = current
            if not isinstance(current, dict):
                raise ConfigError(f"cannot descend through non-mapping key: {dotted_key!r}")
            cursor = current
        cursor[keys[-1]] = yaml.safe_load(raw_value)
    _validate(result, Path(result.get("_source", "<overridden config>")))
    return result


def resolve_local_reference(value: str, *, source: str | Path) -> Path | None:
    """Resolve a local reference if it names an existing file or directory."""

    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate
    source_dir = Path(source).resolve().parent
    for base in (source_dir, repository_root()):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return None
