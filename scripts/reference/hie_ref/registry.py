"""Typed view of models.toml, the registry of pinned harness inputs."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = Path(__file__).resolve().parents[1] / "models.toml"

_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RegistryError(ValueError):
    """models.toml is malformed or not fully pinned."""


@dataclass(frozen=True)
class ConverterSpec:
    repo: str
    tag: str
    commit: str
    sparse_paths: tuple[str, ...]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_repo: str
    revision: str
    license: str
    files: dict[str, str]  # filename -> sha256


@dataclass(frozen=True)
class Registry:
    converter: ConverterSpec
    models: dict[str, ModelSpec]


def models_dir() -> Path:
    """Where downloaded checkpoints live; overridable via HIE_MODELS_DIR."""
    override = os.environ.get("HIE_MODELS_DIR")
    return Path(override) if override else REPO_ROOT / "models"


def cache_dir() -> Path:
    return REPO_ROOT / ".cache"


def _require_sha(value: str, pattern: re.Pattern[str], what: str) -> str:
    if not pattern.fullmatch(value):
        raise RegistryError(f"{what} must be a full lowercase hash, got {value!r}")
    return value


def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    with path.open("rb") as f:
        raw = tomllib.load(f)

    conv = raw["converter"]
    converter = ConverterSpec(
        repo=conv["repo"],
        tag=conv["tag"],
        commit=_require_sha(conv["commit"], _GIT_SHA, "converter.commit"),
        sparse_paths=tuple(conv["sparse_paths"]),
    )

    models: dict[str, ModelSpec] = {}
    for name, entry in raw.get("models", {}).items():
        files = {
            filename: _require_sha(digest, _SHA256, f"models.{name}.files.{filename}")
            for filename, digest in entry["files"].items()
        }
        if not files:
            raise RegistryError(f"models.{name} lists no files")
        models[name] = ModelSpec(
            name=name,
            hf_repo=entry["hf_repo"],
            revision=_require_sha(entry["revision"], _GIT_SHA, f"models.{name}.revision"),
            license=entry["license"],
            files=files,
        )

    return Registry(converter=converter, models=models)
