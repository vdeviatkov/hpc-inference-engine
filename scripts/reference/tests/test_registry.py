from pathlib import Path

import pytest

from hie_ref.registry import RegistryError, load_registry


def test_checked_in_registry_is_fully_pinned():
    registry = load_registry()  # validates every revision and sha256 on load
    assert registry.converter.commit
    assert "smollm2-135m" in registry.models
    assert "model.safetensors" in registry.models["smollm2-135m"].files


def test_rejects_unpinned_revision(tmp_path: Path):
    registry = tmp_path / "models.toml"
    registry.write_text(
        """
[converter]
repo = "https://example.com/repo.git"
tag = "v1"
commit = "8642541b255bfb5dc39cd351a178be09013a55d6"
sparse_paths = ["/a"]

[models.m]
hf_repo = "org/m"
revision = "main"
license = "mit"
files = { "config.json" = "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843" }
"""
    )
    with pytest.raises(RegistryError, match=r"models\.m\.revision"):
        load_registry(registry)
