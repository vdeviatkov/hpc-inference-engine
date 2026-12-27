import hashlib
from pathlib import Path

import pytest

from hie_ref.fetch import FetchError, download, hf_url


def _source(tmp_path: Path, content: bytes) -> tuple[str, str]:
    src = tmp_path / "src.bin"
    src.write_bytes(content)
    return src.as_uri(), hashlib.sha256(content).hexdigest()


def test_download_verifies_and_is_idempotent(tmp_path: Path):
    url, sha = _source(tmp_path, b"weights")
    dest = tmp_path / "out" / "model.bin"

    assert download(url, dest, sha) is True
    assert dest.read_bytes() == b"weights"
    assert download(url, dest, sha) is False  # already valid: nothing fetched


def test_download_replaces_corrupted_file(tmp_path: Path):
    url, sha = _source(tmp_path, b"weights")
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"truncated")

    assert download(url, dest, sha) is True
    assert dest.read_bytes() == b"weights"


def test_download_rejects_sha_mismatch_and_leaves_nothing(tmp_path: Path):
    url, _ = _source(tmp_path, b"tampered")
    dest = tmp_path / "model.bin"

    with pytest.raises(FetchError, match="sha256 mismatch"):
        download(url, dest, "0" * 64)
    assert not dest.exists()
    assert not dest.with_name("model.bin.part").exists()


def test_hf_url_pins_revision():
    assert (
        hf_url("org/model", "abc123", "config.json")
        == "https://huggingface.co/org/model/resolve/abc123/config.json"
    )
