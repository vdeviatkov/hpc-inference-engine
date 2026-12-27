"""Download pinned checkpoints and the pinned GGUF converter, verifying integrity.

Idempotent: files that already exist with the expected sha256 are not downloaded
again, and an intact converter checkout at the pinned commit is left untouched.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from hie_ref.registry import ConverterSpec, ModelSpec

_CHUNK = 1 << 20
_USER_AGENT = "hie-ref/0.1"


class FetchError(RuntimeError):
    """A download or checkout failed or did not match its pin."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hf_url(repo: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def download(url: str, dest: Path, expected_sha256: str) -> bool:
    """Download url to dest and verify it. Returns False if dest was already valid."""
    if dest.exists() and sha256_file(dest) == expected_sha256:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request) as response, partial.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                _progress(dest.name, done, total)
    except OSError as e:
        partial.unlink(missing_ok=True)
        raise FetchError(f"download failed: {url}: {e}") from e

    actual = digest.hexdigest()
    if actual != expected_sha256:
        partial.unlink(missing_ok=True)
        raise FetchError(
            f"sha256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
        )
    partial.replace(dest)
    return True


def _progress(name: str, done: int, total: int) -> None:
    if not sys.stderr.isatty() or total < 8 * _CHUNK:
        return
    end = "\n" if done >= total else ""
    print(
        f"\r  {name}: {100 * done // total:3d}% ({done >> 20}/{total >> 20} MiB)",
        end=end,
        file=sys.stderr,
        flush=True,
    )


def fetch_model(spec: ModelSpec, models_root: Path) -> Path:
    """Fetch every pinned file of a model into models_root/<name>/."""
    target = models_root / spec.name
    for filename, sha in spec.files.items():
        fetched = download(hf_url(spec.hf_repo, spec.revision, filename), target / filename, sha)
        print(f"  {'fetched ' if fetched else 'ok      '} {spec.name}/{filename}")
    return target


def _git(*args: str, cwd: Path) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise FetchError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _converter_intact(checkout: Path, commit: str) -> bool:
    if not (checkout / ".git").is_dir():
        return False
    try:
        head = _git("rev-parse", "HEAD", cwd=checkout)
        dirty = _git("status", "--porcelain", cwd=checkout)
    except FetchError:
        return False
    return head == commit and not dirty


def fetch_converter(spec: ConverterSpec, cache_root: Path) -> Path:
    """Sparse, blobless checkout of exactly one llama.cpp commit."""
    checkout = cache_root / f"llama.cpp-{spec.commit[:12]}"
    if _converter_intact(checkout, spec.commit):
        print(f"  ok       converter llama.cpp {spec.tag} ({spec.commit[:12]})")
        return checkout

    if checkout.exists():
        shutil.rmtree(checkout)
    checkout.mkdir(parents=True)
    try:
        _git("init", "--quiet", cwd=checkout)
        _git("remote", "add", "origin", spec.repo, cwd=checkout)
        _git("sparse-checkout", "set", "--no-cone", *spec.sparse_paths, cwd=checkout)
        _git(
            "fetch",
            "--quiet",
            "--depth",
            "1",
            "--filter=blob:none",
            "origin",
            spec.commit,
            cwd=checkout,
        )
        _git("checkout", "--quiet", "FETCH_HEAD", cwd=checkout)
        head = _git("rev-parse", "HEAD", cwd=checkout)
    except FetchError:
        shutil.rmtree(checkout, ignore_errors=True)
        raise
    if head != spec.commit:
        shutil.rmtree(checkout, ignore_errors=True)
        raise FetchError(f"converter checkout is at {head}, expected {spec.commit}")

    print(f"  fetched  converter llama.cpp {spec.tag} ({spec.commit[:12]})")
    return checkout
