"""Fetch the pinned source files into data/raw/ and check their SHA-256.

Every source in data/sources.toml is fetched the same way:

    git clone --filter=blob:none --no-checkout <repo> data/raw/<key>
    git -C data/raw/<key> checkout <commit> -- <paths>

so only the listed files are downloaded. Each file is then compared with its
pinned SHA-256 and any mismatch stops the fetch. Running the fetch again is
cheap: if every file is already present with the right hash, git is not called.

This module uses the standard library only, so it works before numpy and
pandas are installed.

The pins (data/sources.toml) and the fetched files (data/raw/) live in the
source checkout, so the package is meant to be installed from it in editable
mode (pip install -e .). For any other install, set N400PARTS_ROOT to the
checkout.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

# Where an editable install finds the checkout (src/n400parts/fetch.py -> repository root).
_CHECKOUT = Path(__file__).resolve().parents[2]

# Settings passed to every git call. They make the checked-out bytes identical
# to the committed blobs on any platform, so that the pinned hashes apply.
_GIT_OPTIONS = ("-c", "core.autocrlf=false", "-c", "core.eol=lf")


class FetchError(RuntimeError):
    """A source could not be fetched."""


class ChecksumError(FetchError):
    """A fetched file is missing or does not match its pinned SHA-256."""


@dataclass(frozen=True)
class Source:
    key: str
    repo: str
    commit: str
    files: dict[str, str] = field(default_factory=dict)  # path -> sha256
    description: str = ""


def repo_root() -> Path:
    """The source checkout, which holds data/sources.toml; N400PARTS_ROOT overrides it."""
    override = os.environ.get("N400PARTS_ROOT")
    root = Path(override) if override else _CHECKOUT
    if not (root / "data" / "sources.toml").is_file():
        raise FetchError(
            f"{root / 'data' / 'sources.toml'} not found. The data pins are read from the source checkout: "
            "install the package from it with `pip install -e .`, or set N400PARTS_ROOT to the checkout.")
    return root


def sources_toml() -> Path:
    return repo_root() / "data" / "sources.toml"


def raw_dir() -> Path:
    """Folder holding the fetched data: N400PARTS_RAW_DIR if set, else data/raw in the checkout."""
    override = os.environ.get("N400PARTS_RAW_DIR")
    return Path(override) if override else repo_root() / "data" / "raw"


def load_sources(path: Path | str | None = None) -> dict[str, Source]:
    """Read and sanity-check the source pins (default: data/sources.toml in the checkout)."""
    path = sources_toml() if path is None else path
    with open(path, "rb") as fh:
        table = tomllib.load(fh)
    sources = {}
    for key, entry in table.items():
        commit = entry["commit"]
        if len(commit) != 40 or not _is_hex(commit):
            raise ValueError(f"{path}: [{key}] commit must be a full 40-digit hash, got {commit!r}")
        files = dict(entry["files"])
        for rel, digest in files.items():
            if len(digest) != 64 or not _is_hex(digest):
                raise ValueError(f"{path}: [{key}] {rel}: not a SHA-256 hex digest: {digest!r}")
            parts = Path(rel).parts
            if Path(rel).is_absolute() or ".." in parts:
                raise ValueError(f"{path}: [{key}] {rel}: paths must be relative to the repository root")
        sources[key] = Source(key=key, repo=entry["repo"], commit=commit, files=files,
                              description=entry.get("description", ""))
    return sources


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(source: Source, dest: Path) -> list[str]:
    """Return a list of problems with the files under dest; empty when all is well."""
    problems = []
    for rel, expected in source.files.items():
        path = dest / rel
        if not path.is_file():
            problems.append(f"{path}: missing")
            continue
        found = sha256_file(path)
        if found != expected:
            problems.append(f"{path}: SHA-256 mismatch\n    expected {expected}\n    found    {found}")
    return problems


def verify(source: Source, dest: Path) -> None:
    """Raise ChecksumError unless every pinned file is present with the right hash."""
    problems = check_files(source, dest)
    if problems:
        raise ChecksumError(
            f"[{source.key}] {len(problems)} file(s) do not match data/sources.toml "
            f"(commit {source.commit}):\n  " + "\n  ".join(problems) + "\n"
            f"Delete {dest} and fetch again. If the error persists, the pin itself is "
            "wrong and has to be checked by hand; do not edit the hash to make it pass."
        )


def _is_hex(text: str) -> bool:
    return all(c in "0123456789abcdef" for c in text)


Runner = Callable[[Sequence[str]], str]


def run_git(args: Sequence[str]) -> str:
    """Run git with the given arguments and return its standard output."""
    cmd = ["git", *_GIT_OPTIONS, *args]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as err:
        raise FetchError("git is not installed or not on PATH") from err
    if done.returncode != 0:
        raise FetchError(f"command failed ({done.returncode}): {' '.join(cmd)}\n{done.stderr.strip()}")
    return done.stdout


def fetch_source(source: Source, raw: Path | None = None, git: Runner = run_git,
                 log: Callable[[str], None] = print) -> Path:
    """Fetch one source into raw/<key>/ and verify it; return that folder."""
    dest = (raw or raw_dir()) / source.key
    if not check_files(source, dest):
        log(f"[{source.key}] {len(source.files)} file(s) present and verified")
        return dest

    if not (dest / ".git").exists():
        if dest.exists() and any(dest.iterdir()):
            raise FetchError(f"{dest} exists but is not a git clone; remove it and fetch again")
        dest.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{source.key}] cloning {source.repo} (no blobs)")
        git(["clone", "--quiet", "--filter=blob:none", "--no-checkout", source.repo, str(dest)])
    else:
        origin = git(["-C", str(dest), "remote", "get-url", "origin"]).strip()
        if origin.rstrip("/").removesuffix(".git") != source.repo.rstrip("/").removesuffix(".git"):
            raise FetchError(f"{dest} is a clone of {origin}, not {source.repo}; remove it and fetch again")

    try:
        git(["-C", str(dest), "cat-file", "-e", f"{source.commit}^{{commit}}"])
    except FetchError:
        log(f"[{source.key}] fetching commit {source.commit[:12]}")
        git(["-C", str(dest), "fetch", "--quiet", "--filter=blob:none", "origin", source.commit])

    log(f"[{source.key}] checking out {len(source.files)} file(s) at {source.commit[:12]}")
    git(["-C", str(dest), "checkout", "--quiet", source.commit, "--", *source.files])
    verify(source, dest)
    log(f"[{source.key}] {len(source.files)} file(s) verified")
    return dest


def fetch_all(keys: Sequence[str] | None = None, raw: Path | None = None,
              sources_toml: Path | str | None = None, git: Runner = run_git,
              log: Callable[[str], None] = print) -> dict[str, Path]:
    """Fetch the sources with the given keys (default: all) listed in the pin file (default: the checkout's)."""
    sources = load_sources(sources_toml)
    unknown = [k for k in (keys or []) if k not in sources]
    if unknown:
        raise FetchError(f"unknown source key(s) {unknown}; known: {sorted(sources)}")
    chosen = list(keys) if keys else list(sources)
    return {key: fetch_source(sources[key], raw=raw, git=git, log=log) for key in chosen}
