"""The fetcher: hash checks, idempotence and the pin file. No network access."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from n400parts import fetch
from n400parts.fetch import ChecksumError, FetchError, Source

CONTENT = {
    "notes/first.txt": b"The red kite circled over the quiet harbour.\n",
    "notes/second.txt": b"A tall lamp stood beside the open window.\n",
}


def make_source(files=CONTENT) -> Source:
    hashes = {rel: hashlib.sha256(body).hexdigest() for rel, body in files.items()}
    return Source(key="toy", repo="https://example.org/toy.git", commit="0" * 40, files=hashes)


def write_files(dest: Path, files=CONTENT) -> None:
    for rel, body in files.items():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(body)


def no_git(args):
    raise AssertionError(f"git should not be called, got {list(args)}")


def test_sha256_file(tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    assert fetch.sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_verify_accepts_matching_files(tmp_path):
    write_files(tmp_path)
    fetch.verify(make_source(), tmp_path)


def test_corrupted_file_fails_the_hash_check(tmp_path):
    write_files(tmp_path)
    target = tmp_path / "notes/second.txt"
    target.write_bytes(target.read_bytes().replace(b"tall", b"tail"))
    with pytest.raises(ChecksumError) as info:
        fetch.verify(make_source(), tmp_path)
    message = str(info.value)
    assert "second.txt" in message and "SHA-256 mismatch" in message
    assert make_source().files["notes/second.txt"] in message  # the expected hash is shown
    assert fetch.sha256_file(target) in message  # and so is the one found
    assert "first.txt" not in message


def test_missing_file_is_reported(tmp_path):
    write_files(tmp_path, {"notes/first.txt": CONTENT["notes/first.txt"]})
    with pytest.raises(ChecksumError, match="second.txt: missing"):
        fetch.verify(make_source(), tmp_path)


def test_fetch_is_a_no_op_when_files_verify(tmp_path):
    write_files(tmp_path / "toy")
    dest = fetch.fetch_source(make_source(), raw=tmp_path, git=no_git, log=lambda _: None)
    assert dest == tmp_path / "toy"


def test_fetch_clones_checks_out_and_verifies(tmp_path):
    calls = []

    def fake_git(args):
        calls.append(list(args))
        if args[0] == "clone":
            Path(args[-1], ".git").mkdir(parents=True)
        if "checkout" in args:
            write_files(tmp_path / "toy")
        return ""

    fetch.fetch_source(make_source(), raw=tmp_path, git=fake_git, log=lambda _: None)
    clone = calls[0]
    assert clone[:4] == ["clone", "--quiet", "--filter=blob:none", "--no-checkout"]
    checkout = calls[-1]
    assert checkout[checkout.index("checkout") + 2] == "0" * 40
    assert sorted(checkout[checkout.index("--") + 1:]) == sorted(CONTENT)


def test_fetch_stops_when_checked_out_files_do_not_match(tmp_path):
    def fake_git(args):
        if args[0] == "clone":
            Path(args[-1], ".git").mkdir(parents=True)
        if "checkout" in args:
            write_files(tmp_path / "toy", {rel: body + b"x" for rel, body in CONTENT.items()})
        return ""

    with pytest.raises(ChecksumError, match="do not edit the hash"):
        fetch.fetch_source(make_source(), raw=tmp_path, git=fake_git, log=lambda _: None)


def test_fetch_refuses_a_foreign_folder(tmp_path):
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "something.txt").write_text("unrelated")
    with pytest.raises(FetchError, match="not a git clone"):
        fetch.fetch_source(make_source(), raw=tmp_path, git=no_git, log=lambda _: None)


def test_pin_file_is_well_formed():
    sources = fetch.load_sources()
    assert set(sources) == {"af2019", "devarda"}
    assert sources["af2019"].commit == "9f407b41f98b787c3d96de71fecfcef670073c23"
    assert sources["devarda"].commit == "47b7f923a27111da428d3802d9ab52c6db835ba8"
    assert len(sources["af2019"].files) == 6
    assert list(sources["devarda"].files) == ["all_measures.csv"]


def test_pin_file_rejects_bad_hashes(tmp_path):
    bad = tmp_path / "sources.toml"
    bad.write_text('[toy]\nrepo = "x"\ncommit = "' + "a" * 40 + '"\n[toy.files]\n"a.txt" = "1234"\n')
    with pytest.raises(ValueError, match="not a SHA-256"):
        fetch.load_sources(bad)


def test_checkout_can_be_named_and_its_absence_is_explained(tmp_path, monkeypatch):
    monkeypatch.delenv("N400PARTS_RAW_DIR", raising=False)
    monkeypatch.setenv("N400PARTS_ROOT", str(tmp_path))
    with pytest.raises(FetchError, match="pip install -e"):
        fetch.load_sources()
    (tmp_path / "data").mkdir()
    pins = tmp_path / "data" / "sources.toml"
    pins.write_text('[toy]\nrepo = "x"\ncommit = "' + "a" * 40 + '"\n[toy.files]\n"a.txt" = "' + "b" * 64 + '"\n')
    assert fetch.repo_root() == tmp_path
    assert set(fetch.load_sources()) == {"toy"}
    assert fetch.raw_dir() == tmp_path / "data" / "raw"
    monkeypatch.setenv("N400PARTS_RAW_DIR", str(tmp_path / "elsewhere"))
    assert fetch.raw_dir() == tmp_path / "elsewhere"
