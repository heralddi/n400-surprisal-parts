"""Shared fixtures.

Tests that need the fetched data skip when it is missing, unless
REQUIRE_DATA=1 is set (as in CI), in which case missing data is an error.
"""

from __future__ import annotations

import os

# One thread per process for the linear algebra, set before numpy is loaded:
# the matrices are small, and several threads per fit only slow each other down.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import pytest  # noqa: E402

from n400parts import data  # noqa: E402
from n400parts.fetch import ChecksumError, load_sources, raw_dir, verify  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    root = raw_dir()
    try:
        for key, source in load_sources().items():
            verify(source, root / key)
    except ChecksumError as err:
        message = f"fetched data missing or changed; run `make fetch` first\n{err}"
        if os.environ.get("REQUIRE_DATA") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return root


@pytest.fixture(scope="session")
def eeg(raw):
    return data.read_eeg(raw)


@pytest.fixture(scope="session")
def subjects(raw):
    return data.read_subjects(raw)


@pytest.fixture(scope="session")
def surprisal(raw):
    return data.read_surprisal(raw)


@pytest.fixture(scope="session")
def published(raw):
    return data.read_published_fits(raw)


@pytest.fixture(scope="session")
def analysable(eeg, subjects):
    return data.prepare_eeg(eeg, subjects)
