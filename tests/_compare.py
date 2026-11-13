"""Comparing results that are computed twice.

The same computation repeated, in the same process or in another one, can
differ in the last digits: how a math library sums depends on the machine and
on how the arrays sit in memory. A difference of one part in a billion is
taken as equal; a seed that was not used, or folds that differ, change the
results far more than that.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

RELATIVE = 1e-9
ABSOLUTE = 1e-12


def assert_same(found, expected, path: str = "") -> None:
    """found equals expected: numbers up to rounding, everything else exactly, through nested dicts and lists."""
    if isinstance(expected, Mapping):
        assert isinstance(found, Mapping) and set(found) == set(expected), path
        for key in expected:
            assert_same(found[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(found, (list, tuple)) and len(found) == len(expected), path
        for index, (left, right) in enumerate(zip(found, expected)):
            assert_same(left, right, f"{path}[{index}]")
    elif isinstance(expected, float):
        assert found == pytest.approx(expected, rel=RELATIVE, abs=ABSOLUTE), path
    else:
        assert found == expected, path
