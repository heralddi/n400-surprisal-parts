"""The committed reports were computed from the committed scores.

Several reports record the SHA-256 of the scored table they were made from.
After a model is scored again every one of them has to be produced again;
these tests say which one was forgotten and how to produce it.
"""

from __future__ import annotations

import json

import pytest

from n400parts import design, score
from n400parts.fetch import repo_root, sha256_file

SLUG = "gpt2"
# report, where it records the hash of the scores, and the command that writes it
REPORTS = [
    ("results/decompA_gpt2_summary.json", ("scores_sha256",), "python scripts/fit_surprisal_features.py gpt2"),
    ("results/bridge_gpt2_summary.json", ("scores_sha256",), "python scripts/fit_bridge.py gpt2"),
    ("results/checks/devarda_gpt2_summary.json", ("scores_sha256",),
     "python -m n400parts.score --config configs/laptop.toml --check devarda"),
    ("results/design_analysis_B.json", ("source", "scores_sha256"), "python scripts/run_design_analysis.py --only B"),
    ("results/n400_gpt2.json", ("source", "scores_sha256"), "python scripts/fit_n400.py gpt2 --recorded"),
    ("results/n400_gpt2_bayes.json", ("source", "scores_sha256"), "python scripts/fit_bayes.py gpt2 --recorded"),
]
NOT_YET = {"results/n400_gpt2.json", "results/n400_gpt2_bayes.json"}  # written once the N400 is analysed


def read(path: str) -> dict:
    return json.loads((repo_root() / path).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def manifest():
    return read(f"derived/scores/{SLUG}/manifest.json")


def test_the_scored_table_is_the_one_its_manifest_describes(manifest):
    path = repo_root() / "derived" / "scores" / SLUG / score.DRAWS_FILE
    assert sha256_file(path) == manifest["output"]["sha256"]


@pytest.mark.parametrize("path, keys, command", REPORTS)
def test_report_names_the_committed_scores(manifest, path, keys, command):
    if not (repo_root() / path).is_file():
        if path in NOT_YET:
            pytest.skip(f"{path} does not exist yet")
        pytest.fail(f"{path} is missing; run `{command}`")
    found = read(path)
    for key in keys:
        found = found[key]
    assert found == manifest["output"]["sha256"], (
        f"{path} was computed from other scores than the committed ones; run `{command}` again")


def test_quality_control_of_the_committed_scores_is_committed(manifest):
    depth = design.depth_of(read("derived/design/manifest.json"), manifest["design_sha256"])
    assert depth is not None, "the scores were made from another design than the committed one"
    path = f"results/qc/{SLUG}_m{depth[0]}_{depth[1]}.json"
    assert (repo_root() / path).is_file(), f"{path} is missing; run `python scripts/run_qc.py {SLUG}`"
    found = read(path)
    assert found["scores"]["sha256"] == manifest["output"]["sha256"], (
        f"{path} was computed from other scores than the committed ones; run `python scripts/run_qc.py {SLUG}` again")
    assert (found["m_bag"], found["m_ctrl"]) == tuple(depth)


def test_design_analysis_of_decomposition_a_names_the_committed_components():
    found = read("results/design_analysis_A.json")["source"]
    assert found["sha256"] == sha256_file(repo_root() / "results" / found["components"]), (
        "results/design_analysis_A.json was computed from other components than the committed ones; run "
        "`python scripts/run_design_analysis.py --only A` again")
