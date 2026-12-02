"""The figures of the main results: drawn from the committed results, with the numbers the reports give."""

from __future__ import annotations

import copy
import importlib.util
import json

import pytest

from n400parts.fetch import repo_root

pytest.importorskip("matplotlib")


def script():
    path = repo_root() / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def committed(name: str) -> dict:
    return json.loads((repo_root() / "results" / name).read_text(encoding="utf-8"))


def test_the_rows_are_those_of_the_reports():
    module = script()
    results, bayes = committed("n400_gpt2.json"), committed("n400_gpt2_bayes.json")
    a4 = module.rows_a4(results)
    assert [row[0] for row in a4] == ["syntactic part (S_syntax)", "semantic part (S_semantic)", "residual (S_resid)"]
    slope = results["A"]["A4"]["slopes"]["S_syntax"]
    assert a4[0][1:] == (slope["estimate"], slope["low"], slope["high"])
    contrasts = module.rows_a4_contrasts(results)
    assert [row[0] for row in contrasts] == ["S_syntax slope minus S_resid slope", "S_semantic slope minus S_resid slope"]
    contrast = results["A"]["A4"]["contrasts"]["semantic_minus_resid"]
    assert contrasts[1][1:] == (contrast["estimate"], contrast["low"], contrast["high"])
    assert [row[0] for row in module.rows_a5(results)][-1] == "semantic distance"
    b = module.rows_b(results, bayes)
    assert b[-1][0] == module.DELTA_LABEL
    assert b[-1][1][0] == results["B"]["Delta"]["estimate"] and b[-1][2] == (
        bayes["Delta"]["mean"], bayes["Delta"]["low"], bayes["Delta"]["high"])
    assert all(row[2] is None for row in module.rows_b(results, None))
    gpt2, networks = module.rows_control(results)
    assert len(gpt2) == 4 and len(networks) == 18
    assert gpt2[0][0] == "GPT-2 small (corrected, BOS; primary)"
    row = results["positive_control"]["corrected, BOS"]
    assert gpt2[0][1] == pytest.approx(row["estimate_per_sd"])
    assert gpt2[0][2] == pytest.approx(row["low"] * row["sd_bits"])
    for _, slope_per_sd, low, high in networks:          # the Wald interval of each network from its slope and z
        assert low < slope_per_sd < high < 0


def test_only_a_matching_usable_bayesian_fit_is_drawn():
    module = script()
    results, bayes = committed("n400_gpt2.json"), committed("n400_gpt2_bayes.json")
    assert module.usable_bayes(results, bayes) is bayes
    assert module.usable_bayes(results, None) is None
    other_scores = copy.deepcopy(bayes)
    other_scores["source"]["scores_sha256"] = "0" * 64
    assert module.usable_bayes(results, other_scores) is None
    other_fit = copy.deepcopy(bayes)
    other_fit["maximum_likelihood_category"] = "B-E"
    assert module.usable_bayes(results, other_fit) is None
    not_usable = copy.deepcopy(bayes)
    not_usable["usable"] = False
    assert module.usable_bayes(results, not_usable) is None
    excluded = copy.deepcopy(results)
    excluded["B"] = {"excluded": "mean I_bag is not positive"}
    assert module.usable_bayes(excluded, bayes) is None


def test_the_category_line_puts_the_category_reported_first():
    module = script()
    results, bayes = committed("n400_gpt2.json"), committed("n400_gpt2_bayes.json")
    ml, first = results["B"]["category"], bayes["category_reported_first"]
    line = module.category_b_line(results, bayes)
    assert line.startswith(f"category {first}: ") and f"maximum likelihood {ml}" in line
    assert module.category_b_line(results, None).endswith("(maximum likelihood only)")


def test_the_script_draws_the_three_figures(tmp_path, capsys):
    import matplotlib

    module = script()
    before = dict(matplotlib.rcParams)
    assert module.main(["--out", str(tmp_path)]) == 0
    assert "wrote" in capsys.readouterr().out
    assert dict(matplotlib.rcParams) == before            # the settings of the figures stay inside the script
    for name in module.FIGURES:
        data = (tmp_path / name).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20_000
    for name in module.FIGURES:                           # the committed figures are there to be shown
        assert (repo_root() / "figures" / name).is_file()
