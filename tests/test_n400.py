"""The N400 models on an invented experiment with a simulated response, and the script on the real design.

Nothing here fits a model to the recorded N400: the invented experiment has
none, and the tests on the fetched data load the trials blind and fill the
response from a scenario of the design analysis.
"""

from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pandas as pd
import pytest

from scipy import stats

from n400parts import data, decompose, design, features, lmm, n400, score, toylm
from n400parts import design_analysis as da
from n400parts.fetch import repo_root
from _compare import assert_same

REFERENCE = {
    "b_star": 0.4,
    "slope_theta_per_bit": 0.03,
    "slope_theta_per_sd": 0.1,
    "sigma2": 1.5,
    "theta": {"(1|subj_nr)": 0.4, "(0+baseline|subj_nr)": 0.1, "(0+log_freq|subj_nr)": 0.1,
              "(0+nr_char|subj_nr)": 0.05, "(0+word_pos|subj_nr)": 0.05, "(1|item)": 0.3},
    "beta": {"(Intercept)": -0.3, "baseline": -0.4, "log_freq": -0.3},
}


def invented(n_sent: int = 24, per_sent: int = 6, n_subj: int = 10, seed: int = 3) -> n400.Inputs:
    """An invented experiment: targets with predictors and a surprisal, context parts, labels and trials."""
    rng = np.random.default_rng(seed)
    targets = pd.DataFrame([(s, p) for s in range(1, n_sent + 1) for p in range(2, 2 + per_sent)],
                           columns=["sent_nr", "word_pos"])
    n = len(targets)
    targets.insert(0, "item", 100 * targets["sent_nr"] + targets["word_pos"])
    targets["log_freq"] = rng.normal(5.0, 1.5, n)
    targets["nr_char"] = rng.integers(2, 10, n).astype(float)
    targets["word_pos"] = targets["word_pos"].astype(float)
    targets["n_dependents"] = rng.poisson(1.0, n).astype(float)
    targets["head_distance"] = rng.integers(0, 6, n).astype(float)
    targets["depth"] = rng.integers(1, 8, n).astype(float)
    targets["closure"] = rng.integers(0, 4, n).astype(float)
    targets["semantic_distance"] = rng.uniform(0.2, 1.0, n)
    targets.loc[5, "semantic_distance"] = np.nan

    def z(name):
        return (targets[name] - targets[name].mean()) / targets[name].std(ddof=1)

    targets["S_full"] = (7.0 - 1.5 * z("log_freq") + 0.5 * z("nr_char") + 0.8 * z("depth") + 0.6 * z("n_dependents")
                         + 0.7 * z("semantic_distance").fillna(0.0) + rng.normal(0.0, 2.0, n))
    targets = targets[["item", "sent_nr", *features.PREDICTORS, "S_full"]]

    parts = pd.DataFrame({"item": targets["item"], "S_ctrl": rng.normal(12.0, 3.5, n),
                          "I_bag": rng.normal(2.0, 2.5, n), "I_order": rng.normal(1.7, 1.8, n),
                          "I_format": rng.normal(0.2, 0.7, n)})
    labels = pd.Series(np.where(rng.random(n) < 0.5, "closed", "open"), index=targets["item"].to_numpy(),
                       name="label")
    control = pd.DataFrame({"item": targets["item"]})
    for name in n400.CONTROL_VARIANTS:
        control[name] = targets["S_full"] + rng.normal(0.0, 0.3, n)

    rows = pd.DataFrame([(s, i) for s in range(1, n_subj + 1) for i in targets["item"]], columns=["subj_nr", "item"])
    rows = rows[rng.random(len(rows)) < 0.9].reset_index(drop=True)
    by_item = targets.set_index("item")
    trials = pd.DataFrame({"subj_nr": rows["subj_nr"], "sent_nr": by_item["sent_nr"].reindex(rows["item"]).to_numpy(),
                           "item": rows["item"], "N400": np.nan, "baseline": rng.normal(size=len(rows))})
    for name in ("log_freq", "nr_char", "word_pos"):
        trials[name] = z(name).set_axis(targets["item"]).reindex(rows["item"]).to_numpy()
    return n400.Inputs(trials, targets, parts, labels, control,
                       {"model": "toy", "draws_used": {"m_bag": 300, "m_ctrl": 500}})


def with_response(inputs: n400.Inputs, scenario: str, seed: int = 1) -> n400.Inputs:
    frame = n400.assemble(inputs.trials, inputs.targets, inputs.parts, inputs.labels)
    response = n400.simulated_response(frame, scenario, REFERENCE, seed)
    return n400.Inputs(inputs.trials.assign(N400=response), inputs.targets, inputs.parts, inputs.labels,
                       inputs.control, inputs.source)


@pytest.fixture(scope="module")
def blind():
    return invented()


@pytest.fixture(scope="module")
def under_a(blind):
    return with_response(blind, "A-1")


@pytest.fixture(scope="module")
def under_b(blind):
    return with_response(blind, "B-3")


# --- specification and arithmetic -----------------------------------------------

def test_terms_put_the_predictors_first_and_drop_what_is_asked():
    fixed, random = n400.terms(["x"], ["x"], extra=["closed"])
    assert fixed == ["x", "closed", "baseline", ("log_freq",), ("nr_char",), ("word_pos",), ("log_freq", "nr_char"),
                     ("log_freq", "word_pos"), ("nr_char", "word_pos"), ("log_freq", "nr_char", "word_pos")]
    assert random == [("1", "subj_nr"), ("x", "subj_nr"), ("baseline", "subj_nr"), ("log_freq", "subj_nr"),
                      ("nr_char", "subj_nr"), ("word_pos", "subj_nr"), ("1", "item")]
    fixed, random = n400.terms(["x", "y"], ["x"], drop=["log_freq"])
    assert fixed == ["x", "y", "baseline", ("nr_char",), ("word_pos",), ("nr_char", "word_pos")]
    assert random == [("1", "subj_nr"), ("x", "subj_nr"), ("baseline", "subj_nr"), ("nr_char", "subj_nr"),
                      ("word_pos", "subj_nr"), ("1", "item")]


def test_the_single_term_model_is_the_original_model(under_a):
    frame = n400.assemble(under_a.trials, under_a.targets)
    fixed, random = n400.terms(["S_full"], ["S_full"])
    ours = lmm.build_design(frame, "N400", fixed, random)
    original = lmm.af_design(frame, predictor="S_full")
    assert ours.xnames == original.xnames and ours.term_names == original.term_names
    np.testing.assert_array_equal(ours.X, original.X)


def test_holm():
    assert n400.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": pytest.approx(0.03), "b": pytest.approx(0.06),
                                                             "c": pytest.approx(0.06)}
    assert n400.holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}
    assert n400.holm({"only": 0.2}) == {"only": 0.2}


def test_linear_ratio_and_likelihood_ratio(under_b):
    frame = n400.assemble(under_b.trials, under_b.targets, under_b.parts, under_b.labels)
    fit = n400.fit_model(frame, n400.PARTS_B, n400.SLOPES_B, extra=["closed"])
    i, j = fit.xnames.index("I_order"), fit.xnames.index("I_bag")
    delta = n400.linear(fit, {"I_order": 1.0, "I_bag": -1.0})
    assert delta["estimate"] == pytest.approx(fit.beta[i] - fit.beta[j])
    variance = fit.cov_beta[i, i] + fit.cov_beta[j, j] - 2 * fit.cov_beta[i, j]
    assert delta["se"] == pytest.approx(math.sqrt(variance))
    assert delta["low"] == pytest.approx(delta["estimate"] - 1.959964 * delta["se"], rel=1e-6)
    assert n400.slope(fit, "I_bag")["z"] == pytest.approx(fit.zvalue("I_bag"))

    rho = n400.ratio(fit, "I_order", "I_bag")
    gradient = np.array([1 / fit.beta[j], -fit.beta[i] / fit.beta[j] ** 2])
    cov = fit.cov_beta[np.ix_([i, j], [i, j])]
    assert rho["estimate"] == pytest.approx(fit.beta[i] / fit.beta[j])
    assert rho["se"] == pytest.approx(math.sqrt(gradient @ cov @ gradient))

    reduced = n400.fit_model(frame, ["S_ctrl", "I_bag", "I_format"], n400.SLOPES_B, extra=["closed"], start=fit)
    test = n400.likelihood_ratio(reduced, fit, 1)
    assert test["chi2"] == pytest.approx(reduced.deviance - fit.deviance) and test["chi2"] > -1e-6
    assert 0.0 <= test["p"] <= 1.0 and test["df"] == 1
    assert n400.excludes_zero({"low": 0.1, "high": 0.2}) and n400.excludes_zero({"low": -0.2, "high": -0.1})
    assert not n400.excludes_zero({"low": -0.1, "high": 0.2})


# --- the trial frame ------------------------------------------------------------

def test_assemble_attaches_centred_predictors(blind):
    frame = n400.assemble(blind.trials, blind.targets, blind.parts, blind.labels)
    _, components, _ = features.decomposition_a(blind.targets)
    by_item = components.set_index("item")
    for name in [*n400.COMPONENTS_A, *n400.SINGLE.values(), *n400.PARTS_B, *n400.DIRECT]:
        assert abs(frame[name].mean()) < 1e-9, name
    shift = frame["S_syntax"] - by_item["S_syntax"].reindex(frame["item"]).to_numpy()
    assert shift.std() < 1e-12                               # the same values up to the centring
    assert set(frame["closed"].unique()) == {0.5, -0.5}
    closed = blind.labels.reindex(frame["item"]).to_numpy() == "closed"
    assert (frame.loc[closed, "closed"] == 0.5).all()
    by_target = frame.drop_duplicates("item")
    assert by_target["depth"].std(ddof=1) == pytest.approx(1.0, abs=0.02)
    missing = blind.targets.loc[blind.targets["semantic_distance"].isna(), "item"].iloc[0]
    others = by_target.loc[by_target["item"] != missing, "semantic_distance"]
    at_mean = by_target.loc[by_target["item"] == missing, "semantic_distance"].iloc[0]
    assert at_mean == pytest.approx(others.mean(), abs=1e-9)  # a missing semantic distance sits at the mean
    without = n400.assemble(blind.trials, blind.targets)
    assert "I_bag" not in without.columns and "closed" not in without.columns


def test_simulated_response_depends_on_scenario_and_seed(blind):
    frame = n400.assemble(blind.trials, blind.targets, blind.parts, blind.labels)
    one = n400.simulated_response(frame, "B-1", REFERENCE, 1)
    np.testing.assert_allclose(n400.simulated_response(frame, "B-1", REFERENCE, 1), one, rtol=1e-9, atol=1e-12)
    assert not np.array_equal(one, n400.simulated_response(frame, "B-1", REFERENCE, 2))
    assert not np.array_equal(one, n400.simulated_response(frame, "B-2", REFERENCE, 1))
    null = n400.simulated_response(frame, "null", REFERENCE, 1)
    assert np.isfinite(null).all() and len(null) == len(frame)


def test_a_blind_frame_cannot_be_fitted(blind):
    frame = n400.assemble(blind.trials, blind.targets)
    with pytest.raises(ValueError, match="missing or infinite"):
        n400.fit_model(frame, ["S_full"], ["S_full"])


# --- decomposition A ------------------------------------------------------------

def test_single_models_give_the_chi_squared_of_the_design_analysis(under_a):
    frame = n400.assemble(under_a.trials, under_a.targets)
    found, base = n400.single_models(frame)
    expected = da.surprisal_chi2(frame.drop(columns="N400"), frame["N400"].to_numpy())
    for label in n400.SINGLE:
        assert found[label]["chi2"] == pytest.approx(expected[label], abs=1e-3)
        assert found[label]["estimate"] < 0 and found[label]["predictor"] == n400.SINGLE[label]
    assert found["drop_A1_A2"] == pytest.approx(found["A1"]["chi2"] - found["A2"]["chi2"])
    assert found["drop_A1_A3"] == pytest.approx(expected["drop_A1_A3"], abs=2e-3)
    assert found["baseline"]["deviance"] == pytest.approx(base.deviance)
    assert found["A1"]["estimate"] == pytest.approx(-REFERENCE["b_star"], abs=5 * found["A1"]["se"])


def test_component_model_recovers_the_scenario(under_a):
    frame = n400.assemble(under_a.trials, under_a.targets)
    found = n400.component_model(frame)
    for name, row in found["slopes"].items():
        assert abs(row["estimate"] + REFERENCE["b_star"]) < 5 * row["se"], name
    slopes, contrasts = found["slopes"], found["contrasts"]
    assert contrasts["syntax_minus_resid"]["estimate"] == pytest.approx(
        slopes["S_syntax"]["estimate"] - slopes["S_resid"]["estimate"])
    assert contrasts["semantic_minus_resid"]["estimate"] == pytest.approx(
        slopes["S_semantic"]["estimate"] - slopes["S_resid"]["estimate"])
    assert found["category"] in da.CATEGORIES["A"] and found["converged"]
    assert set(found["sd"]) >= {"(0+S_syntax|subj_nr)", "(0+S_semantic|subj_nr)", "(0+S_resid|subj_nr)"}


def test_direct_model_tests_the_two_blocks(under_a):
    frame = n400.assemble(under_a.trials, under_a.targets)
    found = n400.direct_model(frame)
    assert list(found["slopes"]) == ["S_full", *n400.DIRECT]
    assert found["tests"]["syntactic"]["df"] == 4 and found["tests"]["semantic"]["df"] == 1
    for test in found["tests"].values():
        assert test["chi2"] > -1e-6 and 0.0 <= test["p"] <= test["p_holm"] <= 1.0
    assert "(0+closure|subj_nr)" in found["sd"]


def test_resample_gives_every_copy_of_a_sentence_its_own_items(blind):
    trials, targets = n400.resample(blind.trials, blind.targets, [1, 1, 3])
    assert len(targets) == 18 and targets["item"].is_unique
    assert targets["sent_nr"].tolist() == [0] * 6 + [1] * 6 + [2] * 6
    assert (targets["item"] // n400.ITEM_STRIDE).tolist() == targets["sent_nr"].tolist()
    assert (targets["item"] % n400.ITEM_STRIDE).tolist() == [102, 103, 104, 105, 106, 107] * 2 + [
        302, 303, 304, 305, 306, 307]
    original = blind.trials[blind.trials["sent_nr"] == 1]
    assert len(trials) == 2 * len(original) + int((blind.trials["sent_nr"] == 3).sum())
    assert set(trials["item"]) == set(targets["item"])
    first = trials[trials["sent_nr"] == 0]
    assert first["subj_nr"].tolist() == original["subj_nr"].tolist()
    assert first["baseline"].tolist() == original["baseline"].tolist()


def test_the_sentence_bootstrap_is_reproducible_and_independent_of_the_processes(under_a):
    one = n400.bootstrap_replicates(under_a.trials, under_a.targets, [0, 1, 2, 3], 7)
    assert [row["rep"] for row in one] == [0, 1, 2, 3]
    again = n400.bootstrap_replicates(under_a.trials, under_a.targets, [2], 7)
    assert_same(again[0], one[2])
    assert n400.bootstrap_replicates(under_a.trials, under_a.targets, [2], 8)[0] != one[2]
    for row in one:
        assert row["drop_A1_A2"] == pytest.approx(row["A1"] - row["A2"])
    spread = n400.spread(n400.bootstrap_replicates, 4, 2, under_a.trials, under_a.targets, 7, "N400")
    assert_same(spread, one)
    found = n400.bootstrap_drops(under_a.trials, under_a.targets, n_boot=4, seed=7)
    values = [row["drop_A1_A3"] for row in one]
    assert found["drop_A1_A3"]["low"] == pytest.approx(np.percentile(values, 2.5))
    assert found["drop_A1_A3"]["high"] == pytest.approx(np.percentile(values, 97.5))
    assert found["n_boot"] == 4 and found["seed"] == 7


def test_a_warm_start_that_does_not_converge_is_fitted_again_from_the_defaults(under_a, monkeypatch):
    frame = n400.assemble(under_a.trials, under_a.targets)
    original = lmm.LinearMixedModel.fit
    calls = []

    def warm_fails(self, theta0=None, **kwargs):
        fit = original(self, theta0=theta0, **kwargs)
        calls.append("cold" if theta0 is None else "warm")
        if theta0 is not None:
            fit.converged = False
        return fit

    monkeypatch.setattr(lmm.LinearMixedModel, "fit", warm_fails)
    base = n400.fit_model(frame, [], [])
    assert calls == ["cold"] and "refit" not in base.messages and not n400.record(base)["refitted"]
    fit = n400.fit_model(frame, ["S_full"], ["S_full"], start=base)
    assert calls == ["cold", "warm", "cold"]
    assert fit.converged and n400.record(fit)["refitted"]


def test_no_category_is_read_from_a_fit_that_does_not_converge(under_b, monkeypatch):
    frame = n400.assemble(under_b.trials, under_b.targets, under_b.parts, under_b.labels)
    original = lmm.LinearMixedModel.fit

    def never(self, theta0=None, **kwargs):
        fit = original(self, theta0=theta0, **kwargs)
        fit.converged = False
        return fit

    monkeypatch.setattr(lmm.LinearMixedModel, "fit", never)
    b = n400.context_model(frame)
    assert b["category"] == n400.NOT_DETERMINED and not b["converged"]
    assert not b["refitted"]                                   # it started from the defaults: nothing to refit
    assert n400.context_model(frame, start=n400.fit_model(frame, [], []))["refitted"]
    assert not b["shared_coefficient_test"]["converged"]
    a4 = n400.component_model(frame, start=n400.fit_model(frame, [], []))
    assert a4["category"] == n400.NOT_DETERMINED
    a5 = n400.direct_model(frame)
    assert not a5["tests"]["syntactic"]["converged"] and not a5["tests"]["semantic"]["converged"]
    control = n400.positive_control(under_b.trials.assign(N400=under_b.trials["N400"]), under_b.control)
    assert not any(row["converged"] for row in control.values())
    flagged = n400.not_converged({"A": {"A4": a4, "A5": a5}, "B": b})
    assert flagged == ["A/A4", "A/A5", "A/A5/tests/syntactic", "A/A5/tests/semantic", "B",
                       "B/shared_coefficient_test"]


def test_bootstrap_replicates_whose_fits_do_not_converge_are_left_out(under_a, monkeypatch):
    every = n400.bootstrap_replicates(under_a.trials, under_a.targets, [0, 1, 2, 3], 7)
    assert all(row["converged"] for row in every)
    original = n400.single_models
    calls = {"n": 0}

    def second_fails(frame, drop=(), response="N400"):
        found, base = original(frame, drop=drop, response=response)
        calls["n"] += 1
        if calls["n"] == 2:
            found["A2"]["converged"] = False
        return found, base

    monkeypatch.setattr(n400, "single_models", second_fails)
    found = n400.bootstrap_drops(under_a.trials, under_a.targets, n_boot=4, seed=7)
    assert found["n_used"] == 3 and found["n_left_out"] == 1
    kept = [row["drop_A1_A3"] for row in every if row["rep"] != 1]
    assert found["drop_A1_A3"]["low"] == pytest.approx(np.percentile(kept, 2.5))
    assert found["drop_A1_A3"]["high"] == pytest.approx(np.percentile(kept, 97.5))
    assert n400.not_converged({"bootstrap": found}) == ["bootstrap (1 of 4 replicates left out)"]


# --- decomposition B ------------------------------------------------------------

def test_context_model_recovers_a_scenario_without_an_order_effect(blind, under_b):
    frame = n400.assemble(under_b.trials, under_b.targets, under_b.parts, under_b.labels)
    found = n400.context_model(frame)
    b = REFERENCE["b_star"]
    truth = {"S_ctrl": -b, "I_bag": b, "I_order": 0.0, "I_format": b, "closed": 0.0}
    for name, value in truth.items():
        assert abs(found["slopes"][name]["estimate"] - value) < 5 * found["slopes"][name]["se"], name
    assert found["Delta"]["estimate"] == pytest.approx(
        found["slopes"]["I_order"]["estimate"] - found["slopes"]["I_bag"]["estimate"])
    assert found["shared_coefficient_test"]["chi2"] > 10        # the two slopes differ by b
    assert found["category"] in ("B-B", "B-C", "other")
    assert found["rho"] is not None and abs(found["rho"]["estimate"]) < 5 * found["rho"]["se"]
    assert "corrected_for_attenuation" not in found

    low = n400.context_model(frame, reliabilities={"I_bag": 0.9795, "I_order": 0.9911})
    assert low["reliability"] == {"I_bag": 0.9795, "I_order": 0.9911, "target": 0.98, "below_target": ["I_bag"]}
    corrected = low["corrected_for_attenuation"]
    assert corrected["I_bag"] == pytest.approx(found["slopes"]["I_bag"]["estimate"] / 0.9795)
    assert corrected["I_order"] == pytest.approx(found["slopes"]["I_order"]["estimate"] / 0.9911)
    assert corrected["Delta"] == pytest.approx(corrected["I_order"] - corrected["I_bag"])
    report = n400.to_markdown({"A": n400.decomposition_a(under_b.trials, under_b.targets, n_boot=0, direct=False),
                               "B": low, "positive_control": {}, "n_trials": 1, "n_targets": 1, "n_participants": 1,
                               "source": under_b.source}, "title")
    assert "reliability of I_bag 0.9795 and of I_order 0.9911; the target is 0.98" in report   # never rounded up
    assert "I_bag is below the target" in report
    high = n400.context_model(frame, reliabilities={"I_bag": 0.98, "I_order": 0.99})
    assert "corrected_for_attenuation" not in high and high["reliability"]["below_target"] == []

    null = with_response(blind, "null", seed=4)
    frame = n400.assemble(null.trials, null.targets, null.parts, null.labels)
    found = n400.context_model(frame, closed=False)
    assert "closed" not in found["slopes"]
    assert (found["rho"] is None) == (not n400.excludes_zero(found["slopes"]["I_bag"]))


# --- everything together --------------------------------------------------------

def test_positive_control_and_the_whole_analysis_with_its_report(under_b):
    found = n400.analyse(under_b, n_boot=2, seed=5)
    assert found["n_targets"] == 144 and found["n_participants"] == 10
    assert list(found["positive_control"]) == list(n400.CONTROL_VARIANTS)
    for row in found["positive_control"].values():
        assert row["estimate_per_sd"] == pytest.approx(row["estimate"] * row["sd_bits"])
        assert row["chi2"] > -1e-6
    assert found["A"]["bootstrap"]["n_boot"] == 2 and "A5" in found["A"]
    assert found["B"]["category"] in da.CATEGORIES["B"]
    found = json.loads(json.dumps(found))                      # everything can be written as JSON
    found["networks"] = {"n": 2, "epoch": 9, "fits": [{"network": "SRN 1", "b": -0.2338, "z": -5.61, "chi2": 32.9},
                                                      {"network": "GRU 2", "b": -0.2787, "z": -6.93, "chi2": 51.0}]}
    report = n400.to_markdown(found, "N400 models: toy")
    for expected in ("## Decomposition A", "## Decomposition B", "## Positive control", "| A3 |", "Delta = I_order",
                     "| the four syntactic predictors |", "the 2 fully trained networks", "| GRU 2 | -0.2787 | -6.93 | 51.00 |",
                     "300 bag and 500 control draws", n400.reading_of_a4(found["A"]["A4"])):
        assert expected in report
    assert "## Robustness" not in report and "## Held-out prediction" not in report
    assert n400.not_converged(found) == [] and "Every fit converged." in report
    assert "| closed (closed minus open, microvolts) |" in report and n400.B_READINGS[found["B"]["category"]] in report
    assert "The planned tests of A5 are these likelihood-ratio tests" in report
    assert "Category (maximum likelihood): **" in report                 # the Bayesian fit has not run yet
    assert "are expected to be positive even when every part counts" not in report
    broken = json.loads(json.dumps(found))
    broken["A"]["A5"]["converged"] = False
    broken["held_out"] = {"blocks": {"n_fits": 50, "n_not_converged": 2}}
    assert n400.not_converged(broken) == ["A/A5", "held_out/blocks (2 of 50 fits)"]
    del broken["held_out"]
    assert "did not converge and have to be read with care: A/A5." in n400.to_markdown(broken, "title")
    found["robustness"] = {"R3": json.loads(json.dumps(n400.variant_models(
        under_b.trials, None, under_b.parts, under_b.labels, base_targets=under_b.targets)))}
    found["held_out"] = n400.held_out_comparisons(under_b.trials, under_b.targets, under_b.parts, n_folds=2,
                                                  n_flips=200)
    report = n400.to_markdown(found, "N400 models: toy")
    assert "| main |" in report and "| R3 |" in report and "| I_order |" in report
    assert "2 folds over" in report and "Held out: whole sentences" in report
    without = n400.decomposition_a(under_b.trials, under_b.targets, n_boot=0, direct=False)
    assert "bootstrap" not in without and "A5" not in without


# --- robustness variants --------------------------------------------------------

def test_robustness_variants_fit_what_they_say(under_b):
    rng = np.random.default_rng(12)
    targets = under_b.targets.assign(S_full=under_b.targets["S_full"] + rng.normal(0, 0.2, len(under_b.targets)))
    parts = under_b.parts.assign(I_bag=under_b.parts["I_bag"] + 0.1)
    kept = under_b.parts[under_b.parts["item"] % 100 > 2].reset_index(drop=True)      # as if k = 1 were dropped
    found = n400.robustness(under_b, targets, parts, kept)
    assert list(found) == ["R1", "R2", "R3", "R4", "R5_dependency", "R5_constituency"]
    assert found["R1"]["n_trials"] == len(under_b.trials) and {"A", "B"} <= set(found["R1"])
    open_items = under_b.labels.index[under_b.labels == "open"]
    assert found["R2"]["n_trials"] == int(under_b.trials["item"].isin(open_items).sum())
    assert found["R2"]["n_targets"] == len(open_items) and "closed" not in found["R2"]["B"]["slopes"]
    assert "A" not in found["R3"] and found["R3"]["n_targets"] == len(kept)
    assert "closed" in found["R3"]["B"]["slopes"]
    for model in (found["R4"]["A"]["A4"], found["R4"]["B"], found["R4"]["A"]["A1"]):
        assert "(0+log_freq|subj_nr)" not in model["sd"] and "(0+nr_char|subj_nr)" in model["sd"]
    assert "(0+log_freq|subj_nr)" in found["R1"]["B"]["sd"]
    for name in ("R5_dependency", "R5_constituency"):
        assert "B" not in found[name] and found[name]["A"]["A4"]["category"] in da.CATEGORIES["A"]
    assert found["R5_dependency"]["A"]["A2"]["chi2"] != found["R5_constituency"]["A"]["A2"]["chi2"]
    main = n400.variant_models(under_b.trials, under_b.targets, under_b.parts, under_b.labels)
    assert main["B"]["Delta"]["estimate"] != found["R1"]["B"]["Delta"]["estimate"]


def test_reduced_blocks_change_only_the_syntactic_component(blind):
    full = n400.assemble(blind.trials, blind.targets)
    reduced = n400.assemble(blind.trials, blind.targets, blocks=n400.blocks_with(n400.DEPENDENCY))
    assert n400.blocks_with(n400.DEPENDENCY)["syntactic"] == ("n_dependents", "head_distance")
    assert not np.allclose(full["S_syntax"], reduced["S_syntax"])
    np.testing.assert_allclose(full["S_full"], reduced["S_full"])
    expected = features.components(features.block_regression(blind.targets, "S_full",
                                                               n400.blocks_with(n400.DEPENDENCY)))
    shift = reduced["S_syntax"] - expected.set_index("item")["S_syntax"].reindex(reduced["item"]).to_numpy()
    assert shift.std() < 1e-12


@pytest.fixture(scope="module")
def toy_scores():
    rows = []
    for sent_nr, sentence in enumerate(toylm.toy_corpus(), start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    tokens = pd.DataFrame(rows)
    last = tokens.groupby("sent_nr")["word_pos"].transform("max")
    analysable = tokens.loc[(tokens["word_pos"] > 1) & (tokens["word_pos"] < last), "item"]
    types = data.type_table(tokens, analysable)
    corpus = score.corpus_from_tokens(tokens, analysable, keep_case_ids=set(), type_id_of=data.type_id_map(types))
    bag, ctrl = design.make_bag_draws(corpus.targets, m=30), design.make_ctrl_draws(corpus.targets, tokens, m=18)
    return bag, ctrl


@pytest.mark.parametrize("kind", ["bigram", "bag"])
def test_bag_mixture_without_the_original_order(toy_scores, kind):
    bag, ctrl = toy_scores
    tokens_corpus = None  # the corpus is rebuilt below so that each language model scores it afresh
    rows = []
    for sent_nr, sentence in enumerate(toylm.toy_corpus(), start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    tokens = pd.DataFrame(rows)
    last = tokens.groupby("sent_nr")["word_pos"].transform("max")
    analysable = tokens.loc[(tokens["word_pos"] > 1) & (tokens["word_pos"] < last), "item"]
    types = data.type_table(tokens, analysable)
    corpus = score.corpus_from_tokens(tokens, analysable, keep_case_ids=set(), type_id_of=data.type_id_map(types))
    assert tokens_corpus is None
    draws = score.score_corpus(toylm.ToyLM(kind, seed=5), corpus, bag, ctrl, batch_size=8, items_per_shard=7)
    whole = decompose.summarise(draws, bag, ctrl).set_index("item")
    found = n400.drop_original_order(draws, bag, ctrl).set_index("item")
    assert list(found.columns) == n400.PARTS_B
    one_word = whole.index[whole["k"] == 1]
    assert len(one_word) > 0 and not set(one_word) & set(found.index)
    assert set(found.index) == set(bag.loc[bag["is_identity"] == 0, "item"])
    np.testing.assert_allclose(found["S_ctrl"], whole.loc[found.index, "S_ctrl"])
    np.testing.assert_allclose(found["I_format"], whole.loc[found.index, "I_format"])
    np.testing.assert_allclose(found["I_bag"] + found["I_order"],
                               whole.loc[found.index, "I_bag"] + whole.loc[found.index, "I_order"], atol=1e-9)
    if kind == "bag":       # a model that ignores order: nothing changes
        np.testing.assert_allclose(found["I_order"], 0.0, atol=1e-9)
        np.testing.assert_allclose(found["I_bag"], whole.loc[found.index, "I_bag"], atol=1e-9)
        return
    item = found.index[np.argmax(np.abs(found["I_order"] - whole.loc[found.index, "I_order"]))]
    others = draws[(draws["item"] == item) & (draws["cond"] == "bag") & (draws["is_identity"] == 0)]
    probability = np.exp(decompose.logprob(others).to_numpy())
    mixture = -np.log2((others["mult"] * probability).sum() / others["mult"].sum())
    assert found.loc[item, "I_order"] == pytest.approx(mixture - whole.loc[item, "S_norm"], abs=1e-9)
    assert found.loc[item, "I_order"] != pytest.approx(whole.loc[item, "I_order"], abs=1e-6)


# --- held-out comparison --------------------------------------------------------

def test_natural_spline_is_linear_beyond_the_outer_knots():
    knots = n400.spline_knots(np.arange(101.0))
    assert knots.tolist() == [0.0, 25.0, 50.0, 75.0, 100.0]
    x = np.linspace(-50.0, 150.0, 2001)
    basis = n400.natural_spline(x, knots)
    assert basis.shape == (2001, 4) and np.array_equal(basis[:, 0], x)
    second = np.diff(basis, n=2, axis=0) / (x[1] - x[0]) ** 2
    middle = x[1:-1]
    assert np.abs(second[middle < -1]).max() < 1e-6 and np.abs(second[middle > 101]).max() < 1e-6
    assert np.abs(second[(middle > 30) & (middle < 45), 1:]).max() > 1e-3     # curved between the knots
    assert np.abs(np.diff(second, axis=0)).max() < 0.05                    # the second derivative has no jump
    assert np.linalg.matrix_rank(np.column_stack([np.ones_like(x), basis])) == 5
    with pytest.raises(ValueError, match="increasing"):
        n400.natural_spline(x, [0.0, 1.0, 1.0])


def test_folds_keep_a_participants_sentence_together(blind):
    fold = n400.fold_of_trials(blind.trials, n_folds=5, seed=3)
    blocks = blind.trials.assign(fold=fold).groupby(["subj_nr", "sent_nr"])["fold"]
    assert (blocks.nunique() == 1).all()
    sizes = blocks.first().value_counts()
    assert len(sizes) == 5 and sizes.max() - sizes.min() <= 1
    assert np.array_equal(fold, n400.fold_of_trials(blind.trials, n_folds=5, seed=3))
    assert not np.array_equal(fold, n400.fold_of_trials(blind.trials, n_folds=5, seed=4))


def test_predictions_use_the_predicted_random_effects(under_b):
    frame = n400.assemble(under_b.trials, under_b.targets, under_b.parts)
    fixed, random = n400.terms(["S_full"], ["S_full"])
    design_all = lmm.build_design(frame, "N400", fixed, random)
    fit = lmm.LinearMixedModel.from_design(design_all).fit()
    residual = design_all.y - n400.predict(fit, design_all, design_all)
    # the estimating equations of the predicted effects: Z'(residual) = b / theta^2, term by term
    theta = dict(zip(fit.term_names, fit.theta, strict=True))
    for term in design_all.terms:
        if theta[term.name] < 1e-3:
            continue
        sums = np.bincount(term.codes, weights=residual * term.values, minlength=term.nlevels)
        np.testing.assert_allclose(sums, fit.ranef[term.name] / theta[term.name] ** 2, rtol=1e-3, atol=1e-4)
    assert residual.var() < (design_all.y - design_all.X @ fit.beta).var()
    new = frame.head(40).assign(item=999_999, subj_nr=frame["subj_nr"].iloc[0])
    design_new = lmm.build_design(new, "N400", fixed, random)
    by_subject = n400.predict(fit, design_all, design_new) - design_new.X @ fit.beta
    unknown = frame.head(40).assign(item=999_999, subj_nr=77)
    design_unknown = lmm.build_design(unknown, "N400", fixed, random)
    np.testing.assert_allclose(n400.predict(fit, design_all, design_unknown), design_unknown.X @ fit.beta)
    assert np.abs(by_subject).max() > 0                       # a known participant, an unknown item


def test_log_density_and_sign_flip():
    y, mean = np.array([0.3, -1.2, 2.0]), np.array([0.0, 0.5, 1.5])
    np.testing.assert_allclose(n400.log_density(y, mean, 2.5), stats.norm.logpdf(y, mean, math.sqrt(2.5)))
    rng = np.random.default_rng(6)
    centred = rng.normal(0.0, 1.0, 400)
    assert n400.sign_flip(centred - centred.mean(), n_flips=2000, seed=1) > 0.5
    assert n400.sign_flip(centred + 0.5, n_flips=2000, seed=1) == pytest.approx(1 / 2001)
    assert n400.sign_flip(centred + 0.1, 2000, seed=[1, 2]) == n400.sign_flip(centred + 0.1, 2000, seed=[1, 2])
    assert n400.sign_flip(-(centred + 0.5), n_flips=2000, seed=1) == pytest.approx(1 / 2001)   # two-sided


def test_held_out_comparison_finds_a_part_that_counts(blind):
    data_b1 = with_response(blind, "B-1")
    found = n400.held_out(data_b1.trials, data_b1.targets, data_b1.parts, n_folds=3, n_flips=2000)
    assert found["n_folds"] == 3 and found["n_blocks"] == blind.trials.groupby(["subj_nr", "sent_nr"]).ngroups
    assert found["n_fits"] == 15 and found["n_not_converged"] == 0
    assert len(found["knots_bits"]) == 5
    for name in n400.HELD_OUT_EXTRA:
        row = found[name]
        assert row["gain_per_trial"] == pytest.approx(row["log_density_per_trial"]
                                                      - found["baseline"]["log_density_per_trial"])
        assert row["gain_total"] == pytest.approx(row["gain_per_trial"] * len(blind.trials))
        assert 0 < row["p"] <= row["p_holm"] <= 1

    # with whole sentences held out no item effect can stand in for a part that counts
    both = n400.held_out_comparisons(data_b1.trials, data_b1.targets, data_b1.parts, n_folds=3, n_flips=2000)
    assert list(both) == ["blocks", "sentences"]
    assert_same(both["blocks"], found)                   # the same folds and the same flips every time
    sentences = both["sentences"]
    assert sentences["n_blocks"] == 24
    assert sentences["I_bag"]["gain_total"] > 20 and sentences["I_bag"]["p"] < 0.01
    assert sentences["I_bag"]["share_of_blocks_better"] > 0.7
    assert sentences["I_bag"]["gain_total"] > both["blocks"]["I_bag"]["gain_total"]
    assert sentences["baseline"]["log_density_per_trial"] < both["blocks"]["baseline"]["log_density_per_trial"]
    other_folds = n400.fold_of_trials(blind.trials, n_folds=3, seed=n400.FOLD_SEED + 1)
    assert not np.array_equal(other_folds, n400.fold_of_trials(blind.trials, n_folds=3))


def script():
    path = repo_root() / "scripts" / "fit_n400.py"
    spec = importlib.util.spec_from_file_location("fit_n400", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_keeps_simulations_out_of_results_and_lists_the_networks(capsys):
    module = script()
    results = repo_root() / "results"
    assert module.inside(results, results) and module.inside(results / "sub" / "folder", results)
    assert not module.inside(repo_root() / "docs", results)
    assert module.main(["gpt2", "--simulate", "B-1"]) == 1
    assert "--out" in capsys.readouterr().err
    for folder in (results, results / "simulated"):
        assert module.main(["gpt2", "--simulate", "B-1", "--out", str(folder)]) == 1
    assert not (results / "simulated").exists()
    for arguments in (["gpt2"], ["gpt2", "--recorded", "--simulate", "B-1"]):   # the response has to be named, once
        with pytest.raises(SystemExit):
            module.main(arguments)
    capsys.readouterr()
    networks = module.network_fits(results)
    assert networks["n"] == 18 and networks["epoch"] == 9 and len({fit["network"] for fit in networks["fits"]}) == 18
    assert all(-0.3 < fit["b"] < -0.19 and fit["z"] < -4.9 for fit in networks["fits"])


def test_the_script_rebuilds_the_report_and_finds_the_matching_bayesian_results(under_b, tmp_path, capsys):
    module = script()
    expected = module.design_expectation(repo_root() / "results")
    assert expected["scenario"] == "A-1" and expected["n_rep"] == 200
    assert expected["drop_A1_A2"] == pytest.approx(0.951, abs=1e-3) and expected["drop_A1_A3"] == pytest.approx(
        2.861, abs=1e-3)
    assert module.main(["gpt2", "--report-only", "--out", str(tmp_path)]) == 1
    assert "fit the models first" in capsys.readouterr().err
    found = json.loads(json.dumps(n400.analyse(under_b, n_boot=0)))
    found["source"]["scores_sha256"] = "abc"
    (tmp_path / "n400_gpt2.json").write_text(json.dumps(found), encoding="utf-8")
    assert module.bayes_summary(tmp_path, "n400_gpt2", found) is None
    bayes = {"source": {"scores_sha256": "abc"}, "usable": True, "category": "B-E",
             "Delta": {"mean": 0.0, "low": -0.01, "high": 0.01},
             "maximum_likelihood_category": found["B"]["category"], "category_reported_first": "B-E"}
    (tmp_path / "n400_gpt2_bayes.json").write_text(json.dumps(bayes), encoding="utf-8")
    assert module.bayes_summary(tmp_path, "n400_gpt2", found)["category"] == "B-E"
    assert module.bayes_summary(tmp_path, "n400_gpt2", {**found, "source": {"scores_sha256": "other"}}) is None
    assert module.main(["gpt2", "--report-only", "--out", str(tmp_path)]) == 0
    report = (tmp_path / "n400_gpt2.md").read_text(encoding="utf-8")
    assert "means are +0.95 and +2.86" in report
    assert ("gives the same category" in report) == (found["B"]["category"] == "B-E")
    assert json.loads((tmp_path / "n400_gpt2.json").read_text(encoding="utf-8")) == found   # the .json is untouched


def test_the_recorded_n400_is_loaded_only_with_the_extended_design_and_its_quality_control(monkeypatch):
    first = n400.quality_control("gpt2", {"m_bag": 50, "m_ctrl": 20})
    assert first["reliability"] == {"I_bag": pytest.approx(0.8525, abs=1e-4), "I_order": pytest.approx(0.9439, abs=1e-4)}
    assert first["means_positive"] == {"I_bag": True, "I_order": True}
    assert first["file"] == "results/qc/gpt2_m50_20.json"
    assert n400.quality_control("gpt2", {"m_bag": 1, "m_ctrl": 1}) is None
    assert n400.quality_control("gpt2", {"m_bag": 300, "m_ctrl": 500})["reliability"]["I_bag"] < 0.98

    def no_trials(*args, **kwargs):
        raise AssertionError("the trials were read")

    real = score.read_parts
    monkeypatch.setattr(n400, "read_trials", no_trials)            # every refusal comes before the trials are read
    monkeypatch.setattr(n400.score, "read_parts", lambda slug, corrected=True: real(slug, corrected, m_bag=50,
                                                                                      m_ctrl=20))
    with pytest.raises(ValueError, match="extended design"):
        n400.load("gpt2", blind=False)
    monkeypatch.setattr(n400.score, "read_parts", real)
    monkeypatch.setattr(n400, "quality_control", lambda slug, used, results=None: None)
    with pytest.raises(FileNotFoundError, match="run_qc.py"):
        n400.load("gpt2", blind=False)


def test_a_model_whose_parts_are_not_reliably_positive_is_left_out_of_decomposition_b(under_b):
    checked = {"file": "results/qc/toy.json", "reliability": {"I_bag": 0.99, "I_order": 0.99},
               "means_positive": {"I_bag": True, "I_order": False}}
    inputs = n400.Inputs(under_b.trials, under_b.targets, under_b.parts, under_b.labels, under_b.control,
                         {**under_b.source, "quality_control": checked})
    reason = n400.decomposition_b_excluded(inputs)
    assert "mean I_order" in reason and "section 5" in reason
    found = n400.analyse(inputs, n_boot=0)
    assert found["B"] == {"excluded": reason} and found["A"]["A4"]["category"] in da.CATEGORIES["A"]
    variants = n400.robustness(inputs, under_b.targets, under_b.parts, under_b.parts, decomposition_b=False)
    assert list(variants) == ["R1", "R2", "R4", "R5_dependency", "R5_constituency"]
    assert not any("B" in row for row in variants.values())
    found = json.loads(json.dumps({**found, "robustness": variants}))
    report = n400.to_markdown(found, "title")
    assert f"Not analysed: {reason}." in report and f"| main | {len(under_b.trials)} |" in report and "excluded | |" in report
    usable = {**checked, "means_positive": {"I_bag": True, "I_order": True}}
    with_qc = n400.Inputs(*[getattr(under_b, name) for name in ("trials", "targets", "parts", "labels", "control")],
                          {**under_b.source, "quality_control": usable})
    assert n400.decomposition_b_excluded(with_qc) is None
    assert n400.analyse(with_qc, n_boot=0)["B"]["reliability"]["I_bag"] == 0.99       # read from the quality control


def test_the_report_cites_the_design_analysis_and_the_bayesian_category(under_b):
    found = json.loads(json.dumps(n400.analyse(under_b, n_boot=2, seed=5)))
    found["B"]["category"] = "B-D"
    found["robustness"] = {"R1": {"n_trials": 1, "B": {"category": "B-A", "Delta": found["B"]["Delta"]}},
                           "R5_dependency": {"n_trials": 1}}
    expected = {"scenario": "A-1", "n_rep": 200, "drop_A1_A2": 0.95, "drop_A1_A3": 2.86}
    delta = {"mean": 0.04, "low": -0.001, "high": 0.09}
    pending = n400.to_markdown({**found, "design_expectation": expected}, "title")
    assert "means are +0.95 and +2.86" in pending and "Category (maximum likelihood): **B-D**." in pending
    assert "with another category than the main maximum-likelihood fit (B-D): R1 (B-A)." in pending
    same = n400.to_markdown({**found, "bayes": {"usable": True, "category": "B-D", "category_reported_first": "B-D",
                                                "Delta": delta}}, "title")
    assert "Category: **B-D**." in same and "give the same category" in same and "Delta +0.0400" in same
    differ = n400.to_markdown({**found, "bayes": {"usable": True, "category": "B-A",
                                                  "category_reported_first": "B-A", "Delta": delta}}, "title")
    section = differ[differ.index("## Decomposition B"):]
    assert section.index("Category: **B-A**.") < section.index("Maximum likelihood gives **B-D**")   # B-A first
    assert "amendment (7) puts the more conservative category first" in section
    assert n400.B_READINGS["B-A"] in section and n400.B_READINGS["B-D"] in section
    unusable = n400.to_markdown({**found, "bayes": {"usable": False, "category": "B-A",
                                                    "category_reported_first": "B-D", "Delta": delta}}, "title")
    assert "Category: **B-D**." in unusable
    assert "did not meet the convergence criteria of amendment (10) and is not used" in unusable


def test_the_readings_that_the_plan_fixes():
    def row(low, high):
        return {"estimate": (low + high) / 2, "se": 1.0, "z": 0.0, "low": low, "high": high}

    up, down, none = row(0.1, 0.5), row(-0.5, -0.1), row(-0.2, 0.2)
    a4 = {"category": "A-i", "slopes": {"S_syntax": down, "S_semantic": none, "S_resid": down},
          "contrasts": {"syntax_minus_resid": none, "semantic_minus_resid": none}}
    assert n400.reading_of_a4(a4).startswith("No detectable difference between the parts")
    assert "not evidence that the parts count alike" in n400.reading_of_a4(a4)
    a4 |= {"category": "A-ii", "contrasts": {"syntax_minus_resid": down, "semantic_minus_resid": none}}
    assert n400.reading_of_a4(a4) == "Structure-weighted: the syntactic part reliably counts more per bit than the residual."
    a4 |= {"category": "A-iii", "slopes": {"S_syntax": down, "S_semantic": down, "S_resid": none}}
    assert n400.reading_of_a4(a4) == ("Structure-only: the interval of the residual's slope contains zero, and the "
                                      "slope of the syntactic part and of the semantic part is reliably negative.")
    a4 |= {"category": "A-iv", "contrasts": {"syntax_minus_resid": none, "semantic_minus_resid": up}}
    assert n400.reading_of_a4(a4) == ("Inconclusive: no other row of the table applies. Direction: the semantic "
                                      "part reliably counts less per bit than the residual.")
    assert n400.reading_of_a4({**a4, "category": n400.NOT_DETERMINED}).startswith("No category")
    assert n400.reading_of_drop(up, "syntactic") == "Removing the syntactic part weakens the surprisal effect."
    assert n400.reading_of_drop(none, "structural").startswith("No detectable change")
    assert "does not foresee" in n400.reading_of_drop(down, "structural")
    assert n400.reading_of_drop(None, "syntactic").startswith("Too few")
    assert set(n400.B_READINGS) == {*da.CATEGORIES["B"], n400.NOT_DETERMINED}
    assert n400.B_READINGS["B-D"].startswith("Order-weighted") and n400.B_READINGS["B-A"].startswith("One number")
    assert n400.p_text(5.1e-5) == "< 0.0001" and n400.p_text(0.0526) == "0.0526"


@pytest.mark.slow
def test_blind_inputs_of_the_real_design_match_the_committed_components(raw):
    inputs = n400.load("gpt2", raw=raw)                      # blind unless asked otherwise
    assert inputs.trials["N400"].isna().all() and len(inputs.trials) == 32_033
    assert inputs.source["quality_control"]["file"] == "results/qc/gpt2_m300_500.json"
    assert n400.decomposition_b_excluded(inputs) is None
    assert len(inputs.targets) == 1_487 and list(inputs.control.columns) == ["item", *n400.CONTROL_VARIANTS]
    frame = n400.assemble(inputs.trials, inputs.targets, inputs.parts, inputs.labels)
    stored, _ = da.load_frame("A", raw=raw)
    for name in [*n400.COMPONENTS_A, *n400.SINGLE.values()]:
        np.testing.assert_allclose(frame[name].to_numpy(), stored[name].to_numpy(), atol=2e-6)
    direct = da.load_direct_frame(raw=raw)
    for name in n400.DIRECT:
        np.testing.assert_allclose(frame[name].to_numpy(), direct[name].to_numpy(), atol=1e-9)
    stored_b, _ = da.load_frame("B", raw=raw)
    for name in [*n400.PARTS_B, "closed"]:
        np.testing.assert_allclose(frame[name].to_numpy(), stored_b[name].to_numpy(), atol=1e-9)


@pytest.mark.slow
def test_the_script_on_the_real_design_with_a_simulated_response(raw, tmp_path, capsys):
    module = script()
    assert module.main(["gpt2", "--simulate", "B-3", "--seed", "2", "--n-boot", "2", "--out", str(tmp_path)]) == 0
    assert "decomposition B" in capsys.readouterr().out
    found = json.loads((tmp_path / "n400_gpt2_simulated_B-3.json").read_text(encoding="utf-8"))
    assert found["simulated"] == {"scenario": "B-3", "seed": 2}
    assert found["n_trials"] == 32_033 and found["B"]["category"] in da.CATEGORIES["B"]
    b_star = da.reference_effects(raw)["b_star"]
    assert abs(found["B"]["Delta"]["estimate"] + b_star) < 4 * found["B"]["Delta"]["se"]
    report = (tmp_path / "n400_gpt2_simulated_B-3.md").read_text(encoding="utf-8")
    assert report.startswith("# N400 models on a response simulated from scenario B-3 (not a result)")
    assert not (repo_root() / "results" / "n400_gpt2_simulated_B-3.json").exists()


def test_repeated_results_are_compared_up_to_rounding():
    # the two runs of the held-out comparison on one laptop differed like this
    first = {"I_bag": {"gain_per_trial": 0.0019295150864050972, "gain_total": 2.523805733017867, "n": 240}}
    second = {"I_bag": {"gain_per_trial": 0.001929515086405104, "gain_total": 2.523805733017876, "n": 240}}
    assert_same(first, second)
    with pytest.raises(AssertionError):
        assert_same(first, {"I_bag": {**second["I_bag"], "gain_total": 2.5239}})
    with pytest.raises(AssertionError):
        assert_same(first, {"I_bag": {**second["I_bag"], "n": 241}})
    with pytest.raises(AssertionError):
        assert_same([1.0, 2.0], [1.0])
