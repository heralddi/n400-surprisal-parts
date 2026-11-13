"""The Bayesian model of decomposition B: priors, convergence measures, and sampling on an invented experiment.

The sampling tests need PyMC and run only in the environment with the stats
extra (pytest -m stats). Nothing here reads the recorded N400.
"""

from __future__ import annotations

import numpy as np
import pytest

from n400parts import bayes, lmm, n400
from n400parts import design_analysis as da
from test_n400 import REFERENCE, invented, with_response


@pytest.fixture(scope="module")
def frame():
    data = with_response(invented(n_sent=16, per_sent=5, n_subj=8, seed=11), "B-3", seed=2)
    return n400.assemble(data.trials, data.targets, data.parts, data.labels)


def test_priors_follow_the_kind_of_parameter(frame):
    design = bayes.context_design(frame)
    assert design.xnames[:6] == ["(Intercept)", "S_ctrl", "I_bag", "I_order", "I_format", "closed"]
    assert bayes.fixed_prior_sd(design.xnames).tolist() == [5.0, 0.5, 0.5, 0.5, 0.5, 2.0] + [2.0] * 8
    scales = dict(zip(design.term_names, bayes.random_prior_sd(design.terms), strict=True))
    assert scales["(1|subj_nr)"] == 2.0 and scales["(1|item)"] == 2.0
    assert scales["(0+I_order|subj_nr)"] == 0.5 and scales["(0+S_ctrl|subj_nr)"] == 0.5
    assert scales["(0+baseline|subj_nr)"] == 1.0 and scales["(0+word_pos|subj_nr)"] == 1.0
    without = bayes.context_design(frame, closed=False)
    assert "closed" not in without.xnames
    assert (bayes.DRAWS, bayes.TUNE, bayes.CHAINS, bayes.SEED) == (1000, 1000, 4, 20261110)


def test_rhat_and_effective_sample_size():
    rng = np.random.default_rng(1)
    independent = rng.normal(size=(4, 1000))
    assert bayes.rhat(independent) == pytest.approx(1.0, abs=0.01)
    assert bayes.ess(independent) == pytest.approx(4000, rel=0.15)
    apart = independent + np.array([[0.0], [0.0], [3.0], [3.0]])
    assert bayes.rhat(apart) > 1.5 and bayes.ess(apart) < 50
    drifting = independent + np.linspace(0.0, 3.0, 1000)       # every chain moves: only the split shows it
    assert bayes.rhat(drifting) > 1.2
    rho = 0.9
    chains = np.empty((4, 4000))
    chains[:, 0] = rng.normal(size=4)
    noise = rng.normal(scale=np.sqrt(1 - rho**2), size=(4, 4000))
    for t in range(1, 4000):
        chains[:, t] = rho * chains[:, t - 1] + noise[:, t]
    assert bayes.ess(chains) == pytest.approx(16000 * (1 - rho) / (1 + rho), rel=0.25)
    assert bayes.split_chains(np.arange(10.0).reshape(1, 10)).tolist() == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


def test_describe_interval_sign_and_the_more_conservative_category():
    rng = np.random.default_rng(2)
    row = bayes.describe(rng.normal(1.0, 0.2, size=(4, 2000)))
    assert row["mean"] == pytest.approx(1.0, abs=0.01) and row["sd"] == pytest.approx(0.2, abs=0.01)
    assert row["low"] == pytest.approx(1.0 - 1.96 * 0.2, abs=0.02) and row["high"] > row["low"]
    assert bayes.interval_sign(row) == 1
    assert bayes.interval_sign({"low": -0.3, "high": -0.1}) == -1 and bayes.interval_sign({"low": -1, "high": 1}) == 0
    assert bayes.more_conservative("B-B", "B-E") == "B-E" and bayes.more_conservative("B-D", "B-A") == "B-A"
    assert bayes.more_conservative("B-C", "B-C") == "B-C"
    assert bayes.more_conservative(n400.NOT_DETERMINED, "B-B") == "B-B"          # a fit that did not converge
    assert bayes.more_conservative("B-A", n400.NOT_DETERMINED) == "B-A"
    assert bayes.more_conservative(n400.NOT_DETERMINED, n400.NOT_DETERMINED) == n400.NOT_DETERMINED
    assert set(bayes.CONSERVATIVE_ORDER) == set(da.CATEGORIES["B"])
    assert da.category_b_from_signs(1, 0) == "B-A" and da.category_b_from_signs(0, -1) == "B-B"
    assert da.category_b_from_signs(-1, 1) == "B-D" and da.category_b_from_signs(-1, 0) == "other"


def test_summary_of_given_draws(frame):
    design = bayes.context_design(frame)
    rng = np.random.default_rng(3)
    beta = rng.normal(0.0, 0.01, size=(2, 500, len(design.xnames)))
    beta[:, :, design.xnames.index("I_bag")] += 0.4
    beta[:, :, design.xnames.index("I_order")] += 0.1
    draws = {"beta": beta, "sigma": rng.normal(1.2, 0.01, size=(2, 500)),
             "tau": np.abs(rng.normal(0.3, 0.01, size=(2, 500, len(design.terms)))), "divergences": 3}
    found = bayes.summarise(draws, design)
    assert list(found["slopes"]) == ["S_ctrl", "I_bag", "I_order", "I_format", "closed"]
    assert found["Delta"]["mean"] == pytest.approx(-0.3, abs=0.01) and found["category"] == "B-C"
    assert found["divergences"] == 3 and found["chains"] == 2 and found["draws_per_chain"] == 500
    assert set(found["sd"]) == set(design.term_names) and found["max_rhat"] < 1.05
    check = found["diagnostics"]
    assert check["n_parameters"] == len(design.xnames) + 1 + len(design.terms)     # fixed effects, sigma, SDs
    assert not check["converged"]                            # three divergent transitions
    assert check["criteria"] == {"divergences": 0, "max_rhat": 1.01, "min_ess": 400}
    report = bayes.to_markdown(found, "title", {"category": "B-B", "Delta": {"estimate": -0.3, "low": -0.4,
                                                                             "high": -0.2}})
    assert "Category: **B-C**" in report and "the more conservative category is B-B" in report
    same = bayes.to_markdown(found, "title", {"category": "B-C", "Delta": {"estimate": -0.3, "low": -0.4,
                                                                           "high": -0.2}})
    assert "give the same category" in same and "Maximum likelihood" not in bayes.to_markdown(found, "title")


def fake_draws(design, rng, divergences=0, stuck=None, chains=4, draws=1000):
    """Independent draws for every parameter; the random-effect SD named in stuck sits at another value in each chain."""
    out = {"beta": rng.normal(0.0, 0.01, size=(chains, draws, len(design.xnames))),
           "sigma": rng.normal(1.2, 0.01, size=(chains, draws)),
           "tau": np.abs(rng.normal(0.3, 0.01, size=(chains, draws, len(design.terms)))), "divergences": divergences}
    if stuck is not None:
        out["tau"][:, :, design.term_names.index(stuck)] += np.arange(chains)[:, None] * 0.05
    return out


def test_diagnostics_cover_every_scalar_parameter(frame):
    design = bayes.context_design(frame)
    rng = np.random.default_rng(4)
    good = bayes.diagnostics(fake_draws(design, rng), design)
    assert good["converged"] and good["max_rhat"] < 1.01 and good["min_ess"] > 3000
    stuck = bayes.diagnostics(fake_draws(design, rng, stuck="(1|item)"), design)
    assert not stuck["converged"] and stuck["max_rhat_of"] == "SD (1|item)" and stuck["max_rhat"] > 1.5
    short = bayes.diagnostics(fake_draws(design, rng, draws=60), design)       # 240 draws in all: too few
    assert not short["converged"] and short["min_ess"] < 400 and short["max_rhat"] < 1.1


def test_a_fit_that_fails_the_criteria_is_run_once_more(frame, monkeypatch):
    design = bayes.context_design(frame)
    calls = []

    def answers(*outcomes):
        def fake_sample(design_, draws, tune, chains, seed, cores, target_accept):
            calls.append({"draws": draws, "tune": tune, "target_accept": target_accept})
            return fake_draws(design_, np.random.default_rng(len(calls)), **outcomes[len(calls) - 1])
        return fake_sample

    monkeypatch.setattr(bayes, "sample", answers({}))
    found = bayes.fit_context_model(frame)
    assert found["usable"] and len(found["attempts"]) == 1 and calls == [
        {"draws": 1000, "tune": 1000, "target_accept": 0.9}]

    calls.clear()
    monkeypatch.setattr(bayes, "sample", answers({"divergences": 2}, {}))
    found = bayes.fit_context_model(frame)
    assert found["usable"] and len(found["attempts"]) == 2
    assert calls[1] == {"draws": 2000, "tune": 2000, "target_accept": 0.95}
    assert found["sampler"]["draws"] == 2000 and found["attempts"][0]["diagnostics"]["divergences"] == 2

    calls.clear()
    monkeypatch.setattr(bayes, "sample", answers({"divergences": 2}, {"stuck": "(0+I_bag|subj_nr)"}, {}))
    found = bayes.fit_context_model(frame)
    assert not found["usable"] and len(found["attempts"]) == 2 and len(calls) == 2     # never a third run
    report = bayes.to_markdown(found, "title", {"category": "B-B", "Delta": {"estimate": -0.3, "low": -0.4,
                                                                             "high": -0.2}})
    assert "does not meet the convergence criteria" in report and "after 2 runs" in report
    assert "the maximum-likelihood category stands" in report and "more conservative" not in report

    calls.clear()
    monkeypatch.setattr(bayes, "sample", answers({"divergences": 1}))
    assert not bayes.fit_context_model(frame, retry=None)["usable"] and len(calls) == 1


def test_effective_sample_size_of_constant_draws():
    assert bayes.ess(np.full((4, 100), 0.25)) == 400.0


@pytest.mark.stats
def test_rhat_and_effective_sample_size_agree_with_arviz():
    az = pytest.importorskip("arviz")
    rng = np.random.default_rng(9)
    cases = [rng.normal(size=(4, 1000)), rng.normal(size=(4, 1001)), rng.standard_t(2, size=(2, 300))]
    for rho in (0.9, 0.5, -0.5):
        x = np.empty((4, 1500))
        x[:, 0] = rng.normal(size=4)
        noise = rng.normal(scale=np.sqrt(1 - rho**2), size=(4, 1500))
        for t in range(1, 1500):
            x[:, t] = rho * x[:, t - 1] + noise[:, t]
        cases += [x, x + np.array([[0.0], [0.0], [0.3], [0.3]]), x + np.linspace(0.0, 1.0, 1500)]
    for x in cases:
        assert bayes.ess(x) == pytest.approx(float(az.ess(x, method="mean")), rel=1e-9)
        assert bayes.rhat(x) == pytest.approx(float(az.rhat(x, method="split")), rel=1e-9)


@pytest.mark.stats
def test_sampling_agrees_with_maximum_likelihood_on_an_invented_experiment(frame):
    pytest.importorskip("pymc")
    found = bayes.fit_context_model(frame, draws=300, tune=300, chains=2, seed=5, retry=None)
    design = bayes.context_design(frame)
    fit = lmm.LinearMixedModel.from_design(design).fit()
    for name in ("S_ctrl", "I_bag", "I_order", "I_format"):
        row = found["slopes"][name]
        assert abs(row["mean"] - fit.coef(name)) < 0.5 * fit.stderr(name), name
        # with eight participants the posterior is wider than the Wald interval: it carries the uncertainty
        # about the by-participant slope variance, which maximum likelihood puts at its estimate
        assert 0.8 * fit.stderr(name) < row["sd"] < 2.0 * fit.stderr(name), name
    assert found["Delta"]["mean"] == pytest.approx(fit.coef("I_order") - fit.coef("I_bag"), abs=0.03)
    assert found["Delta"]["mean"] == pytest.approx(-REFERENCE["b_star"], abs=4 * found["Delta"]["sd"])
    assert found["max_rhat"] < 1.05 and found["category"] in da.CATEGORIES["B"]
    assert found["sampler"] == {"tune": 300, "draws": 300, "chains": 2, "seed": 5, "target_accept": 0.9}
    assert found["priors"] == bayes.PRIOR_SD and len(found["attempts"]) == 1
    assert found["diagnostics"]["n_parameters"] == len(design.xnames) + 1 + len(design.terms)
