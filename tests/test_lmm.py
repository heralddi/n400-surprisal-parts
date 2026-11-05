"""The mixed-model engine: known answers on simulated data, both evaluation paths,
and (marked slow) the reference fits against Aurnhammer & Frank's published values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from n400parts import data, lmm

TRUE_BETA = {"(Intercept)": 2.0, "x": 0.5, "w": -0.3}
TRUE_SD = {"(1|subj)": 0.8, "(0+x|subj)": 0.4, "(1|item)": 0.6}
TRUE_SIGMA = 1.0
RANDOM = [("1", "subj"), ("x", "subj"), ("1", "item")]


def simulate(seed: int, n_subj: int = 20, n_item: int = 50, slope_sd: float = TRUE_SD["(0+x|subj)"]) -> pd.DataFrame:
    """Fully crossed subjects x items; random intercepts for both and a random slope of x by subject."""
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subj), n_item)
    item = np.tile(np.arange(n_item), n_subj)
    x = rng.normal(size=subj.size)
    w = rng.normal(size=n_item)[item]  # an item-level covariate
    u0 = rng.normal(scale=TRUE_SD["(1|subj)"], size=n_subj)
    u1 = rng.normal(scale=slope_sd, size=n_subj)
    v0 = rng.normal(scale=TRUE_SD["(1|item)"], size=n_item)
    y = (TRUE_BETA["(Intercept)"] + TRUE_BETA["x"] * x + TRUE_BETA["w"] * w
         + u0[subj] + u1[subj] * x + v0[item] + rng.normal(scale=TRUE_SIGMA, size=subj.size))
    return pd.DataFrame({"y": y, "x": x, "w": w, "subj": subj, "item": item})


def design_of(frame: pd.DataFrame) -> lmm.Design:
    return lmm.build_design(frame, "y", ["x", "w"], RANDOM)


def direct_deviance(design: lmm.Design, theta) -> dict:
    """The ML fit at a given theta, straight from the marginal covariance V = sigma2 V0 with
    V0 = I + Z Lambda Lambda' Z': generalised least squares for beta, sigma2 = r'V0^-1 r / n,
    Cov(beta) = sigma2 (X'V0^-1 X)^-1, -2 log-likelihood, and BLUPs b = Lambda Lambda' Z' V0^-1 r."""
    n = len(design.y)
    Z = np.column_stack([np.where(t.codes[:, None] == np.arange(t.nlevels), t.values[:, None], 0.0)
                         for t in design.terms])
    lam = np.concatenate([np.full(t.nlevels, th) for t, th in zip(design.terms, theta)])
    V0 = np.eye(n) + (Z * lam) @ (Z * lam).T
    V0inv = np.linalg.inv(V0)
    X, y = design.X, design.y
    XtVX = X.T @ V0inv @ X
    beta = np.linalg.solve(XtVX, X.T @ V0inv @ y)
    r = y - X @ beta
    r2 = r @ V0inv @ r
    sigma2 = r2 / n
    deviance = n * np.log(2 * np.pi * r2 / n) + np.linalg.slogdet(V0)[1] + n
    b = lam ** 2 * (Z.T @ V0inv @ r)
    blups, start = {}, 0
    for t in design.terms:
        blups[t.name] = b[start:start + t.nlevels]
        start += t.nlevels
    return {"deviance": deviance, "beta": beta, "sigma2": sigma2, "cov": sigma2 * np.linalg.inv(XtVX),
            "blups": blups}


# --- design helpers ----------------------------------------------------------

def test_expand_interaction_order():
    assert lmm.expand_interaction(("a", "b", "c")) == [
        ("a",), ("b",), ("c",), ("a", "b"), ("a", "c"), ("b", "c"), ("a", "b", "c")]


def test_af_design_layout():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({
        "N400": rng.normal(size=40), "surp": rng.normal(size=40), "baseline": rng.normal(size=40),
        "log_freq": rng.normal(size=40), "nr_char": rng.normal(size=40), "word_pos": rng.normal(size=40),
        "subj_nr": np.repeat([3, 1, 2, 4], 10), "item": np.tile(np.arange(10) + 101, 4),
    })
    full = lmm.af_design(frame, surprisal=True)
    assert full.xnames == ["(Intercept)", "surp", "baseline", "log_freq", "nr_char", "word_pos",
                           "log_freq:nr_char", "log_freq:word_pos", "nr_char:word_pos",
                           "log_freq:nr_char:word_pos"]
    assert full.term_names == ["(1|subj_nr)", "(0+surp|subj_nr)", "(0+baseline|subj_nr)",
                               "(0+log_freq|subj_nr)", "(0+nr_char|subj_nr)", "(0+word_pos|subj_nr)",
                               "(1|item)"]
    three_way = frame.log_freq * frame.nr_char * frame.word_pos
    assert np.allclose(full.X[:, -1], three_way)
    base = lmm.af_design(frame, surprisal=False)
    assert "surp" not in base.xnames and "(0+surp|subj_nr)" not in base.term_names
    assert len(base.xnames) == 9 and len(base.term_names) == 6
    no_slope = lmm.af_design(frame, surprisal=True, surprisal_slope=False)
    assert no_slope.xnames == full.xnames and np.array_equal(no_slope.X, full.X)
    assert no_slope.term_names == base.term_names
    subj = base.terms[0]
    assert list(subj.levels) == [1, 2, 3, 4]  # levels are sorted
    assert (subj.levels[subj.codes] == frame.subj_nr).all()


def test_rank_deficient_design_is_refused():
    frame = simulate(0, n_subj=5, n_item=6).assign(x2=lambda f: 2 * f.x)
    design = lmm.build_design(frame, "y", ["x", "x2"], RANDOM)
    with pytest.raises(ValueError, match="rank deficient"):
        lmm.LinearMixedModel.from_design(design)


# --- deviance, estimates and BLUPs against direct formulas ------------------

@pytest.mark.parametrize("method", ["schur", "dense"])
def test_deviance_and_blups_match_the_marginal_likelihood(method):
    design = design_of(simulate(3, n_subj=8, n_item=15))
    model = lmm.LinearMixedModel.from_design(design, method=method)
    assert model.method == method
    for theta in ([0.7, 0.3, 0.5], [0.0, 1.2, 0.2], [2.0, 0.0, 0.0]):
        direct = direct_deviance(design, theta)
        assert model.deviance(theta) == pytest.approx(direct["deviance"], rel=1e-11, abs=1e-8)
        fit = model.estimates(theta)
        assert np.allclose(fit.beta, direct["beta"], rtol=0, atol=1e-10)
        # ML, not REML: sigma2 = r2 / n. Dividing by n - p instead would make sigma2 and
        # Cov(beta) larger by n / (n - p), here 120 / 117.
        assert fit.sigma2 == pytest.approx(direct["sigma2"], rel=1e-9)
        assert np.allclose(fit.cov_beta, direct["cov"], rtol=1e-9, atol=0)
        assert np.allclose(fit.se, np.sqrt(np.diag(direct["cov"])), rtol=1e-9, atol=0)
        for name in design.term_names:
            assert np.allclose(fit.ranef[name], direct["blups"][name], rtol=0, atol=1e-10)


def test_dense_and_schur_paths_agree(monkeypatch):
    design = design_of(simulate(5))
    schur = lmm.LinearMixedModel.from_design(design, method="schur")
    dense = lmm.LinearMixedModel.from_design(design, method="dense")
    monkeypatch.setattr(lmm, "MAX_POOLED_GROUPS", 0)
    unpooled = lmm.LinearMixedModel.from_design(design, method="schur")
    assert schur._pooled and not unpooled._pooled
    rng = np.random.default_rng(11)
    thetas = [rng.uniform(0, 2, size=3) for _ in range(5)] + [np.zeros(3), np.array([0.0, 0.5, 3.0])]
    for theta in thetas:
        reference = dense.deviance(theta)
        assert abs(schur.deviance(theta) - reference) < 1e-6
        assert abs(unpooled.deviance(theta) - reference) < 1e-6
    fit_s, fit_d = schur.fit(), dense.fit()
    assert abs(fit_s.deviance - fit_d.deviance) < 1e-6
    assert np.allclose(fit_s.beta, fit_d.beta, atol=1e-6)
    assert np.allclose(fit_s.se, fit_d.se, atol=1e-6)
    assert abs(dense.deviance(fit_s.theta) - fit_s.deviance) < 1e-6
    for name in design.term_names:
        assert np.allclose(fit_s.ranef[name], fit_d.ranef[name], atol=1e-5)


# --- simulated recovery -------------------------------------------------------

def test_simulated_recovery():
    """20 subjects x 50 items, crossed: the true fixed effects lie within 3 SE of the estimates."""
    design = design_of(simulate(2026))
    fit = lmm.LinearMixedModel.from_design(design).fit()
    assert fit.converged
    for name, true in TRUE_BETA.items():
        assert abs(fit.coef(name) - true) < 3 * fit.stderr(name), name
    # Variance components have no standard errors here; with 20 subjects a loose check has to do.
    assert np.sqrt(fit.sigma2) == pytest.approx(TRUE_SIGMA, rel=0.1)
    for name, true in TRUE_SD.items():
        assert fit.sd[name] == pytest.approx(true, rel=0.5), name
    # the optimum is a minimum of the deviance along every coordinate
    model = lmm.LinearMixedModel.from_design(design)
    for k in range(3):
        for step in (-1e-3, 1e-3):
            theta = fit.theta.copy()
            theta[k] = max(theta[k] + step, 0.0)
            assert model.deviance(theta) >= fit.deviance - 1e-7


def test_warm_start_reaches_the_same_optimum():
    frame = simulate(7)
    base = lmm.LinearMixedModel.from_design(lmm.build_design(frame, "y", ["w"], [("1", "subj"), ("1", "item")]))
    base_fit = base.fit()
    design = design_of(frame)
    start = lmm.warm_start(design.term_names, base_fit)
    assert start[1] == 0.5  # the new slope term
    assert start[0] == base_fit.theta[0] and start[2] == base_fit.theta[1]
    model = lmm.LinearMixedModel.from_design(design)
    warm, cold = model.fit(start), model.fit()
    assert abs(warm.deviance - cold.deviance) < 1e-6
    assert np.allclose(warm.beta, cold.beta, atol=1e-5)


@pytest.fixture(scope="module")
def slope_model():
    """A model whose random slope is clearly not zero at the optimum, and that optimum."""
    model = lmm.LinearMixedModel.from_design(design_of(simulate(15, slope_sd=0.1)))
    reference = model.fit()
    assert reference.converged and reference.theta[1] > 0.1
    return model, reference


def test_fit_from_a_spurious_zero_reaches_the_optimum(slope_model):
    model, reference = slope_model
    start = reference.theta.copy()
    start[1] = 0.0  # the random slope, at a stationary point of the deviance
    fit = model.fit(start)
    assert fit.converged
    assert abs(fit.deviance - reference.deviance) < 1e-6
    assert abs(fit.theta[1] - reference.theta[1]) < 1e-4


def test_boundary_check_moves_a_fit_off_a_stationary_zero(slope_model, monkeypatch):
    """theta_k = 0 is a stationary point, so a gradient method started there may stay there (it
    did for one reference fit). Make L-BFGS-B unable to leave zero: the boundary check alone must
    then get the fit away, and when the round limit stops it first, the better point it found is
    returned, but not as converged."""
    model, reference = slope_model
    frame = simulate(15, slope_sd=0.1)
    no_slope = lmm.LinearMixedModel.from_design(
        lmm.build_design(frame, "y", ["x", "w"], [("1", "subj"), ("1", "item")])).fit()
    real_minimize = lmm.optimize.minimize

    def stays_at_zero(fun, x0, method=None, bounds=None, **kwargs):
        x0 = np.asarray(x0, dtype=float)
        free = x0 > 0
        if method != "L-BFGS-B" or free.all():
            return real_minimize(fun, x0, method=method, bounds=bounds, **kwargs)

        def on_free(z):
            full = np.zeros_like(x0)
            full[free] = z
            return fun(full)

        result = real_minimize(on_free, x0[free], method=method,
                               bounds=[b for b, f in zip(bounds, free) if f], **kwargs)
        full = np.zeros_like(x0)
        full[free] = result.x
        result.x = full
        return result

    monkeypatch.setattr(lmm.optimize, "minimize", stays_at_zero)
    start = reference.theta.copy()
    start[1] = 0.0
    stuck = model.fit(start, polish=False, max_rounds=1)
    assert not stuck.converged
    assert "limit reached" in stuck.messages["rounds"]
    assert stuck.optimizer == "boundary check" and stuck.theta[1] > 0
    assert stuck.deviance == pytest.approx(model.deviance(stuck.theta), abs=1e-9)
    # below the best the first round could do on the boundary, above the optimum
    assert reference.deviance + 1e-3 < stuck.deviance < no_slope.deviance - 1e-3
    # a fit stopped by the round limit is not converged, whatever its gradient
    assert not model.fit(start, polish=False, max_rounds=1, gtol=np.inf).converged
    fixed = model.fit(start, polish=False)
    assert fixed.converged and fixed.rounds >= 2
    assert abs(fixed.deviance - reference.deviance) < 1e-6
    assert abs(fixed.theta[1] - reference.theta[1]) < 1e-4


def test_exhausted_rounds_keep_the_best_point_and_are_not_converged(slope_model):
    model, reference = slope_model
    fit = model.fit(maxfev=12, max_rounds=1)  # both optimisers stop after 12 evaluations
    assert not fit.converged
    assert fit.rounds == 1 and "limit reached" in fit.messages["rounds"]
    assert "gradient check" in fit.messages
    assert np.abs(fit.gradient).max() > 1e-2
    assert fit.deviance == pytest.approx(model.deviance(fit.theta), abs=1e-9)
    assert fit.deviance > reference.deviance + 1e-3


def test_restarts_recover_from_early_stops(slope_model):
    """With tiny evaluation budgets every round stops early; the gradient check keeps restarting."""
    model, reference = slope_model
    fit = model.fit(maxfev=12, max_rounds=100)
    assert fit.converged and fit.rounds > 1
    assert np.abs(fit.gradient).max() <= 1e-2
    assert abs(fit.deviance - reference.deviance) < 1e-6


def test_a_gradient_check_that_cannot_pass_is_reported(slope_model):
    model, reference = slope_model
    fit = model.fit(gtol=0.0)  # no finite-difference gradient is exactly zero
    assert not fit.converged
    assert fit.rounds < 10 and "limit reached" not in fit.messages["rounds"]  # it stalled
    assert "gradient check" in fit.messages
    assert abs(fit.deviance - reference.deviance) < 1e-6


def test_gradient(slope_model):
    model, reference = slope_model
    # small at the optimum, and the same as plain central differences
    assert np.abs(reference.gradient).max() < 1e-2
    assert np.allclose(model.gradient(reference.theta), reference.gradient, rtol=0, atol=1e-9)
    theta = np.array([0.5, 0.2, 0.3])
    h = 1e-4
    expected = [(model.deviance(theta + h * e) - model.deviance(theta - h * e)) / (2 * h) for e in np.eye(3)]
    assert np.allclose(model.gradient(theta), expected, rtol=1e-4, atol=1e-6)
    # the deviance is even in every component, so its derivative at zero is zero
    assert model.gradient([0.5, 0.0, 0.3])[1] == 0.0


def test_probe_moves_off_a_stationary_zero_and_off_a_premature_stop():
    probe = lmm.LinearMixedModel._probe

    def double_well(th):  # even in theta, negative curvature at zero, minimum at 0.2
        return float((th[0] ** 2 - 0.04) ** 2)

    def bowl(th):  # minimum at (0.3, 0), on the boundary in the second component
        return float((th[0] - 0.3) ** 2 + th[1] ** 2)

    moved = probe(np.array([0.0]), double_well(np.array([0.0])), double_well)
    assert moved is not None and moved[0] > 0
    # an interior point where one component is clearly not at its minimum
    moved = probe(np.array([0.2, 0.0]), bowl(np.array([0.2, 0.0])), bowl)
    assert moved is not None and moved[0] > 0.2 and moved[1] == 0.0
    # nothing to gain at the minimum
    assert probe(np.array([0.3, 0.0]), bowl(np.array([0.3, 0.0])), bowl) is None


def test_deviance_is_inf_where_the_factorisation_fails(monkeypatch):
    model = lmm.LinearMixedModel.from_design(design_of(simulate(0, n_subj=5, n_item=6)))

    def broken(theta):
        raise np.linalg.LinAlgError("not positive definite")

    monkeypatch.setattr(model, "_profile", broken)
    assert model.deviance([0.5, 0.5, 0.5]) == np.inf


def test_genuine_zero_variance_stays_at_zero():
    frame = simulate(8)
    rng = np.random.default_rng(0)
    frame["noise_group"] = rng.integers(0, 15, size=len(frame))  # a factor with no effect at all
    design = lmm.build_design(frame, "y", ["x", "w"], RANDOM + [("1", "noise_group")])
    model = lmm.LinearMixedModel.from_design(design)
    fit = model.fit()
    assert fit.converged
    assert fit.theta[3] < 1e-4
    assert fit.messages["rounds"] == "1"  # the boundary check found nothing better
    for step in (1e-3, 1e-2):
        trial = fit.theta.copy()
        trial[3] = step
        assert model.deviance(trial) > fit.deviance


@pytest.mark.slow
def test_wald_interval_coverage():
    """40 simulated data sets: the 95% Wald intervals of the fixed effects cover the truth."""
    covered = {name: 0 for name in TRUE_BETA}
    for seed in range(40):
        fit = lmm.LinearMixedModel.from_design(design_of(simulate(1000 + seed))).fit()
        for name, true in TRUE_BETA.items():
            covered[name] += abs(fit.coef(name) - true) < 1.959964 * fit.stderr(name)
    # With nominal 95% coverage, 33 or fewer hits out of 40 has probability below 0.5%.
    assert all(hits >= 34 for hits in covered.values()), covered


# --- reference fits on the real data ------------------------------------------

# Published chi2, b and z of surprisal for six networks, from lmm_EEG.csv (rounded).
REFERENCE = {
    "GRU_6470000_0_surprisal": (40.38988, -0.243821, -5.852409),
    "SRN_6470000_0_surprisal": (32.94531, -0.233804, -5.609742),
    "LSTM_6470000_0_surprisal": (39.49562, -0.241560, -5.813390),
    "LSTM_6470000_3_surprisal": (45.59897, -0.264416, -6.361745),
    "GRU_6470000_2_surprisal": (50.45415, -0.271767, -7.162827),
    "LSTM_1000_0_surprisal": (8.86799, 0.126493, 1.855072),
}
TOLERANCE = {"chi2": 0.05, "b": 0.001, "z": 0.01}


@pytest.fixture(scope="module")
def baseline_fit(analysable):
    design = lmm.af_design(analysable, surprisal=False)
    return design, lmm.LinearMixedModel.from_design(design).fit()


def network_model(column, analysable, surprisal):
    frame, _ = data.attach_surprisal(analysable, surprisal, column)
    design = lmm.af_design(frame, surprisal=True)
    return design, lmm.LinearMixedModel.from_design(design)


def check_reference(column, analysable, surprisal, baseline_fit):
    base_design, base = baseline_fit
    design, model = network_model(column, analysable, surprisal)
    fit = model.fit(lmm.warm_start(design.term_names, base))
    chi2_pub, b_pub, z_pub = REFERENCE[column]
    assert fit.converged
    assert abs((base.deviance - fit.deviance) - chi2_pub) < TOLERANCE["chi2"]
    assert abs(fit.coef("surp") - b_pub) < TOLERANCE["b"]
    assert abs(fit.zvalue("surp") - z_pub) < TOLERANCE["z"]
    # both optima are stationary points, and a cold start ends at the same one
    assert np.abs(model.gradient(fit.theta)).max() < 1e-2
    assert np.abs(lmm.LinearMixedModel.from_design(base_design).gradient(base.theta)).max() < 1e-2
    assert abs(model.fit().deviance - fit.deviance) < 1e-6
    # the Schur path agrees with the dense computation at both optima
    dense = lmm.LinearMixedModel.from_design(design, method="dense")
    assert abs(dense.deviance(fit.theta) - fit.deviance) < 1e-6
    base_dense = lmm.LinearMixedModel.from_design(base_design, method="dense")
    assert abs(base_dense.deviance(base.theta) - base.deviance) < 1e-6


@pytest.mark.slow
def test_reference_fit_gru_rep1_epoch9(analysable, surprisal, baseline_fit):
    check_reference("GRU_6470000_0_surprisal", analysable, surprisal, baseline_fit)


@pytest.mark.slow
@pytest.mark.parametrize("column", [c for c in REFERENCE if c != "GRU_6470000_0_surprisal"])
def test_other_reference_fits(column, analysable, surprisal, baseline_fit):
    check_reference(column, analysable, surprisal, baseline_fit)


@pytest.mark.slow
def test_warm_start_does_not_stop_early(analysable, surprisal, baseline_fit):
    """From the baseline theta, the first round on LSTM epoch 5 rep 1 used to stop at a point that
    was not stationary (deviance 4.7e-4 too high) and still be reported as converged."""
    _, base = baseline_fit
    design, model = network_model("LSTM_100000_0_surprisal", analysable, surprisal)
    warm = model.fit(lmm.warm_start(design.term_names, base))
    cold = model.fit()
    assert warm.converged and cold.converged
    assert abs(warm.deviance - cold.deviance) < 1e-6
    assert np.abs(warm.gradient).max() < 1e-2
