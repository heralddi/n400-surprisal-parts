"""Design analysis: the covariance at known variances, the decision categories and the simulation.

The arithmetic is tested on invented designs. The last tests recompute the
committed results from the fetched data; none of them reads the recorded N400.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from n400parts import data, lmm
from n400parts import design_analysis as da
from n400parts.fetch import repo_root, sha256_file
from _compare import assert_same

REFERENCE = {
    "b_star": 0.5,
    "slope_theta_per_bit": 0.05,
    "slope_theta_per_sd": 0.2,
    "sigma2": 1.5,
    "theta": {"(1|subj_nr)": 0.4, "(0+baseline|subj_nr)": 0.1, "(0+log_freq|subj_nr)": 0.1,
              "(0+nr_char|subj_nr)": 0.05, "(0+word_pos|subj_nr)": 0.05, "(1|item)": 0.3},
    "beta": {"(Intercept)": -0.3, "baseline": -0.4, "log_freq": -0.3},
}


def invented_frame(n_subj: int = 10, n_item: int = 60, seed: int = 5, keep: float = 0.9) -> pd.DataFrame:
    """Trials of an invented experiment with the columns of both decompositions (no response)."""
    rng = np.random.default_rng(seed)
    items = np.arange(101, 101 + n_item)
    by_item = pd.DataFrame({"item": items})
    for name in ("log_freq", "nr_char", "word_pos", *da.PREDICTORS["A"], *da.PREDICTORS["B"], *da.DIRECT):
        by_item[name] = rng.normal(size=n_item)
    by_item["closed"] = np.where(rng.random(n_item) < 0.5, 0.5, -0.5)
    by_item["S_full"] = by_item[["log_freq", *da.PREDICTORS["A"]]].sum(axis=1)
    by_item["S_full_minus_syntax"] = by_item["S_full"] - by_item["S_syntax"]
    by_item["S_full_minus_struct"] = by_item["S_full_minus_syntax"] - by_item["S_semantic"]
    rows = pd.DataFrame([(s, i) for s in range(1, n_subj + 1) for i in items], columns=["subj_nr", "item"])
    rows = rows[rng.random(len(rows)) < keep]          # unbalanced, as after trial rejection
    frame = rows.merge(by_item, on="item").reset_index(drop=True)
    frame["baseline"] = rng.normal(size=len(frame))
    return frame


@pytest.fixture(scope="module")
def frame():
    return invented_frame()


# --- covariance and precision ---------------------------------------------------

def gls_covariance(design: lmm.Design, theta, sigma2: float) -> np.ndarray:
    """sigma2 (X' V0^-1 X)^-1 with V0 = I + sum_k theta_k^2 Z_k Z_k', written out with dense matrices."""
    v0 = np.eye(len(design.y))
    for term, t in zip(design.terms, theta, strict=True):
        z = np.zeros((len(design.y), term.nlevels))
        z[np.arange(len(design.y)), term.codes] = term.values
        v0 += t**2 * z @ z.T
    return sigma2 * np.linalg.inv(design.X.T @ np.linalg.solve(v0, design.X))


@pytest.mark.parametrize("decomposition", ["A", "B"])
def test_covariance_is_the_generalised_least_squares_covariance(frame, decomposition):
    design = da.build(frame, decomposition)
    theta = da.true_theta(design.term_names, REFERENCE)
    expected = gls_covariance(design, theta, REFERENCE["sigma2"])
    found = da.covariance(design, theta, REFERENCE["sigma2"])
    np.testing.assert_allclose(found, expected, rtol=1e-7, atol=1e-12)
    # the response handed to the engine plays no role
    np.testing.assert_allclose(da.covariance(design, theta, REFERENCE["sigma2"], seed=7), found, rtol=1e-9)


def test_model_terms_are_those_of_the_plan(frame):
    a, b = da.build(frame, "A"), da.build(frame, "B")
    controls = ["baseline", "log_freq", "nr_char", "word_pos", "log_freq:nr_char", "log_freq:word_pos",
                "nr_char:word_pos", "log_freq:nr_char:word_pos"]
    assert a.xnames == ["(Intercept)", "S_syntax", "S_semantic", "S_resid", *controls]
    assert b.xnames == ["(Intercept)", "S_ctrl", "I_bag", "I_order", "I_format", "closed", *controls]
    subject_slopes = ["(0+baseline|subj_nr)", "(0+log_freq|subj_nr)", "(0+nr_char|subj_nr)", "(0+word_pos|subj_nr)"]
    assert a.term_names == ["(1|subj_nr)", "(0+S_syntax|subj_nr)", "(0+S_semantic|subj_nr)", "(0+S_resid|subj_nr)",
                            *subject_slopes, "(1|item)"]
    assert b.term_names == ["(1|subj_nr)", "(0+S_ctrl|subj_nr)", "(0+I_bag|subj_nr)", "(0+I_order|subj_nr)",
                            *subject_slopes, "(1|item)"]


def test_assumed_parameters_take_the_baseline_values_and_the_scenario(frame):
    design = da.build(frame, "B")
    theta = dict(zip(design.term_names, da.true_theta(design.term_names, REFERENCE), strict=True))
    assert theta["(1|item)"] == 0.3 and theta["(0+baseline|subj_nr)"] == 0.1
    assert theta["(0+I_order|subj_nr)"] == 0.05            # a new slope gets the surprisal slope's value
    beta = dict(zip(design.xnames, da.true_beta(design.xnames, REFERENCE, {"I_order": 0.25}), strict=True))
    assert beta["I_order"] == 0.25 and beta["log_freq"] == -0.3 and beta["(Intercept)"] == -0.3
    assert beta["I_bag"] == 0.0 and beta["nr_char"] == 0.0  # not in the scenario, not in the baseline


def test_precision_gives_standard_errors_of_slopes_and_contrasts():
    xnames = ["(Intercept)", "S_ctrl", "I_bag", "I_order", "I_format"]
    cov = np.diag([1.0, 0.04, 0.01, 0.09, 0.25])
    cov[2, 3] = cov[3, 2] = 0.006
    found = da.precision(cov, xnames, "B", b_star=0.5)
    assert found["I_bag"]["se"] == pytest.approx(0.1)
    assert found["I_order"]["se_over_b_star"] == pytest.approx(0.6)
    delta = math.sqrt(0.01 + 0.09 - 2 * 0.006)
    assert found["Delta"]["se"] == pytest.approx(delta)
    assert found["Delta"]["mde80"] == pytest.approx(2.8015852 * delta, rel=1e-6)
    assert found["Delta"]["mde80_over_b_star"] == pytest.approx(2.8015852 * delta / 0.5, rel=1e-6)
    assert list(found) == ["S_ctrl", "I_bag", "I_order", "I_format", "Delta"]


def test_precision_of_the_model_with_the_structural_predictors(frame):
    fixed, random = da.direct_terms()
    design = lmm.build_design(frame.assign(_y=0.0), "_y", fixed, random)
    assert design.xnames[:7] == ["(Intercept)", "S_full", "n_dependents", "head_distance", "depth", "closure",
                                 "semantic_distance"]
    assert design.term_names[:7] == ["(1|subj_nr)", "(0+S_full|subj_nr)", "(0+n_dependents|subj_nr)",
                                     "(0+head_distance|subj_nr)", "(0+depth|subj_nr)", "(0+closure|subj_nr)",
                                     "(0+semantic_distance|subj_nr)"]
    theta = [0.4, 0.05, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.3]   # bits for S_full, SDs for the others
    expected = gls_covariance(design, theta, REFERENCE["sigma2"])
    found = da.direct_precision(frame, REFERENCE)
    sd_full = frame["S_full"].std(ddof=1)
    assert found["sd_S_full_bits"] == pytest.approx(sd_full)
    assert found["surprisal_effect_per_sd"] == pytest.approx(0.5 * sd_full)
    assert list(found["precision"]) == ["S_full", *da.DIRECT]
    for name, row in found["precision"].items():
        j = design.xnames.index(name)
        assert row["se"] == pytest.approx(math.sqrt(expected[j, j]), rel=1e-7)
        unit = 0.5 if name == "S_full" else 0.5 * sd_full
        assert row["se_over_surprisal_effect"] == pytest.approx(row["se"] / unit)
        assert row["mde80_over_surprisal_effect"] == pytest.approx(2.8015852 * row["se"] / unit, rel=1e-6)


def test_attach_centres_over_the_trials_and_refuses_missing_targets(frame):
    by_item = pd.DataFrame({"item": np.sort(frame["item"].unique())})
    by_item["x"] = np.arange(len(by_item), dtype=float)
    out = da.attach(frame[["subj_nr", "item"]], by_item, ["x"])
    assert abs(out["x"].mean()) < 1e-12
    assert out.groupby("item")["x"].nunique().max() == 1
    raw = da.attach(frame[["subj_nr", "item"]], by_item, ["x"], centre=False)
    assert raw["x"].tolist() == [float(i - 101) for i in frame["item"]]
    with pytest.raises(ValueError, match="missing"):
        da.attach(frame[["subj_nr", "item"]], by_item.iloc[1:], ["x"])


# --- decision categories --------------------------------------------------------

def test_sign_of_uses_the_95_percent_interval():
    assert da.sign_of(0.2, 0.1) == 1 and da.sign_of(-0.2, 0.1) == -1
    assert da.sign_of(0.19, 0.1) == 0 and da.sign_of(-0.19, 0.1) == 0
    assert da.sign_of(np.array([0.5, 0.0, -0.5]), np.array([0.1, 0.1, 0.1])).tolist() == [1, 0, -1]


UP, DOWN, NONE = (1.0, 0.1), (-1.0, 0.1), (0.05, 0.1)     # estimate and standard error

B_ROWS = [
    (UP, NONE, "B-A"),       # order information counts, and no differently from bag information
    (NONE, DOWN, "B-B"),
    (UP, DOWN, "B-C"),
    (UP, UP, "B-D"),
    (NONE, UP, "B-D"),
    (DOWN, UP, "B-D"),
    (NONE, NONE, "B-E"),
    (DOWN, NONE, "other"),   # more order information with a more negative N400: no row of the table
    (DOWN, DOWN, "other"),
]


@pytest.mark.parametrize("order, delta, expected", B_ROWS)
def test_category_b_follows_the_decision_table(order, delta, expected):
    assert da.category_b(*order, *delta) == expected


def test_category_b_takes_arrays():
    order = np.array([row[0] for row in B_ROWS])
    delta = np.array([row[1] for row in B_ROWS])
    found = da.category_b(order[:, 0], order[:, 1], delta[:, 0], delta[:, 1])
    assert found.tolist() == [row[2] for row in B_ROWS]


A_ROWS = [
    # syntax, semantic, residual, syntax - residual, semantic - residual
    (DOWN, DOWN, DOWN, NONE, NONE, "A-i"),
    (NONE, NONE, DOWN, NONE, NONE, "A-i"),
    (DOWN, NONE, DOWN, DOWN, NONE, "A-ii"),
    (NONE, DOWN, DOWN, NONE, DOWN, "A-ii"),
    (DOWN, NONE, NONE, NONE, NONE, "A-iii"),
    (NONE, DOWN, NONE, NONE, NONE, "A-iii"),
    (DOWN, NONE, NONE, DOWN, NONE, "A-iii"),   # both A-ii and A-iii hold: A-iii is checked first
    (NONE, NONE, NONE, NONE, NONE, "A-iv"),
    (DOWN, NONE, DOWN, UP, NONE, "A-iv"),      # the structural part counts, but less than the residual
    (NONE, NONE, DOWN, DOWN, NONE, "A-iv"),    # a contrast differs from zero without a reliable structural slope
    (NONE, NONE, UP, NONE, NONE, "A-iv"),      # a residual slope of the wrong sign
    (UP, NONE, NONE, NONE, NONE, "A-iv"),
]


@pytest.mark.parametrize("syntax, semantic, resid, c_syntax, c_semantic, expected", A_ROWS)
def test_category_a_follows_the_decision_table_and_its_order(syntax, semantic, resid, c_syntax, c_semantic,
                                                             expected):
    assert da.category_a(*syntax, *semantic, *resid, *c_syntax, *c_semantic) == expected


def test_classify_reads_the_quantities_by_name():
    names = ["S_syntax", "S_semantic", "S_resid", "syntax_minus_resid", "semantic_minus_resid"]
    for *values, expected in A_ROWS:
        estimates = {name: value[0] for name, value in zip(names, values, strict=True)}
        ses = {name: value[1] for name, value in zip(names, values, strict=True)}
        assert da.classify("A", estimates, ses) == expected
    estimates = {"I_order": 1.0, "Delta": -1.0, "I_bag": 2.0}
    assert da.classify("B", estimates, {name: 0.1 for name in estimates}) == "B-C"


def test_scenarios_are_multiples_of_the_reference_effect():
    found = da.scenarios(0.5)
    assert list(found["A"]) == ["A-1", "A-2", "A-3"] and list(found["B"]) == ["B-1", "B-2", "B-3"]
    assert found["A"]["A-2"] == {"S_syntax": -1.0, "S_semantic": -1.0, "S_resid": -0.5}
    assert found["B"]["B-1"] == {"S_ctrl": -0.5, "I_bag": 0.5, "I_order": 0.5, "I_format": 0.5}
    assert found["B"]["B-3"]["I_order"] == 0.0
    assert da.truth("B", found["B"]["B-2"])["Delta"] == pytest.approx(-0.25)
    assert da.truth("A", found["A"]["A-3"]) == {"S_syntax": -0.5, "S_semantic": -0.5, "S_resid": 0.0,
                                                 "syntax_minus_resid": -0.5, "semantic_minus_resid": -0.5}
    assert set(da.SCENARIO_NOTES) == set(found["A"]) | set(found["B"])


def test_outcome_probabilities_with_very_precise_estimates():
    """With tiny standard errors only the 5% error rate of each interval moves an outcome."""
    b = 0.5
    xnames = ["(Intercept)", *da.PREDICTORS["B"]]
    cov = np.eye(len(xnames)) * (b / 1000) ** 2
    found = da.outcome_probabilities("B", da.scenarios(b)["B"]["B-1"], cov, xnames, n_draws=400_000, seed=1)
    assert sum(found.values()) == pytest.approx(1.0)
    assert found["B-A"] == pytest.approx(0.95, abs=0.003)
    assert found["B-C"] == pytest.approx(0.025, abs=0.002) and found["B-D"] == pytest.approx(0.025, abs=0.002)
    found = da.outcome_probabilities("B", da.scenarios(b)["B"]["B-3"], cov, xnames, n_draws=400_000, seed=1)
    assert found["B-B"] == pytest.approx(0.95, abs=0.003)
    assert found["B-C"] == pytest.approx(0.025, abs=0.002) and found["other"] == pytest.approx(0.025, abs=0.002)

    xnames = ["(Intercept)", *da.PREDICTORS["A"]]
    cov = np.eye(len(xnames)) * (b / 1000) ** 2
    scenarios = da.scenarios(b)["A"]
    found = da.outcome_probabilities("A", scenarios["A-1"], cov, xnames, n_draws=400_000, seed=1)
    assert 0.90 < found["A-i"] < 0.95 and found["A-iii"] == 0.0
    assert da.outcome_probabilities("A", scenarios["A-2"], cov, xnames, seed=1)["A-ii"] == pytest.approx(1.0)
    found = da.outcome_probabilities("A", scenarios["A-3"], cov, xnames, n_draws=400_000, seed=1)
    assert found["A-iii"] == pytest.approx(0.95, abs=0.003) and found["A-ii"] == pytest.approx(0.05, abs=0.003)


def test_outcome_probabilities_without_any_effect():
    xnames = ["(Intercept)", *da.PREDICTORS["B"]]
    found = da.outcome_probabilities("B", {}, np.eye(len(xnames)), xnames, n_draws=400_000, seed=2)
    assert found["B-E"] > 0.9                       # both intervals contain zero unless one errs
    assert sum(found.values()) == pytest.approx(1.0)


# --- simulation -----------------------------------------------------------------

def test_simulated_responses_have_the_assumed_variances():
    frame = invented_frame(n_subj=40, n_item=300, seed=9, keep=1.0)
    design = da.build(frame, "B")
    theta = np.array([0.8 if name == "(1|item)" else 0.0 for name in design.term_names])
    beta = np.zeros(len(design.xnames))
    y = da.simulate_response(design, beta, theta, 2.0, np.random.default_rng(4))
    item_means = pd.Series(y).groupby(frame["item"].to_numpy()).mean()
    assert item_means.var(ddof=1) == pytest.approx(2.0 * (0.8**2 + 1 / 40), rel=0.2)
    within = (pd.Series(y) - item_means.reindex(frame["item"]).to_numpy()).var(ddof=1)
    assert within == pytest.approx(2.0, rel=0.05)
    shifted = da.simulate_response(design, beta + 1.0, theta, 2.0, np.random.default_rng(4))
    np.testing.assert_allclose(shifted - y, design.X.sum(axis=1), atol=1e-9)


@pytest.mark.parametrize("decomposition", ["A", "B"])
def test_simulation_is_reproducible_and_recovers_the_effects(frame, decomposition):
    effects = da.scenarios(REFERENCE["b_star"])[decomposition][f"{decomposition}-2"]
    seed = da.scenario_stream(3, decomposition, 1)
    records = da.simulate(frame, decomposition, effects, REFERENCE, 4, seed)
    assert [r["rep"] for r in records] == [0, 1, 2, 3]
    again = da.simulate(frame, decomposition, effects, REFERENCE, [2], seed)
    assert_same(again[0]["estimates"], records[2]["estimates"])
    assert again[0]["category"] == records[2]["category"]
    other = da.simulate(frame, decomposition, effects, REFERENCE, [2], da.scenario_stream(3, decomposition, 2))
    assert other[0]["estimates"] != records[2]["estimates"]
    true = da.truth(decomposition, effects)
    for record in records:
        assert record["category"] in da.CATEGORIES[decomposition]
        for name, value in true.items():
            assert abs(record["estimates"][name] - value) < 5 * record["ses"][name]
    summary = da.summarise_simulation(records, decomposition, effects)
    assert summary["n_rep"] == 4 and sum(summary["categories"].values()) == pytest.approx(1.0)
    assert summary["first_replicate"]["estimates"] == records[0]["estimates"]
    assert set(summary["interval_coverage"]) == set(true)


def test_simulation_does_not_depend_on_the_number_of_processes(frame):
    effects = da.scenarios(REFERENCE["b_star"])["B"]["B-1"]
    one = da.simulate_parallel(frame, "B", effects, REFERENCE, 6, [1, 1, 0], jobs=1)
    three = da.simulate_parallel(frame, "B", effects, REFERENCE, 6, [1, 1, 0], jobs=3)
    assert [r["rep"] for r in three] == [0, 1, 2, 3, 4, 5]
    assert_same([r["estimates"] for r in three], [r["estimates"] for r in one])


def test_surprisal_chi_squared_and_its_drops(frame):
    design = da.build(frame, "A")
    effects = da.scenarios(REFERENCE["b_star"])["A"]["A-1"]
    y = da.simulate_response(design, da.true_beta(design.xnames, REFERENCE, effects),
                             da.true_theta(design.term_names, REFERENCE), REFERENCE["sigma2"],
                             np.random.default_rng(8))
    found = da.surprisal_chi2(frame, y)
    assert found["A1"] > 20 and found["A2"] > 0 and found["A3"] > 0
    assert found["drop_A1_A2"] == pytest.approx(found["A1"] - found["A2"])
    same = frame.assign(S_full_minus_syntax=frame["S_full"], S_full_minus_struct=frame["S_full"])
    found = da.surprisal_chi2(same, y)
    assert abs(found["drop_A1_A2"]) < 1e-6 and abs(found["drop_A1_A3"]) < 1e-6


def test_analyse_and_the_report_on_an_invented_design(frame):
    reference = {**REFERENCE, "n_networks": 18, "b_star_range": [0.4, 0.6], "slope_sd_per_bit": 0.06}
    results = {}
    direct = da.direct_precision(frame, reference)
    for key in ("A", "B"):
        centred = da.attach(frame.drop(columns=da.PREDICTORS[key]),
                            frame.drop_duplicates("item"), da.PREDICTORS[key])
        found = da.analyse(key, centred, reference, n_rep=2, seed=5, n_draws=20_000)
        assert found["n_trials"] == len(frame) and found["n_items"] == 60 and found["n_participants"] == 10
        assert list(found["scenarios"]) == [f"{key}-1", f"{key}-2", f"{key}-3"]
        for scenario in found["scenarios"].values():
            assert sum(scenario["analytic"].values()) == pytest.approx(1.0)
            assert scenario["simulated"]["n_rep"] == 2
        assert ("chi2_mean" in found["scenarios"][f"{key}-1"]["simulated"]) == (key == "A")
        source = ({"model": "toy", "components": "components.tsv", "sha256": "0"} if key == "A" else
                  {"model": "toy", "scores_sha256": "0", "draws_used": {"m_bag": 300, "m_ctrl": 500}})
        results[key] = json.loads(json.dumps({"reference": reference, "source": source, **found}))
    assert "### Model A5" not in da.to_markdown(results)
    results["A"]["direct"] = direct
    report = da.to_markdown(results)
    assert "### Model A5" in report and "| semantic_distance |" in report
    assert "## Decomposition A" in report and "## Decomposition B" in report
    assert "300 bag and 500 control draws" in report and "share among 2 simulated data sets" in report
    without = da.analyse("B", frame, reference, n_rep=0, n_draws=20_000)
    assert "simulated" not in without["scenarios"]["B-1"]
    only_b = da.to_markdown({"B": {"reference": reference, "source": results["B"]["source"], **without}})
    assert "## Decomposition A" not in only_b and "simulated data sets" not in only_b


# --- the fetched data and the committed results ---------------------------------

def committed(key: str) -> dict:
    path = repo_root() / "results" / f"design_analysis_{key}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_design_frame_has_no_recorded_n400(raw):
    frame = da.design_frame(raw)
    assert "N400" not in frame.columns
    assert len(frame) == 32_033 and frame["item"].nunique() == 1_487 and frame["subj_nr"].nunique() == 24


def test_reference_effects_come_from_the_committed_reproduction(raw):
    reference = da.reference_effects(raw)
    baseline = json.loads((repo_root() / "results" / "af2019_baseline.json").read_text(encoding="utf-8"))
    assert reference["n_networks"] == 18
    assert reference["sigma2"] == baseline["sigma2"] and reference["theta"] == baseline["theta"]
    low, high = reference["b_star_range"]
    assert 0.04 < low <= reference["b_star"] <= high < 0.08
    assert 3.5 < reference["mean_surprisal_sd_bits"] < 4.5
    assert reference["slope_sd_per_bit"] == pytest.approx(
        reference["slope_theta_per_bit"] * math.sqrt(baseline["sigma2"]))
    assert reference["slope_sd_per_sd"] == pytest.approx(
        reference["slope_theta_per_sd"] * math.sqrt(baseline["sigma2"]))
    assert reference["slope_theta_per_sd"] > reference["slope_theta_per_bit"] > 0
    # one network by hand: the slope per SD of its surprisal, divided by that SD in bits
    table = pd.read_csv(repo_root() / "results" / "af2019_reproduction.tsv", sep="\t")
    row = table[(table["rnntype"] == "LSTM") & (table["epoch"] == 9) & (table["rep"] == 1)].iloc[0]
    nats = data.read_surprisal(raw).set_index("item")[data.surprisal_column("LSTM", 9, 1)]
    sd_bits = nats.reindex(data.prepare_eeg(raw=raw)["item"]).std(ddof=1) / math.log(2)
    assert low <= abs(row["b_rep"]) / sd_bits <= high


def test_committed_design_analysis_of_decomposition_a_matches_a_recomputation(raw):
    stored = committed("A")
    frame, source = da.load_frame("A", raw=raw)
    assert source == stored["source"]
    assert source["sha256"] == sha256_file(repo_root() / "results" / source["components"])
    for name in da.PREDICTORS["A"]:
        assert abs(frame[name].mean()) < 1e-9
    reference = da.reference_effects(raw)
    assert reference["b_star"] == pytest.approx(stored["reference"]["b_star"], rel=1e-9)
    found = da.analyse("A", frame, reference, n_rep=0, seed=stored["seed"], n_draws=stored["n_draws"])
    for name, row in stored["precision"].items():
        assert found["precision"][name]["se"] == pytest.approx(row["se"], rel=1e-6)
        assert found["precision"][name]["mde80_over_b_star"] == pytest.approx(row["mde80_over_b_star"], rel=1e-6)
    for name, scenario in stored["scenarios"].items():
        for category, value in scenario["analytic"].items():
            assert found["scenarios"][name]["analytic"][category] == pytest.approx(value, abs=1e-3)
    assert found["predictor_sd_bits"] == pytest.approx(stored["predictor_sd_bits"], rel=1e-9)

    direct = da.load_direct_frame(raw=raw)
    by_target = direct.drop_duplicates("item")
    for name in da.DIRECT:
        assert abs(direct[name].mean()) < 1e-9                         # centred over the trials
        assert by_target[name].std(ddof=1) == pytest.approx(1.0, abs=2e-3)   # in SDs over the targets
    again = da.direct_precision(direct, reference)
    assert again["surprisal_effect_per_sd"] == pytest.approx(stored["direct"]["surprisal_effect_per_sd"], rel=1e-9)
    for name, row in stored["direct"]["precision"].items():
        assert again["precision"][name]["se"] == pytest.approx(row["se"], rel=1e-6)


def test_the_committed_report_is_built_from_the_committed_results():
    results = {key: committed(key) for key in ("A", "B")}
    report = (repo_root() / "results" / "design_analysis.md").read_text(encoding="utf-8")
    assert da.to_markdown(results) == report
    assert results["A"]["reference"] == results["B"]["reference"]
    assert results["A"]["n_rep"] == results["B"]["n_rep"] == 200


@pytest.mark.slow
def test_committed_design_analysis_of_decomposition_b_matches_a_recomputation(raw):
    stored = committed("B")
    frame, source = da.load_frame("B", raw=raw)
    assert source == stored["source"]
    found = da.analyse("B", frame, da.reference_effects(raw), n_rep=0, seed=stored["seed"],
                       n_draws=stored["n_draws"])
    for name, row in stored["precision"].items():
        assert found["precision"][name]["se"] == pytest.approx(row["se"], rel=1e-6)
    for name, scenario in stored["scenarios"].items():
        for category, value in scenario["analytic"].items():
            assert found["scenarios"][name]["analytic"][category] == pytest.approx(value, abs=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("key", ["A", "B"])
def test_first_simulated_data_set_of_every_scenario_is_reproduced(raw, key):
    stored = committed(key)
    frame, _ = da.load_frame(key, raw=raw)
    reference = da.reference_effects(raw)
    for number, (name, scenario) in enumerate(stored["scenarios"].items()):
        first = scenario["simulated"]["first_replicate"]
        record = da.simulate(frame, key, scenario["effects"], reference, [first["rep"]],
                             da.scenario_stream(stored["seed"], key, number))[0]
        assert record["category"] == first["category"], name
        for quantity, value in first["estimates"].items():
            assert record["estimates"][quantity] == pytest.approx(value, abs=1e-5), (name, quantity)
