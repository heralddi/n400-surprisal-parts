"""Design analysis: how precisely the planned N400 models can estimate what they are meant to estimate.

    python scripts/run_design_analysis.py
    python scripts/run_design_analysis.py --only B --jobs 4

Nothing here looks at the recorded N400. The inputs are the design itself
(who saw which word, the control variables, the predictors of the two
decompositions for GPT-2 small) and three quantities taken from the
reproduction of Aurnhammer & Frank (2019), which is already committed:

    sigma2 and the variance parameters of the baseline model
        results/af2019_baseline.json
    b_star, the size of a surprisal effect on the N400 per bit
        the mean over the 18 fully trained networks of |slope per SD| divided
        by the SD, over the analysable trials, of that network's surprisal in
        bits (results/af2019_reproduction.tsv, surprisal.csv)
    the by-participant SD of that slope, per bit and per SD
        from the same fits (results/af2019_fits.tsv), in units of sigma

Precision
    With the variance parameters taken as known, the covariance of the
    fixed effects does not depend on the response:

        Cov(beta) = sigma2 * (X' V0^-1 X)^-1,    V0 = I + Z Lambda Lambda' Z'

    which the model engine returns for any response as cov_beta / sigma2 at
    a given theta. From it follow the standard error of every coefficient
    and contrast and the smallest effect detectable with 80% power in a
    two-sided 5% test (2.80 standard errors).

Outcomes
    Estimates are drawn from their normal distribution around the effects of
    a scenario and each draw is put through the decision table of the
    analysis plan, which gives the probability of every category if that
    scenario were true. Three scenarios per decomposition, in units of
    b_star; see scenarios().

Simulation
    Responses are generated from the model (the scenario's fixed effects,
    one draw of every random effect, noise; all with the baseline
    variances), and the model is refitted with every variance parameter
    estimated. The spread of the estimates, the standard errors the fits
    report, the coverage of their 95% intervals and the frequency of the
    categories are set against the figures above. For decomposition A the
    chi-squared of the single surprisal term of models A1 to A3 is computed
    on the same simulated responses.

Model A5 (the structural predictors themselves next to S_full) gets the
precision only; see direct_precision().

Signs: a negative slope means that more surprisal gives a more negative N400.
The information terms of the context decomposition (I_bag, I_order, I_format)
reduce surprisal, so under a pure surprisal account their slopes are positive.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, features, lists, lmm, score
from .fetch import repo_root, sha256_file

Z95 = 1.959963984540054
POWER80 = Z95 + 0.8416212335729143  # two-sided 5% test, 80% power

PREDICTORS = {"A": ["S_syntax", "S_semantic", "S_resid"], "B": ["S_ctrl", "I_bag", "I_order", "I_format"]}
EXTRA_FIXED = {"A": [], "B": ["closed"]}
SLOPES = {"A": ["S_syntax", "S_semantic", "S_resid"], "B": ["S_ctrl", "I_bag", "I_order"]}
CONTRASTS = {
    "A": {"syntax_minus_resid": {"S_syntax": 1.0, "S_resid": -1.0},
          "semantic_minus_resid": {"S_semantic": 1.0, "S_resid": -1.0}},
    "B": {"Delta": {"I_order": 1.0, "I_bag": -1.0}},
}
CATEGORIES = {"A": ["A-i", "A-ii", "A-iii", "A-iv"], "B": ["B-A", "B-B", "B-C", "B-D", "B-E", "other"]}
SURPRISAL_MODELS = {"A1": "S_full", "A2": "S_full_minus_syntax", "A3": "S_full_minus_struct"}
DIRECT = (*features.SYNTACTIC, *features.SEMANTIC)  # model A5: the structural predictors themselves, next to S_full


# ---------------------------------------------------------------------------
# Reference quantities from the reproduction
# ---------------------------------------------------------------------------

def reference_effects(raw: Path | None = None, results: Path | None = None) -> dict:
    """b_star and the slope SD per bit from the 18 fully trained networks, and the baseline variances."""
    results = repo_root() / "results" if results is None else results
    with open(results / "af2019_baseline.json", encoding="utf-8") as fh:
        baseline = json.load(fh)
    fits = pd.read_csv(results / "af2019_fits.tsv", sep="\t")
    table = pd.read_csv(results / "af2019_reproduction.tsv", sep="\t")
    last = int(table["epoch"].max())
    table = table[table["epoch"] == last].merge(fits[fits["epoch"] == last], on=["rnntype", "epoch", "rep"])
    analysable = data.prepare_eeg(raw=raw)[["item"]]
    surprisal = data.read_surprisal(raw).set_index("item")
    rows = []
    for row in table.itertuples():
        column = data.surprisal_column(row.rnntype, int(row.epoch), int(row.rep))
        bits = surprisal[column].reindex(analysable["item"]).to_numpy(dtype=float) / math.log(2.0)
        sd_bits = float(np.std(bits, ddof=1))
        rows.append({"rnntype": row.rnntype, "rep": int(row.rep), "sd_bits": sd_bits,
                     "slope_per_bit": float(row.b_rep) / sd_bits,
                     "slope_theta_per_sd": float(row.theta_surp_subj_nr),
                     "slope_theta_per_bit": float(row.theta_surp_subj_nr) / sd_bits})
    nets = pd.DataFrame(rows)
    sigma2 = float(baseline["sigma2"])
    return {
        "n_networks": int(len(nets)),
        "b_star": float(nets["slope_per_bit"].abs().mean()),
        "b_star_range": [float(nets["slope_per_bit"].abs().min()), float(nets["slope_per_bit"].abs().max())],
        "slope_theta_per_bit": float(nets["slope_theta_per_bit"].mean()),
        "slope_sd_per_bit": float(nets["slope_theta_per_bit"].mean() * math.sqrt(sigma2)),
        "slope_theta_per_sd": float(nets["slope_theta_per_sd"].mean()),
        "slope_sd_per_sd": float(nets["slope_theta_per_sd"].mean() * math.sqrt(sigma2)),
        "mean_surprisal_sd_bits": float(nets["sd_bits"].mean()),
        "sigma2": sigma2,
        "theta": {k: float(v) for k, v in baseline["theta"].items()},
        "beta": {k: float(v) for k, v in baseline["beta"].items()},
    }


# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

def design_frame(raw: Path | None = None) -> pd.DataFrame:
    """The analysable trials with their design columns; the recorded N400 is dropped at once."""
    frame = data.prepare_eeg(raw=raw)
    return frame.drop(columns=["N400"]).reset_index(drop=True)


def attach(frame: pd.DataFrame, by_item: pd.DataFrame, columns: Sequence[str], centre: bool = True) -> pd.DataFrame:
    """Add item-level columns to the trial frame, centred at the mean over the trials."""
    values = by_item.set_index("item")[list(columns)].reindex(frame["item"])
    if values.isna().any().any():
        raise ValueError("a predictor is missing for some analysable trials")
    values = values.to_numpy(dtype=float)
    if centre:
        values = values - values.mean(axis=0)
    out = frame.copy()
    for j, name in enumerate(columns):
        out[name] = values[:, j]
    return out


def load_frame(decomposition: str, slug: str = "gpt2", raw: Path | None = None,
               results: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """The trial frame with the predictors of one decomposition, and a record of where they came from.

    A: the components of results/decompA_<slug>_components.tsv, with the three
    single surprisal predictors of models A1 to A3. B: the context parts of
    the model's scores (every draw they hold) and the closed/open code.
    """
    frame = design_frame(raw)
    if decomposition == "A":
        results = repo_root() / "results" if results is None else results
        path = results / f"decompA_{slug}_components.tsv"
        components = pd.read_csv(path, sep="\t")
        frame = attach(frame, components, [*PREDICTORS["A"], *SURPRISAL_MODELS.values()])
        return frame, {"model": slug, "components": path.name, "sha256": sha256_file(path)}
    parts, manifest = score.read_parts(slug)
    labels = lists.analysable_labels(raw).reindex(parts["item"])
    if labels.isna().any():
        raise ValueError("a scored target has no closed/open label")
    parts = parts.assign(closed=np.where(labels.to_numpy() == "closed", 0.5, -0.5))
    frame = attach(attach(frame, parts, PREDICTORS["B"]), parts, ["closed"], centre=False)
    return frame, {"model": slug, "scores_sha256": manifest["output"]["sha256"],
                   "draws_used": dict(manifest["used_draws"])}


def model_terms(decomposition: str) -> tuple[list, list]:
    """Fixed and random specifications of the primary model, for lmm.build_design."""
    fixed = [*PREDICTORS[decomposition], *EXTRA_FIXED[decomposition], "baseline",
             *lmm.expand_interaction(lmm.AF_INTERACTION)]
    random = [("1", "subj_nr"), *[(name, "subj_nr") for name in SLOPES[decomposition]],
              *[(name, "subj_nr") for name in lmm.AF_SUBJECT_SLOPES], ("1", "item")]
    return fixed, random


def build(frame: pd.DataFrame, decomposition: str, response: np.ndarray | None = None) -> lmm.Design:
    fixed, random = model_terms(decomposition)
    y = np.zeros(len(frame)) if response is None else np.asarray(response, dtype=float)
    return lmm.build_design(frame.assign(_y=y), "_y", fixed, random)


def true_theta(term_names: Sequence[str], reference: Mapping, slope_theta: float | None = None) -> np.ndarray:
    """Variance parameters assumed true: the baseline's for its terms, the surprisal slope's for new slopes."""
    slope = reference["slope_theta_per_bit"] if slope_theta is None else slope_theta
    return np.array([reference["theta"].get(name, slope) for name in term_names], dtype=float)


def true_beta(xnames: Sequence[str], reference: Mapping, effects: Mapping[str, float]) -> np.ndarray:
    """Fixed effects assumed true: the scenario's for the predictors, the baseline's for the controls, else 0."""
    return np.array([effects.get(name, reference["beta"].get(name, 0.0)) for name in xnames], dtype=float)


# ---------------------------------------------------------------------------
# Analytic precision
# ---------------------------------------------------------------------------

def covariance(design: lmm.Design, theta: Sequence[float], sigma2: float, seed: int = 0) -> np.ndarray:
    """Cov(beta) = sigma2 (X' V0^-1 X)^-1 at known variance parameters.

    The engine's estimates at a fixed theta give sigma2_hat (X' V0^-1 X)^-1
    for whatever response it is handed, so any response serves; a random one
    keeps the residual sum of squares away from zero.
    """
    y = np.random.default_rng(seed).normal(size=len(design.y))
    model = lmm.LinearMixedModel(y, design.X, design.terms, design.xnames)
    fit = model.estimates(np.asarray(theta, dtype=float))
    return fit.cov_beta / fit.sigma2 * float(sigma2)


def weights(xnames: Sequence[str], contrast: Mapping[str, float]) -> np.ndarray:
    w = np.zeros(len(xnames))
    for name, value in contrast.items():
        w[list(xnames).index(name)] = value
    return w


def precision(cov: np.ndarray, xnames: Sequence[str], decomposition: str, b_star: float) -> dict:
    """Standard errors and minimal detectable effects of the predictors' slopes and of the contrasts."""
    out = {}
    targets = {name: {name: 1.0} for name in PREDICTORS[decomposition]} | CONTRASTS[decomposition]
    for name, contrast in targets.items():
        w = weights(xnames, contrast)
        se = float(math.sqrt(w @ cov @ w))
        out[name] = {"se": se, "mde80": POWER80 * se, "se_over_b_star": se / b_star,
                     "mde80_over_b_star": POWER80 * se / b_star}
    return out


# ---------------------------------------------------------------------------
# Model A5: the structural predictors next to surprisal
# ---------------------------------------------------------------------------

def load_direct_frame(slug: str = "gpt2", raw: Path | None = None, results: Path | None = None) -> pd.DataFrame:
    """The trial frame of model A5: S_full in bits and the structural predictors in standard deviations.

    The predictors are standardised over the analysable targets exactly as in
    the surprisal regression (a missing semantic distance at the mean) and,
    like S_full, centred over the trials.
    """
    frame, _ = load_frame("A", slug, raw, results)
    predictors, _ = features.read_predictors(raw)
    z, _, _ = features.standardise(predictors[list(DIRECT)].to_numpy(dtype=float))
    by_item = pd.DataFrame(z, columns=list(DIRECT)).assign(item=predictors["item"].to_numpy())
    return attach(frame, by_item, DIRECT)


def direct_terms() -> tuple[list, list]:
    """Fixed and random specifications of model A5, for lmm.build_design."""
    fixed = ["S_full", *DIRECT, "baseline", *lmm.expand_interaction(lmm.AF_INTERACTION)]
    random = [("1", "subj_nr"), ("S_full", "subj_nr"), *[(name, "subj_nr") for name in DIRECT],
              *[(name, "subj_nr") for name in lmm.AF_SUBJECT_SLOPES], ("1", "item")]
    return fixed, random


def direct_precision(frame: pd.DataFrame, reference: Mapping) -> dict:
    """Standard errors of the slopes of model A5, by the normal approximation only.

    The slope of a structural predictor is in microvolts per standard
    deviation of the predictor and is compared with the surprisal effect per
    standard deviation of S_full, b_star times that SD. Its by-participant
    SD is taken to be that of the surprisal slope per standard deviation.
    """
    fixed, random = direct_terms()
    design = lmm.build_design(frame.assign(_y=0.0), "_y", fixed, random)
    assumed = {**reference["theta"], "(0+S_full|subj_nr)": reference["slope_theta_per_bit"],
               **{f"(0+{name}|subj_nr)": reference["slope_theta_per_sd"] for name in DIRECT}}
    theta = np.array([assumed[name] for name in design.term_names], dtype=float)
    cov = covariance(design, theta, reference["sigma2"])
    sd_full = float(np.std(frame["S_full"].to_numpy(), ddof=1))
    effect = reference["b_star"] * sd_full
    out = {"sd_S_full_bits": sd_full, "surprisal_effect_per_sd": effect, "precision": {}}
    for name in ("S_full", *DIRECT):
        se = float(math.sqrt(cov[design.xnames.index(name), design.xnames.index(name)]))
        unit = reference["b_star"] if name == "S_full" else effect
        out["precision"][name] = {"se": se, "se_over_surprisal_effect": se / unit,
                                  "mde80_over_surprisal_effect": POWER80 * se / unit}
    return out


# ---------------------------------------------------------------------------
# Decision categories of the analysis plan
# ---------------------------------------------------------------------------

def sign_of(estimate, se):
    """+1 or -1 when the 95% interval excludes zero on that side, else 0 (arrays allowed)."""
    estimate, se = np.asarray(estimate, dtype=float), np.asarray(se, dtype=float)
    return np.where(estimate - Z95 * se > 0, 1, np.where(estimate + Z95 * se < 0, -1, 0))


def category_b(beta_order, se_order, delta, se_delta):
    """Decomposition B: B-A one number is enough, B-B bag-like, B-C partial, B-D order-weighted, B-E inconclusive.

    'other' is a slope of I_order that is reliably negative without Delta
    being reliably positive or negative in the planned sense: more order
    information going with a more negative N400, which no row of the plan's
    table foresees.
    """
    return category_b_from_signs(sign_of(beta_order, se_order), sign_of(delta, se_delta))


def category_b_from_signs(order, delta):
    """category_b from the signs of the two intervals: +1 or -1 when an interval excludes zero on that side, else 0."""
    o, d = np.asarray(order), np.asarray(delta)
    out = np.full(np.shape(o), "other", dtype=object)
    out[(d == 0) & (o == 0)] = "B-E"
    out[(d == 0) & (o > 0)] = "B-A"
    out[(d < 0) & (o == 0)] = "B-B"
    out[(d < 0) & (o > 0)] = "B-C"
    out[d > 0] = "B-D"
    return out if out.shape else str(out)


def category_a(b_syntax, se_syntax, b_semantic, se_semantic, b_resid, se_resid,
               c_syntax, se_c_syntax, c_semantic, se_c_semantic):
    """Decomposition A: A-i surprisal as such, A-ii structure-weighted, A-iii structure-only, A-iv inconclusive.

    A-iii (the residual's interval contains zero and a structural part is
    reliably negative) is checked first, then A-ii (a structural part is
    reliably negative and reliably more negative per bit than the residual),
    then A-i (the residual is reliably negative and neither contrast differs
    from zero). Everything else is A-iv, including a structural part that
    counts reliably less per bit than the residual.
    """
    s_syn, s_sem, s_res = sign_of(b_syntax, se_syntax), sign_of(b_semantic, se_semantic), sign_of(b_resid, se_resid)
    d_syn, d_sem = sign_of(c_syntax, se_c_syntax), sign_of(c_semantic, se_c_semantic)
    out = np.full(np.shape(s_res), "A-iv", dtype=object)
    out[(s_res < 0) & (d_syn == 0) & (d_sem == 0)] = "A-i"
    out[((s_syn < 0) & (d_syn < 0)) | ((s_sem < 0) & (d_sem < 0))] = "A-ii"
    out[(s_res == 0) & ((s_syn < 0) | (s_sem < 0))] = "A-iii"
    return out if out.shape else str(out)


def classify(decomposition: str, estimates: Mapping[str, np.ndarray], ses: Mapping[str, np.ndarray]):
    """Categories from estimates and standard errors of the predictors' slopes and the contrasts."""
    if decomposition == "B":
        return category_b(estimates["I_order"], ses["I_order"], estimates["Delta"], ses["Delta"])
    return category_a(estimates["S_syntax"], ses["S_syntax"], estimates["S_semantic"], ses["S_semantic"],
                      estimates["S_resid"], ses["S_resid"],
                      estimates["syntax_minus_resid"], ses["syntax_minus_resid"],
                      estimates["semantic_minus_resid"], ses["semantic_minus_resid"])


def scenarios(b_star: float) -> dict[str, dict[str, dict[str, float]]]:
    b = float(b_star)
    return {
        "A": {
            "A-1": {"S_syntax": -b, "S_semantic": -b, "S_resid": -b},
            "A-2": {"S_syntax": -2 * b, "S_semantic": -2 * b, "S_resid": -b},
            "A-3": {"S_syntax": -b, "S_semantic": -b, "S_resid": 0.0},
        },
        "B": {
            "B-1": {"S_ctrl": -b, "I_bag": b, "I_order": b, "I_format": b},
            "B-2": {"S_ctrl": -b, "I_bag": b, "I_order": b / 2, "I_format": b},
            "B-3": {"S_ctrl": -b, "I_bag": b, "I_order": 0.0, "I_format": b},
        },
    }


def outcome_probabilities(decomposition: str, effects: Mapping[str, float], cov: np.ndarray,
                          xnames: Sequence[str], n_draws: int = 200_000, seed: int = 0) -> dict[str, float]:
    """How often each category is reached when the estimates are normal around the scenario's effects."""
    names = PREDICTORS[decomposition]
    index = [list(xnames).index(name) for name in names]
    sub = cov[np.ix_(index, index)]
    mean = np.array([effects.get(name, 0.0) for name in names])
    draws = np.random.default_rng(seed).multivariate_normal(mean, sub, size=n_draws)
    estimates = {name: draws[:, j] for j, name in enumerate(names)}
    ses = {name: math.sqrt(sub[j, j]) for j, name in enumerate(names)}
    for cname, contrast in CONTRASTS[decomposition].items():
        w = np.array([contrast.get(name, 0.0) for name in names])
        estimates[cname] = draws @ w
        ses[cname] = math.sqrt(w @ sub @ w)
    found = pd.Series(classify(decomposition, estimates, ses)).value_counts(normalize=True)
    return {name: float(found.get(name, 0.0)) for name in CATEGORIES[decomposition]}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_response(design: lmm.Design, beta: np.ndarray, theta: np.ndarray, sigma2: float,
                      rng: np.random.Generator) -> np.ndarray:
    """A response drawn from the model: fixed effects, one draw of every random effect, and noise."""
    sigma = math.sqrt(sigma2)
    y = design.X @ beta + rng.normal(0.0, sigma, size=len(design.y))
    for term, t in zip(design.terms, theta, strict=True):
        if t > 0:
            y = y + term.values * rng.normal(0.0, t * sigma, size=term.nlevels)[term.codes]
    return y


def refit(design: lmm.Design, y: np.ndarray, theta0: np.ndarray, decomposition: str) -> dict:
    """Fit the primary model to a simulated response; estimates, standard errors and the category."""
    model = lmm.LinearMixedModel(y, design.X, design.terms, design.xnames)
    fit = model.fit(theta0=theta0)
    estimates, ses = {}, {}
    targets = {name: {name: 1.0} for name in PREDICTORS[decomposition]} | CONTRASTS[decomposition]
    for name, contrast in targets.items():
        w = weights(design.xnames, contrast)
        estimates[name] = float(w @ fit.beta)
        ses[name] = float(math.sqrt(w @ fit.cov_beta @ w))
    return {"estimates": estimates, "ses": ses, "category": str(classify(decomposition, estimates, ses)),
            "converged": bool(fit.converged)}


def surprisal_chi2(frame: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    """Chi-squared of the single surprisal term of models A1 to A3 against the baseline, for one response."""
    data_frame = frame.assign(N400=y)
    base = lmm.LinearMixedModel.from_design(lmm.af_design(data_frame, surprisal=False)).fit()
    out = {}
    for label, column in SURPRISAL_MODELS.items():
        fit = lmm.LinearMixedModel.from_design(lmm.af_design(data_frame, predictor=column)).fit()
        out[label] = float(base.deviance - fit.deviance)
    out["drop_A1_A2"] = out["A1"] - out["A2"]
    out["drop_A1_A3"] = out["A1"] - out["A3"]
    return out


def simulate(frame: pd.DataFrame, decomposition: str, effects: Mapping[str, float], reference: Mapping,
             reps: int | Sequence[int], seed: Sequence[int], chi2: bool = False) -> list[dict]:
    """Simulated data sets for one scenario, each refitted.

    reps is a number of replicates or the replicate numbers to run; the random
    numbers of a replicate depend only on seed and its number, so replicates
    can be run in any order and in separate processes.
    """
    design = build(frame, decomposition)
    theta = true_theta(design.term_names, reference)
    beta = true_beta(design.xnames, reference, effects)
    records = []
    for rep in (range(reps) if isinstance(reps, int) else reps):
        rng = np.random.default_rng([*seed, int(rep)])
        y = simulate_response(design, beta, theta, reference["sigma2"], rng)
        record = {"rep": int(rep), **refit(design, y, theta, decomposition)}
        if chi2:
            record["chi2"] = surprisal_chi2(frame, y)
        records.append(record)
    return records


def simulate_parallel(frame: pd.DataFrame, decomposition: str, effects: Mapping[str, float], reference: Mapping,
                      n_rep: int, seed: Sequence[int], chi2: bool = False, jobs: int = 1) -> list[dict]:
    """simulate() with the replicates spread over jobs processes; the result does not depend on jobs."""
    if jobs <= 1 or n_rep < 2 * jobs:
        return simulate(frame, decomposition, effects, reference, n_rep, seed, chi2)
    chunks = [list(range(start, n_rep, jobs)) for start in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(simulate, frame, decomposition, dict(effects), dict(reference), chunk, list(seed),
                               chi2) for chunk in chunks]
        records = [record for future in futures for record in future.result()]
    return sorted(records, key=lambda record: record["rep"])


def truth(decomposition: str, effects: Mapping[str, float]) -> dict[str, float]:
    """The true value of every slope and contrast under a scenario."""
    out = {name: float(effects.get(name, 0.0)) for name in PREDICTORS[decomposition]}
    for cname, contrast in CONTRASTS[decomposition].items():
        out[cname] = float(sum(weight * out[name] for name, weight in contrast.items()))
    return out


def summarise_simulation(records: Sequence[Mapping], decomposition: str,
                         effects: Mapping[str, float] | None = None) -> dict:
    names = list(records[0]["estimates"])
    est = pd.DataFrame([r["estimates"] for r in records])
    ses = pd.DataFrame([r["ses"] for r in records])
    cats = pd.Series([r["category"] for r in records]).value_counts(normalize=True)
    out = {
        "n_rep": int(len(records)),
        "n_converged": int(sum(r["converged"] for r in records)),
        "mean_estimate": {n: float(est[n].mean()) for n in names},
        "sd_of_estimates": {n: float(est[n].std(ddof=1)) for n in names},
        "mean_reported_se": {n: float(ses[n].mean()) for n in names},
        "categories": {name: float(cats.get(name, 0.0)) for name in CATEGORIES[decomposition]},
        "first_replicate": {"rep": int(records[0]["rep"]), "estimates": dict(records[0]["estimates"]),
                            "category": records[0]["category"]},
    }
    if effects is not None:
        true = truth(decomposition, effects)
        out["interval_coverage"] = {n: float(((est[n] - true[n]).abs() <= Z95 * ses[n]).mean()) for n in names}
    if "chi2" in records[0]:
        chi = pd.DataFrame([r["chi2"] for r in records])
        out["chi2_mean"] = {c: float(chi[c].mean()) for c in chi.columns}
        out["chi2_sd"] = {c: float(chi[c].std(ddof=1)) for c in chi.columns}
        out["share_of_positive_drops"] = {c: float((chi[c] > 0).mean()) for c in ("drop_A1_A2", "drop_A1_A3")}
    return out


def scenario_stream(seed: int, decomposition: str, number: int) -> list[int]:
    """The seed of one scenario's random numbers: the run's seed, the decomposition and the scenario's position."""
    return [int(seed), "AB".index(decomposition), int(number)]


def analyse(decomposition: str, frame: pd.DataFrame, reference: Mapping, n_rep: int = 200,
            seed: int = 20261110, jobs: int = 1, n_draws: int = 200_000) -> dict:
    """Precision, outcome probabilities and the simulation check of one decomposition's primary model."""
    design = build(frame, decomposition)
    theta = true_theta(design.term_names, reference)
    cov = covariance(design, theta, reference["sigma2"])
    out = {
        "decomposition": decomposition,
        "n_trials": int(len(frame)),
        "n_items": int(frame["item"].nunique()),
        "n_participants": int(frame["subj_nr"].nunique()),
        "predictor_sd_bits": {name: float(np.std(frame[name].to_numpy(), ddof=1))
                              for name in PREDICTORS[decomposition]},
        "assumed_theta": {name: float(value) for name, value in zip(design.term_names, theta, strict=True)},
        "precision": precision(cov, design.xnames, decomposition, reference["b_star"]),
        "n_rep": int(n_rep),
        "seed": int(seed),
        "n_draws": int(n_draws),
        "scenarios": {},
    }
    for number, (name, effects) in enumerate(scenarios(reference["b_star"])[decomposition].items()):
        stream = scenario_stream(seed, decomposition, number)
        analytic = outcome_probabilities(decomposition, effects, cov, design.xnames, n_draws,
                                         seed=np.random.SeedSequence(stream).generate_state(1)[0])
        records = simulate_parallel(frame, decomposition, effects, reference, n_rep, stream,
                                    chi2=decomposition == "A", jobs=jobs) if n_rep else []
        out["scenarios"][name] = {"effects": {k: float(v) for k, v in effects.items()}, "analytic": analytic}
        if records:
            out["scenarios"][name]["simulated"] = summarise_simulation(records, decomposition, effects)
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

TITLES = {"A": "Decomposition A: structural components (model A4)",
          "B": "Decomposition B: context parts"}
SCENARIO_NOTES = {
    "A-1": "every part counts like surprisal",
    "A-2": "the structural parts count double",
    "A-3": "only the structural parts count",
    "B-1": "every part counts like surprisal",
    "B-2": "order information counts half",
    "B-3": "order information does not count",
}


def _effects_in_b_star(effects: Mapping[str, float], b_star: float) -> str:
    return ", ".join(f"{name} {value / b_star:+.1f}" for name, value in effects.items())


def to_markdown(results: Mapping[str, Mapping]) -> str:
    """The report for results/design_analysis.md, from the dictionaries written by scripts/run_design_analysis.py."""
    reference = next(iter(results.values()))["reference"]
    b = reference["b_star"]
    lines = [
        "# Design analysis",
        "",
        "How precisely the planned N400 models can estimate what they are meant to estimate, worked out from the "
        "design alone and checked on simulated responses. The recorded N400 is not used anywhere. Every figure is "
        "in design_analysis_A.json and design_analysis_B.json; `make design-analysis` produces them and "
        "src/n400parts/design_analysis.py explains the method.",
        "",
        "## What is assumed",
        "",
        f"- b_star = {b:.4f} microvolts per bit, the size of a surprisal effect: the mean absolute surprisal "
        f"slope of the {reference['n_networks']} fully trained networks of the reproduction, each divided by the "
        f"SD of its surprisal in bits (range {reference['b_star_range'][0]:.4f} to "
        f"{reference['b_star_range'][1]:.4f}).",
        f"- By-participant SD of a slope: {reference['slope_sd_per_bit']:.4f} microvolts per bit, from the same "
        "fits.",
        f"- Residual variance {reference['sigma2']:.2f} and the variances of the other random effects: the "
        "baseline model of the reproduction (results/af2019_baseline.json).",
        "- The standard errors below take these variances as known. The simulation draws responses from the "
        "model and refits it with every variance estimated.",
        "- A negative slope means that more surprisal gives a more negative N400. The information terms of "
        "decomposition B reduce surprisal, so under a pure surprisal account their slopes are positive.",
    ]
    for key in ("A", "B"):
        if key not in results:
            continue
        res = results[key]
        cats = CATEGORIES[key]
        sds = ", ".join(f"{name} {value:.2f}" for name, value in res["predictor_sd_bits"].items())
        lines += ["", f"## {TITLES[key]}", ""]
        source = res["source"]
        if key == "B":
            used = source["draws_used"]
            lines.append(f"Scores of {source['model']} with {used['m_bag']} bag and {used['m_ctrl']} control draws "
                         f"per target. {res['n_trials']} trials, {res['n_items']} targets, "
                         f"{res['n_participants']} participants. SD of the predictors over the trials, in bits: "
                         f"{sds}.")
        else:
            lines.append(f"Components of {source['model']} surprisal ({source['components']}). {res['n_trials']} "
                         f"trials, {res['n_items']} targets, {res['n_participants']} participants. SD of the "
                         f"predictors over the trials, in bits: {sds}.")
        lines += ["", "| Quantity | Standard error, microvolts per bit | Standard error, in b_star | "
                  "Smallest effect detectable with 80% power, in b_star |", "|---|---|---|---|"]
        for name, p in res["precision"].items():
            lines.append(f"| {name} | {p['se']:.4f} | {p['se_over_b_star']:.2f} | {p['mde80_over_b_star']:.2f} |")
        simulated = all("simulated" in sc for sc in res["scenarios"].values())
        lines += ["", "Probability of each category of the decision table under three scenarios, by normal "
                  "approximation" + (f"; in brackets the share among {res['n_rep']} simulated data sets" if simulated
                                     else "") + ". Effects are in units of b_star.", "",
                  "| Scenario | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
        for name, sc in res["scenarios"].items():
            cells = [f"{sc['analytic'][c]:.2f}" + (f" ({sc['simulated']['categories'][c]:.2f})" if simulated else "")
                     for c in cats]
            lines.append(f"| {name}, {SCENARIO_NOTES[name]}: {_effects_in_b_star(sc['effects'], b)} | "
                         + " | ".join(cells) + " |")
        if simulated:
            lines += ["", "Simulation against the normal approximation, for the contrasts:", "",
                      "| Scenario | Contrast | Standard error assumed | SD of the simulated estimates | "
                      "Mean standard error reported by the fits | Share of 95% intervals that contain the truth |",
                      "|---|---|---|---|---|---|"]
            for name, sc in res["scenarios"].items():
                sim = sc["simulated"]
                for q in CONTRASTS[key]:
                    lines.append(f"| {name} | {q} | {res['precision'][q]['se']:.4f} | "
                                 f"{sim['sd_of_estimates'][q]:.4f} | {sim['mean_reported_se'][q]:.4f} | "
                                 f"{sim['interval_coverage'][q]:.2f} |")
        if simulated and key == "A":
            lines += ["", "Chi-squared of the single surprisal term of models A1 to A3 against the baseline in the "
                      "simulated data, mean (SD), and the share of data sets in which the chi-squared drops:", "",
                      "| Scenario | A1 | A2 | A3 | A1 - A2 | A1 - A3 | Share A1 > A2 | Share A1 > A3 |",
                      "|---|---|---|---|---|---|---|---|"]
            for name, sc in res["scenarios"].items():
                sim = sc["simulated"]
                m, sd, share = sim["chi2_mean"], sim["chi2_sd"], sim["share_of_positive_drops"]
                lines.append(f"| {name} | " + " | ".join(
                    f"{m[c]:.1f} ({sd[c]:.1f})" for c in ("A1", "A2", "A3", "drop_A1_A2", "drop_A1_A3"))
                    + f" | {share['drop_A1_A2']:.2f} | {share['drop_A1_A3']:.2f} |")
        if key == "A" and "direct" in res:
            direct = res["direct"]
            lines += ["", "### Model A5: the structural predictors next to surprisal", "",
                      "S_full in bits and the five structural predictors in standard deviations over the targets, "
                      "each with a by-participant slope; normal approximation only. The unit of comparison is the "
                      f"surprisal effect per standard deviation of S_full, b_star x {direct['sd_S_full_bits']:.2f} "
                      f"bits = {direct['surprisal_effect_per_sd']:.3f} microvolts (for S_full itself, b_star).", "",
                      "| Predictor | Standard error, microvolts per SD (per bit for S_full) | Standard error, in "
                      "surprisal effects | Smallest effect detectable with 80% power, in surprisal effects |",
                      "|---|---|---|---|"]
            for name, p in direct["precision"].items():
                lines.append(f"| {name} | {p['se']:.4f} | {p['se_over_surprisal_effect']:.2f} | "
                             f"{p['mde80_over_surprisal_effect']:.2f} |")
    lines.append("")
    return "\n".join(lines)
