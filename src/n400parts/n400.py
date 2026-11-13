"""The N400 models of the analysis plan (docs/analysis_plan.md, sections 6 and 7 with the amendments).

    python scripts/fit_n400.py gpt2 --recorded                 # the planned models on the recorded N400
    python scripts/fit_n400.py gpt2 --simulate B-2 --out DIR   # the same code on a simulated response

Every model is the model of Aurnhammer & Frank (2019) with its surprisal
term replaced, fitted by maximum likelihood (lmm.py):

    N400 ~ predictors + baseline + log_freq * nr_char * word_pos
           + (1 | subj) + one (0 + predictor | subj) per listed slope
           + (0 + baseline | subj) + (0 + log_freq | subj) + (0 + nr_char | subj) + (0 + word_pos | subj)
           + (1 | item)

Predictors in bits are centred over the analysable trials and not scaled;
the controls are z-scored as in the original analysis. A negative slope
means that more surprisal gives a more negative N400. Intervals are Wald 95%
intervals.

Decomposition A (section 6, amendments 3, 4 and 6)
    A1, A2, A3  one surprisal term: S_full, S_full_minus_syntax and
                S_full_minus_struct. The chi-squared of a term is the drop in
                deviance from the baseline without it (the slope and its
                by-participant variance, as in the original analysis). The
                drops A1 - A2 and A1 - A3 get a percentile interval from a
                bootstrap over sentences.
    A4          S_syntax, S_semantic and S_resid together, each with a
                by-participant slope: the three slopes, the contrasts
                syntax - resid and semantic - resid, and the category of the
                decision table.
    A5          S_full and the five structural predictors in standard
                deviations, each with a by-participant slope: the slopes, and
                likelihood-ratio tests of the four syntactic predictors
                together and of semantic distance (fixed effects removed,
                random effects unchanged), Holm-corrected over the two.

Decomposition B (section 7)
    S_ctrl, I_bag, I_order and I_format with the closed/open code; slopes by
    participant for S_ctrl, I_bag and I_order. Delta = beta_order - beta_bag
    with its interval, a likelihood-ratio test against the model in which
    I_bag and I_order share one coefficient (random effects unchanged), rho =
    beta_order / beta_bag with a delta-method interval when the interval of
    beta_bag excludes zero, and the category of the decision table. The
    split-half reliabilities of I_bag and I_order from the quality control
    are reported with the model; when one is below its target, the slopes of
    I_bag and I_order are also given divided by their reliability.

Positive control
    The original model with S_full in its four variants: with and without
    the word-probability correction, with and without BOS.

The sentence bootstrap
    Sentences are drawn with replacement, as many as there are. A sentence
    drawn more than once enters as separate sentences: its targets get item
    labels of their own and with them their own item effects. In every
    replicate the surprisal regression and its components are computed again
    from the drawn targets, and the baseline and A1 to A3 are refitted.

Robustness (section 7; decomposition A means the baseline and A1 to A4)
    R1  both decompositions from the uncorrected word probabilities
    R2  the trials of open-class targets only; the predictors are those of
        the main analysis, centred again over the remaining trials, and the
        closed/open code leaves the model of decomposition B
    R3  decomposition B with the bag mixture taken over the draws that are
        not the original order; targets whose draws are all the original
        order (one context word) are left out
    R4  every term that involves log frequency leaves the N400 model, fixed
        and random
    R5  decomposition A with the syntactic block reduced to the two
        dependency measures, and to the two constituency measures

Held-out comparison (section 7, secondary)
    Every participant x sentence block (a participant's analysable trials
    of one sentence) is put into one of ten folds at random. A model is
    fitted to nine folds and predicts the trials of the tenth: the fixed
    effects plus the predicted effects of the trial's participant and item
    (zero for a level the nine folds do not contain), with the estimated
    residual variance. The score is the Gaussian log density of a trial.
    The baseline holds the controls and a natural cubic spline of S_full
    with 4 degrees of freedom (knots at the minimum, the quartiles and the
    maximum of S_full over the targets) and a by-participant slope of
    S_full; each alternative adds one of I_order, I_bag, S_syntax and
    S_semantic with its by-participant slope. An alternative is compared
    with the baseline by the per-block sums of the score in a two-sided
    sign-flip test over the blocks, Holm-corrected over the four.
    With blocks as the unit every held-out word has been seen by other
    participants in the nine folds, and its predicted item effect already
    carries much of what a word-level predictor could add. The comparison
    is therefore run a second time with whole sentences as the unit, for
    the folds and for the test: no held-out word is then known to the model.

The functions take the response as a column of the trial frame, so the same
code runs on the recorded N400 and on a response simulated from a scenario of
the design analysis (simulated_response).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data, decompose, design, features, lists, lmm, score, wordprob
from . import design_analysis as da
from .fetch import repo_root

Z95 = da.Z95
SINGLE = da.SURPRISAL_MODELS
COMPONENTS_A = da.PREDICTORS["A"]
PARTS_B = da.PREDICTORS["B"]
SLOPES_B = da.SLOPES["B"]
DIRECT = da.DIRECT
SYNTACTIC = features.SYNTACTIC
SEMANTIC = features.SEMANTIC

N_BOOT = 200
NOT_DETERMINED = "not determined"  # the category of a model whose fit did not converge (amendment (10))
MIN_DRAWS = (features.BRIDGE_MIN_BAG_DRAWS, features.BRIDGE_MIN_CTRL_DRAWS)  # the extended design, amendment (2)
BOOT_SEED = 20261110
ITEM_STRIDE = 100_000  # a bootstrap copy's item label is copy * ITEM_STRIDE + item
RELIABILITY_TARGET = 0.98
TRIAL_COLUMNS = ["subj_nr", "sent_nr", "item", "N400", "baseline", "log_freq", "nr_char", "word_pos"]
DEPENDENCY = ("n_dependents", "head_distance")
CONSTITUENCY = ("depth", "closure")
SPLINE_DF = 4
SPLINE = [f"spline_{k}" for k in range(1, SPLINE_DF + 1)]
HELD_OUT_EXTRA = ("I_order", "I_bag", "S_syntax", "S_semantic")
HELD_OUT_UNITS = {"blocks": ("subj_nr", "sent_nr"), "sentences": ("sent_nr",)}
N_FOLDS = 10
FOLD_SEED = 20261110
N_FLIPS = 10_000
CONTROL_VARIANTS = {"corrected, BOS": ("full", True), "uncorrected, BOS": ("full", False),
                    "corrected, no BOS": ("full_nobos", True), "uncorrected, no BOS": ("full_nobos", False)}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass
class Inputs:
    """What the models are fitted to.

    trials    the analysable trials: TRIAL_COLUMNS, with the recorded N400
    targets   one row per target: item, sent_nr, the eight predictors in
              their original units, and S_full in bits
    parts     one row per target: item and the context parts in bits
    labels    closed/open label of every target, indexed by item
    control   the four S_full variants of the positive control, by item
    source    where the scores came from
    """

    trials: pd.DataFrame
    targets: pd.DataFrame
    parts: pd.DataFrame
    labels: pd.Series
    control: pd.DataFrame
    source: dict


def full_pass(draws: pd.DataFrame, cond: str, corrected: bool) -> pd.Series:
    """Surprisal in bits of every target in a whole-sentence condition (full or full_nobos), by item."""
    rows = draws[draws["cond"] == cond]
    if rows.empty or rows["item"].duplicated().any():
        raise ValueError(f"the scored table needs exactly one {cond} row per item")
    bits = wordprob.surprisal_bits(decompose.logprob(rows, corrected))
    return pd.Series(np.asarray(bits, dtype=float), index=rows["item"].to_numpy(), name="S_full").sort_index()


def quality_control(slug: str, used: Mapping[str, int], results: Path | None = None) -> dict | None:
    """What the models need from the quality control of a model's scores (scripts/run_qc.py), or None if it was not run.

    The split-half reliabilities of I_bag and I_order (amendment (2)) and
    whether mean I_bag and mean I_order are reliably positive (section 5: a
    model that fails is excluded from the inference of decomposition B).
    """
    results = repo_root() / "results" if results is None else results
    path = results / "qc" / f"{slug}_m{used['m_bag']}_{used['m_ctrl']}.json"
    if not path.is_file():
        return None
    found = json.loads(path.read_text(encoding="utf-8"))
    return {"file": f"results/qc/{path.name}",
            "reliability": {name: float(found["reliability"][name]["reliability"]) for name in ("I_bag", "I_order")},
            "means_positive": {name: bool(found["means_positive"][name]) for name in ("I_bag", "I_order")}}


def read_trials(raw: Path | None = None, blind: bool = True) -> pd.DataFrame:
    """The analysable trials (TRIAL_COLUMNS); with blind=True the N400 column is emptied at once."""
    trials = data.prepare_eeg(raw=raw)[TRIAL_COLUMNS].reset_index(drop=True)
    if blind:
        trials["N400"] = np.nan
    return trials


def load(slug: str = "gpt2", raw: Path | None = None, corrected: bool = True, blind: bool = True) -> Inputs:
    """The trials, the targets with their predictors and the context parts of a scored model.

    Unless blind=False is asked for, the recorded N400 is not kept: the
    column is empty and has to be filled with a simulated response before
    anything can be fitted. With blind=False the scores must come from the
    extended design and their quality control must have been run; both are
    checked before the EEG table is read.
    """
    parts, manifest = score.read_parts(slug, corrected=corrected)
    used = dict(manifest["used_draws"])
    checked = quality_control(slug, used)
    if not blind:
        if used["m_bag"] < MIN_DRAWS[0] or used["m_ctrl"] < MIN_DRAWS[1]:
            raise ValueError(f"the scores of {slug} hold {used['m_bag']} bag and {used['m_ctrl']} control draws per "
                             f"target; the N400 models need the extended design ({MIN_DRAWS[0]} and "
                             f"{MIN_DRAWS[1]}). Score it first (docs/laptop.md).")
        if checked is None:
            raise FileNotFoundError(f"no quality control for the scores of {slug}; run scripts/run_qc.py {slug} first")
    trials = read_trials(raw, blind)
    predictors, annotation = features.read_predictors(raw)
    draws, _ = score.read_scores(slug)
    targets = features.attach_response(predictors, parts.set_index("item")["S_full"])
    labels = lists.analysable_labels(raw).reindex(targets["item"])
    if labels.isna().any():
        raise ValueError("a target has no closed/open label")
    control = pd.DataFrame({name: full_pass(draws, cond, flag).reindex(targets["item"])
                            for name, (cond, flag) in CONTROL_VARIANTS.items()})
    control.insert(0, "item", targets["item"].to_numpy())
    source = {"model": slug, "revision": manifest.get("revision"), "scores_sha256": manifest["output"]["sha256"],
              "draws_used": used, "corrected": bool(corrected),
              "annotation_sha256": annotation["files"][features.FEATURES_FILE]["sha256"],
              "quality_control": checked}
    return Inputs(trials, targets, parts[["item", *PARTS_B]], labels, control.reset_index(drop=True), source)


def assemble(trials: pd.DataFrame, targets: pd.DataFrame, parts: pd.DataFrame | None = None,
             labels: pd.Series | None = None, blocks: Mapping[str, Sequence[str]] | None = None) -> pd.DataFrame:
    """The trial frame with every predictor of the models attached.

    The components of decomposition A are computed here from targets (the
    block regression of S_full, with other blocks than the planned ones if
    blocks is given), the structural predictors are standardised over the
    targets, and everything measured in bits or standard deviations is
    centred over the trials. With parts and labels the context parts and
    the closed/open code (+0.5 closed, -0.5 open) are attached as well.
    targets, parts and labels may cover more targets than the trials do.
    """
    components = features.components(features.block_regression(targets, "S_full", blocks))
    frame = da.attach(trials, components, [*COMPONENTS_A, *SINGLE.values()])
    z, _, _ = features.standardise(targets[list(DIRECT)].to_numpy(dtype=float))
    by_item = pd.DataFrame(z, columns=list(DIRECT)).assign(item=targets["item"].to_numpy())
    frame = da.attach(frame, by_item, DIRECT)
    if parts is not None:
        frame = da.attach(frame, parts, PARTS_B)
    if labels is not None:
        code = pd.DataFrame({"item": labels.index.to_numpy(),
                             "closed": np.where(labels.to_numpy() == "closed", 0.5, -0.5)})
        frame = da.attach(frame, code, ["closed"], centre=False)
    return frame


def simulated_response(frame: pd.DataFrame, scenario: str, reference: Mapping, seed: int) -> np.ndarray:
    """A response drawn from a scenario of the design analysis ('A-1' ... 'B-3'), or 'null' for no effect."""
    key = "B" if scenario.startswith("B") else "A"
    effects = {} if scenario == "null" else da.scenarios(reference["b_star"])[key][scenario]
    design = da.build(frame.drop(columns="N400", errors="ignore"), key)
    theta = da.true_theta(design.term_names, reference)
    beta = da.true_beta(design.xnames, reference, effects)
    return da.simulate_response(design, beta, theta, reference["sigma2"], np.random.default_rng([int(seed)]))


# ---------------------------------------------------------------------------
# Fitting and reading a model
# ---------------------------------------------------------------------------

def terms(predictors: Sequence[str], slopes: Sequence[str], extra: Sequence[str] = (),
          drop: Sequence[str] = ()) -> tuple[list, list]:
    """Fixed and random specifications for lmm.build_design.

    predictors and extra come before the controls; slopes are the predictors
    with a by-participant slope. Every control term that involves a name in
    drop is left out, fixed and random.
    """
    interaction = [combo for combo in lmm.expand_interaction(lmm.AF_INTERACTION) if not set(combo) & set(drop)]
    fixed = [*predictors, *extra, *[name for name in ("baseline",) if name not in drop], *interaction]
    random = [("1", "subj_nr"), *[(name, "subj_nr") for name in slopes],
              *[(name, "subj_nr") for name in lmm.AF_SUBJECT_SLOPES if name not in drop], ("1", "item")]
    return fixed, random


def fit_with_refit(model: lmm.LinearMixedModel, start: lmm.LMMFit | Mapping[str, float] | None = None) -> lmm.LMMFit:
    """Fit a model, from the values of an earlier fit if start is given (amendment (10)).

    A warm-started fit that does not converge is fitted again from the
    engine's default starting values; of the two, a converged fit is kept
    before one that did not converge, and then the lower deviance. The kept
    fit's messages say when this happened.
    """
    if start is None:
        return model.fit()
    warm = model.fit(theta0=lmm.warm_start(model.term_names, start, default=0.05))
    if warm.converged:
        return warm
    cold = model.fit()
    kept = min((warm, cold), key=lambda fit: (not fit.converged, fit.deviance))
    kept.messages["refit"] = "the warm-started fit did not converge; fitted again from the default starting values"
    return kept


def fit_model(frame: pd.DataFrame, predictors: Sequence[str], slopes: Sequence[str], extra: Sequence[str] = (),
              drop: Sequence[str] = (), response: str = "N400",
              start: lmm.LMMFit | Mapping[str, float] | None = None) -> lmm.LMMFit:
    """Fit one model; start gives starting values for the variance parameters it shares with an earlier fit."""
    fixed, random = terms(predictors, slopes, extra, drop)
    model = lmm.LinearMixedModel.from_design(lmm.build_design(frame, response, fixed, random))
    return fit_with_refit(model, start)


def linear(fit: lmm.LMMFit, weights: Mapping[str, float]) -> dict:
    """Estimate, standard error, z and 95% interval of a linear combination of fixed effects."""
    w = np.zeros(len(fit.xnames))
    for name, value in weights.items():
        w[fit.xnames.index(name)] = value
    estimate = float(w @ fit.beta)
    se = float(math.sqrt(w @ fit.cov_beta @ w))
    return {"estimate": estimate, "se": se, "z": estimate / se, "low": estimate - Z95 * se,
            "high": estimate + Z95 * se}


def slope(fit: lmm.LMMFit, name: str) -> dict:
    return linear(fit, {name: 1.0})


def ratio(fit: lmm.LMMFit, numerator: str, denominator: str) -> dict:
    """numerator / denominator of two fixed effects with a delta-method standard error and interval."""
    i, j = fit.xnames.index(numerator), fit.xnames.index(denominator)
    a, b = float(fit.beta[i]), float(fit.beta[j])
    rho = a / b
    variance = (fit.cov_beta[i, i] - 2 * rho * fit.cov_beta[i, j] + rho**2 * fit.cov_beta[j, j]) / b**2
    se = float(math.sqrt(variance))
    return {"estimate": rho, "se": se, "low": rho - Z95 * se, "high": rho + Z95 * se}


def likelihood_ratio(reduced: lmm.LMMFit, full: lmm.LMMFit, df: int) -> dict:
    """The likelihood-ratio test of a reduced model against the full one; converged is true when both fits converged."""
    chi2 = float(reduced.deviance - full.deviance)
    return {"chi2": chi2, "df": int(df), "p": float(stats.chi2.sf(max(chi2, 0.0), df)),
            "converged": bool(reduced.converged and full.converged)}


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values, by name."""
    ordered = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p_values[name]))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}


def record(fit: lmm.LMMFit) -> dict:
    """What is kept of every fit besides its estimates."""
    return {"deviance": float(fit.deviance), "sigma2": float(fit.sigma2), "nobs": int(fit.nobs),
            "converged": bool(fit.converged), "refitted": "refit" in fit.messages, "sd": fit.sd}


def excludes_zero(row: Mapping[str, float]) -> bool:
    return row["low"] > 0 or row["high"] < 0


# ---------------------------------------------------------------------------
# Decomposition A
# ---------------------------------------------------------------------------

def single_models(frame: pd.DataFrame, drop: Sequence[str] = (), response: str = "N400") -> tuple[dict, lmm.LMMFit]:
    """The baseline and A1 to A3: slope and chi-squared of each surprisal term, and the two drops."""
    base = fit_model(frame, [], [], drop=drop, response=response)
    out: dict = {"baseline": record(base)}
    for label, column in SINGLE.items():
        fit = fit_model(frame, [column], [column], drop=drop, response=response, start=base)
        out[label] = {"predictor": column, "sd_bits": float(np.std(frame[column].to_numpy(), ddof=1)),
                      **slope(fit, column), "chi2": float(base.deviance - fit.deviance), **record(fit)}
    out["drop_A1_A2"] = out["A1"]["chi2"] - out["A2"]["chi2"]
    out["drop_A1_A3"] = out["A1"]["chi2"] - out["A3"]["chi2"]
    return out, base


def component_model(frame: pd.DataFrame, drop: Sequence[str] = (), response: str = "N400",
                    start: lmm.LMMFit | None = None) -> dict:
    """A4: the three components together, their contrasts and the category."""
    fit = fit_model(frame, COMPONENTS_A, COMPONENTS_A, drop=drop, response=response, start=start)
    rows = {name: slope(fit, name) for name in COMPONENTS_A}
    rows |= {name: linear(fit, weights) for name, weights in da.CONTRASTS["A"].items()}
    category = da.classify("A", {k: v["estimate"] for k, v in rows.items()}, {k: v["se"] for k, v in rows.items()})
    return {"slopes": {name: rows[name] for name in COMPONENTS_A},
            "contrasts": {name: rows[name] for name in da.CONTRASTS["A"]},
            "category": str(category) if fit.converged else NOT_DETERMINED, **record(fit)}


def direct_model(frame: pd.DataFrame, drop: Sequence[str] = (), response: str = "N400",
                 start: lmm.LMMFit | None = None) -> dict:
    """A5: S_full and the structural predictors themselves; tests of the syntactic block and of semantic distance."""
    names = ["S_full", *DIRECT]
    full = fit_model(frame, names, names, drop=drop, response=response, start=start)
    tests = {}
    for block, members in (("syntactic", SYNTACTIC), ("semantic", SEMANTIC)):
        kept = [name for name in names if name not in members]
        reduced = fit_model(frame, kept, names, drop=drop, response=response, start=full)
        tests[block] = likelihood_ratio(reduced, full, len(members))
    adjusted = holm({block: test["p"] for block, test in tests.items()})
    for block in tests:
        tests[block]["p_holm"] = adjusted[block]
    return {"slopes": {name: slope(full, name) for name in names}, "tests": tests, **record(full)}


def resample(trials: pd.DataFrame, targets: pd.DataFrame, drawn: Sequence[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The trials and the targets of the drawn sentences, every copy of a sentence with item labels of its own.

    drawn lists sentence numbers, one per draw. The copy number replaces the
    sentence number in both tables.
    """
    by_target = targets.groupby("sent_nr").indices
    by_trial = trials.groupby("sent_nr").indices
    out = []
    for table, groups in ((trials, by_trial), (targets, by_target)):
        index = np.concatenate([groups.get(sent, np.empty(0, dtype=np.int64)) for sent in drawn]).astype(np.int64)
        copy = np.repeat(np.arange(len(drawn)), [len(groups.get(sent, ())) for sent in drawn])
        new = table.iloc[index].reset_index(drop=True)
        new["item"] = copy * ITEM_STRIDE + new["item"].to_numpy()
        new["sent_nr"] = copy
        out.append(new)
    return out[0], out[1]


def bootstrap_replicates(trials: pd.DataFrame, targets: pd.DataFrame, reps: Sequence[int], seed: int,
                         response: str = "N400") -> list[dict]:
    """The chi-squared of A1 to A3 and the two drops in the given replicates of the sentence bootstrap."""
    sentences = np.sort(targets["sent_nr"].unique())
    records = []
    for rep in reps:
        rng = np.random.default_rng([int(seed), int(rep)])
        drawn = sentences[rng.integers(0, len(sentences), size=len(sentences))]
        new_trials, new_targets = resample(trials, targets, drawn)
        frame = assemble(new_trials, new_targets)
        found, _ = single_models(frame, response=response)
        converged = found["baseline"]["converged"] and all(found[label]["converged"] for label in SINGLE)
        records.append({"rep": int(rep), **{label: found[label]["chi2"] for label in SINGLE},
                        "drop_A1_A2": found["drop_A1_A2"], "drop_A1_A3": found["drop_A1_A3"],
                        "converged": bool(converged)})
    return records


def spread(function: Callable[..., list[dict]], n: int, jobs: int, *args) -> list[dict]:
    """function(*args[:-k], replicate numbers, ...) over n replicates in jobs processes.

    function takes the replicate numbers as the argument after the two data
    tables, as bootstrap_replicates does; the result does not depend on jobs.
    """
    head, tail = args[:2], args[2:]
    if jobs <= 1 or n < 2 * jobs:
        return function(*head, list(range(n)), *tail)
    chunks = [list(range(start, n, jobs)) for start in range(jobs)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(function, *head, chunk, *tail) for chunk in chunks]
        records = [row for future in futures for row in future.result()]
    return sorted(records, key=lambda row: row["rep"])


def bootstrap_drops(trials: pd.DataFrame, targets: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                    jobs: int = 1, response: str = "N400") -> dict:
    """Percentile 95% intervals of the chi-squared drops A1 - A2 and A1 - A3 over the sentence bootstrap.

    A replicate in which one of the four fits did not converge is left out
    of the intervals and counted (amendment (10)).
    """
    records = pd.DataFrame(spread(bootstrap_replicates, n_boot, jobs, trials, targets, seed, response))
    used = records[records["converged"]]
    out: dict = {"n_boot": int(n_boot), "seed": int(seed), "n_used": int(len(used)),
                 "n_left_out": int(len(records) - len(used))}
    for name in ("drop_A1_A2", "drop_A1_A3"):
        values = used[name].to_numpy(dtype=float)
        if len(values) < 2:
            out[name] = None
            continue
        low, high = np.percentile(values, [2.5, 97.5])
        out[name] = {"low": float(low), "high": float(high), "mean": float(values.mean()),
                     "sd": float(values.std(ddof=1)), "share_positive": float((values > 0).mean())}
    return out


def decomposition_a(trials: pd.DataFrame, targets: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                    jobs: int = 1, drop: Sequence[str] = (), response: str = "N400", direct: bool = True) -> dict:
    """Every model of decomposition A on one set of trials and targets."""
    frame = assemble(trials, targets)
    out, base = single_models(frame, drop=drop, response=response)
    out["A4"] = component_model(frame, drop=drop, response=response, start=base)
    if direct:
        out["A5"] = direct_model(frame, drop=drop, response=response, start=base)
    if n_boot:
        out["bootstrap"] = bootstrap_drops(trials, targets, n_boot, seed, jobs, response)
    out["component_sd_bits"] = {name: float(np.std(frame[name].to_numpy(), ddof=1)) for name in COMPONENTS_A}
    return out


# ---------------------------------------------------------------------------
# Decomposition B
# ---------------------------------------------------------------------------

def context_model(frame: pd.DataFrame, drop: Sequence[str] = (), response: str = "N400", closed: bool = True,
                  reliabilities: Mapping[str, float] | None = None, start: lmm.LMMFit | None = None) -> dict:
    """The model of decomposition B: slopes, Delta, the shared-coefficient test, rho and the category."""
    extra = ["closed"] if closed else []
    full = fit_model(frame, PARTS_B, SLOPES_B, extra=extra, drop=drop, response=response, start=start)
    shared_frame = frame.assign(I_shared=frame["I_bag"] + frame["I_order"])
    shared = fit_model(shared_frame, ["S_ctrl", "I_shared", "I_format"], SLOPES_B, extra=extra, drop=drop,
                       response=response, start=full)
    slopes = {name: slope(full, name) for name in [*PARTS_B, *extra]}
    delta = linear(full, da.CONTRASTS["B"]["Delta"])
    out = {
        "slopes": slopes,
        "Delta": delta,
        "shared_coefficient_test": likelihood_ratio(shared, full, 1),
        "rho": ratio(full, "I_order", "I_bag") if excludes_zero(slopes["I_bag"]) else None,
        "category": str(da.category_b(slopes["I_order"]["estimate"], slopes["I_order"]["se"],
                                      delta["estimate"], delta["se"])) if full.converged else NOT_DETERMINED,
        "part_sd_bits": {name: float(np.std(frame[name].to_numpy(), ddof=1)) for name in PARTS_B},
        **record(full),
    }
    if reliabilities is not None:
        below = sorted(name for name, value in reliabilities.items() if value < RELIABILITY_TARGET)
        out["reliability"] = {**{name: float(value) for name, value in reliabilities.items()},
                              "target": RELIABILITY_TARGET, "below_target": below}
        if below:
            corrected = {name: slopes[name]["estimate"] / reliabilities[name] for name in ("I_bag", "I_order")}
            out["corrected_for_attenuation"] = {**corrected, "Delta": corrected["I_order"] - corrected["I_bag"]}
    return out


# ---------------------------------------------------------------------------
# Robustness variants
# ---------------------------------------------------------------------------

def blocks_with(syntactic: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The blocks of the surprisal regression with another syntactic block."""
    return {"surface": features.SURFACE, "syntactic": tuple(syntactic), "semantic": features.SEMANTIC}


def drop_original_order(draws: pd.DataFrame, bag: pd.DataFrame, ctrl: pd.DataFrame,
                        corrected: bool = True) -> pd.DataFrame:
    """The context parts with the bag mixture taken over the draws that are not the original order.

    Targets all of whose bag draws are the original order (targets with one
    context word) are left out.
    """
    other = bag[bag["is_identity"] == 0]
    keep = other["item"].unique()
    rows = draws[draws["item"].isin(keep) & ~((draws["cond"] == "bag") & (draws["is_identity"] == 1))]
    table = decompose.summarise(rows, other, ctrl[ctrl["item"].isin(keep)], corrected=corrected)
    return table[["item", *PARTS_B]]


def parts_without_original(slug: str, corrected: bool = True) -> pd.DataFrame:
    """drop_original_order for the committed scores of a model."""
    draws, manifest = score.read_scores(slug)
    depth = manifest["design_depth"]
    bag, ctrl, _ = design.read_design(m_bag=depth["m_bag"], m_ctrl=depth["m_ctrl"])
    return drop_original_order(draws, bag, ctrl, corrected)


def variant_models(trials: pd.DataFrame, targets: pd.DataFrame | None, parts: pd.DataFrame | None = None,
                   labels: pd.Series | None = None, drop: Sequence[str] = (),
                   blocks: Mapping[str, Sequence[str]] | None = None, response: str = "N400",
                   base_targets: pd.DataFrame | None = None) -> dict:
    """The models of one variant: decomposition A (baseline, A1 to A4) if targets is given, B if parts is.

    For a variant of decomposition B alone, base_targets supplies the
    targets the frame is assembled from.
    """
    frame = assemble(trials, targets if targets is not None else base_targets, parts, labels, blocks)
    out: dict = {"n_trials": int(len(frame)), "n_targets": int(frame["item"].nunique())}
    start = None
    if targets is not None:
        out["A"], start = single_models(frame, drop=drop, response=response)
        out["A"]["A4"] = component_model(frame, drop=drop, response=response, start=start)
    if parts is not None:
        out["B"] = context_model(frame, drop=drop, response=response, closed=labels is not None, start=start)
    return out


def robustness(inputs: Inputs, uncorrected_targets: pd.DataFrame, uncorrected_parts: pd.DataFrame,
               without_original: pd.DataFrame, response: str = "N400", decomposition_b: bool = True) -> dict:
    """R1 to R5 for the trials of inputs.

    uncorrected_targets and uncorrected_parts are the targets and context
    parts from the uncorrected word probabilities (load(..., corrected=
    False)); without_original is parts_without_original's table. With
    decomposition_b=False (a model excluded from the inference of
    decomposition B) only the models of decomposition A are fitted.
    """
    trials, targets, parts, labels = inputs.trials, inputs.targets, inputs.parts, inputs.labels
    use_parts, use_uncorrected = (parts, uncorrected_parts) if decomposition_b else (None, None)
    open_class = trials[trials["item"].isin(labels.index[labels == "open"])].reset_index(drop=True)
    out = {
        "R1": variant_models(trials, uncorrected_targets, use_uncorrected, labels, response=response),
        "R2": variant_models(open_class, targets, use_parts, None, response=response),
    }
    if decomposition_b:
        other_orders = trials[trials["item"].isin(without_original["item"])].reset_index(drop=True)
        out["R3"] = variant_models(other_orders, None, without_original, labels, response=response,
                                   base_targets=targets)
    out |= {
        "R4": variant_models(trials, targets, use_parts, labels, drop=("log_freq",), response=response),
        "R5_dependency": variant_models(trials, targets, blocks=blocks_with(DEPENDENCY), response=response),
        "R5_constituency": variant_models(trials, targets, blocks=blocks_with(CONSTITUENCY), response=response),
    }
    return out


# ---------------------------------------------------------------------------
# Held-out comparison
# ---------------------------------------------------------------------------

def spline_knots(values, df: int = SPLINE_DF) -> np.ndarray:
    """The minimum, df - 1 equally spaced quantiles and the maximum."""
    values = np.asarray(values, dtype=float)
    inner = np.quantile(values, np.linspace(0.0, 1.0, df + 1)[1:-1])
    return np.concatenate([[values.min()], inner, [values.max()]])


def natural_spline(x, knots) -> np.ndarray:
    """Basis of the natural cubic spline with these knots, without the constant: len(knots) - 1 columns.

    The first column is x. The others are cubic between the knots and linear
    beyond the outer two (Hastie, Tibshirani & Friedman, 2009, eq. 5.4).
    """
    x, knots = np.asarray(x, dtype=float), np.asarray(knots, dtype=float)
    if len(knots) < 3 or np.any(np.diff(knots) <= 0):
        raise ValueError("a natural spline needs at least three increasing knots")

    def d(k: int) -> np.ndarray:
        return (np.clip(x - knots[k], 0.0, None) ** 3 - np.clip(x - knots[-1], 0.0, None) ** 3) / (
            knots[-1] - knots[k])

    last = d(len(knots) - 2)
    return np.column_stack([x, *[d(k) - last for k in range(len(knots) - 2)]])


def fold_of_trials(trials: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = FOLD_SEED,
                   unit: Sequence[str] = ("subj_nr", "sent_nr")) -> np.ndarray:
    """The fold of every trial; all trials of a unit (by default a participant x sentence block) share a fold."""
    block = trials.groupby(list(unit), sort=True).ngroup().to_numpy()
    n_blocks = int(block.max()) + 1
    fold = np.empty(n_blocks, dtype=int)
    fold[np.random.default_rng(int(seed)).permutation(n_blocks)] = np.arange(n_blocks) % n_folds
    return fold[block]


def predict(fit: lmm.LMMFit, train: lmm.Design, test: lmm.Design) -> np.ndarray:
    """Predicted response of the test rows: fixed effects plus the predicted random effects of known levels."""
    mean = test.X @ fit.beta
    for known, new in zip(train.terms, test.terms, strict=True):
        effects = pd.Series(fit.ranef[known.name], index=known.levels).reindex(new.levels).fillna(0.0).to_numpy()
        mean = mean + effects[new.codes] * new.values
    return mean


def log_density(y: np.ndarray, mean: np.ndarray, sigma2: float) -> np.ndarray:
    return -0.5 * (math.log(2.0 * math.pi * sigma2) + (y - mean) ** 2 / sigma2)


def sign_flip(differences, n_flips: int = N_FLIPS, seed: int | Sequence[int] = 0) -> float:
    """Two-sided sign-flip p-value for the mean of the differences."""
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(differences.sum())
    count = 0
    for start in range(0, n_flips, 500):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(min(500, n_flips - start), len(differences)))
        count += int((np.abs(signs @ differences) >= observed * (1 - 1e-12)).sum())
    return (count + 1) / (n_flips + 1)


def held_out(trials: pd.DataFrame, targets: pd.DataFrame, parts: pd.DataFrame, n_folds: int = N_FOLDS,
             seed: int = FOLD_SEED, n_flips: int = N_FLIPS, response: str = "N400",
             unit: Sequence[str] = ("subj_nr", "sent_nr"), extra: Sequence[str] = HELD_OUT_EXTRA) -> dict:
    """Does a component improve the prediction of held-out trials beyond a flexible function of S_full?"""
    frame = assemble(trials, targets, parts)
    knots = spline_knots(targets["S_full"])
    basis = pd.DataFrame(natural_spline(targets["S_full"], knots), columns=SPLINE)
    frame = da.attach(frame, basis.assign(item=targets["item"].to_numpy()), SPLINE)
    frame[SPLINE] = frame[SPLINE] / frame[SPLINE].std(ddof=1)
    fold = fold_of_trials(frame, n_folds, seed, unit)
    models = {"baseline": (SPLINE, ["S_full"])}
    models |= {name: ([*SPLINE, name], ["S_full", name]) for name in extra}
    density = {name: np.empty(len(frame)) for name in models}
    previous: dict[str, lmm.LMMFit] = {}
    not_converged = 0
    for f in range(n_folds):
        train, test = frame[fold != f], frame[fold == f]
        for name, (predictors, slopes) in models.items():
            fixed, random = terms(predictors, slopes)
            known = lmm.build_design(train, response, fixed, random)
            model = lmm.LinearMixedModel.from_design(known)
            fit = fit_with_refit(model, previous.get(name, previous.get("baseline")))
            previous[name] = fit
            not_converged += not fit.converged
            new = lmm.build_design(test, response, fixed, random)
            density[name][fold == f] = log_density(new.y, predict(fit, known, new), fit.sigma2)
    block = frame.groupby(list(unit), sort=True).ngroup().to_numpy()
    out: dict = {"n_folds": int(n_folds), "seed": int(seed), "n_flips": int(n_flips),
                 "n_blocks": int(block.max()) + 1, "knots_bits": [float(k) for k in knots],
                 "n_fits": int(n_folds * len(models)), "n_not_converged": int(not_converged),
                 "baseline": {"log_density_per_trial": float(density["baseline"].mean())}}
    p_values = {}
    for number, name in enumerate(extra):
        gain = np.bincount(block, weights=density[name] - density["baseline"])
        p_values[name] = sign_flip(gain, n_flips, seed=[int(seed), number])
        out[name] = {"log_density_per_trial": float(density[name].mean()),
                     "gain_per_trial": float(gain.sum() / len(frame)), "gain_total": float(gain.sum()),
                     "share_of_blocks_better": float((gain > 0).mean()), "p": p_values[name]}
    for name, value in holm(p_values).items():
        out[name]["p_holm"] = value
    return out


def held_out_comparisons(trials: pd.DataFrame, targets: pd.DataFrame, parts: pd.DataFrame,
                         response: str = "N400", n_folds: int = N_FOLDS, n_flips: int = N_FLIPS,
                         extra: Sequence[str] = HELD_OUT_EXTRA) -> dict:
    """held_out with participant x sentence blocks as the unit, and with whole sentences.

    The Holm correction runs over the tests of one unit (amendment (11)).
    """
    return {name: held_out(trials, targets, parts, n_folds=n_folds, n_flips=n_flips, response=response, unit=unit,
                           extra=extra)
            for name, unit in HELD_OUT_UNITS.items()}


# ---------------------------------------------------------------------------
# Positive control
# ---------------------------------------------------------------------------

def positive_control(trials: pd.DataFrame, control: pd.DataFrame, response: str = "N400") -> dict:
    """The original model with each variant of S_full: slope per bit and per SD, z and chi-squared."""
    base = fit_model(trials, [], [], response=response)
    out = {}
    for name in [column for column in control.columns if column != "item"]:
        frame = da.attach(trials, control.rename(columns={name: "surp"}), ["surp"])
        fit = fit_model(frame, ["surp"], ["surp"], response=response, start=base)
        sd = float(np.std(frame["surp"].to_numpy(), ddof=1))
        row = slope(fit, "surp")
        out[name] = {"sd_bits": sd, **row, "estimate_per_sd": row["estimate"] * sd,
                     "chi2": float(base.deviance - fit.deviance),
                     "converged": bool(fit.converged and base.converged)}   # the chi-squared needs both fits
    return out


# ---------------------------------------------------------------------------
# Everything, and the report
# ---------------------------------------------------------------------------

def decomposition_b_excluded(inputs: Inputs) -> str | None:
    """Why the model is excluded from the inference of decomposition B (section 5), or None."""
    checked = inputs.source.get("quality_control")
    if checked is None or all(checked["means_positive"].values()):
        return None
    failed = [name for name, positive in checked["means_positive"].items() if not positive]
    return (f"the 95% interval of mean {' and of mean '.join(failed)} does not lie above zero "
            f"({checked['file']}), so the model is excluded from the inference of decomposition B (section 5)")


def analyse(inputs: Inputs, n_boot: int = N_BOOT, seed: int = BOOT_SEED, jobs: int = 1,
            reliabilities: Mapping[str, float] | None = None, response: str = "N400") -> dict:
    """Decomposition A, decomposition B and the positive control for one scored model.

    The reliabilities default to those of the quality control in the
    inputs' source.
    """
    frame = assemble(inputs.trials, inputs.targets, inputs.parts, inputs.labels)
    checked = inputs.source.get("quality_control")
    if reliabilities is None and checked is not None:
        reliabilities = checked["reliability"]
    excluded = decomposition_b_excluded(inputs)
    return {
        "source": inputs.source,
        "n_trials": int(len(inputs.trials)),
        "n_targets": int(len(inputs.targets)),
        "n_participants": int(inputs.trials["subj_nr"].nunique()),
        "A": decomposition_a(inputs.trials, inputs.targets, n_boot, seed, jobs, response=response),
        "B": ({"excluded": excluded} if excluded else
              context_model(frame, response=response, reliabilities=reliabilities)),
        "positive_control": positive_control(inputs.trials, inputs.control, response=response),
    }


def not_converged(results: Mapping) -> list[str]:
    """Where in analyse()'s result (and the robustness and held-out parts) a fit did not converge."""
    found: list[str] = []

    def walk(node, path: str) -> None:
        if not isinstance(node, Mapping):
            return
        if node.get("converged") is False:
            found.append(path)
        if node.get("n_not_converged"):
            found.append(f"{path} ({node['n_not_converged']} of {node['n_fits']} fits)")
        if node.get("n_left_out"):
            found.append(f"{path} ({node['n_left_out']} of {node['n_boot']} replicates left out)")
        for key, value in node.items():
            walk(value, f"{path}/{key}" if path else str(key))

    walk(results, "")
    return found


def _sign(row: Mapping[str, float]) -> int:
    return 1 if row["low"] > 0 else -1 if row["high"] < 0 else 0


STRUCTURAL = {"S_syntax": ("syntax_minus_resid", "the syntactic part"),
              "S_semantic": ("semantic_minus_resid", "the semantic part")}


def reading_of_a4(a4: Mapping) -> str:
    """The sentence that sections 6 and amendment (6) fix for the category of model A4."""
    category, slopes, contrasts = a4["category"], a4["slopes"], a4["contrasts"]
    if category == NOT_DETERMINED:
        return "No category: the fit did not converge (amendment (10))."
    if category == "A-i":
        return ("No detectable difference between the parts: the slope of the residual is reliably negative and both "
                "contrast intervals contain zero. This is not evidence that the parts count alike.")
    if category == "A-ii":
        parts = [label for name, (contrast, label) in STRUCTURAL.items()
                 if _sign(slopes[name]) < 0 and _sign(contrasts[contrast]) < 0]
        return f"Structure-weighted: {' and '.join(parts)} reliably counts more per bit than the residual."
    if category == "A-iii":
        parts = [label for name, (_, label) in STRUCTURAL.items() if _sign(slopes[name]) < 0]
        return (f"Structure-only: the interval of the residual's slope contains zero, and the slope of "
                f"{' and of '.join(parts)} is reliably negative.")
    less = [label for name, (contrast, label) in STRUCTURAL.items() if _sign(contrasts[contrast]) > 0]
    return "Inconclusive: no other row of the table applies." + (
        f" Direction: {' and '.join(less)} reliably counts less per bit than the residual." if less else "")


B_READINGS = {
    "B-A": "One number is enough: the slope of I_order is reliably positive and the interval of Delta contains zero.",
    "B-B": "Bag-like: Delta is reliably negative and the interval of the I_order slope contains zero.",
    "B-C": "Partial: Delta is reliably negative and the slope of I_order is reliably positive.",
    "B-D": "Order-weighted: Delta is reliably positive, so a bit of order information goes with a larger change in "
           "the N400 than a bit of bag information.",
    "B-E": "Inconclusive: the intervals of the I_order slope and of Delta both contain zero.",
    "other": "Not foreseen by the table of section 7 (amendment (6)): the slope of I_order is reliably negative and "
             "Delta is not reliably positive.",
    NOT_DETERMINED: "No category: the fit did not converge (amendment (10)).",
}


def p_text(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def reading_of_drop(interval: Mapping[str, float] | None, removed: str) -> str:
    """The sentence that section 6 and amendment (6) fix for a change in chi-squared and its interval."""
    if interval is None:
        return "Too few usable bootstrap replicates for an interval."
    if interval["low"] > 0:
        return f"Removing the {removed} part weakens the surprisal effect."
    if interval["high"] < 0:
        return (f"The interval lies below zero, which the plan does not foresee: the surprisal term fits better "
                f"without the {removed} part.")
    return "No detectable change: the interval contains zero. This is not evidence that the part plays no role."


def _row(name: str, row: Mapping[str, float]) -> str:
    return (f"| {name} | {row['estimate']:+.4f} | {row['se']:.4f} | {row['z']:+.2f} | "
            f"[{row['low']:+.4f}, {row['high']:+.4f}] |")


def to_markdown(results: Mapping, title: str) -> str:
    """A short report of analyse()'s result."""
    a, b = results["A"], results["B"]
    used = results["source"]["draws_used"]
    lines = [
        f"# {title}", "",
        f"{results['n_trials']} trials, {results['n_targets']} targets, {results['n_participants']} participants; "
        f"scores of {results['source']['model']} with {used['m_bag']} bag and {used['m_ctrl']} control draws per "
        "target. Slopes are in microvolts per bit unless a row says otherwise; a negative slope means that more "
        "surprisal gives a more negative N400. Intervals are 95% Wald intervals. Every figure is in the .json file "
        "of the same name.",
        "",
        ("Every fit converged." if not not_converged(results) else
         "These fits did not converge and have to be read with care: " + "; ".join(not_converged(results)) + "."),
        "", "## Decomposition A", "",
        "One surprisal term at a time (chi-squared against the baseline without surprisal):", "",
        "| Model | Predictor | SD, bits | Slope | SE | z | 95% interval | Chi-squared |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label in SINGLE:
        row = a[label]
        lines.append(f"| {label} | {row['predictor']} | {row['sd_bits']:.2f} | {row['estimate']:+.4f} | "
                     f"{row['se']:.4f} | {row['z']:+.2f} | [{row['low']:+.4f}, {row['high']:+.4f}] | "
                     f"{row['chi2']:.2f} |")
    lines += ["", "| Change in chi-squared | Value | Sentence-bootstrap 95% interval | Reading |", "|---|---|---|---|"]
    for name, label, removed in (("drop_A1_A2", "A1 - A2 (syntactic part removed)", "syntactic"),
                                 ("drop_A1_A3", "A1 - A3 (syntactic and semantic parts removed)", "structural")):
        boot = a.get("bootstrap", {}).get(name)
        interval = ("not computed" if "bootstrap" not in a else "fewer than two usable replicates" if boot is None
                    else f"[{boot['low']:+.2f}, {boot['high']:+.2f}]")
        reading = reading_of_drop(boot, removed) if "bootstrap" in a else ""
        lines.append(f"| {label} | {a[name]:+.2f} | {interval} | {reading} |")
    expected = results.get("design_expectation")
    if expected:
        lines += ["", f"The drops are expected to be positive even when every part counts like surprisal: in the "
                  f"design analysis (scenario {expected['scenario']}, {expected['n_rep']} simulated data sets) their "
                  f"means are {expected['drop_A1_A2']:+.2f} and {expected['drop_A1_A3']:+.2f}. A positive drop "
                  "alone does not show that the removed part counts more per bit than the rest."]
    lines += ["", f"A4, the components together. Category: **{a['A4']['category']}**. {reading_of_a4(a['A4'])}", "",
              "| Quantity | Estimate | SE | z | 95% interval |", "|---|---|---|---|---|"]
    lines += [_row(name, row) for name, row in {**a["A4"]["slopes"], **a["A4"]["contrasts"]}.items()]
    if "A5" in a:
        lines += ["", "A5, the structural predictors next to surprisal (microvolts per SD of the predictor; per "
                  "bit for S_full):", "", "| Predictor | Estimate | SE | z | 95% interval |", "|---|---|---|---|---|"]
        lines += [_row(name, row) for name, row in a["A5"]["slopes"].items()]
        lines += ["", "| Test | Chi-squared | df | p | p, Holm |", "|---|---|---|---|---|"]
        labels = {"syntactic": "the four syntactic predictors", "semantic": "semantic distance"}
        for block, test in a["A5"]["tests"].items():
            lines.append(f"| {labels.get(block, block)} | {test['chi2']:.2f} | {test['df']} | {p_text(test['p'])} | "
                         f"{p_text(test['p_holm'])} |")
        lines += ["", "The planned tests of A5 are these likelihood-ratio tests; the Wald intervals of single "
                  "predictors above are descriptive."]
    lines += _decomposition_b(b, results)
    lines += ["", "## Positive control", "",
              "The original model with the language model's S_full in place of the network surprisal:", "",
              "| Variant | SD, bits | Slope per bit | Slope per SD | z | Chi-squared |", "|---|---|---|---|---|---|"]
    for name, row in results["positive_control"].items():
        lines.append(f"| {name} | {row['sd_bits']:.2f} | {row['estimate']:+.4f} | {row['estimate_per_sd']:+.4f} | "
                     f"{row['z']:+.2f} | {row['chi2']:.2f} |")
    if "networks" in results:
        n = results["networks"]
        lines += ["", f"Next to them, the {n['n']} fully trained networks of the reproduction "
                  "(results/af2019_reproduction.tsv), with surprisal per SD:", "",
                  "| Network | Slope per SD | z | Chi-squared |", "|---|---|---|---|"]
        lines += [f"| {fit['network']} | {fit['b']:+.4f} | {fit['z']:+.2f} | {fit['chi2']:.2f} |" for fit in n["fits"]]
    lines += _robustness_and_held_out(results)
    lines.append("")
    return "\n".join(lines)


def _category_lines(results: Mapping) -> list[str]:
    """The category of decomposition B as section 7 and amendments (7) and (10) say to report it.

    The maximum-likelihood category stands alone until the Bayesian
    re-estimation has run, and when that fit is not usable. When the two
    categories differ, the more conservative one comes first.
    """
    b, model = results["B"], results["source"]["model"]
    ml = b["category"]
    bayes = results.get("bayes")
    where = f"results/n400_{model}_bayes.md"
    if not bayes:
        return [f"Category (maximum likelihood): **{ml}**. {B_READINGS.get(ml, '')}", "",
                f"The model is also re-estimated in a Bayesian model ({where}); if the two categories differ, the "
                "more conservative one comes first (amendment (7))."]
    if not bayes["usable"]:
        return [f"Category: **{ml}**. {B_READINGS.get(ml, '')}", "",
                "This is the maximum-likelihood category. The Bayesian re-estimation did not meet the convergence "
                f"criteria of amendment (10) and is not used ({where})."]
    posterior = (f"Delta {bayes['Delta']['mean']:+.4f}, 95% posterior interval [{bayes['Delta']['low']:+.4f}, "
                 f"{bayes['Delta']['high']:+.4f}]")
    if bayes["category"] == ml:
        return [f"Category: **{ml}**. {B_READINGS.get(ml, '')}", "",
                f"Maximum likelihood and the Bayesian re-estimation ({where}; {posterior}) give the same category."]
    first = bayes["category_reported_first"]
    return [f"Category: **{first}**. {B_READINGS.get(first, '')}", "",
            f"The two analyses differ, and amendment (7) puts the more conservative category first. Maximum "
            f"likelihood gives **{ml}** ({B_READINGS.get(ml, '')}); the Bayesian re-estimation ({where}; "
            f"{posterior}) gives **{bayes['category']}**."]


def _decomposition_b(b: Mapping, results: Mapping | None = None) -> list[str]:
    lines = ["", "## Decomposition B", ""]
    if "excluded" in b:
        return lines + [f"Not analysed: {b['excluded']}."]
    if results is None:
        lines.append(f"Category (maximum likelihood): **{b['category']}**. {B_READINGS.get(b['category'], '')}")
    else:
        lines += _category_lines(results)
        others = {name: row["B"]["category"] for name, row in results.get("robustness", {}).items()
                  if "B" in row and "category" in row["B"] and row["B"]["category"] != b["category"]}
        if others:
            lines += ["", "Robustness variants (maximum likelihood) with another category than the main "
                      f"maximum-likelihood fit ({b['category']}): "
                      + ", ".join(f"{name} ({category})" for name, category in others.items()) + "."]
    lines += ["", "Maximum-likelihood estimates:"]
    lines += ["", "| Quantity | Estimate | SE | z | 95% interval |", "|---|---|---|---|---|"]
    lines += [_row("closed (closed minus open, microvolts)" if name == "closed" else name, row)
              for name, row in b["slopes"].items()]
    lines.append(_row("Delta = I_order - I_bag", b["Delta"]))
    test = b["shared_coefficient_test"]
    lines += ["", f"Test against one shared coefficient for I_bag and I_order: chi-squared {test['chi2']:.2f}, "
              f"{test['df']} df, p = {test['p']:.4f}."]
    if b["rho"] is not None:
        lines.append(f"rho = beta_order / beta_bag = {b['rho']['estimate']:.3f}, 95% interval "
                     f"[{b['rho']['low']:.3f}, {b['rho']['high']:.3f}].")
    else:
        lines.append("rho is not reported: the interval of the I_bag slope contains zero.")
    if "reliability" in b:
        r = b["reliability"]
        lines += ["", f"Monte Carlo noise of the predictors (quality control): split-half reliability of I_bag "
                  f"{r['I_bag']:.4f} and of I_order {r['I_order']:.4f}; the target is {r['target']}."]
        if r["below_target"]:
            c = b["corrected_for_attenuation"]
            lines.append(f"{' and '.join(r['below_target'])} "
                         f"{'is' if len(r['below_target']) == 1 else 'are'} below the target. As a sensitivity "
                         "analysis, the slopes divided by the reliability of their predictor: I_bag "
                         f"{c['I_bag']:+.4f}, I_order {c['I_order']:+.4f}, Delta {c['Delta']:+.4f}.")
    return lines


def _robustness_and_held_out(results: Mapping) -> list[str]:
    a, b = results["A"], results["B"]
    lines: list[str] = []
    if "robustness" in results:
        lines += ["", "## Robustness", "",
                  "R1 uncorrected word probabilities; R2 open-class targets only; R3 bag mixture without the "
                  "original order; R4 no log-frequency terms; R5 syntactic block reduced to the dependency or the "
                  "constituency measures. All are reported; none replaces the main analysis. R4 shows how much a "
                  "conclusion leans on the frequency control and is not a second answer to question 2 (amendment "
                  "(7)).", "",
                  "| Variant | Trials | A4 category | beta_resid | A1 - A2 | A1 - A3 | B category (ML) | Delta | "
                  "95% interval of Delta |", "|---|---|---|---|---|---|---|---|---|"]
        rows = {"main": {"n_trials": results["n_trials"], "A": a, "B": b}, **results["robustness"]}
        for name, row in rows.items():
            left = (f"{row['A']['A4']['category']} | {row['A']['A4']['slopes']['S_resid']['estimate']:+.4f} | "
                    f"{row['A']['drop_A1_A2']:+.2f} | {row['A']['drop_A1_A3']:+.2f}" if "A" in row else "| | |")
            if "B" not in row:
                right = "| |"
            elif "excluded" in row["B"]:
                right = "excluded | |"
            else:
                right = (f"{row['B']['category']} | {row['B']['Delta']['estimate']:+.4f} | "
                         f"[{row['B']['Delta']['low']:+.4f}, {row['B']['Delta']['high']:+.4f}]")
            lines.append(f"| {name} | {row['n_trials']} | {left} | {right} |")
    if "held_out" in results:
        lines += ["", "## Held-out prediction", "",
                  "Baseline: the controls and a natural cubic spline of S_full with 4 degrees of freedom. Gain is "
                  "the Gaussian log density of the held-out trials under the model with one more predictor minus "
                  "that under the baseline; p from a sign-flip test over the units, Holm-corrected over the "
                  "predictors of one unit (amendment (11))."]
        units = {"blocks": "participant x sentence blocks (every held-out word is known from other participants)",
                 "sentences": "whole sentences (no held-out word is known)"}
        for key, h in results["held_out"].items():
            lines += ["", f"Held out: {units[key]}; {h['n_folds']} folds over {h['n_blocks']} units; baseline log "
                      f"density per trial {h['baseline']['log_density_per_trial']:.5f} nats.", "",
                      "| Added | Gain per trial, nats | Total gain, nats | Share of units that gain | p | p, Holm |",
                      "|---|---|---|---|---|---|"]
            for name in [name for name in HELD_OUT_EXTRA if name in h]:
                row = h[name]
                lines.append(f"| {name} | {row['gain_per_trial']:+.6f} | {row['gain_total']:+.2f} | "
                             f"{row['share_of_blocks_better']:.3f} | {row['p']:.4f} | {row['p_holm']:.4f} |")
    return lines
