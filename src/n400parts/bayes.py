"""Bayesian re-estimation of the model of decomposition B (analysis plan, section 7), with PyMC.

    python scripts/fit_bayes.py gpt2 --recorded     # in an environment with the "stats" extra

The model has the structure of n400.context_model: the same fixed effects
and the same independent random effects. Every parameter has a prior, and
the result is a posterior distribution instead of an estimate with a
standard error.

Priors (fixed here before any model of the N400 with the new predictors was
fitted; microvolts, and bits for the four parts)

    intercept                                      Normal(0, 5)
    slopes of S_ctrl, I_bag, I_order and I_format  Normal(0, 0.5) per bit
    other fixed effects                            Normal(0, 2) per unit of the predictor
    residual SD                                    HalfNormal(10)
    SD of the participant and the item intercepts  HalfNormal(2)
    SD of the by-participant slopes of the parts   HalfNormal(0.5) per bit
    SD of the by-participant slopes of the controls  HalfNormal(1)

In the reproduction a surprisal effect is about 0.06 microvolts per bit, the
residual SD about 3.5 and the largest random-effect SD about 0.7, so every
prior is wide against what it describes and none favours a sign.

Sampling: NUTS with 4 chains of 1,000 warm-up and 1,000 kept draws, target
acceptance 0.9, seed 20261110. A random effect is written as its SD times a
standard normal variable.

Reported: posterior mean, SD and 95% equal-tailed interval of every slope
and of Delta = beta_order - beta_bag, with split R-hat and effective sample
size (split chains without rank normalisation: R-hat as in Gelman et al.,
2013, and the effective sample size as Stan and ArviZ compute it); the
number of divergent transitions; and the category of the decision table of
section 7 read with these intervals in place of the Wald intervals.

Convergence (amendment (10) of the plan): the fit counts only when it has no
divergent transitions and, for every fixed effect, the residual SD and every
random-effect SD, an R-hat of at most 1.01 and an effective sample size of
at least 400. Otherwise it is run once more with 2,000 warm-up and 2,000
kept draws per chain and a target acceptance of 0.95. If that run fails as
well, the fit is reported as not usable and its category is not used.

PyMC is imported only when a model is built, so the rest of the package does
not need it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from . import design_analysis as da
from . import lmm, n400

PARTS = tuple(n400.PARTS_B)
PRIOR_SD = {"intercept": 5.0, "part": 0.5, "other": 2.0, "sigma": 10.0, "sd_intercept": 2.0,
            "sd_part_slope": 0.5, "sd_control_slope": 1.0}
DRAWS = 1000
TUNE = 1000
CHAINS = 4
TARGET_ACCEPT = 0.9
SEED = 20261110
MAX_RHAT = 1.01
MIN_ESS = 400
RETRY = {"draws": 2000, "tune": 2000, "target_accept": 0.95}
# from the one that claims least to the one that claims most, for the case that two analyses disagree
CONSERVATIVE_ORDER = ("B-E", "other", "B-A", "B-B", "B-C", "B-D")


def fixed_prior_sd(xnames: Sequence[str]) -> np.ndarray:
    """Prior SD of every fixed effect in the order of xnames."""
    return np.array([PRIOR_SD["intercept"] if name == "(Intercept)" else
                     PRIOR_SD["part"] if name in PARTS else PRIOR_SD["other"] for name in xnames])


def random_prior_sd(terms: Sequence[lmm.RandomTerm]) -> np.ndarray:
    """Prior scale of the SD of every random-effect term."""
    return np.array([PRIOR_SD["sd_intercept"] if term.covariate == "1" else
                     PRIOR_SD["sd_part_slope"] if term.covariate in PARTS else PRIOR_SD["sd_control_slope"]
                     for term in terms])


def build_model(design: lmm.Design):
    """The PyMC model of a design: variables beta (in the order of design.xnames), sigma, tau_k and z_k."""
    import pymc as pm

    with pm.Model() as model:
        beta = pm.Normal("beta", mu=0.0, sigma=fixed_prior_sd(design.xnames), shape=len(design.xnames))
        sigma = pm.HalfNormal("sigma", sigma=PRIOR_SD["sigma"])
        mean = pm.math.dot(design.X, beta)
        for k, (term, scale) in enumerate(zip(design.terms, random_prior_sd(design.terms), strict=True)):
            tau = pm.HalfNormal(f"tau_{k}", sigma=float(scale))
            z = pm.Normal(f"z_{k}", mu=0.0, sigma=1.0, shape=term.nlevels)
            mean = mean + tau * z[term.codes] * term.values
        pm.Normal("y", mu=mean, sigma=sigma, observed=design.y)
    return model


def sample(design: lmm.Design, draws: int = DRAWS, tune: int = TUNE, chains: int = CHAINS,
           seed: int = SEED, cores: int | None = None, target_accept: float = TARGET_ACCEPT) -> dict:
    """Posterior draws: beta (chains x draws x fixed effects), sigma and tau (chains x draws [x terms])."""
    import pymc as pm

    with build_model(design):
        found = pm.sample(draws=draws, tune=tune, chains=chains, cores=cores or chains, random_seed=seed,
                          target_accept=target_accept, progressbar=False)
    posterior = found.posterior
    tau = np.stack([np.asarray(posterior[f"tau_{k}"].values) for k in range(len(design.terms))], axis=-1)
    return {"beta": np.asarray(posterior["beta"].values), "sigma": np.asarray(posterior["sigma"].values),
            "tau": tau, "divergences": int(np.asarray(found.sample_stats["diverging"].values).sum())}


# ---------------------------------------------------------------------------
# Convergence measures
# ---------------------------------------------------------------------------

def split_chains(x: np.ndarray) -> np.ndarray:
    """Every chain cut into its two halves: (chains, draws) -> (2 * chains, draws // 2)."""
    x = np.asarray(x, dtype=float)
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, x.shape[1] - half:]], axis=0)


def rhat(x: np.ndarray) -> float:
    """Split R-hat of draws arranged as (chains, draws)."""
    x = split_chains(x)
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    between = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def ess(x: np.ndarray) -> float:
    """Effective sample size of draws arranged as (chains, draws), as Stan and ArviZ compute it for the mean.

    The chains are split in halves; the autocorrelations are combined over
    the chains, summed in pairs until a pair sum turns negative (Geyer's
    initial positive sequence, made monotone), and the even term of that
    pair is added when it is positive.
    """
    x = split_chains(x)
    m, n = x.shape
    if np.ptp(x) < 1e-10 * abs(np.max(x)):
        return float(m * n)
    centred = x - x.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred, n=2 * n, axis=1)
    acov = np.fft.irfft(spectrum * np.conj(spectrum), n=2 * n, axis=1)[:, :n] / n
    mean_var = acov[:, 0].mean() * n / (n - 1)
    var_plus = mean_var * (n - 1) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    rho = np.zeros(n)
    even, odd = 1.0, 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[0], rho[1] = even, odd
    t = 1
    while t < n - 3 and even + odd > 0.0:
        even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if even + odd >= 0:
            rho[t + 1], rho[t + 2] = even, odd
        t += 2
    max_t = t - 2
    if even > 0:
        rho[max_t + 1] = even
    t = 1
    while t <= max_t - 2:                    # the pair sums may not increase
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2.0
        t += 2
    tau = -1.0 + 2.0 * rho[:max_t + 1].sum() + rho[max_t + 1:max_t + 2].sum()
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def describe(x: np.ndarray) -> dict:
    """Posterior mean, SD, 95% equal-tailed interval, split R-hat and effective sample size of one quantity."""
    low, high = np.percentile(x, [2.5, 97.5])
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "low": float(low), "high": float(high),
            "rhat": rhat(x), "ess": ess(x)}


def interval_sign(row: Mapping[str, float]) -> int:
    return 1 if row["low"] > 0 else -1 if row["high"] < 0 else 0


def more_conservative(first: str, second: str) -> str:
    """Of two categories of decomposition B, the one that claims less.

    A category that was not determined (a fit that did not converge) gives
    way to the other one.
    """
    known = [category for category in (first, second) if category in CONSERVATIVE_ORDER]
    return min(known, key=CONSERVATIVE_ORDER.index) if known else n400.NOT_DETERMINED


# ---------------------------------------------------------------------------
# The model of decomposition B
# ---------------------------------------------------------------------------

def context_design(frame, response: str = "N400", closed: bool = True) -> lmm.Design:
    fixed, random = n400.terms(n400.PARTS_B, n400.SLOPES_B, extra=["closed"] if closed else [])
    return lmm.build_design(frame, response, fixed, random)


def diagnostics(draws: Mapping[str, np.ndarray], design: lmm.Design) -> dict:
    """R-hat and effective sample size of every fixed effect, the residual SD and every random-effect SD."""
    series = {name: draws["beta"][:, :, j] for j, name in enumerate(design.xnames)}
    series["sigma"] = draws["sigma"]
    series |= {f"SD {term.name}": draws["tau"][:, :, k] for k, term in enumerate(design.terms)}
    rhats = {name: rhat(x) for name, x in series.items()}
    sizes = {name: ess(x) for name, x in series.items()}
    worst_rhat = max(rhats, key=rhats.get)
    worst_ess = min(sizes, key=sizes.get)
    out = {
        "divergences": int(draws["divergences"]),
        "n_parameters": len(series),
        "max_rhat": float(rhats[worst_rhat]), "max_rhat_of": worst_rhat,
        "min_ess": float(sizes[worst_ess]), "min_ess_of": worst_ess,
        "criteria": {"divergences": 0, "max_rhat": MAX_RHAT, "min_ess": MIN_ESS},
    }
    out["converged"] = bool(out["divergences"] == 0 and out["max_rhat"] <= MAX_RHAT and out["min_ess"] >= MIN_ESS)
    return out


def summarise(draws: Mapping[str, np.ndarray], design: lmm.Design) -> dict:
    """Slopes, Delta, the category and the random-effect SDs from posterior draws of the model of decomposition B."""
    names = [name for name in design.xnames if name in PARTS or name == "closed"]
    beta = draws["beta"]
    slopes = {name: describe(beta[:, :, design.xnames.index(name)]) for name in names}
    delta = describe(beta[:, :, design.xnames.index("I_order")] - beta[:, :, design.xnames.index("I_bag")])
    category = da.category_b_from_signs(interval_sign(slopes["I_order"]), interval_sign(delta))
    check = diagnostics(draws, design)
    return {
        "slopes": slopes,
        "Delta": delta,
        "category": str(category),
        "sigma": describe(draws["sigma"]),
        "sd": {term.name: describe(draws["tau"][:, :, k]) for k, term in enumerate(design.terms)},
        "divergences": check["divergences"],
        "chains": int(beta.shape[0]),
        "draws_per_chain": int(beta.shape[1]),
        "max_rhat": check["max_rhat"],
        "min_ess": check["min_ess"],
        "diagnostics": check,
    }


def fit_context_model(frame, response: str = "N400", closed: bool = True, draws: int = DRAWS, tune: int = TUNE,
                      chains: int = CHAINS, seed: int = SEED, cores: int | None = None,
                      retry: Mapping[str, float] | None = RETRY) -> dict:
    """Sample the model of decomposition B for a trial frame of n400.assemble, check convergence and summarise it.

    A fit that fails the convergence criteria is run once more with the
    settings in retry (None: no second run). The summary is that of the
    last run; usable says whether it met the criteria, and attempts lists
    the settings and diagnostics of every run.
    """
    design = context_design(frame, response, closed)
    settings = {"tune": int(tune), "draws": int(draws), "chains": int(chains), "seed": int(seed),
                "target_accept": TARGET_ACCEPT}
    attempts = []
    while True:
        out = summarise(sample(design, settings["draws"], settings["tune"], chains, seed, cores,
                               settings["target_accept"]), design)
        attempts.append({"sampler": dict(settings), "diagnostics": out["diagnostics"]})
        if out["diagnostics"]["converged"] or retry is None or len(attempts) > 1:
            break
        settings = {**settings, **{key: retry[key] for key in ("draws", "tune", "target_accept")}}
    out["priors"] = dict(PRIOR_SD)
    out["sampler"] = dict(settings)
    out["attempts"] = attempts
    out["usable"] = bool(out["diagnostics"]["converged"])
    return out


def to_markdown(result: Mapping, title: str, maximum_likelihood: Mapping | None = None) -> str:
    lines = [
        f"# {title}", "",
        "The model of decomposition B with priors on every parameter (src/n400parts/bayes.py), sampled with "
        f"{result['chains']} chains of {result['draws_per_chain']} draws. Slopes in microvolts per bit; intervals are "
        "95% equal-tailed posterior intervals.", "",
        f"Category: **{result['category']}**. {n400.B_READINGS.get(result['category'], '')}", "",
        f"Divergent transitions: {result['divergences']}; largest R-hat "
        f"{result['max_rhat']:.3f} ({result['diagnostics']['max_rhat_of']}); smallest effective sample size "
        f"{result['min_ess']:.0f} ({result['diagnostics']['min_ess_of']}), over every fixed effect, the residual SD "
        "and every random-effect SD.", "",
        ("The fit meets the convergence criteria (no divergent transitions, R-hat at most "
         f"{MAX_RHAT}, effective sample size at least {MIN_ESS})" if result.get("usable", True) else
         f"**The fit does not meet the convergence criteria (no divergent transitions, R-hat at most {MAX_RHAT}, "
         f"effective sample size at least {MIN_ESS}) and is not used**")
        + (f" after {len(result['attempts'])} runs." if len(result.get("attempts", [])) > 1 else "."), "",
        "| Quantity | Posterior mean | Posterior SD | 95% interval | R-hat | Effective sample size |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in {**result["slopes"], "Delta = I_order - I_bag": result["Delta"]}.items():
        lines.append(f"| {name} | {row['mean']:+.4f} | {row['sd']:.4f} | [{row['low']:+.4f}, {row['high']:+.4f}] | "
                     f"{row['rhat']:.3f} | {row['ess']:.0f} |")
    if maximum_likelihood is not None:
        ml = maximum_likelihood
        first = more_conservative(result["category"], ml["category"])
        verdict = ("The Bayesian fit is not used, so the maximum-likelihood category stands." if not
                   result.get("usable", True) else "The two analyses give the same category." if
                   ml["category"] == result["category"] else
                   f"The two analyses differ; the more conservative category is {first}.")
        lines += ["", f"Maximum likelihood (results of scripts/fit_n400.py): category {ml['category']}, Delta "
                  f"{ml['Delta']['estimate']:+.4f} [{ml['Delta']['low']:+.4f}, {ml['Delta']['high']:+.4f}]. "
                  + verdict]
    lines.append("")
    return "\n".join(lines)
