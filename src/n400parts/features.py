"""Decomposition A: surprisal regressed on surface, syntactic and semantic predictors (no N400 involved).

    python scripts/fit_surprisal_features.py devarda   # the released GPT-2 small surprisal
    python scripts/fit_surprisal_features.py gpt2      # our own scores of a model
    python scripts/fit_bridge.py gpt2                  # the same predictors against I_order and I_bag

Predictors, one row per analysable target word, in three blocks
    surface    log_freq, nr_char, word_pos: the columns of data_EEG.csv as
               they stand. They are the three variables that the N400 models
               hold as controls, so the surface part of surprisal is an exact
               linear combination of those controls.
    syntactic  n_dependents and head_distance from the dependency parse,
               depth and closure from the constituency parse.
    semantic   semantic_distance.
    The parse features come from derived/annotation/features.tsv, which
    read_annotation() checks against the SHA-256, the row count and the
    column list in its manifest. Nothing here needs spaCy.

Standardising
    Every predictor is z-scored over the targets that enter the regression:
    (x - mean) / SD with the sample SD (ddof = 1). The coefficients are
    therefore in bits per standard deviation of the predictor. R-squared, its
    increments and the components do not depend on this scaling.

Missing semantic distance
    A target has no semantic distance when it has no vector or no earlier
    word of its sentence has one. The mean and the SD are taken over the
    targets that have a value, and the standardised value of the others is
    set to 0, that mean: the semantic term adds nothing for such a target,
    and the target stays in the regression for everything else. No indicator
    column is added, because with a handful of such targets it would fit
    them exactly and book their whole residual as semantic. Every fit
    reports how many targets the rule touched and which. A missing value in
    any other predictor is an error.

The block regression (block_regression)
    Ordinary least squares of the response on an intercept and all
    predictors: the coefficients with standard errors and 95% intervals from
    the t distribution (the textbook formulas, which treat the targets as
    independent with one error variance), variance inflation factors,
    R-squared, and for every block the R-squared lost when that block is
    left out of the full model. That is the block's increment when it is
    entered last, so the order of entry plays no role.

Components (components)
    S_surface, S_syntax, S_semantic   the fitted contribution of each block,
                                      centred over the targets
    S_resid                           the residual
    S_full_minus_syntax               S_full - S_syntax
    S_full_minus_struct               S_full - S_syntax - S_semantic
    All are in bits, and S_full = mean + S_surface + S_syntax + S_semantic +
    S_resid holds for every target (check_identity).

Bridge (bridge)
    The same regression with I_order and with I_bag as the response, the
    increment of the syntactic block when entered last for each, and the
    difference of the two increments with a percentile interval from a
    bootstrap over sentences: sentences are drawn with replacement, all
    targets of a drawn sentence stay together, and the standardising, the
    missing-value rule and both regressions are repeated in every replicate.
    check_bridge_draws() says which scores the bridge may be fitted on.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data, decompose, wordprob
from .fetch import repo_root, sha256_file

FEATURES_FILE = "features.tsv"
MANIFEST_FILE = "manifest.json"

SURFACE = ("log_freq", "nr_char", "word_pos")
SYNTACTIC = ("n_dependents", "head_distance", "depth", "closure")
SEMANTIC = ("semantic_distance",)
BLOCKS = {"surface": SURFACE, "syntactic": SYNTACTIC, "semantic": SEMANTIC}
PREDICTORS = SURFACE + SYNTACTIC + SEMANTIC
MAY_BE_MISSING = SEMANTIC  # the only predictors the missing-value rule applies to

COMPONENT_OF_BLOCK = {"surface": "S_surface", "syntactic": "S_syntax", "semantic": "S_semantic"}
COMPONENT_COLUMNS = ["S_full", "S_surface", "S_syntax", "S_semantic", "S_resid", "S_full_minus_syntax",
                     "S_full_minus_struct"]
LEVEL = 0.95
IDENTITY_TOLERANCE = 1e-9  # bits

BRIDGE_RESPONSES = ("I_order", "I_bag")
N_BOOT = 2000
BOOT_SEED = 20261110
# Draws per target that the bridge asks of a scored table (see check_bridge_draws).
BRIDGE_MIN_BAG_DRAWS = 300
BRIDGE_MIN_CTRL_DRAWS = 500


class FeatureError(RuntimeError):
    """The annotation files or a table of predictors are not what the regression needs."""


# ---------------------------------------------------------------------------
# The predictors
# ---------------------------------------------------------------------------

def annotation_dir() -> Path:
    return repo_root() / "derived" / "annotation"


def read_annotation(folder: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """features.tsv and its manifest, after checking the file against the manifest.

    The SHA-256 of the file, its number of rows and its columns must be the
    ones the manifest records, the rows must be keyed by item = 100 * sent_nr
    + word_pos without repeats, and the syntactic columns must be complete.
    semantic_distance is NaN where the field is empty.
    """
    folder = annotation_dir() if folder is None else Path(folder)
    manifest_path, path = folder / MANIFEST_FILE, folder / FEATURES_FILE
    for needed in (manifest_path, path):
        if not needed.is_file():
            raise FileNotFoundError(f"{needed} not found; the annotation is made with python -m n400parts.annotate "
                                    "in the parse environment (docs/parsing.md)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        entry = manifest["files"][FEATURES_FILE]
        expected, rows = str(entry["sha256"]), int(entry["rows"])
    except (KeyError, TypeError, ValueError) as err:
        raise FeatureError(f"{manifest_path} does not describe {FEATURES_FILE} ({err!r})") from err
    found = sha256_file(path)
    if found != expected:
        raise FeatureError(f"{path} does not match {MANIFEST_FILE}: expected SHA-256 {expected}, found {found}. "
                           "Every analysis reads the committed annotation; restore it from git.")
    table = pd.read_csv(path, sep="\t")
    if len(table) != rows:
        raise FeatureError(f"{path} has {len(table)} rows; {MANIFEST_FILE} records {rows}")
    if "columns" in entry and list(table.columns) != list(entry["columns"]):
        raise FeatureError(f"{path} has the columns {list(table.columns)}; {MANIFEST_FILE} records {entry['columns']}")
    required = ["sent_nr", "word_pos", "item", *SYNTACTIC, *SEMANTIC]
    absent = [c for c in required if c not in table.columns]
    if absent:
        raise FeatureError(f"{path} lacks the columns {absent}")
    if table["item"].duplicated().any() or not (table["item"] == 100 * table["sent_nr"] + table["word_pos"]).all():
        raise FeatureError(f"{path}: the rows are not keyed by item = 100 * sent_nr + word_pos, once each")
    if table[list(SYNTACTIC)].isna().any().any():
        raise FeatureError(f"{path}: missing values in the syntactic columns")
    return table, manifest


def read_eeg_blind(raw: Path | None = None) -> pd.DataFrame:
    """data_EEG.csv without its N400 column, which nothing in this module is allowed to see."""
    return data.read_eeg(raw).drop(columns="N400")


def surface_table(eeg: pd.DataFrame, subjects: pd.DataFrame) -> pd.DataFrame:
    """One row per analysable target: item, sent_nr, word_pos, log_freq and nr_char as they stand in data_EEG.csv.

    A target is a word token with at least one analysable trial. Only the id
    columns, the three covariates and the reject flags are used, so the
    function works on a table without the N400 column.
    """
    columns = ["item", "sent_nr", "word_pos", "log_freq", "nr_char"]
    rows = eeg.loc[data.analysable_mask(eeg, subjects), columns]
    if rows.isna().any().any():
        raise ValueError("missing surface values among the analysable trials")
    if (rows.groupby("item")[columns[1:]].nunique() > 1).any().any():
        raise ValueError("a surface variable differs between the trials of one item")
    table = rows.drop_duplicates("item").sort_values("item").reset_index(drop=True)
    if not (table["item"] == 100 * table["sent_nr"] + table["word_pos"]).all():
        raise ValueError("item is not 100 * sent_nr + word_pos for every target")
    return table


def predictor_table(surface: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """The eight predictors of every target in their original units: item, sent_nr, then PREDICTORS.

    surface is surface_table's output and annotation the features table; the
    two are joined on item, and their sentence numbers and word positions
    must agree.
    """
    parse = annotation.set_index("item")
    absent = sorted(set(surface["item"]) - set(parse.index))
    if absent:
        raise FeatureError(f"no annotation for the items {absent[:10]}")
    parse = parse.loc[surface["item"].to_numpy()]
    for column in ("sent_nr", "word_pos"):
        if not np.array_equal(parse[column].to_numpy(), surface[column].to_numpy()):
            raise FeatureError(f"{column} differs between the annotation and the EEG table")
    table = surface[["item", "sent_nr", *SURFACE]].reset_index(drop=True)
    for column in SYNTACTIC + SEMANTIC:
        table[column] = parse[column].to_numpy(dtype=float)
    return table


def read_predictors(raw: Path | None = None, folder: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """The predictor table of the fetched data and the committed annotation, with the annotation manifest."""
    annotation, manifest = read_annotation(folder)
    surface = surface_table(read_eeg_blind(raw), data.read_subjects(raw))
    return predictor_table(surface, annotation), manifest


# ---------------------------------------------------------------------------
# The responses
# ---------------------------------------------------------------------------

def full_surprisal(draws: pd.DataFrame, corrected: bool = True) -> pd.Series:
    """S_full in bits of every scored target, by item: the full pass (displayed sentence prefix, with BOS).

    corrected=True applies the word-probability correction, which is the
    primary version; corrected=False takes the token probabilities alone.
    """
    rows = draws[draws["cond"] == "full"]
    if rows.empty:
        raise ValueError("the scored table has no rows of the full pass")
    if rows["item"].duplicated().any():
        raise ValueError("several full-pass rows for one item")
    bits = wordprob.surprisal_bits(decompose.logprob(rows, corrected))
    return pd.Series(bits, index=rows["item"].to_numpy(), name="S_full").sort_index()


def devarda_surprisal(matched: pd.DataFrame) -> pd.Series:
    """The released GPT-2 small surprisal in bits (s_GPT2 / ln 2), by item, of the words GPT-2 does not split.

    matched is data.match_devarda's output, so every row is a word whose
    sentence text matches the corpus; rows that the released file marks as
    several tokens (is_multitoken_GPT2) are left out.
    """
    single = matched[pd.to_numeric(matched["is_multitoken_GPT2"]).astype(int) == 0]
    bits = pd.to_numeric(single["s_GPT2"]).to_numpy(dtype=float) / np.log(2.0)
    return pd.Series(bits, index=single["item"].to_numpy(), name="S_full").sort_index()


def attach_response(predictors: pd.DataFrame, values: pd.Series, name: str = "S_full",
                    complete: bool = True) -> pd.DataFrame:
    """Add a response to the predictor table by item.

    With complete=True the values must cover exactly the targets of the
    table. With complete=False the targets without a value are dropped and
    values of other items are ignored.
    """
    if not values.index.is_unique:
        raise ValueError(f"{name}: several values for one item")
    targets = set(predictors["item"])
    if complete and set(values.index) != targets:
        raise ValueError(f"{name}: {len(targets - set(values.index))} targets have no value and "
                         f"{len(set(values.index) - targets)} values belong to no target")
    table = predictors[predictors["item"].isin(values.index)].reset_index(drop=True)
    table[name] = values.reindex(table["item"]).to_numpy(dtype=float)
    return table


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------

def standardise(x, strict: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise z-scores over the values that are present; a missing value becomes 0, the column mean.

    Returns the standardised matrix, the means and the sample SDs (ddof = 1).
    A constant column is an error unless strict is False, in which case it
    becomes a column of zeros (a bootstrap sample may happen to have one).
    """
    x = np.asarray(x, dtype=float)
    present = ~np.isnan(x)
    count = present.sum(axis=0)
    mean = np.where(present, x, 0.0).sum(axis=0) / np.maximum(count, 1)
    deviation = np.where(present, x - mean, 0.0)
    sd = np.sqrt((deviation ** 2).sum(axis=0) / np.maximum(count - 1, 1))
    varying = (count > 1) & (sd > 0)
    if strict and not varying.all():
        raise FeatureError(f"columns {np.flatnonzero(~varying).tolist()} are constant or empty and cannot be "
                           "standardised")
    z = np.divide(deviation, sd, out=np.zeros_like(deviation), where=varying)
    return z, mean, sd


def _least_squares(y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (intercept first) and residuals of y on an intercept and the columns of z."""
    x = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta, y - x @ beta


def r_squared(y, z):
    """R-squared of y on an intercept and the columns of z; y may hold several responses as columns."""
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    _, residual = _least_squares(y, z)
    return 1.0 - (residual ** 2).sum(axis=0) / ((y - y.mean(axis=0)) ** 2).sum(axis=0)


def last_entry_increment(y, z, columns: Sequence[int]):
    """R-squared of the full model minus that of the model without the given columns of z."""
    z = np.asarray(z, dtype=float)
    others = np.setdiff1d(np.arange(z.shape[1]), np.asarray(columns, dtype=int))
    return r_squared(y, z) - r_squared(y, z[:, others])


@dataclass(frozen=True, eq=False)
class BlockRegression:
    """One fitted block regression; arrays run over the targets or over the coefficients (intercept first)."""

    items: np.ndarray
    response: np.ndarray
    blocks: dict[str, tuple[str, ...]]
    names: tuple[str, ...]          # the predictors, block after block
    z: np.ndarray                   # standardised predictors, one column per name
    centre: np.ndarray              # mean each predictor was standardised with (original units)
    scale: np.ndarray               # and its SD
    missing_items: dict[str, list[int]]  # per predictor that may be missing: the targets set to the mean
    beta: np.ndarray
    se: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    vif: np.ndarray                 # one per predictor
    df_residual: int
    sigma: float                    # residual SD
    r2: float
    r2_adjusted: float
    increments: dict[str, float]    # R-squared lost when the block is left out of the full model
    contributions: dict[str, np.ndarray]  # fitted contribution of each block, centred
    residual: np.ndarray
    level: float

    @property
    def mean(self) -> float:
        return float(self.response.mean())

    def coefficient_table(self) -> pd.DataFrame:
        """term, block, estimate, se, ci_low, ci_high, vif, mean, sd; the last three are empty for the intercept."""
        block_of = {name: block for block, names in self.blocks.items() for name in names}
        table = pd.DataFrame({
            "term": ["intercept", *self.names],
            "block": ["", *(block_of[name] for name in self.names)],
            "estimate": self.beta, "se": self.se, "ci_low": self.ci_low, "ci_high": self.ci_high,
        })
        for column, values in (("vif", self.vif), ("mean", self.centre), ("sd", self.scale)):
            table[column] = np.concatenate([[np.nan], values])
        return table

    def summary(self) -> dict:
        """The numbers of the fit that are not per coefficient or per target, ready for JSON."""
        return {
            "n_targets": int(len(self.response)),
            "n_predictors": len(self.names),
            "df_residual": int(self.df_residual),
            "mean_bits": self.mean,
            "sd_bits": float(self.response.std(ddof=1)),
            "r2": float(self.r2),
            "r2_adjusted": float(self.r2_adjusted),
            "residual_sd_bits": float(self.sigma),
            "r2_increment_last": {block: float(value) for block, value in self.increments.items()},
            "blocks": {block: list(names) for block, names in self.blocks.items()},
            "interval_level": self.level,
            "set_to_mean": {name: {"n_targets": len(items), "items": items}
                            for name, items in self.missing_items.items()},
        }


def block_regression(table: pd.DataFrame, response: str, blocks: Mapping[str, Sequence[str]] | None = None,
                     level: float = LEVEL) -> BlockRegression:
    """Ordinary least squares of table[response] on the standardised predictors of all blocks.

    table has one row per target with the columns item, response and every
    predictor in its original units (predictor_table plus attach_response).
    blocks maps a block name to its predictors and defaults to BLOCKS.
    """
    blocks = {block: tuple(names) for block, names in (BLOCKS if blocks is None else blocks).items()}
    names = tuple(name for block_names in blocks.values() for name in block_names)
    if len(set(names)) != len(names) or not names:
        raise FeatureError("every predictor must belong to exactly one block")
    if table["item"].duplicated().any():
        raise FeatureError("several rows for one item")
    y = table[response].to_numpy(dtype=float)
    x_raw = table[list(names)].to_numpy(dtype=float)
    if np.isnan(y).any():
        raise FeatureError(f"{response} has missing values")
    absent = np.isnan(x_raw)
    for j, name in enumerate(names):
        if absent[:, j].any() and name not in MAY_BE_MISSING:
            raise FeatureError(f"{name} has {int(absent[:, j].sum())} missing values; only "
                               f"{', '.join(MAY_BE_MISSING)} may be missing")
    items = table["item"].to_numpy()
    missing_items = {name: [int(i) for i in items[absent[:, j]]]
                     for j, name in enumerate(names) if name in MAY_BE_MISSING}

    z, centre, scale = standardise(x_raw)
    n, p = z.shape
    design = np.column_stack([np.ones(n), z])
    if n <= p + 1:
        raise FeatureError(f"{n} targets are too few for {p} predictors")
    if np.linalg.matrix_rank(design) < p + 1:
        raise FeatureError("the predictors are linearly dependent")
    beta, residual = _least_squares(y, z)
    df = n - p - 1
    rss = float(residual @ residual)
    tss = float(((y - y.mean()) ** 2).sum())
    if tss == 0.0:
        raise FeatureError(f"{response} is constant")
    sigma2 = rss / df
    se = np.sqrt(sigma2 * np.diag(np.linalg.inv(design.T @ design)))
    half = stats.t.ppf(0.5 + level / 2.0, df) * se
    vif = np.diag(np.linalg.inv(np.atleast_2d(np.corrcoef(z, rowvar=False))))

    columns = {block: [names.index(name) for name in block_names] for block, block_names in blocks.items()}
    contributions = {}
    for block, index in columns.items():
        part = z[:, index] @ beta[1:][index]
        contributions[block] = part - part.mean()
    return BlockRegression(
        items=items, response=y, blocks=blocks, names=names, z=z, centre=centre, scale=scale,
        missing_items=missing_items, beta=beta, se=se, ci_low=beta - half, ci_high=beta + half, vif=vif,
        df_residual=df, sigma=float(np.sqrt(sigma2)), r2=1.0 - rss / tss,
        r2_adjusted=1.0 - (rss / df) / (tss / (n - 1)),
        increments={block: float(last_entry_increment(y, z, index)) for block, index in columns.items()},
        contributions=contributions, residual=residual, level=level,
    )


# ---------------------------------------------------------------------------
# The components of decomposition A
# ---------------------------------------------------------------------------

def identity_gap(table: pd.DataFrame, mean: float | None = None) -> np.ndarray:
    """S_full - (mean + S_surface + S_syntax + S_semantic + S_resid) for every row; zero up to rounding."""
    mean = float(table["S_full"].mean()) if mean is None else mean
    parts = table["S_surface"] + table["S_syntax"] + table["S_semantic"] + table["S_resid"]
    return (table["S_full"] - (mean + parts)).to_numpy()


def check_identity(table: pd.DataFrame, mean: float | None = None, tol: float = IDENTITY_TOLERANCE) -> None:
    gap = np.abs(identity_gap(table, mean))
    if not np.all(gap <= tol):
        worst = int(np.argmax(gap))
        raise FeatureError(f"the component identity fails for item {int(table['item'].iloc[worst])}: "
                           f"|gap| = {gap[worst]:.3e} > {tol}")


def components(fit: BlockRegression) -> pd.DataFrame:
    """The parts of S_full for every target, in bits: item and COMPONENT_COLUMNS.

    fit is a block regression of S_full with the blocks surface, syntactic
    and semantic. The identity is checked before the table is returned.
    """
    absent = [block for block in COMPONENT_OF_BLOCK if block not in fit.blocks]
    if absent:
        raise FeatureError(f"the regression has no {' or '.join(absent)} block")
    table = pd.DataFrame({"item": fit.items, "S_full": fit.response})
    for block, name in COMPONENT_OF_BLOCK.items():
        table[name] = fit.contributions[block]
    table["S_resid"] = fit.residual
    table["S_full_minus_syntax"] = table["S_full"] - table["S_syntax"]
    table["S_full_minus_struct"] = table["S_full"] - table["S_syntax"] - table["S_semantic"]
    check_identity(table, fit.mean)
    return table[["item", *COMPONENT_COLUMNS]]


def component_summary(table: pd.DataFrame) -> dict:
    """SD (ddof = 1, bits) of every component column and their correlation matrix, rounded to six decimals."""
    corr = np.corrcoef(table[COMPONENT_COLUMNS].to_numpy(dtype=float), rowvar=False)
    return {
        "component_sd_bits": {name: float(table[name].std(ddof=1)) for name in COMPONENT_COLUMNS},
        "component_correlations": {a: {b: round(float(corr[i, j]), 6) + 0.0 for j, b in enumerate(COMPONENT_COLUMNS)}
                                   for i, a in enumerate(COMPONENT_COLUMNS)},
        "identity_max_abs_gap_bits": float(np.abs(identity_gap(table)).max()),
    }


def decomposition_a(table: pd.DataFrame, response: str = "S_full") -> tuple[BlockRegression, pd.DataFrame, dict]:
    """The block regression of S_full, the component table and the summary of both."""
    fit = block_regression(table, response)
    parts = components(fit)
    return fit, parts, {**fit.summary(), **component_summary(parts)}


# ---------------------------------------------------------------------------
# The bridge to decomposition B
# ---------------------------------------------------------------------------

def draws_per_target(draws: pd.DataFrame) -> pd.DataFrame:
    """item, bag, ctrl: the number of bag and of control draws behind every target of a scored table.

    Draws that gave the same sequence were scored once and carry a
    multiplicity, so the multiplicities are added up.
    """
    rows = draws[draws["cond"].isin(["bag", "ctrl"])]
    counts = rows.groupby(["item", "cond"])["mult"].sum().unstack("cond")
    items = pd.Index(sorted(draws["item"].unique()), name="item")
    return counts.reindex(index=items, columns=["bag", "ctrl"]).fillna(0).astype(int).reset_index()


def check_bridge_draws(draws: pd.DataFrame, min_bag: int | None = None, min_ctrl: int | None = None) -> dict:
    """Refuse a scored table with too few draws per target for the bridge; return the smallest counts found.

    The bridge compares an R-squared increment for I_order with one for
    I_bag. Monte Carlo noise in a response lowers its R-squared, and every
    increment with it, in proportion to the reliability of that response, so
    unless both parts are measured almost without noise a difference between
    the two increments can come from the noise alone. The bridge is therefore
    fitted only on scores of the extended design, 300 bag and 500 control
    draws per target, and scores of fewer draws are refused.
    """
    min_bag = BRIDGE_MIN_BAG_DRAWS if min_bag is None else min_bag
    min_ctrl = BRIDGE_MIN_CTRL_DRAWS if min_ctrl is None else min_ctrl
    counts = draws_per_target(draws)
    found = {"min_bag_draws": int(counts["bag"].min()), "min_ctrl_draws": int(counts["ctrl"].min())}
    if found["min_bag_draws"] < min_bag or found["min_ctrl_draws"] < min_ctrl:
        raise FeatureError(f"the scores hold {found['min_bag_draws']} bag and {found['min_ctrl_draws']} control "
                           f"draws for some targets; the bridge needs at least {min_bag} and {min_ctrl}. Score the "
                           "extended design first.")
    return found


def sentence_bootstrap(sent_nr, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Row indices of n_boot bootstrap samples over sentences.

    Each sample draws as many sentences as there are, with replacement, and
    takes every row of a drawn sentence, as often as the sentence was drawn.
    """
    rng = np.random.default_rng(seed)
    labels, inverse = np.unique(np.asarray(sent_nr), return_inverse=True)
    rows = [np.flatnonzero(inverse == index) for index in range(len(labels))]
    for _ in range(n_boot):
        drawn = rng.integers(0, len(labels), size=len(labels))
        yield np.concatenate([rows[index] for index in drawn])


@dataclass(frozen=True, eq=False)
class Bridge:
    """Both bridge regressions and the difference of their last-entry increments of one block."""

    fits: dict[str, BlockRegression]
    block: str
    difference: float      # increment for the first response minus the increment for the second
    ci_low: float
    ci_high: float
    level: float
    n_boot: int
    seed: int
    replicates: np.ndarray

    def coefficient_table(self) -> pd.DataFrame:
        tables = [fit.coefficient_table().assign(response=name) for name, fit in self.fits.items()]
        table = pd.concat(tables, ignore_index=True)
        return table[["response", *[c for c in table.columns if c != "response"]]]

    def summary(self) -> dict:
        first, second = self.fits
        return {
            "regressions": {name: fit.summary() for name, fit in self.fits.items()},
            "block": self.block,
            "increment_difference": {
                "definition": f"last-entry R-squared increment of the {self.block} block for {first} minus the "
                              f"one for {second}",
                "estimate": float(self.difference),
                "ci_low": float(self.ci_low),
                "ci_high": float(self.ci_high),
                "level": self.level,
                "method": "percentile interval, bootstrap over sentences",
                "n_boot": int(self.n_boot),
                "seed": int(self.seed),
            },
        }


def bridge(table: pd.DataFrame, responses: Sequence[str] = BRIDGE_RESPONSES, block: str = "syntactic",
           blocks: Mapping[str, Sequence[str]] | None = None, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
           level: float = LEVEL) -> Bridge:
    """Block regressions of two responses on the same predictors and the difference of one block's increments.

    table has one row per target with item, sent_nr, the two responses
    (I_order and I_bag, in bits) and the predictors in their original units.
    The interval of the difference is the percentile interval over n_boot
    sentence-bootstrap replicates, each of which repeats the whole procedure
    on the resampled targets.
    """
    first, second = responses
    fits = {name: block_regression(table, name, blocks, level) for name in (first, second)}
    names = fits[first].names
    columns = [names.index(name) for name in fits[first].blocks[block]]
    x_raw = table[list(names)].to_numpy(dtype=float)
    y = table[[first, second]].to_numpy(dtype=float)

    def difference(rows: np.ndarray) -> float:
        z, _, _ = standardise(x_raw[rows], strict=False)
        increment = last_entry_increment(y[rows], z, columns)
        return float(increment[0] - increment[1])

    replicates = np.array([difference(rows) for rows in sentence_bootstrap(table["sent_nr"], n_boot, seed)])
    if not np.isfinite(replicates).all():
        raise FeatureError("a bootstrap sample had a constant response")
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(replicates, [tail, 1.0 - tail])
    return Bridge(fits=fits, block=block, difference=fits[first].increments[block] - fits[second].increments[block],
                  ci_low=float(low), ci_high=float(high), level=level, n_boot=n_boot, seed=seed, replicates=replicates)
