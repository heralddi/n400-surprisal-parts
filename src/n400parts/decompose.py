"""The decomposition of a word's surprisal into context parts.

Four surprisals (bits) are computed for every analysable target word:

S_full  after the displayed sentence prefix, exactly as the participants read
        it (condition full; full_nobos is the same without the BOS token);
S_norm  after the normalised prefix in its original order (condition norm);
S_bag   the mixture over the random orders of the normalised context words
        (condition bag): -log2 of the mean probability over the draws;
S_ctrl  the mixture over random contexts of the same length drawn from the
        other sentences (condition ctrl).

The parts are the differences along that chain:

I_bag    = S_ctrl - S_bag     what the identity of the context words adds
I_order  = S_bag  - S_norm    what their order adds on top
I_format = S_norm - S_full    what punctuation and capitalisation add

so that S_full = S_ctrl - I_bag - I_order - I_format holds exactly. With one
context word there is only one order, so I_order = 0 by construction.

summarise() turns the scored draws of one model (derived/scores/<slug>/
draws.tsv.gz) into one row per target with these quantities, their Monte
Carlo standard errors and split-half values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import design, wordprob

CONDITIONS = ("full", "full_nobos", "norm", "bag", "ctrl")
DRAW_COLUMNS = ["item", "cond", "draw", "mult", "is_identity", "n_tok", "lp_tok", "lp_bow_before", "lp_bow_after"]
COMPONENTS = ("I_bag", "I_order", "I_format")
IDENTITY_TOLERANCE = 1e-12


def components(s_full, s_norm, s_bag, s_ctrl) -> dict[str, np.ndarray]:
    """I_bag, I_order and I_format from the four surprisals (any array-like, in bits)."""
    s_full, s_norm, s_bag, s_ctrl = (np.asarray(x, dtype=float) for x in (s_full, s_norm, s_bag, s_ctrl))
    return {"I_bag": s_ctrl - s_bag, "I_order": s_bag - s_norm, "I_format": s_norm - s_full}


def identity_gap(table: pd.DataFrame) -> np.ndarray:
    """S_full - (S_ctrl - I_bag - I_order - I_format) for every row; zero up to rounding."""
    return (table["S_full"] - (table["S_ctrl"] - table["I_bag"] - table["I_order"] - table["I_format"])).to_numpy()


def check_identity(table: pd.DataFrame, tol: float = IDENTITY_TOLERANCE) -> None:
    gap = np.abs(identity_gap(table))
    if not np.all(gap <= tol):
        worst = int(np.argmax(gap))
        raise ValueError(f"the decomposition identity fails for item {int(table['item'].iloc[worst])}: "
                         f"|gap| = {gap[worst]:.3e} > {tol}")
    one_word = table["k"] == 1
    if not np.all(table.loc[one_word, "I_order"] == 0.0):
        raise ValueError("I_order must be exactly 0 for targets with one context word")


def logprob(draws: pd.DataFrame, corrected: bool = True) -> pd.Series:
    """The log-probability (nats) of each scored row, corrected or not."""
    if corrected:
        return wordprob.corrected_logprob(draws["lp_tok"], draws["lp_bow_before"], draws["lp_bow_after"])
    return draws["lp_tok"].astype(float)


def _single_condition(draws: pd.DataFrame, cond: str, lp: pd.Series, items: pd.Index) -> pd.Series:
    rows = draws[draws["cond"] == cond]
    if rows["item"].duplicated().any():
        raise ValueError(f"condition {cond}: several rows for one item")
    values = pd.Series(wordprob.surprisal_bits(lp[rows.index]), index=rows["item"].to_numpy())
    missing = items.difference(values.index)
    if len(missing):
        raise ValueError(f"condition {cond}: no row for items {missing.tolist()[:10]}")
    return values.reindex(items)


def _mixture_condition(draws: pd.DataFrame, cond: str, lp: pd.Series, items: pd.Index,
                       design_table: pd.DataFrame, column: str) -> pd.DataFrame:
    """S, MC standard error, split halves and the number of distinct draws for a mixture condition."""
    rows = draws[draws["cond"] == cond]
    reps = design.representatives(design_table, column)
    expected = design_table.groupby("item").size()
    out = {}
    for item, group in rows.groupby("item", sort=True):
        if group["draw"].duplicated().any():
            raise ValueError(f"condition {cond}, item {item}: duplicated draw indices")
        if int(group["mult"].sum()) != int(expected.get(item, 0)):
            raise ValueError(f"condition {cond}, item {item}: multiplicities sum to {int(group['mult'].sum())}, "
                             f"the design has {int(expected.get(item, 0))} draws")
        values = lp[group.index].to_numpy()
        mult = group["mult"].to_numpy(dtype=float)
        item_reps = reps[reps["item"] == item]
        even, odd = wordprob.half_multiplicities(item_reps["draw"], item_reps["rep"], group["draw"].to_numpy())
        if not np.array_equal(even + odd, mult):
            raise ValueError(f"condition {cond}, item {item}: the scored draws do not match the design")
        s_even, s_odd = wordprob.split_half_bits(values, even, odd)
        out[item] = {
            f"S_{cond}": wordprob.mixture_surprisal_bits(values, mult),
            f"se_{cond}": wordprob.mixture_se_bits(values, mult),
            f"S_{cond}_even": s_even,
            f"S_{cond}_odd": s_odd,
            f"n_{cond}_distinct": len(group),
        }
    table = pd.DataFrame.from_dict(out, orient="index")
    missing = items.difference(table.index)
    if len(missing):
        raise ValueError(f"condition {cond}: no rows for items {missing.tolist()[:10]}")
    return table.reindex(items)


def restrict(draws: pd.DataFrame, bag_design: pd.DataFrame, ctrl_design: pd.DataFrame) -> pd.DataFrame:
    """The scored table cut down to the draws of shorter design tables.

    A table scored with more draws per target holds every sequence of the
    first draws, because a sequence is stored under the index of its first
    draw. This keeps the rows the shorter design needs and gives them the
    multiplicities they have in it; the sentence passes are kept as they are.
    """
    kept = [draws[~draws["cond"].isin(["bag", "ctrl"])]]
    for cond, table, column in (("bag", bag_design, "perm"), ("ctrl", ctrl_design, "refs")):
        wanted = design.distinct(table, column)[["item", "draw", "mult"]]
        rows = draws[draws["cond"] == cond].drop(columns="mult").merge(wanted, on=["item", "draw"], how="inner")
        if len(rows) != len(wanted):
            raise ValueError(f"condition {cond}: {len(wanted) - len(rows)} sequences of the design were not scored")
        kept.append(rows[DRAW_COLUMNS])
    table = pd.concat(kept, ignore_index=True)
    order = {c: i for i, c in enumerate(CONDITIONS)}
    table["_c"] = table["cond"].map(order)
    return table.sort_values(["item", "_c", "draw"]).drop(columns="_c").reset_index(drop=True)[DRAW_COLUMNS]


def summarise(draws: pd.DataFrame, bag_design: pd.DataFrame, ctrl_design: pd.DataFrame,
              corrected: bool = True) -> pd.DataFrame:
    """One row per target: the four surprisals, the three parts, MC errors and split halves (bits).

    draws is the table written by the scoring step (columns DRAW_COLUMNS);
    bag_design and ctrl_design are the committed design tables, needed to
    map the original draw indices onto the distinct scored sequences.
    """
    missing = [c for c in DRAW_COLUMNS if c not in draws.columns]
    if missing:
        raise ValueError(f"draws table lacks columns {missing}")
    unknown = sorted(set(draws["cond"]) - set(CONDITIONS))
    if unknown:
        raise ValueError(f"unknown conditions {unknown}")
    draws = draws.reset_index(drop=True)
    items = pd.Index(sorted(draws["item"].unique()), name="item")
    lp = pd.Series(logprob(draws, corrected).to_numpy(), index=draws.index)

    table = pd.DataFrame(index=items)
    table["k"] = (items % 100 - 1).to_numpy()
    n_tok = draws.groupby("item")["n_tok"].agg(["min", "max"])
    if (n_tok["min"] != n_tok["max"]).any():
        bad = n_tok.index[n_tok["min"] != n_tok["max"]].tolist()[:10]
        raise ValueError(f"the target of items {bad} has a different number of tokens in different conditions")
    table["n_tok"] = n_tok["max"].reindex(items)
    table["S_full"] = _single_condition(draws, "full", lp, items)
    table["S_full_nobos"] = _single_condition(draws, "full_nobos", lp, items)
    table["S_norm"] = _single_condition(draws, "norm", lp, items)
    bag = _mixture_condition(draws, "bag", lp, items, bag_design, "perm")
    ctrl = _mixture_condition(draws, "ctrl", lp, items, ctrl_design, "refs")
    table = table.join(bag).join(ctrl)
    parts = components(table["S_full"], table["S_norm"], table["S_bag"], table["S_ctrl"])
    for name in COMPONENTS:
        table[name] = parts[name]
    # with one context word the bag has a single sequence, the original order: make the zero exact
    table.loc[table["k"] == 1, "I_order"] = 0.0
    check_identity(table)
    return table.reset_index()
