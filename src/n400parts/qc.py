"""Quality control of the context decomposition, without the N400.

    python scripts/run_qc.py gpt2                          # with every draw the scores hold
    python scripts/run_qc.py gpt2 --m-bag 50 --m-ctrl 20   # as if only the first draws had been scored

S_bag and S_ctrl are Monte Carlo estimates: the log of a mean probability
over M_bag random orders or M_ctrl random contexts. Everything here asks how
much of I_bag = S_ctrl - S_bag and I_order = S_bag - S_norm is noise from
that sampling, and whether the parts behave as they should, before any of
them is related to the EEG data.

Split halves
    decompose.summarise also returns S_bag and S_ctrl computed from the
    even-numbered and from the odd-numbered draws only. The correlation r of
    the two half-estimates of a part over the targets gives the reliability
    of the whole estimate by the Spearman-Brown formula, 2 r / (1 + r).

Error variance
    Each half uses half the draws, so its Monte Carlo error variance is about
    twice that of the whole estimate, v. The true value cancels in
    even - odd, whose variance is therefore about 4 v:

        v = var(even - odd) / 4

    (the whole estimate is not exactly the mean of its halves, since the
    logarithm is taken after averaging, so this is a close approximation, not
    an identity). The delta-method standard errors that summarise attaches to
    every estimate give a second, usually smaller, figure: mean(se^2).

More draws
    With error variance proportional to 1 / M, the reliability expected from
    other numbers of draws follows from the observed variances:

        true variance of I_bag    = var(I_bag) - (v_bag + v_ctrl)
        true variance of I_order  = var(I_order) - v_bag
        reliability(I_bag)   = true / (true + v_bag * M_bag_now / M_bag + v_ctrl * M_ctrl_now / M_ctrl)
        reliability(I_order) = true / (true + v_bag * M_bag_now / M_bag)

Bias
    The logarithm of a Monte Carlo mean is biased: -log2 of the mean
    overestimates the surprisal by about (ln 2 / 2) * se^2 bits, with se the
    standard error in bits. It shrinks like 1 / M.

Behaviour of the parts
    mean I_bag and mean I_order should be positive (sentence bootstrap), and
    mean I_order should be larger for closed-class than for open-class
    targets (permutation of the labels over the targets).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

RELIABILITY_TARGET = 0.98
GRID = ((50, 20), (100, 40), (200, 300), (300, 500), (400, 600))
PARTS_B = ["S_ctrl", "I_bag", "I_order", "I_format"]
PARTS_A = ["S_syntax", "S_semantic", "S_resid"]


def spearman_brown(r: float) -> float:
    """Reliability of a whole estimate from the correlation of its two halves."""
    return 2.0 * r / (1.0 + r)


def split_half(even: Sequence[float], odd: Sequence[float]) -> dict[str, float]:
    even, odd = np.asarray(even, dtype=float), np.asarray(odd, dtype=float)
    r = float(np.corrcoef(even, odd)[0, 1])
    return {"r_halves": r, "reliability": spearman_brown(r)}


def error_variance(even: Sequence[float], odd: Sequence[float]) -> float:
    """Monte Carlo error variance of the whole estimate, from its two halves: var(even - odd) / 4."""
    diff = np.asarray(even, dtype=float) - np.asarray(odd, dtype=float)
    return float(np.var(diff, ddof=1) / 4.0)


def half_parts(parts: pd.DataFrame) -> pd.DataFrame:
    """I_bag and I_order computed from the even and from the odd draws."""
    return pd.DataFrame({
        "I_bag_even": parts["S_ctrl_even"] - parts["S_bag_even"],
        "I_bag_odd": parts["S_ctrl_odd"] - parts["S_bag_odd"],
        "I_order_even": parts["S_bag_even"] - parts["S_norm"],
        "I_order_odd": parts["S_bag_odd"] - parts["S_norm"],
    })


def predicted_reliability(true_bag: float, true_order: float, v_bag: float, v_ctrl: float,
                          now: tuple[int, int], then: tuple[int, int]) -> dict[str, float]:
    """Reliability of I_bag and I_order expected with `then` = (M_bag, M_ctrl) draws, error variance ~ 1 / M."""
    e_bag = v_bag * now[0] / then[0]
    e_ctrl = v_ctrl * now[1] / then[1]
    return {"I_bag": true_bag / (true_bag + e_bag + e_ctrl), "I_order": true_order / (true_order + e_bag)}


def log_mean_bias(se_bits: float) -> float:
    """Approximate upward bias, in bits, of -log2 of a Monte Carlo mean whose standard error is se_bits."""
    return 0.5 * math.log(2.0) * float(se_bits) ** 2


def bootstrap_mean(values: Sequence[float], groups: Sequence[int], n_boot: int,
                   rng: np.random.Generator, level: float = 0.95) -> dict[str, float]:
    """Mean with a percentile interval from resampling whole groups (sentences)."""
    frame = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(groups)})
    sums = frame.groupby("g")["v"].agg(["sum", "size"])
    total, count = sums["sum"].to_numpy(), sums["size"].to_numpy()
    picks = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = total[picks].sum(axis=1) / count[picks].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(frame["v"].mean()), "lower": float(lo), "upper": float(hi)}


def permutation_test(values: Sequence[float], first_group: Sequence[bool], n_perm: int,
                     rng: np.random.Generator) -> dict[str, float]:
    """Difference of the two group means with a two-sided p-value from permuting the labels."""
    values = np.asarray(values, dtype=float)
    mask = np.asarray(first_group, dtype=bool)
    n_first = int(mask.sum())
    observed = float(values[mask].mean() - values[~mask].mean())
    total = values.sum()
    count = 0
    for _ in range(n_perm):
        chosen = rng.permutation(len(values))[:n_first]
        s = values[chosen].sum()
        stat = s / n_first - (total - s) / (len(values) - n_first)
        count += abs(stat) >= abs(observed) - 1e-12
    return {"n_first": n_first, "n_second": int(len(values) - n_first), "mean_first": float(values[mask].mean()),
            "mean_second": float(values[~mask].mean()), "difference": observed,
            "p_two_sided": float((count + 1) / (n_perm + 1))}


def vif(frame: pd.DataFrame) -> dict[str, float]:
    """Variance inflation factors: the diagonal of the inverse correlation matrix."""
    inverse = np.linalg.inv(np.corrcoef(frame.to_numpy(dtype=float), rowvar=False))
    return {name: float(value) for name, value in zip(frame.columns, np.diag(inverse), strict=True)}


def _quantiles(values: pd.Series) -> dict[str, float]:
    q = values.quantile([0.5, 0.9, 0.95]).to_numpy()
    return {"median": float(q[0]), "p90": float(q[1]), "p95": float(q[2]), "max": float(values.max())}


def summary(parts: pd.DataFrame, m_bag: int, m_ctrl: int, labels: pd.Series | None = None,
            components_a: pd.DataFrame | None = None, grid: Sequence[tuple[int, int]] = GRID,
            n_boot: int = 2000, n_perm: int = 10_000, seed: int = 20261110) -> dict:
    """All quality-control figures for one model's decomposition (the table from decompose.summarise).

    labels: closed/open label by item, for the comparison of I_order between
    the two classes. components_a: the item-keyed components of the
    structural decomposition of the same model's surprisal, for the joint
    correlation table.
    """
    parts = parts.sort_values("item").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    halves = half_parts(parts)
    multi = parts["k"] >= 2
    gap = parts["S_full"] - (parts["S_ctrl"] - parts["I_bag"] - parts["I_order"] - parts["I_format"])

    v_bag = error_variance(parts["S_bag_even"], parts["S_bag_odd"])
    v_ctrl = error_variance(parts["S_ctrl_even"], parts["S_ctrl_odd"])
    var_bag, var_order = float(parts["I_bag"].var(ddof=1)), float(parts["I_order"].var(ddof=1))
    true_bag, true_order = var_bag - (v_bag + v_ctrl), var_order - v_bag

    reliability = {
        "I_bag": split_half(halves["I_bag_even"], halves["I_bag_odd"]),
        "I_order": split_half(halves["I_order_even"], halves["I_order_odd"]),
        "I_order_k_at_least_2": split_half(halves.loc[multi, "I_order_even"], halves.loc[multi, "I_order_odd"]),
        "S_bag": split_half(parts["S_bag_even"], parts["S_bag_odd"]),
        "S_ctrl": split_half(parts["S_ctrl_even"], parts["S_ctrl_odd"]),
    }
    out = {
        "n_targets": int(len(parts)),
        "m_bag": int(m_bag),
        "m_ctrl": int(m_ctrl),
        "identity_max_abs_gap_bits": float(gap.abs().max()),
        "n_targets_with_one_context_word": int((parts["k"] == 1).sum()),
        "I_order_is_zero_with_one_context_word": bool((parts.loc[parts["k"] == 1, "I_order"] == 0).all()),
        "n_multi_token_targets": int((parts["n_tok"] > 1).sum()),
        "reliability_target": RELIABILITY_TARGET,
        "reliability": reliability,
        "meets_target": {name: bool(reliability[name]["reliability"] >= RELIABILITY_TARGET)
                         for name in ("I_bag", "I_order")},
        "error_variance_bits2": {
            "S_bag": {"split_half": v_bag, "delta_method": float((parts["se_bag"] ** 2).mean())},
            "S_ctrl": {"split_half": v_ctrl, "delta_method": float((parts["se_ctrl"] ** 2).mean())},
        },
        "variance_bits2": {
            "I_bag": {"observed": var_bag, "error": v_bag + v_ctrl, "true": true_bag,
                      "reliability": true_bag / var_bag},
            "I_order": {"observed": var_order, "error": v_bag, "true": true_order,
                        "reliability": true_order / var_order},
        },
        "predicted_reliability": [
            {"m_bag": int(mb), "m_ctrl": int(mc),
             **predicted_reliability(true_bag, true_order, v_bag, v_ctrl, (m_bag, m_ctrl), (mb, mc))}
            for mb, mc in grid
        ],
        "standard_error_bits": {"S_bag": _quantiles(parts["se_bag"]), "S_ctrl": _quantiles(parts["se_ctrl"])},
        "log_mean_bias_bits": {
            name: {"at_median_se": log_mean_bias(parts[col].median()),
                   "at_p95_se": log_mean_bias(parts[col].quantile(0.95)),
                   "mean_from_split_halves": 0.5 * math.log(2.0) * v}
            for name, col, v in (("S_bag", "se_bag", v_bag), ("S_ctrl", "se_ctrl", v_ctrl))
        },
        "means_bits": {name: bootstrap_mean(parts[name], parts["item"] // 100, n_boot, rng)
                       for name in ("I_bag", "I_order", "I_format")},
        "sd_bits": {name: float(parts[name].std(ddof=1)) for name in ["S_full", *PARTS_B]},
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    out["means_positive"] = {name: bool(out["means_bits"][name]["lower"] > 0) for name in ("I_bag", "I_order")}

    if labels is not None:
        closed = (labels.reindex(parts["item"]) == "closed").to_numpy()
        test = permutation_test(parts["I_order"], closed, n_perm, rng)
        test_multi = permutation_test(parts.loc[multi, "I_order"], closed[multi.to_numpy()], n_perm, rng)
        out["I_order_closed_vs_open"] = {"first_group": "closed", "second_group": "open", "n_perm": int(n_perm),
                                         "all_targets": test, "k_at_least_2": test_multi}

    table = parts[["item", "S_full", *PARTS_B]]
    names_a: list[str] = []
    if components_a is not None:
        names_a = [c for c in ["S_surface", *PARTS_A] if c in components_a.columns]
        table = table.merge(components_a[["item", *names_a]], on="item", how="inner")
    out["n_targets_in_correlations"] = int(len(table))
    out["correlations"] = {a: {b: round(float(v), 6) for b, v in row.items()}
                           for a, row in table.drop(columns="item").corr().to_dict().items()}
    out["vif"] = {"context_parts": vif(table[PARTS_B])}
    if set(PARTS_A) <= set(names_a):
        out["vif"]["structural_parts"] = vif(table[PARTS_A])
    return out


def to_markdown(s: dict, title: str) -> str:
    """A short readable version of the summary."""
    rel = s["reliability"]
    lines = [
        f"# {title}",
        "",
        f"{s['n_targets']} targets; {s['m_bag']} bag draws and {s['m_ctrl']} control draws per target. "
        "No EEG data are involved. Every figure is in the JSON file next to this one.",
        "",
        "## Monte Carlo noise",
        "",
        "| Part | Correlation of halves | Reliability (Spearman-Brown) | Meets "
        f"{s['reliability_target']} |",
        "|---|---|---|---|",
    ]
    for name in ("I_bag", "I_order"):
        lines.append(f"| {name} | {rel[name]['r_halves']:.4f} | {rel[name]['reliability']:.4f} | "
                     f"{'yes' if s['meets_target'][name] else 'no'} |")
    lines += [
        f"| I_order, targets with two or more context words | {rel['I_order_k_at_least_2']['r_halves']:.4f} | "
        f"{rel['I_order_k_at_least_2']['reliability']:.4f} | |",
        "",
        f"Error variance from the split halves: S_bag {s['error_variance_bits2']['S_bag']['split_half']:.3f}, "
        f"S_ctrl {s['error_variance_bits2']['S_ctrl']['split_half']:.3f} bits squared "
        f"(delta method: {s['error_variance_bits2']['S_bag']['delta_method']:.3f} and "
        f"{s['error_variance_bits2']['S_ctrl']['delta_method']:.3f}). "
        f"Observed variance of I_bag {s['variance_bits2']['I_bag']['observed']:.3f} and of I_order "
        f"{s['variance_bits2']['I_order']['observed']:.3f} bits squared.",
        "",
        "Reliability expected with other numbers of draws (error variance proportional to 1 / M):",
        "",
        "| M_bag | M_ctrl | I_bag | I_order |",
        "|---|---|---|---|",
    ]
    for row in s["predicted_reliability"]:
        lines.append(f"| {row['m_bag']} | {row['m_ctrl']} | {row['I_bag']:.4f} | {row['I_order']:.4f} |")
    bias = s["log_mean_bias_bits"]
    lines += [
        "",
        f"Upward bias of the log of the Monte Carlo mean: S_ctrl {bias['S_ctrl']['at_median_se']:.3f} bits at the "
        f"median target and {bias['S_ctrl']['at_p95_se']:.3f} at the 95th percentile; S_bag "
        f"{bias['S_bag']['at_median_se']:.3f} and {bias['S_bag']['at_p95_se']:.3f}.",
        "",
        "## Behaviour of the parts",
        "",
        f"The identity S_full = S_ctrl - I_bag - I_order - I_format holds to "
        f"{s['identity_max_abs_gap_bits']:.1e} bits. {s['n_multi_token_targets']} targets have more than one token.",
        "",
        "| Part | Mean (bits) | 95% interval, sentence bootstrap |",
        "|---|---|---|",
    ]
    for name in ("I_bag", "I_order", "I_format"):
        m = s["means_bits"][name]
        lines.append(f"| {name} | {m['mean']:.3f} | {m['lower']:.3f} to {m['upper']:.3f} |")
    if "I_order_closed_vs_open" in s:
        t = s["I_order_closed_vs_open"]["all_targets"]
        lines += [
            "",
            f"Mean I_order of the {t['n_first']} closed-class targets: {t['mean_first']:.3f} bits; of the "
            f"{t['n_second']} open-class targets: {t['mean_second']:.3f} bits; difference {t['difference']:.3f} "
            f"(permutation p = {t['p_two_sided']:.4f}).",
        ]
    lines += ["", "## Collinearity", ""]
    for group, values in s["vif"].items():
        lines.append(f"Variance inflation factors, {group.replace('_', ' ')}: "
                     + ", ".join(f"{k} {v:.2f}" for k, v in values.items()) + ".")
    lines.append("")
    return "\n".join(lines)
