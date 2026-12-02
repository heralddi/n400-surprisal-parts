"""Figures of the main results of GPT-2 small (results/n400_gpt2.json and results/n400_gpt2_bayes.json).

    python scripts/make_figures.py
    python scripts/make_figures.py --out some/folder

Writes three PNG files to figures/:
    decomposition_a.png   model A4 (the components of surprisal and their
                          contrasts with the residual, per bit) above model A5
                          (the structural predictors, per SD)
    decomposition_b.png   the four terms of decomposition B and Delta, by
                          maximum likelihood and in the Bayesian model
    positive_control.png  the GPT-2 surprisal effect per SD next to the 18
                          fully trained networks of the reproduction

Every figure shows estimates with their 95% intervals; the reports in results/
give the same numbers in tables. The figures are drawn with matplotlib's
default settings and its bundled DejaVu Sans font, so that they do not depend
on the settings or fonts of the machine they are drawn on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from n400parts.fetch import repo_root  # noqa: E402

Z95 = 1.959963984540054
FIGURES = ("decomposition_a.png", "decomposition_b.png", "positive_control.png")

# colours: blue and vermilion of the colour-blind-safe set of Okabe and Ito, greys for text and lines
COLOURS = ("#0072b2", "#d55e00")
MARKERS = ("o", "D")
BACKGROUND, TEXT, GREY_TEXT, GRID, SPINE, ZERO = "#ffffff", "#222222", "#555555", "#e5e5e5", "#bbbbbb", "#888888"

A4_LABELS = {"S_syntax": "syntactic part (S_syntax)", "S_semantic": "semantic part (S_semantic)",
             "S_resid": "residual (S_resid)"}
A4_CONTRASTS = {"syntax_minus_resid": "S_syntax slope minus S_resid slope",
                "semantic_minus_resid": "S_semantic slope minus S_resid slope"}
A5_LABELS = {"n_dependents": "number of dependents", "head_distance": "distance to the head",
             "depth": "syntactic depth", "closure": "constituents closed", "semantic_distance": "semantic distance"}
B_LABELS = {"S_ctrl": "S_ctrl (after random words)", "I_bag": "I_bag (which words came before)",
            "I_order": "I_order (their order)", "I_format": "I_format (punctuation, capitals)"}
DELTA_LABEL = "Delta (I_order slope minus I_bag slope)"

# the names of the categories in the decision tables of the plan (A-i as amendment (6) has it read)
A_NAMES = {"A-i": "no detectable difference between the parts", "A-ii": "structure-weighted",
           "A-iii": "structure-only", "A-iv": "inconclusive", "not determined": "the fit did not converge"}
B_NAMES = {"B-A": "one number is enough", "B-B": "bag-like", "B-C": "partial", "B-D": "order-weighted",
           "B-E": "inconclusive", "other": "not foreseen by the table", "not determined": "the fit did not converge"}
PRIMARY = "corrected, BOS"                     # the primary variant of the positive control


# ---------------------------------------------------------------------------
# The rows of each figure: label, estimate, low, high
# ---------------------------------------------------------------------------

def rows_a4(results: dict) -> list[tuple[str, float, float, float]]:
    slopes = results["A"]["A4"]["slopes"]
    return [(A4_LABELS[name], slopes[name]["estimate"], slopes[name]["low"], slopes[name]["high"])
            for name in A4_LABELS]


def rows_a4_contrasts(results: dict) -> list[tuple[str, float, float, float]]:
    contrasts = results["A"]["A4"]["contrasts"]
    return [(A4_CONTRASTS[name], contrasts[name]["estimate"], contrasts[name]["low"], contrasts[name]["high"])
            for name in A4_CONTRASTS]


def rows_a5(results: dict) -> list[tuple[str, float, float, float]]:
    slopes = results["A"]["A5"]["slopes"]
    return [(A5_LABELS[name], slopes[name]["estimate"], slopes[name]["low"], slopes[name]["high"])
            for name in A5_LABELS]


def rows_b(results: dict, bayes: dict | None) -> list[tuple[str, tuple, tuple | None]]:
    """Per row: label, (estimate, low, high) by maximum likelihood, and the Bayesian (mean, low, high) or None."""
    out = []
    for name, label in B_LABELS.items():
        ml = results["B"]["slopes"][name]
        post = bayes["slopes"][name] if bayes else None
        out.append((label, (ml["estimate"], ml["low"], ml["high"]),
                    (post["mean"], post["low"], post["high"]) if post else None))
    ml, post = results["B"]["Delta"], bayes["Delta"] if bayes else None
    out.append((DELTA_LABEL, (ml["estimate"], ml["low"], ml["high"]),
                (post["mean"], post["low"], post["high"]) if post else None))
    return out


def rows_control(results: dict) -> tuple[list, list]:
    """GPT-2 variants and networks: label, slope per SD, low, high (Wald intervals from slope and z)."""
    gpt2 = []
    for name, row in results["positive_control"].items():
        sd = row["sd_bits"]
        label = f"GPT-2 small ({name}; primary)" if name == PRIMARY else f"GPT-2 small ({name})"
        gpt2.append((label, row["estimate"] * sd, row["low"] * sd, row["high"] * sd))
    networks = []
    for fit in results["networks"]["fits"]:
        se = fit["b"] / fit["z"]
        networks.append((fit["network"], fit["b"], fit["b"] - Z95 * se, fit["b"] + Z95 * se))
    return gpt2, networks


def usable_bayes(results: dict, bayes: dict | None) -> dict | None:
    """The Bayesian results, if they were computed from the same scores and maximum-likelihood fit and are usable
    (the same conditions under which scripts/fit_n400.py names them in the report); None otherwise."""
    if bayes is None or "excluded" in results["B"]:
        return None
    same = (bayes.get("source", {}).get("scores_sha256") == results["source"]["scores_sha256"]
            and bayes.get("simulated") == results.get("simulated")
            and bayes.get("maximum_likelihood_category") == results["B"]["category"])
    return bayes if same and bayes.get("usable") is True else None


def category_b_line(results: dict, bayes: dict | None) -> str:
    ml = results["B"]["category"]
    if bayes is None:
        return f"category {ml}: {B_NAMES.get(ml, ml)} (maximum likelihood only)"
    first = bayes.get("category_reported_first", ml)
    if bayes["category"] == ml:
        return f"category {ml}: {B_NAMES.get(ml, ml)} (maximum likelihood and Bayesian)"
    return (f"category {first}: {B_NAMES.get(first, first)} "
            f"(maximum likelihood {ml}, Bayesian {bayes['category']})")


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def style(ax, xlabel: str) -> None:
    ax.set_facecolor(BACKGROUND)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="x", colors=GREY_TEXT, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=TEXT, labelsize=9.5, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0.0, color=ZERO, linewidth=1.0, zorder=1)
    ax.set_xlabel(xlabel, color=GREY_TEXT, fontsize=9)


def interval(ax, y: float, estimate: float, low: float, high: float, colour: str, marker: str = "o") -> None:
    ax.plot([low, high], [y, y], color=colour, linewidth=1.6, solid_capstyle="butt", zorder=2)
    ax.plot([estimate], [y], marker=marker, markersize=7 if marker == "o" else 6, color=colour,
            markeredgecolor=BACKGROUND, markeredgewidth=1.5, linestyle="none", zorder=3)


def title(ax, text: str, subtitle: str) -> None:
    """Title and a grey subtitle of one or more lines above the axes."""
    ax.set_title(text + "\n" * (subtitle.count("\n") + 1), loc="left", fontsize=11, color=TEXT, pad=2)
    ax.text(0.0, 1.0, subtitle, transform=ax.transAxes, fontsize=9, color=GREY_TEXT, va="bottom", linespacing=1.3)


def dot_panel(ax, rows, colour: str, apart: list | None = None) -> None:
    """Rows from top to bottom; the rows of `apart` follow a little below the others."""
    rows, apart = list(rows), list(apart or [])
    positions = [len(rows) + len(apart) - index + (0.5 if apart else 0.0) for index in range(len(rows))]
    positions += [len(apart) - index for index in range(len(apart))]
    for y, (label, estimate, low, high) in zip(positions, rows + apart):
        interval(ax, y, estimate, low, high, colour)
    ax.set_yticks(positions, [row[0] for row in rows + apart])
    ax.set_ylim(min(positions) - 0.6, max(positions) + 0.6)


def figure_a(results: dict, path: Path) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 7.8), gridspec_kw={"height_ratios": [5.5, 5]})
    dot_panel(top, rows_a4(results), COLOURS[0], apart=rows_a4_contrasts(results))
    style(top, "microvolts per bit (negative: more negative N400)")
    category = results["A"]["A4"]["category"]
    reading = f"category {category}: {A_NAMES.get(category, category)}"
    if category == "A-i":
        reading += "\n(both contrasts with the residual contain zero)"
    title(top, "Model A4: components of GPT-2 surprisal", reading)
    dot_panel(bottom, rows_a5(results), COLOURS[0])
    style(bottom, "microvolts per SD of the predictor (negative: more negative N400)")
    tests = results["A"]["A5"]["tests"]
    title(bottom, "Model A5: structural predictors added to surprisal",
          f"likelihood-ratio tests, Holm-corrected: syntactic block p {_p(tests['syntactic']['p_holm'])},\n"
          f"semantic distance p {_p(tests['semantic']['p_holm'])}; the intervals of single predictors\n"
          "are descriptive")
    fig.tight_layout(h_pad=3)
    _save(fig, path)


def figure_b(results: dict, bayes: dict | None, path: Path) -> None:
    rows = rows_b(results, bayes)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    # the four terms, then Delta a little apart below them
    positions = [len(rows) - 1 - index + (0.0 if index == len(rows) - 1 else 0.5) for index in range(len(rows))]
    for (label, ml, post), y in zip(rows, positions):
        interval(ax, y + (0.13 if post else 0.0), *ml, COLOURS[0], MARKERS[0])
        if post:
            interval(ax, y - 0.13, *post, COLOURS[1], MARKERS[1])
    ax.set_yticks(positions, [row[0] for row in rows])
    ax.set_ylim(min(positions) - 0.6, max(positions) + 0.6)
    style(ax, "microvolts per bit (surprisal effect: S_ctrl negative, information terms positive)")
    title(ax, "Decomposition B: surprisal split by ablation of the context", category_b_line(results, bayes))
    where = " (upper line of each pair)" if bayes else ""
    handles = [plt.Line2D([], [], color=COLOURS[0], marker=MARKERS[0], markeredgecolor=BACKGROUND, linewidth=1.6,
                          label=f"maximum likelihood, Wald 95% interval{where}")]
    if bayes:
        handles.append(plt.Line2D([], [], color=COLOURS[1], marker=MARKERS[1], markeredgecolor=BACKGROUND,
                                  linewidth=1.6, label="Bayesian, 95% posterior interval (lower line)"))
    fig.tight_layout()
    _legend_below(fig, ax, handles, columns=1)
    _save(fig, path)


def figure_control(results: dict, path: Path) -> None:
    gpt2, networks = rows_control(results)
    rows = [(row, 0) for row in gpt2] + [(row, 1) for row in networks]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    positions = []
    for index, (row, series) in enumerate(rows):
        y = len(rows) - index + (0.6 if index < len(gpt2) else 0.0)
        positions.append(y)
        interval(ax, y, row[1], row[2], row[3], COLOURS[series], MARKERS[series])
    ax.set_yticks(positions, [row[0] for row, _ in rows])
    ax.set_ylim(min(positions) - 0.8, max(positions) + 0.8)
    style(ax, "microvolts per SD of surprisal (negative: more negative N400)")
    title(ax, "Positive control: the surprisal effect on the N400",
          "slope per SD with Wald 95% interval, in the model of Aurnhammer & Frank (2019)")
    handles = [plt.Line2D([], [], color=COLOURS[0], marker=MARKERS[0], markeredgecolor=BACKGROUND, linewidth=1.6,
                          label="GPT-2 small (this project; BOS: beginning-of-sequence token)"),
               plt.Line2D([], [], color=COLOURS[1], marker=MARKERS[1], markeredgecolor=BACKGROUND, linewidth=1.6,
                          label="fully trained networks of Aurnhammer & Frank (2019), refitted")]
    fig.tight_layout()
    _legend_below(fig, ax, handles, columns=1)
    _save(fig, path)


def _legend_below(fig, ax, handles, columns: int) -> None:
    """The legend 0.55 inch under the axes, below the axis title, where it cannot cover the data."""
    height = ax.get_position().height * fig.get_figheight()
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.55 / height), ncol=columns, fontsize=8.5,
              frameon=False, labelcolor=TEXT, borderaxespad=0.0, handlelength=2.2)


def _p(p: float) -> str:
    return "< 0.001" if p < 1e-3 else f"= {p:.3f}"


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, facecolor=BACKGROUND, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: figures)")
    args = parser.parse_args(argv)
    results_dir = repo_root() / "results"
    path = results_dir / "n400_gpt2.json"
    if not path.is_file():
        print(f"error: {path} not found; run `make n400` first", file=sys.stderr)
        return 1
    results = json.loads(path.read_text(encoding="utf-8"))
    bayes_path = results_dir / "n400_gpt2_bayes.json"
    found = json.loads(bayes_path.read_text(encoding="utf-8")) if bayes_path.is_file() else None
    bayes = usable_bayes(results, found)
    if found is not None and bayes is None:
        print(f"note: {bayes_path.name} is not drawn (another fit, or not usable)", file=sys.stderr)
    out = args.out or repo_root() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with matplotlib.rc_context():               # matplotlib's defaults, not the settings or fonts of this machine
        matplotlib.rcdefaults()
        plt.rcParams["font.family"] = "DejaVu Sans"
        figure_a(results, out / FIGURES[0])
        written.append(FIGURES[0])
        if "excluded" in results["B"]:
            print(f"note: decomposition B is excluded ({results['B']['excluded']}); {FIGURES[1]} is not drawn",
                  file=sys.stderr)
        else:
            figure_b(results, bayes, out / FIGURES[1])
            written.append(FIGURES[1])
        figure_control(results, out / FIGURES[2])
        written.append(FIGURES[2])
    print(f"wrote {', '.join(written)} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
