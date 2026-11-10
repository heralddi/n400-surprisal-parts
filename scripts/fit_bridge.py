"""The bridge between the two decompositions (question 4 of the analysis plan; no N400 involved).

    python scripts/fit_bridge.py gpt2

Ordinary least-squares regressions of I_order and of I_bag, the order part
and the bag part of the surprisal of every analysable target under one scored
model, on the standardised predictors of decomposition A. For each of the
two, the R-squared increment of the syntactic block when it is entered last;
the analysis plan expects the larger one for I_order. The difference of the
two increments gets a 95% percentile interval from a bootstrap over
sentences. The details are in src/n400parts/features.py.

The scores have to come from the extended design, with at least 300 bag and
500 control draws for every target. Scores of fewer draws are refused and
nothing is written, because the Monte Carlo noise of the two parts would
distort the comparison (features.check_bridge_draws).

--uncorrected takes the token probabilities without the word-probability
correction, which is robustness variant R1 of the analysis plan. The EEG
table is read for its covariates and reject flags only: its N400 column is
dropped as soon as the file is read.

Outputs (numbers keyed by predictor name; no words)
    results/bridge_<slug>_coefficients.tsv   both regressions: response,
        term, block, estimate (bits per SD of the predictor), se, ci_low and
        ci_high (95%), vif, and the mean and sd the predictor was
        standardised with
    results/bridge_<slug>_summary.json       R-squared and the block
        increments of both regressions, the difference of the syntactic
        increments with its interval, the number of bootstrap replicates and
        the seed, the smallest numbers of draws per target, and what the
        inputs were
With --uncorrected the names begin with bridge_<slug>_uncorrected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from n400parts import decompose, design, features, fetch, score


def results_dir() -> Path:
    return fetch.repo_root() / "results"


def file_stem(slug: str, corrected: bool = True) -> str:
    return f"bridge_{slug}" + ("" if corrected else "_uncorrected")


def load_predictors() -> tuple[pd.DataFrame, dict]:
    """The predictor table of the analysable targets and the manifest of the annotation."""
    return features.read_predictors()


def compute(model: str, corrected: bool = True) -> tuple[pd.DataFrame, dict]:
    """The coefficient table of both regressions and the summary, for the scores of one model."""
    slug = score.model_slug(model)
    draws, manifest = score.read_scores(slug)
    smallest = features.check_bridge_draws(draws)
    table, annotation_manifest = load_predictors()
    bag, ctrl, _ = design.read_design()
    parts = decompose.summarise(draws, bag, ctrl, corrected=corrected).set_index("item")
    for name in features.BRIDGE_RESPONSES:
        table = features.attach_response(table, parts[name], name)
    result = features.bridge(table)
    summary = {
        "source": slug,
        "corrected": corrected,
        "model": manifest["model"],
        "revision": manifest["revision"],
        "scores_sha256": manifest["output"]["sha256"],
        **smallest,
        **result.summary(),
        "annotation_sha256": annotation_manifest["files"][features.FEATURES_FILE]["sha256"],
        "data_EEG_sha256": design.source_summary()["data_EEG_sha256"],
    }
    return result.coefficient_table(), summary


def write(out: Path, stem: str, coefficients: pd.DataFrame, summary: dict) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}_coefficients.tsv", out / f"{stem}_summary.json"]
    coefficients.to_csv(paths[0], sep="\t", index=False, float_format="%.6f", lineterminator="\n")
    with open(paths[1], "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slug", metavar="SLUG", help="the slug of a scored model, such as gpt2")
    parser.add_argument("--uncorrected", action="store_true",
                        help="token probabilities without the word-probability correction")
    parser.add_argument("--out", type=Path, default=None, help="where to write the two files (default: results)")
    args = parser.parse_args(argv)
    try:
        coefficients, summary = compute(args.slug, corrected=not args.uncorrected)
    except (OSError, ValueError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    paths = write(args.out or results_dir(), file_stem(summary["source"], not args.uncorrected), coefficients, summary)
    block = summary["block"]
    order, bag = (summary["regressions"][name]["r2_increment_last"][block] for name in features.BRIDGE_RESPONSES)
    diff = summary["increment_difference"]
    print(f"bridge ({summary['source']}): entered last, the {block} block adds {order:.4f} to the R-squared of "
          f"I_order and {bag:.4f} to that of I_bag; difference {diff['estimate']:.4f}, 95% interval "
          f"[{diff['ci_low']:.4f}, {diff['ci_high']:.4f}] over {diff['n_boot']} sentence-bootstrap replicates; "
          f"wrote {', '.join(str(p) for p in paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
