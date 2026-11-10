"""Decomposition A, question 1: surprisal regressed on the linguistic predictors (no N400 involved).

    python scripts/fit_surprisal_features.py devarda
    python scripts/fit_surprisal_features.py gpt2
    python scripts/fit_surprisal_features.py gpt2 --uncorrected

SOURCE says where the surprisal of the analysable target words comes from:

devarda       The GPT-2 small surprisal released by de Varda et al. (2024),
              s_GPT2 converted from nats to bits, for the targets whose
              sentence text matches their file and that GPT-2 does not split
              into several tokens. The analysis plan allows it as a stand-in
              for our own scores in this regression only.
a model slug  The corrected S_full of the full pass in derived/scores/<slug>/
              (the displayed sentence prefix, with BOS), for every target.
              --uncorrected takes the token probabilities without the
              word-probability correction, which is robustness variant R1 of
              the analysis plan.

The predictors, the regression, the rule for a missing semantic distance and
the components are described in src/n400parts/features.py. The EEG table is
read for its covariates and reject flags only: its N400 column is dropped as
soon as the file is read.

Outputs (numbers keyed by item or by predictor name; no words)
    results/decompA_<source>_coefficients.tsv   term, block, estimate (bits
        per SD of the predictor), se, ci_low and ci_high (95%), vif, and the
        mean and sd the predictor was standardised with
    results/decompA_<source>_summary.json       the targets used, R-squared,
        the R-squared increment of every block when it is entered last, the
        targets whose semantic distance was set to the mean, the SD of every
        component, their correlations, and what the inputs were
    results/decompA_<source>_components.tsv     item, S_full, S_surface,
        S_syntax, S_semantic, S_resid, S_full_minus_syntax and
        S_full_minus_struct, in bits
With --uncorrected the names begin with decompA_<source>_uncorrected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from n400parts import data, design, features, fetch, score

DEVARDA = "devarda"


def results_dir() -> Path:
    return fetch.repo_root() / "results"


def file_stem(source: str, corrected: bool = True) -> str:
    return f"decompA_{source}" + ("" if corrected else "_uncorrected")


def compute(source: str, corrected: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The coefficient table, the component table and the summary for one source of surprisal."""
    eeg = features.read_eeg_blind()
    annotation, annotation_manifest = features.read_annotation()
    predictors = features.predictor_table(features.surface_table(eeg, data.read_subjects()), annotation)
    targets = set(predictors["item"])
    source = DEVARDA if source == DEVARDA else score.model_slug(source)
    info: dict = {"source": source, "n_analysable_targets": len(targets)}
    if source == DEVARDA:
        if not corrected:
            raise ValueError("the released surprisal has no corrected and uncorrected version")
        matched = data.match_devarda(data.read_devarda(), data.rebuild_sentences(eeg), data.tokens(eeg))
        values = features.devarda_surprisal(matched)
        table = features.attach_response(predictors, values, complete=False)
        info.update({
            "response": "released s_GPT2 of de Varda et al. (2024), nats divided by ln 2",
            "n_without_text_match": len(targets - set(matched["item"])),
            "n_multi_token": len((targets & set(matched["item"])) - set(values.index)),
            "all_measures_sha256": fetch.load_sources()["devarda"].files["all_measures.csv"],
        })
    else:
        draws, manifest = score.read_scores(source)
        table = features.attach_response(predictors, features.full_surprisal(draws, corrected))
        info.update({
            "response": ("corrected" if corrected else "uncorrected") + " S_full of the full pass, in bits",
            "corrected": corrected,
            "model": manifest["model"],
            "revision": manifest["revision"],
            "scores_sha256": manifest["output"]["sha256"],
        })
    fit, parts, summary = features.decomposition_a(table)
    info.update(summary)
    info["annotation_sha256"] = annotation_manifest["files"][features.FEATURES_FILE]["sha256"]
    info["data_EEG_sha256"] = design.source_summary()["data_EEG_sha256"]
    return fit.coefficient_table(), parts, info


def write(out: Path, stem: str, coefficients: pd.DataFrame, parts: pd.DataFrame, summary: dict) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}_coefficients.tsv", out / f"{stem}_summary.json", out / f"{stem}_components.tsv"]
    coefficients.to_csv(paths[0], sep="\t", index=False, float_format="%.6f", lineterminator="\n")
    with open(paths[1], "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    parts.to_csv(paths[2], sep="\t", index=False, float_format="%.6f", lineterminator="\n")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", metavar="SOURCE", help=f"{DEVARDA}, or the slug of a scored model such as gpt2")
    parser.add_argument("--uncorrected", action="store_true",
                        help="token probabilities without the word-probability correction (scored models only)")
    parser.add_argument("--out", type=Path, default=None, help="where to write the three files (default: results)")
    args = parser.parse_args(argv)
    try:
        coefficients, parts, summary = compute(args.source, corrected=not args.uncorrected)
    except (OSError, ValueError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    source = summary["source"]
    paths = write(args.out or results_dir(), file_stem(source, not args.uncorrected), coefficients, parts, summary)
    increments = summary["r2_increment_last"]
    n_mean = summary["set_to_mean"]["semantic_distance"]["n_targets"]
    print(f"decomposition A ({source}): {summary['n_targets']} targets, R-squared {summary['r2']:.4f}; entered "
          f"last, the syntactic block adds {increments['syntactic']:.4f} and the semantic block "
          f"{increments['semantic']:.4f}; semantic distance set to the mean for {n_mean} "
          f"target{'' if n_mean == 1 else 's'}; wrote {', '.join(str(p) for p in paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
