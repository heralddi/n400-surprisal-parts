"""Look closer at the networks whose refit differs most from the published fit in lmm_EEG.csv.

    python scripts/check_af2019_mismatches.py                  # see --min-gap
    python scripts/check_af2019_mismatches.py --nets SRN_1000_2_surprisal

The networks are taken from results/af2019_reproduction.tsv: every row outside
the tolerances, and every row whose chi2 differs from the published one by at
least --min-gap (default 1e-4). For each, three fits of the same data are
compared:

published  the fit in lmm_EEG.csv. Its deviance is not published, but it
           follows from chi2: the baseline deviance minus chi2. This assumes
           that the original baseline fit reached the same deviance as ours.
ml         the maximum-likelihood fit, from both starts as in
           reproduce_af2019.py, keeping the lower deviance.
zero       the same model without (0+surp|subj_nr), that is, with the
           variance of the by-participant surprisal slope held at zero.

For each fit the table gives its deviance minus that of the ml fit, the theta
of the surprisal slope where known, chi2, b and z of surprisal, and the
differences from the published values. Written to
results/af2019_mismatches.tsv; nothing is tuned to match.
"""

from __future__ import annotations

import os

# One BLAS thread, as in reproduce_af2019.py; this must happen before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from n400parts import data, fetch, lmm

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOLERANCE = {"chi2": 0.05, "b": 0.001, "z": 0.01}
COLUMNS = ["rnntype", "epoch", "rep", "reason", "fit", "deviance_minus_ml", "theta_surp", "chi2", "b", "z",
           "d_chi2", "d_b", "d_z"]
FITS = ("published", "ml", "zero")


def outside_tolerance(table: pd.DataFrame) -> pd.Series:
    return ((table["d_chi2"].abs() >= TOLERANCE["chi2"]) | (table["d_b"].abs() >= TOLERANCE["b"])
            | (table["d_z"].abs() >= TOLERANCE["z"]))


def select(table: pd.DataFrame, min_gap: float, nets: list[data.Network] | None) -> list[tuple[data.Network, str]]:
    if nets:
        return [(net, "chosen") for net in nets]
    outside = outside_tolerance(table)
    chosen = []
    for row, out in zip(table.itertuples(), outside, strict=True):
        if out:
            reason = "outside tolerance"
        elif abs(row.d_chi2) >= min_gap:
            reason = f"|d chi2| >= {min_gap:g}"
        else:
            continue
        chosen.append((data.Network(row.rnntype, int(row.epoch), int(row.rep)), reason))
    return chosen


def best_fit(design: lmm.Design, base_theta: dict[str, float]) -> lmm.LMMFit:
    """The lower-deviance fit of a warm start (baseline theta, 0.5 for new terms) and a cold start."""
    model = lmm.LinearMixedModel.from_design(design)
    warm = model.fit(lmm.warm_start(design.term_names, base_theta))
    cold = model.fit()
    return warm if warm.deviance <= cold.deviance else cold


def compare(net: data.Network, reason: str, frame: pd.DataFrame, surprisal: pd.DataFrame,
            published: pd.DataFrame, base: lmm.LMMFit) -> list[dict]:
    joined, _ = data.attach_surprisal(frame, surprisal, net.column)
    base_theta = dict(zip(base.term_names, base.theta, strict=True))
    ml = best_fit(lmm.af_design(joined), base_theta)
    zero = best_fit(lmm.af_design(joined, surprisal_slope=False), base_theta)
    for fit in (ml, zero):
        if not fit.converged:
            print(f"warning: {net.column}: a fit did not pass the convergence checks: {fit.messages}",
                  file=sys.stderr)
    pub = published.loc[net.column]
    values = {
        "published": (base.deviance - pub.chi2, np.nan, pub.chi2, pub.b_surp, pub.z_surp),
        "ml": (ml.deviance, ml.theta[ml.term_names.index("(0+surp|subj_nr)")], base.deviance - ml.deviance,
               ml.coef("surp"), ml.zvalue("surp")),
        "zero": (zero.deviance, 0.0, base.deviance - zero.deviance, zero.coef("surp"), zero.zvalue("surp")),
    }
    rows = []
    for name in FITS:
        deviance, theta_surp, chi2, b, z = values[name]
        rows.append({"rnntype": net.rnntype, "epoch": net.epoch, "rep": net.rep, "reason": reason, "fit": name,
                     "deviance_minus_ml": deviance - ml.deviance, "theta_surp": theta_surp,
                     "chi2": chi2, "b": b, "z": z,
                     "d_chi2": chi2 - pub.chi2, "d_b": b - pub.b_surp, "d_z": z - pub.z_surp})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=RESULTS / "af2019_reproduction.tsv",
                        help="the output of reproduce_af2019.py")
    parser.add_argument("--min-gap", type=float, default=1e-4,
                        help="also take rows within tolerance whose |d chi2| is at least this (default 1e-4)")
    parser.add_argument("--nets", help="comma-separated surprisal.csv columns, instead of choosing from the table")
    parser.add_argument("--out", type=Path, default=RESULTS / "af2019_mismatches.tsv",
                        help="output table (default: results/af2019_mismatches.tsv)")
    parser.add_argument("--raw-dir", type=Path, default=None, help="fetched data (default data/raw)")
    args = parser.parse_args(argv)

    try:
        raw = args.raw_dir or fetch.raw_dir()
        fetch.verify(fetch.load_sources()["af2019"], raw / "af2019")
    except fetch.FetchError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    table = pd.read_csv(args.table, sep="\t", keep_default_na=False, dtype={"rnntype": str})
    nets = [data.parse_surprisal_column(c.strip()) for c in args.nets.split(",") if c.strip()] if args.nets else None
    chosen = select(table, args.min_gap, nets)
    print(f"{len(chosen)} network(s) chosen from {args.table.name}", flush=True)
    # If the published and refitted baselines differed, every chi2 would be off by that much.
    within = ~outside_tolerance(table)
    print(f"median chi2 difference (refit minus published) over the {int(within.sum())} rows within tolerance: "
          f"{table.loc[within, 'd_chi2'].median():+.1e}", flush=True)

    frame = data.prepare_eeg(raw=raw)
    surprisal = data.read_surprisal(raw)
    published = data.read_published_fits(raw).set_index("column")
    base = lmm.LinearMixedModel.from_design(lmm.af_design(frame, surprisal=False)).fit()
    stored = args.table.with_name("af2019_baseline.json")
    if stored.exists():
        stored_deviance = json.loads(stored.read_text())["deviance"]
        if abs(stored_deviance - base.deviance) > 1e-6:
            raise SystemExit(f"the baseline deviance {base.deviance:.6f} differs from {stored_deviance:.6f} in {stored}")

    rows = []
    for net, reason in chosen:
        rows.extend(compare(net, reason, frame, surprisal, published, base))
        ml, zero = rows[-2], rows[-1]
        print(f"{net.rnntype} epoch {net.epoch} rep {net.rep} ({reason}): published deviance minus ML optimum "
              f"{rows[-3]['deviance_minus_ml']:+.2e}, zero-variance fit minus ML optimum "
              f"{zero['deviance_minus_ml']:+.2e}; d z: ML {ml['d_z']:+.2e}, zero variance {zero['d_z']:+.2e}",
              flush=True)

    out = pd.DataFrame(rows, columns=COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, sep="\t", index=False, float_format="%.10g", na_rep="NA")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
