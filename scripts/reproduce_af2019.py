"""Refit the N400 models of Aurnhammer & Frank (2019) for every RNN and compare with lmm_EEG.csv.

    python scripts/reproduce_af2019.py                 # all 162 networks
    python scripts/reproduce_af2019.py --epochs 9      # the 18 fully trained networks
    python scripts/reproduce_af2019.py --reference     # the six networks checked in tests/test_lmm.py
    python scripts/reproduce_af2019.py --nets GRU_6470000_0_surprisal,LSTM_1000_0_surprisal
    python scripts/reproduce_af2019.py --summary       # only summarise the output so far

The baseline model (no surprisal) is fitted once. Each network's model is then
fitted twice, in one of --workers processes that each use a single BLAS
thread: from the baseline theta with 0.5 for the new by-participant surprisal
slope (the warm start), and from 0.5 for every term (the cold start). The fit
with the lower deviance is kept.

Three files are written to the folder of --out (by default results/):

af2019_reproduction.tsv
    One row per network: chi2, b and z of surprisal as published in
    lmm_EEG.csv and as refitted here, their differences, avsurp, the seconds
    spent on the network (both starts) and `converged`. That flag means that
    the kept fit passed the checks of LinearMixedModel.fit: a small gradient,
    and no lower deviance from moving any one variance parameter on its own.
    It does not rule out a lower optimum elsewhere.
af2019_fits.tsv
    The kept fit of every network in more detail: its deviance and theta, the
    deviance reached from each start, which start was kept, the largest
    gradient component and the number of optimiser rounds.
af2019_baseline.json
    The baseline fit.

Rows are appended to the two tables as fits finish, and networks already in
both are skipped, so an interrupted run is resumed by running the same command
again. A resumed run refuses to mix rows computed against a different
baseline.
"""

from __future__ import annotations

import os

# One BLAS thread per process; this must happen before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import io
import json
import multiprocessing
import platform
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from n400parts import __version__, data, fetch, lmm

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLUMNS = ["rnntype", "epoch", "rep", "chi2_pub", "chi2_rep", "d_chi2", "b_pub", "b_rep", "d_b",
           "z_pub", "z_rep", "d_z", "avsurp_pub", "avsurp_rep", "seconds", "converged"]
TERMS = ["(1|subj_nr)", "(0+surp|subj_nr)", *(f"(0+{v}|subj_nr)" for v in lmm.AF_SUBJECT_SLOPES), "(1|item)"]


def theta_column(term: str) -> str:
    """Column name for a term's theta: (1|subj_nr) -> theta_subj_nr, (0+surp|subj_nr) -> theta_surp_subj_nr."""
    covariate, group = term.strip("()").split("|")
    covariate = covariate.removeprefix("0+")
    return f"theta_{group}" if covariate == "1" else f"theta_{covariate}_{group}"


FIT_COLUMNS = ["rnntype", "epoch", "rep", "deviance", "deviance_warm", "deviance_cold", "kept",
               "max_abs_gradient", "rounds", "seconds_warm", "seconds_cold", *map(theta_column, TERMS)]
FITS_NAME = "af2019_fits.tsv"
BASELINE_NAME = "af2019_baseline.json"
TOLERANCE = {"chi2": 0.05, "b": 0.001, "z": 0.01}
# Two starts whose deviances differ by more than this are reported.
START_GAP = 1e-6
REFERENCE_NETS = [data.Network("GRU", 9, 1), data.Network("SRN", 9, 1), data.Network("LSTM", 9, 1),
                  data.Network("LSTM", 9, 4), data.Network("GRU", 9, 3), data.Network("LSTM", 1, 1)]


# ---------------------------------------------------------------------------
# Work done in the worker processes
# ---------------------------------------------------------------------------

_STATE: dict = {}


def set_state(frame: pd.DataFrame, surprisal: pd.DataFrame, published: pd.DataFrame,
              base_theta: dict[str, float], base_deviance: float) -> None:
    _STATE.update(frame=frame, surprisal=surprisal, published=published.set_index("column"),
                  base_theta=base_theta, base_deviance=base_deviance)


def init_worker(raw: str, base_theta: dict[str, float], base_deviance: float) -> None:
    raw_path = Path(raw)
    set_state(data.prepare_eeg(raw=raw_path), data.read_surprisal(raw_path), data.read_published_fits(raw_path),
              base_theta, base_deviance)


def fit_network(net: data.Network) -> tuple[dict, dict]:
    """Fit one network from both starts; return its output row and the details of the kept fit."""
    start = time.perf_counter()
    frame, avsurp = data.attach_surprisal(_STATE["frame"], _STATE["surprisal"], net.column)
    design = lmm.af_design(frame, surprisal=True)
    if design.term_names != TERMS:
        raise RuntimeError(f"unexpected random-effect terms {design.term_names}")
    model = lmm.LinearMixedModel.from_design(design)
    warm = model.fit(lmm.warm_start(design.term_names, _STATE["base_theta"]))  # 0.5 for (0+surp|subj_nr)
    cold = model.fit()  # 0.5 for every term
    fit, kept = (warm, "warm") if warm.deviance <= cold.deviance else (cold, "cold")
    seconds = time.perf_counter() - start
    pub = _STATE["published"].loc[net.column]
    chi2 = _STATE["base_deviance"] - fit.deviance
    b, z = fit.coef("surp"), fit.zvalue("surp")
    row = {
        "rnntype": net.rnntype, "epoch": net.epoch, "rep": net.rep,
        "chi2_pub": pub.chi2, "chi2_rep": chi2, "d_chi2": chi2 - pub.chi2,
        "b_pub": pub.b_surp, "b_rep": b, "d_b": b - pub.b_surp,
        "z_pub": pub.z_surp, "z_rep": z, "d_z": z - pub.z_surp,
        "avsurp_pub": pub.avsurp, "avsurp_rep": avsurp,
        "seconds": seconds, "converged": fit.converged,
    }
    details = {
        "rnntype": net.rnntype, "epoch": net.epoch, "rep": net.rep,
        "deviance": fit.deviance, "deviance_warm": warm.deviance, "deviance_cold": cold.deviance, "kept": kept,
        "max_abs_gradient": float(np.abs(fit.gradient).max()), "rounds": fit.rounds,
        "seconds_warm": warm.seconds, "seconds_cold": cold.seconds,
        **{theta_column(term): value for term, value in zip(fit.term_names, fit.theta, strict=True)},
    }
    return row, details


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

def format_row(row: dict, columns: list[str] = COLUMNS) -> str:
    cells = []
    for col in columns:
        value = row[col]
        if col in ("rnntype", "kept"):
            cells.append(str(value))
        elif col in ("epoch", "rep", "rounds"):
            cells.append(str(int(value)))
        elif col == "converged":
            cells.append("true" if value else "false")
        elif col.startswith("seconds"):
            cells.append(f"{value:.3f}")
        elif col.startswith("deviance") or col.startswith("theta"):
            cells.append(f"{value:.17g}")  # deviances near 1.7e5 are compared to 1e-6
        else:
            cells.append(f"{value:.10g}")
    return "\t".join(cells) + "\n"


def empty_table(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series(dtype=object) for col in columns})


def read_table(path: Path, columns: list[str] = COLUMNS) -> pd.DataFrame:
    """Read an output table, dropping what an interrupted or older run may have left behind:
    repeated header lines, blank lines and a last line cut short (no line end). The networks
    concerned are then simply fitted again."""
    if not path.exists() or path.stat().st_size == 0:
        return empty_table(columns)
    header = "\t".join(columns)
    lines = path.read_text().splitlines(keepends=True)
    if lines[0].rstrip("\r\n") != header:
        raise SystemExit(f"{path} does not start with the expected header\n  {header}\nmove it away first")
    body = [line for line in lines[1:] if line.strip() and line.rstrip("\r\n") != header]
    if body and not body[-1].endswith("\n"):
        body.pop()
    table = pd.read_csv(io.StringIO(header + "\n" + "".join(body)), sep="\t", keep_default_na=False,
                        dtype={"rnntype": str, "kept": str, "converged": str})
    if "converged" in table.columns:
        table["converged"] = data.parse_flag(table["converged"], "converged")
    return table


def write_table(path: Path, table: pd.DataFrame, columns: list[str] = COLUMNS) -> None:
    """Write a table sorted by architecture, epoch and repetition, replacing the file in one step."""
    order = {t: i for i, t in enumerate(data.RNN_TYPES)}
    table = table.sort_values(["rnntype", "epoch", "rep"], key=lambda s: s.map(order) if s.name == "rnntype" else s)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in table.to_dict("records"):
            fh.write(format_row(row, columns))
    os.replace(tmp, path)


def net_keys(table: pd.DataFrame) -> list[tuple[str, int, int]]:
    return list(zip(table["rnntype"], table["epoch"].astype(int), table["rep"].astype(int)))


def load_outputs(out: Path, repair: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The output table and the fit details, restricted to networks present in both.

    With repair=True both files are rewritten sorted and clean (which also
    creates them, with their header, when missing), so that new rows can be
    appended.
    """
    fits_path = out.with_name(FITS_NAME)
    table, details = read_table(out, COLUMNS), read_table(fits_path, FIT_COLUMNS)
    both = set(net_keys(table)) & set(net_keys(details))
    alone = (set(net_keys(table)) | set(net_keys(details))) - both
    if alone:
        print(f"{len(alone)} network(s) appear in only one of {out.name} and {FITS_NAME}; "
              "they are left out and fitted again", flush=True)
    keys = ["rnntype", "epoch", "rep"]
    table = table.loc[np.array([k in both for k in net_keys(table)], dtype=bool)]
    table = table.drop_duplicates(keys, keep="last")
    details = details.loc[np.array([k in both for k in net_keys(details)], dtype=bool)]
    details = details.drop_duplicates(keys, keep="last")
    if repair:
        write_table(out, table, COLUMNS)
        write_table(fits_path, details, FIT_COLUMNS)
    return table.reset_index(drop=True), details.reset_index(drop=True)


def within_tolerance(table: pd.DataFrame) -> pd.Series:
    return ((table["d_chi2"].abs() < TOLERANCE["chi2"]) & (table["d_b"].abs() < TOLERANCE["b"])
            & (table["d_z"].abs() < TOLERANCE["z"]))


def summarise(table: pd.DataFrame, details: pd.DataFrame, base_deviance: float | None = None) -> None:
    if table.empty:
        print("no rows yet")
        return
    ok = within_tolerance(table)
    print(f"rows: {len(table)}; within tolerance (|d chi2| < {TOLERANCE['chi2']}, |d b| < {TOLERANCE['b']}, "
          f"|d z| < {TOLERANCE['z']}): {int(ok.sum())} of {len(table)}")
    nine = table["epoch"] == 9
    if nine.any():
        print(f"fully trained (epoch 9): {int(ok[nine].sum())} of {int(nine.sum())} within tolerance")
    print(f"not converged: {int((~table['converged'].astype(bool)).sum())}")
    secs = table["seconds"].astype(float)
    print(f"seconds per network (two starts): median {secs.median():.2f}, mean {secs.mean():.2f}, "
          f"max {secs.max():.2f}")
    print(f"largest differences: |d chi2| {table['d_chi2'].abs().max():.2e}, |d b| {table['d_b'].abs().max():.2e}, "
          f"|d z| {table['d_z'].abs().max():.2e}, |d avsurp| "
          f"{(table['avsurp_rep'] - table['avsurp_pub']).abs().max():.2e}")
    gap = (details["deviance_warm"] - details["deviance_cold"]).abs()
    print(f"warm and cold starts: largest deviance difference {gap.max():.2e}; "
          f"{int((gap > START_GAP).sum())} network(s) differ by more than {START_GAP:g}; "
          f"largest gradient component at a kept fit {details['max_abs_gradient'].max():.2e}")
    if base_deviance is not None:
        merged = table.merge(details, on=["rnntype", "epoch", "rep"])
        implied = merged["chi2_rep"] + merged["deviance"]
        print(f"baseline deviance implied by every row (chi2_rep + deviance) minus the stored one: "
              f"largest {(implied - base_deviance).abs().max():.1e}")
    if (~ok).any():
        print("outside tolerance:")
        print(table.loc[~ok, COLUMNS].to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def choose_networks(args) -> list[data.Network]:
    if args.reference:
        return list(REFERENCE_NETS)
    if args.nets:
        return [data.parse_surprisal_column(c.strip()) for c in args.nets.split(",") if c.strip()]
    nets = data.networks()
    if args.epochs:
        wanted = {int(e) for e in args.epochs.split(",")}
        nets = [n for n in nets if n.epoch in wanted]
    if args.rnntypes:
        wanted_types = {t.strip() for t in args.rnntypes.split(",")}
        nets = [n for n in nets if n.rnntype in wanted_types]
    return nets


def fit_baseline(frame: pd.DataFrame) -> tuple[lmm.LMMFit, float]:
    start = time.perf_counter()
    fit = lmm.LinearMixedModel.from_design(lmm.af_design(frame, surprisal=False)).fit()
    return fit, time.perf_counter() - start


def check_baseline(path: Path, fit: lmm.LMMFit, seconds: float, have_rows: bool) -> None:
    """Store the baseline fit, or, when rows exist already, make sure it matches the stored one."""
    if have_rows:
        if not path.exists():
            raise SystemExit(f"the output already has rows but {path} is missing, so it is unknown which "
                             "baseline they were computed against. Move the output tables away and run again.")
        stored = json.loads(path.read_text())
        if abs(stored["deviance"] - fit.deviance) > 1e-6:
            raise SystemExit(
                f"the baseline deviance {fit.deviance:.6f} differs from the stored {stored['deviance']:.6f} "
                f"({path}); rows in the output were computed against the stored one. Move the output "
                "tables and the baseline file away and run again.")
        return
    record = {
        "model": "N400 ~ baseline + log_freq*nr_char*word_pos + (1|subj_nr) + (0+baseline|subj_nr) "
                 "+ (0+log_freq|subj_nr) + (0+nr_char|subj_nr) + (0+word_pos|subj_nr) + (1|item)",
        "deviance": fit.deviance, "nobs": fit.nobs, "sigma2": fit.sigma2,
        "theta": dict(zip(fit.term_names, fit.theta.tolist())),
        "beta": dict(zip(fit.xnames, fit.beta.tolist())),
        "converged": fit.converged, "max_abs_gradient": float(np.abs(fit.gradient).max()),
        "seconds": round(seconds, 3),
        "n400parts": __version__, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
    }
    path.write_text(json.dumps(record, indent=2) + "\n")


def run_fits(todo: list[data.Network], workers: int, init: tuple) -> Iterator[tuple[data.Network, object]]:
    """Yield (network, (row, details)) as fits finish, or (network, exception) for a failed one.
    With workers=0 the fits run in this process."""
    # A failed network is reported and left out of the output, so the next run tries it again.
    if workers == 0:
        init_worker(*init)
        for net in todo:
            try:
                yield net, fit_network(net)
            except Exception as err:
                yield net, err
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=init_worker,
                             initargs=init) as pool:
        futures = {pool.submit(fit_network, net): net for net in todo}
        for future in as_completed(futures):
            try:
                yield futures[future], future.result()
            except Exception as err:
                yield futures[future], err


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--reference", action="store_true", help="only the six reference networks")
    pick.add_argument("--nets", help="comma-separated surprisal.csv column names")
    parser.add_argument("--epochs", help="comma-separated epochs (1-9) to include")
    parser.add_argument("--rnntypes", help="comma-separated architectures (SRN, GRU, LSTM)")
    parser.add_argument("--workers", type=int, default=4,
                        help="worker processes (default 4; 0 fits in this process)")
    parser.add_argument("--limit", type=int, default=None, help="fit at most this many new networks")
    parser.add_argument("--out", type=Path, default=RESULTS / "af2019_reproduction.tsv",
                        help="output table; the other two files go to the same folder")
    parser.add_argument("--raw-dir", type=Path, default=None, help="fetched data (default data/raw)")
    parser.add_argument("--summary", action="store_true", help="only summarise the existing output")
    args = parser.parse_args(argv)

    out: Path = args.out
    base_path = out.with_name(BASELINE_NAME)
    if args.summary:
        table, details = load_outputs(out, repair=False)
        stored = json.loads(base_path.read_text())["deviance"] if base_path.exists() else None
        summarise(table, details, stored)
        return 0

    try:
        raw = args.raw_dir or fetch.raw_dir()
        fetch.verify(fetch.load_sources()["af2019"], raw / "af2019")
    except fetch.FetchError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    table, _ = load_outputs(out)
    done = set(net_keys(table))
    todo = [n for n in choose_networks(args) if tuple(n) not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"{out}: {len(table)} rows present, {len(todo)} network(s) to fit", flush=True)

    frame = data.prepare_eeg(raw=raw)
    base, base_seconds = fit_baseline(frame)
    print(f"baseline: deviance {base.deviance:.6f}, converged {base.converged}, {base_seconds:.2f} s", flush=True)
    check_baseline(base_path, base, base_seconds, have_rows=len(table) > 0)

    failures = 0
    if todo:
        start = time.perf_counter()
        base_theta = dict(zip(base.term_names, base.theta.tolist(), strict=True))
        init = (str(raw), base_theta, base.deviance)
        with open(out, "a") as rows_fh, open(out.with_name(FITS_NAME), "a") as fits_fh:
            for count, (net, result) in enumerate(run_fits(todo, args.workers, init), 1):
                if isinstance(result, Exception):
                    failures += 1
                    print(f"[{count}/{len(todo)}] {net.column}: FAILED: {result!r}", flush=True)
                    continue
                row, details = result
                rows_fh.write(format_row(row, COLUMNS))
                rows_fh.flush()
                fits_fh.write(format_row(details, FIT_COLUMNS))
                fits_fh.flush()
                flag = "" if within_tolerance(pd.DataFrame([row])).iloc[0] else "  OUTSIDE TOLERANCE"
                print(f"[{count}/{len(todo)}] {net.rnntype} epoch {net.epoch} rep {net.rep}: "
                      f"chi2 {row['chi2_rep']:.5f} (d {row['d_chi2']:+.1e}), b {row['b_rep']:.6f} "
                      f"(d {row['d_b']:+.1e}), z {row['z_rep']:.6f} (d {row['d_z']:+.1e}), "
                      f"{row['seconds']:.2f} s{flag}", flush=True)
        print(f"{len(todo) - failures} network(s) in {time.perf_counter() - start:.1f} s wall time "
              f"with {args.workers} worker(s)", flush=True)

    table, details = load_outputs(out)
    summarise(table, details, base.deviance)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
