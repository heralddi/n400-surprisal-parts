"""The planned N400 models for one scored language model (docs/analysis_plan.md).

    python scripts/fit_n400.py gpt2 --recorded
    python scripts/fit_n400.py gpt2 --recorded --jobs 4
    python scripts/fit_n400.py gpt2 --simulate B-2 --out some/folder

Writes results/n400_<model>.json and results/n400_<model>.md: decomposition
A (models A1 to A5 with the sentence bootstrap of the chi-squared drops),
decomposition B, the positive control, the robustness variants R1 to R5 and
the held-out comparison. What is computed is described in
src/n400parts/n400.py. The report also cites the design analysis and, once
scripts/fit_bayes.py has run on the same results, the Bayesian category;
--report-only rebuilds it from the .json without fitting anything.

The response has to be named: --recorded for the recorded N400, or
--simulate with a scenario of the design analysis (A-1 ... B-3, or null).
With --simulate the recorded N400 is never read into a model, which shows
what the code reports when the truth is known. Simulated results do not go
into results/: --out is required and the file names say what they are.

With --recorded the scores must come from the extended design (300 bag and
500 control draws per target) and their quality control (scripts/run_qc.py)
must have been run; otherwise the script stops before the EEG table is read.
A model whose mean I_bag or I_order is not reliably positive in the quality
control is excluded from the inference of decomposition B (section 5 of the
plan): only decomposition A, the positive control, the variants without B
and the held-out comparison without I_bag and I_order are then computed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from n400parts import design_analysis as da
from n400parts import features, lists, n400
from n400parts.fetch import repo_root

SCENARIOS = ["A-1", "A-2", "A-3", "B-1", "B-2", "B-3", "null"]


def inside(path: Path, folder: Path) -> bool:
    """Whether path is folder or lies under it."""
    path, folder = path.resolve(), folder.resolve()
    return path == folder or folder in path.parents


def network_fits(results: Path) -> dict:
    """Slope per SD, z and chi-squared of each fully trained network of the reproduction, for the positive control."""
    table = pd.read_csv(results / "af2019_reproduction.tsv", sep="\t")
    last = table[table["epoch"] == table["epoch"].max()]
    fits = [{"network": f"{row.rnntype} {int(row.rep)}", "b": float(row.b_rep), "z": float(row.z_rep),
             "chi2": float(row.chi2_rep)} for row in last.itertuples()]
    return {"n": len(fits), "epoch": int(last["epoch"].iloc[0]), "fits": fits}


def design_expectation(results: Path) -> dict | None:
    """The mean chi-squared drops of the design analysis when every part counts like surprisal (scenario A-1)."""
    path = results / "design_analysis_A.json"
    if not path.is_file():
        return None
    simulated = json.loads(path.read_text(encoding="utf-8"))["scenarios"]["A-1"]["simulated"]
    return {"scenario": "A-1", "n_rep": int(simulated["n_rep"]),
            "drop_A1_A2": float(simulated["chi2_mean"]["drop_A1_A2"]),
            "drop_A1_A3": float(simulated["chi2_mean"]["drop_A1_A3"])}


def bayes_summary(folder: Path, stem: str, results: dict) -> dict | None:
    """The Bayesian re-estimation of the same results, if it was run on them; None otherwise."""
    path = folder / f"{stem}_bayes.json"
    if not path.is_file() or "excluded" in results["B"]:
        return None
    found = json.loads(path.read_text(encoding="utf-8"))
    same = (found["source"]["scores_sha256"] == results["source"]["scores_sha256"]
            and found.get("simulated") == results.get("simulated")
            and found.get("maximum_likelihood_category") == results["B"]["category"])
    if not same:
        return None
    return {"usable": bool(found["usable"]), "category": found["category"], "Delta": found["Delta"],
            "category_reported_first": found.get("category_reported_first", found["category"])}


def write_report(folder: Path, stem: str, title: str, results: dict) -> None:
    """The .md next to the .json; it also reads the design analysis and, if present, the Bayesian results."""
    extra = {"design_expectation": design_expectation(repo_root() / "results"),
             "bayes": bayes_summary(folder, stem, results)}
    (folder / f"{stem}.md").write_text(n400.to_markdown({**results, **extra}, title), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slug", help="model folder under derived/scores, e.g. gpt2")
    parser.add_argument("--n-boot", type=int, default=n400.N_BOOT, help="replicates of the sentence bootstrap")
    parser.add_argument("--jobs", type=int, default=1, help="processes for the bootstrap (default: 1)")
    parser.add_argument("--main-only", action="store_true",
                        help="leave out the robustness variants and the held-out comparison")
    response = parser.add_mutually_exclusive_group(required=True)
    response.add_argument("--recorded", action="store_true", help="fit the recorded N400")
    response.add_argument("--simulate", choices=SCENARIOS, default=None,
                          help="fit a response drawn from this scenario of the design analysis instead")
    response.add_argument("--report-only", action="store_true",
                          help="only rebuild the .md from results/n400_<model>.json, for example after the "
                               "Bayesian re-estimation")
    parser.add_argument("--seed", type=int, default=1, help="seed of the simulated response")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: results)")
    args = parser.parse_args(argv)
    results_dir = repo_root() / "results"
    out = args.out or results_dir
    if args.simulate and (args.out is None or inside(out, results_dir)):
        print("error: --simulate needs --out with a folder outside results/", file=sys.stderr)
        return 1
    if args.report_only:
        path = out / f"n400_{args.slug}.json"
        if not path.is_file():
            print(f"error: {path} not found; fit the models first", file=sys.stderr)
            return 1
        results = json.loads(path.read_text(encoding="utf-8"))
        write_report(out, f"n400_{args.slug}", f"N400 models: {args.slug}", results)
        print(f"rebuilt n400_{args.slug}.md from n400_{args.slug}.json")
        return 0

    started = time.time()
    try:
        inputs = n400.load(args.slug, blind=not args.recorded)
    except (ValueError, FileNotFoundError, lists.DecisionError, features.FeatureError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if args.simulate:
        frame = n400.assemble(inputs.trials, inputs.targets, inputs.parts, inputs.labels)
        response = n400.simulated_response(frame, args.simulate, da.reference_effects(), args.seed)
        inputs.trials = inputs.trials.assign(N400=response)

    results = n400.analyse(inputs, n_boot=args.n_boot, jobs=args.jobs)
    results["networks"] = network_fits(results_dir)
    with_b = "excluded" not in results["B"]
    if not args.main_only:
        uncorrected = n400.load(args.slug, corrected=False)
        results["robustness"] = n400.robustness(inputs, uncorrected.targets, uncorrected.parts,
                                                n400.parts_without_original(args.slug), decomposition_b=with_b)
        results["held_out"] = n400.held_out_comparisons(
            inputs.trials, inputs.targets, inputs.parts,
            extra=n400.HELD_OUT_EXTRA if with_b else ("S_syntax", "S_semantic"))
    stem, title = f"n400_{args.slug}", f"N400 models: {args.slug}"
    if args.simulate:
        results["simulated"] = {"scenario": args.simulate, "seed": args.seed}
        stem += f"_simulated_{args.simulate}"
        title = f"N400 models on a response simulated from scenario {args.simulate} (not a result): {args.slug}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    write_report(out, stem, title, results)
    b = results["B"]
    summary_b = ("excluded" if not with_b else f"{b['category']} (Delta {b['Delta']['estimate']:+.4f}, 95% interval "
                 f"[{b['Delta']['low']:+.4f}, {b['Delta']['high']:+.4f}])")
    flagged = n400.not_converged(results)
    print(f"{args.slug}: decomposition A {results['A']['A4']['category']}, decomposition B {summary_b}; "
          f"{'every fit converged' if not flagged else str(len(flagged)) + ' places with fits that did not converge'}"
          f"; wrote {stem}.json and {stem}.md ({time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
