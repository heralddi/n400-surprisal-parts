"""The planned N400 models for one scored language model (docs/analysis_plan.md).

    python scripts/fit_n400.py gpt2 --recorded
    python scripts/fit_n400.py gpt2 --recorded --jobs 4
    python scripts/fit_n400.py gpt2 --simulate B-2 --out some/folder

Writes results/n400_<model>.json and results/n400_<model>.md: decomposition
A (models A1 to A5 with the sentence bootstrap of the chi-squared drops),
decomposition B, the positive control, the robustness variants R1 to R5 and
the held-out comparison. What is computed is described in
src/n400parts/n400.py.

The response has to be named: --recorded for the recorded N400, or
--simulate with a scenario of the design analysis (A-1 ... B-3, or null).
With --simulate the recorded N400 is never read into a model, which shows
what the code reports when the truth is known. Simulated results do not go
into results/: --out is required and the file names say what they are.

The context decomposition needs the scores of the extended design (300 bag
and 500 control draws per target) and their quality control
(scripts/run_qc.py); without them the script stops, unless the response is
simulated.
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


def check_depth(used: dict, simulate: bool) -> str | None:
    """Why the scores cannot be analysed, or None when they can."""
    need = (features.BRIDGE_MIN_BAG_DRAWS, features.BRIDGE_MIN_CTRL_DRAWS)
    if simulate or (used["m_bag"] >= need[0] and used["m_ctrl"] >= need[1]):
        return None
    return (f"the scores hold {used['m_bag']} bag and {used['m_ctrl']} control draws per target; the N400 models "
            f"need the extended design ({need[0]} and {need[1]}). Score it first (docs/laptop.md).")


def reliabilities(slug: str, used: dict, results: Path) -> dict | None:
    """Split-half reliability of I_bag and I_order from the quality control of these scores, if it was run."""
    path = results / "qc" / f"{slug}_m{used['m_bag']}_{used['m_ctrl']}.json"
    if not path.is_file():
        return None
    found = json.loads(path.read_text(encoding="utf-8"))["reliability"]
    return {name: float(found[name]["reliability"]) for name in ("I_bag", "I_order")}


def network_range(results: Path) -> dict:
    """Slope per SD, z and chi-squared of the fully trained networks of the reproduction."""
    table = pd.read_csv(results / "af2019_reproduction.tsv", sep="\t")
    last = table[table["epoch"] == table["epoch"].max()]
    out = {"n": int(len(last))}
    for column, name in (("b_rep", "b"), ("z_rep", "z"), ("chi2_rep", "chi2")):
        out[f"{name}_min"], out[f"{name}_max"] = float(last[column].min()), float(last[column].max())
    return out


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
    parser.add_argument("--seed", type=int, default=1, help="seed of the simulated response")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: results)")
    args = parser.parse_args(argv)
    results_dir = repo_root() / "results"
    out = args.out or results_dir
    if args.simulate and (args.out is None or out.resolve() == results_dir.resolve()):
        print("error: --simulate needs --out with a folder other than results/", file=sys.stderr)
        return 1

    started = time.time()
    try:
        inputs = n400.load(args.slug, blind=not args.recorded)
    except (ValueError, FileNotFoundError, lists.DecisionError, features.FeatureError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    used = inputs.source["draws_used"]
    problem = check_depth(used, bool(args.simulate))
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    reliability = reliabilities(args.slug, used, results_dir)
    if reliability is None and not args.simulate:
        print("error: no quality control for these scores; run scripts/run_qc.py first", file=sys.stderr)
        return 1
    if args.simulate:
        frame = n400.assemble(inputs.trials, inputs.targets, inputs.parts, inputs.labels)
        response = n400.simulated_response(frame, args.simulate, da.reference_effects(), args.seed)
        inputs.trials = inputs.trials.assign(N400=response)

    results = n400.analyse(inputs, n_boot=args.n_boot, jobs=args.jobs, reliabilities=reliability)
    results["networks"] = network_range(results_dir)
    if not args.main_only:
        uncorrected = n400.load(args.slug, corrected=False)
        results["robustness"] = n400.robustness(inputs, uncorrected.targets, uncorrected.parts,
                                                n400.parts_without_original(args.slug))
        results["held_out"] = n400.held_out_comparisons(inputs.trials, inputs.targets, inputs.parts)
    stem, title = f"n400_{args.slug}", f"N400 models: {args.slug}"
    if args.simulate:
        results["simulated"] = {"scenario": args.simulate, "seed": args.seed}
        stem += f"_simulated_{args.simulate}"
        title = f"N400 models on a response simulated from scenario {args.simulate} (not a result): {args.slug}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    (out / f"{stem}.md").write_text(n400.to_markdown(results, title), encoding="utf-8")
    print(f"{args.slug}: decomposition A {results['A']['A4']['category']}, decomposition B "
          f"{results['B']['category']} (Delta {results['B']['Delta']['estimate']:+.4f}, 95% interval "
          f"[{results['B']['Delta']['low']:+.4f}, {results['B']['Delta']['high']:+.4f}]); wrote {stem}.json and "
          f"{stem}.md ({time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
