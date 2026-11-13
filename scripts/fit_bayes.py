"""Bayesian re-estimation of the model of decomposition B for one scored language model.

    python scripts/fit_bayes.py gpt2 --recorded
    python scripts/fit_bayes.py gpt2 --simulate B-2 --out some/folder

Needs PyMC (`pip install -e '.[stats]'`, an environment of its own). Writes
results/n400_<model>_bayes.json and .md. The model, its priors and the
sampler settings are in src/n400parts/bayes.py. If results/n400_<model>.json
exists, the category of the maximum-likelihood fit is set next to the
Bayesian one.

The response has to be named: --recorded for the recorded N400, or
--simulate with a scenario of the design analysis. With --simulate the
recorded N400 is never read into the model, and the output goes to --out
under a name that says so.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from n400parts import bayes, features, lists, n400
from n400parts import design_analysis as da
from n400parts.fetch import repo_root

SCENARIOS = ["B-1", "B-2", "B-3", "null"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slug", help="model folder under derived/scores, e.g. gpt2")
    parser.add_argument("--draws", type=int, default=bayes.DRAWS, help="kept draws per chain")
    parser.add_argument("--tune", type=int, default=bayes.TUNE, help="warm-up draws per chain")
    parser.add_argument("--chains", type=int, default=bayes.CHAINS)
    response = parser.add_mutually_exclusive_group(required=True)
    response.add_argument("--recorded", action="store_true", help="fit the recorded N400")
    response.add_argument("--simulate", choices=SCENARIOS, default=None,
                          help="fit a response drawn from this scenario of the design analysis instead")
    parser.add_argument("--seed", type=int, default=1, help="seed of the simulated response")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: results)")
    args = parser.parse_args(argv)
    results_dir = repo_root() / "results"
    out = args.out or results_dir
    if args.simulate and (args.out is None or out.resolve() == results_dir.resolve()
                          or results_dir.resolve() in out.resolve().parents):
        print("error: --simulate needs --out with a folder outside results/", file=sys.stderr)
        return 1

    started = time.time()
    try:
        inputs = n400.load(args.slug, blind=not args.recorded)
    except (ValueError, FileNotFoundError, lists.DecisionError, features.FeatureError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    excluded = n400.decomposition_b_excluded(inputs)
    if excluded and not args.simulate:
        print(f"error: {excluded}", file=sys.stderr)
        return 1
    frame = n400.assemble(inputs.trials, inputs.targets, inputs.parts, inputs.labels)
    if args.simulate:
        frame["N400"] = n400.simulated_response(frame, args.simulate, da.reference_effects(), args.seed)

    result = bayes.fit_context_model(frame, draws=args.draws, tune=args.tune, chains=args.chains)
    result = {"source": inputs.source, "n_trials": int(len(frame)), **result}
    stem, title = f"n400_{args.slug}_bayes", f"Bayesian model of decomposition B: {args.slug}"
    maximum_likelihood = None
    if args.simulate:
        result["simulated"] = {"scenario": args.simulate, "seed": args.seed}
        stem += f"_simulated_{args.simulate}"
        title = (f"Bayesian model of decomposition B on a response simulated from scenario {args.simulate} "
                 f"(not a result): {args.slug}")
    elif (results_dir / f"n400_{args.slug}.json").is_file():
        maximum_likelihood = json.loads((results_dir / f"n400_{args.slug}.json").read_text(encoding="utf-8"))["B"]
        result["maximum_likelihood_category"] = maximum_likelihood["category"]
        result["category_reported_first"] = (bayes.more_conservative(result["category"],
                                                                     maximum_likelihood["category"])
                                             if result["usable"] else maximum_likelihood["category"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    (out / f"{stem}.md").write_text(bayes.to_markdown(result, title, maximum_likelihood), encoding="utf-8")
    delta = result["Delta"]
    print(f"{args.slug}: category {result['category']}, Delta {delta['mean']:+.4f} [{delta['low']:+.4f}, "
          f"{delta['high']:+.4f}], {result['divergences']} divergent transitions, largest R-hat "
          f"{result['max_rhat']:.3f}, smallest effective sample size {result['min_ess']:.0f}, "
          f"{'usable' if result['usable'] else 'NOT usable'} after {len(result['attempts'])} run(s); wrote "
          f"{stem}.json and {stem}.md ({time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
