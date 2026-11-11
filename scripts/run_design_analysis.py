"""Design analysis of the planned N400 models (the recorded N400 is not used).

    python scripts/run_design_analysis.py                  # both decompositions, GPT-2 small
    python scripts/run_design_analysis.py --only B --jobs 4
    python scripts/run_design_analysis.py --report-only    # rebuild the .md from the .json files

Writes results/design_analysis_A.json, results/design_analysis_B.json and
results/design_analysis.md. With 200 simulated data sets per scenario a run
takes about three quarters of an hour on one core; the result does not depend
on --jobs. With several jobs, give every process one linear-algebra thread
(OMP_NUM_THREADS=1, as `make design-analysis` does). What the figures mean is
explained in src/n400parts/design_analysis.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from n400parts import design_analysis as da
from n400parts import features, lists
from n400parts.fetch import repo_root

FILES = {"A": "design_analysis_A.json", "B": "design_analysis_B.json"}
REPORT = "design_analysis.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(FILES), default=None, help="one decomposition instead of both")
    parser.add_argument("--slug", default="gpt2", help="model folder under derived/scores (default: gpt2)")
    parser.add_argument("--n-rep", type=int, default=200, help="simulated data sets per scenario (default: 200)")
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--jobs", type=int, default=1, help="processes for the simulation (default: 1)")
    parser.add_argument("--report-only", action="store_true", help="only rebuild the .md from the .json files")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: results)")
    args = parser.parse_args(argv)
    out = args.out or repo_root() / "results"
    out.mkdir(parents=True, exist_ok=True)

    if not args.report_only:
        reference = da.reference_effects()
        for key in ([args.only] if args.only else sorted(FILES)):
            try:
                frame, source = da.load_frame(key, args.slug)
                direct = da.load_direct_frame(args.slug) if key == "A" else None
            except (ValueError, FileNotFoundError, lists.DecisionError, features.FeatureError) as err:
                print(f"error: {err}", file=sys.stderr)
                return 1
            started = time.time()
            result = da.analyse(key, frame, reference, n_rep=args.n_rep, seed=args.seed, jobs=args.jobs)
            if direct is not None:
                result["direct"] = da.direct_precision(direct, reference)
            with open(out / FILES[key], "w", encoding="utf-8") as fh:
                json.dump({"reference": reference, "source": source, **result}, fh, indent=2)
                fh.write("\n")
            contrast = next(iter(da.CONTRASTS[key]))
            print(f"{key}: standard error of {contrast} {result['precision'][contrast]['se']:.4f} "
                  f"({result['precision'][contrast]['se_over_b_star']:.2f} b_star); wrote {FILES[key]} "
                  f"({time.time() - started:.0f} s)")

    results = {}
    for key, name in FILES.items():
        if (out / name).is_file():
            results[key] = json.loads((out / name).read_text(encoding="utf-8"))
    if not results:
        print(f"error: no design analysis in {out}; run without --report-only first", file=sys.stderr)
        return 1
    (out / REPORT).write_text(da.to_markdown(results), encoding="utf-8")
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
