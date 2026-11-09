"""The by-item regression of the N400 on the released GPT-2 small surprisal (no torch needed).

    python scripts/by_item_gpt2_slope.py

This is the earliest look at the N400 in this project that involves a
language model, disclosed in docs/analysis_plan.md: the mean analysable
N400 of every target word, regressed by ordinary least squares on the
surprisal that de Varda et al. (2024) released for GPT-2 small (s_GPT2,
converted from nats to bits). It uses the released values only, never our
own scores, and it is not a result of the analysis plan.

The main fit covers the analysable targets whose sentence text matches the
released file and that GPT-2 does not split into several tokens; the fit over
all text-matched targets is reported as well. Only the fitted numbers are
written, to results/checks/by_item_gpt2_slope.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from n400parts import checks, data, fetch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write by_item_gpt2_slope.json (default: results/checks)")
    args = parser.parse_args(argv)
    try:
        eeg = data.read_eeg()
        trials = data.prepare_eeg(eeg, data.read_subjects())
        matched = data.match_devarda(data.read_devarda(), data.rebuild_sentences(eeg), data.tokens(eeg))
    except (OSError, ValueError, fetch.FetchError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    result = checks.by_item_slope(trials, matched)
    out = (args.out or checks.checks_dir()) / "by_item_gpt2_slope.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    main_fit, all_fit = result["single_token_items"], result["all_matched_items"]
    print(f"by-item N400 on released GPT-2 small surprisal: {main_fit['slope_uv_per_bit']:.4f} uV/bit "
          f"(SE {main_fit['se_uv_per_bit']:.4f}) over {main_fit['n_items']} single-token text-matched targets; "
          f"{all_fit['slope_uv_per_bit']:.4f} uV/bit over all {all_fit['n_items']} text-matched targets; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
