"""Quality control of a model's context decomposition (no EEG data involved).

    python scripts/run_qc.py gpt2
    python scripts/run_qc.py gpt2 --m-bag 50 --m-ctrl 20

Writes results/qc/<model>_m<M_bag>_<M_ctrl>.json and a short .md next to it.
With --m-bag and --m-ctrl only the first draws of every target are used,
which shows what a smaller design gives. What each figure means is explained
in src/n400parts/qc.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from n400parts import data, lists, qc, score
from n400parts.fetch import repo_root


def closed_labels() -> pd.Series:
    """closed/open label of every analysable target, by item (from data/lists/closed_class.tsv)."""
    eeg = data.read_eeg()
    tok = data.tokens(eeg)
    analysable = np.sort(data.prepare_eeg(eeg, data.read_subjects())["item"].unique())
    types = data.type_table(tok, analysable)
    labels = lists.token_labels(tok, types, lists.closed_class(types))
    return pd.Series(labels.to_numpy(), index=tok["item"].to_numpy(), name="label").loc[analysable]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slug", help="model folder under derived/scores, e.g. gpt2")
    parser.add_argument("--m-bag", type=int, default=None, help="use only the first M bag draws of every target")
    parser.add_argument("--m-ctrl", type=int, default=None, help="use only the first M control draws")
    parser.add_argument("--uncorrected", action="store_true", help="word probabilities without the correction")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: results/qc)")
    args = parser.parse_args(argv)

    try:
        parts, manifest = score.read_parts(args.slug, corrected=not args.uncorrected,
                                           m_bag=args.m_bag, m_ctrl=args.m_ctrl)
        labels = closed_labels()
    except (ValueError, FileNotFoundError, lists.DecisionError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    used = manifest["used_draws"]
    components_path = repo_root() / "results" / f"decompA_{args.slug}_components.tsv"
    components = pd.read_csv(components_path, sep="\t") if components_path.is_file() else None

    summary = qc.summary(parts, used["m_bag"], used["m_ctrl"], labels=labels, components_a=components)
    summary["scores"] = {
        "model": manifest.get("model"),
        "revision": manifest.get("revision"),
        "sha256": manifest["output"]["sha256"],
        "draws_scored": manifest["design_depth"],
        "corrected": not args.uncorrected,
    }
    out = args.out or repo_root() / "results" / "qc"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.slug}_m{used['m_bag']}_{used['m_ctrl']}" + ("_uncorrected" if args.uncorrected else "")
    with open(out / f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    title = f"Quality control of the context decomposition: {args.slug}"
    (out / f"{stem}.md").write_text(qc.to_markdown(summary, title), encoding="utf-8")

    rel = summary["reliability"]
    print(f"{args.slug}, {used['m_bag']} bag and {used['m_ctrl']} control draws: reliability I_bag "
          f"{rel['I_bag']['reliability']:.4f}, I_order {rel['I_order']['reliability']:.4f} "
          f"(target {summary['reliability_target']}); wrote {stem}.json and {stem}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
