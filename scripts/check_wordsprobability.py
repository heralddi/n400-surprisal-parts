"""Compare our full-pass surprisals with the wordsprobability package (laptop only).

    pip install -e '.[check]'          # wordsprobability 0.17, as for results/checks/wordsprobability_gpt2.json
    python scripts/check_wordsprobability.py                      # gpt2 and pythia-160m, if scored
    python scripts/check_wordsprobability.py --models gpt2

For each model that has scores under derived/scores/<slug>/, the script

1. writes the 205 displayed sentences, one per line, to a temporary file
   that is deleted afterwards (nothing from the corpus is committed);
2. runs wordsprobability.get_surprisal_per_word, which scores every sentence
   with a BOS token and returns one row per word with the corrected
   surprisal and, with return_buggy_surprisals, the plain subword sum;
3. aligns its rows with our targets by sentence and whitespace position,
   checking that the word counts agree and that every target's word matches;
4. compares its surprisal_buggy with our uncorrected and its surprisal with
   our corrected full-pass (with BOS) values, in nats; the target is
   < 1e-3 nats;
5. writes only the summary to results/checks/wordsprobability_<slug>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from n400parts import checks, data, score

# wordsprobability's model names for our model ids
PACKAGE_NAMES = {"gpt2": "gpt2-small", "gpt2-medium": "gpt2-medium", "EleutherAI/pythia-160m": "pythia-160m",
                 "EleutherAI/pythia-410m": "pythia-410m"}
DEFAULT_MODELS = ["gpt2", "EleutherAI/pythia-160m"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma-separated model ids")
    parser.add_argument("--out", type=Path, default=None, help="folder for the summaries (default: results/checks)")
    args = parser.parse_args(argv)

    try:
        import wordsprobability
    except ImportError:
        print("error: the wordsprobability package is not installed; run pip install -e '.[check]'", file=sys.stderr)
        return 1

    eeg = data.read_eeg()
    sentences_series = data.rebuild_sentences(eeg)
    corpus = score.load_corpus()
    sentence_order = sorted(corpus.displayed)
    out_dir = args.out or checks.checks_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    status = 0

    with tempfile.TemporaryDirectory() as tmp:
        text_file = Path(tmp) / "sentences.txt"
        text_file.write_text("\n".join(sentences_series[s] for s in sentence_order) + "\n", encoding="utf-8")
        text = text_file.read_text(encoding="utf-8").rstrip("\n")

        for model in [m.strip() for m in args.models.split(",") if m.strip()]:
            slug = score.model_slug(model)
            if model not in PACKAGE_NAMES:
                print(f"[{model}] skipped: wordsprobability has no model under this id")
                continue
            try:
                draws, _ = score.read_scores(slug)
            except FileNotFoundError as err:
                print(f"[{model}] skipped: {err}")
                continue
            except ValueError as err:  # the scores do not fit the current design or case decisions
                print(f"error: {err}", file=sys.stderr)
                return 1
            theirs = wordsprobability.get_surprisal_per_word(text=text, model_name=PACKAGE_NAMES[model],
                                                             return_buggy_surprisals=True)
            checks.check_word_counts(theirs, corpus.displayed, sentence_order)
            ours = checks.our_full_surprisals(draws)
            table = checks.wordsprobability_comparison(theirs, ours, corpus.displayed, sentence_order, corpus.targets)
            summary = checks.wordsprobability_summary(table)
            summary.update({"model": model, "wordsprobability": getattr(wordsprobability, "__version__", None)})
            with open(out_dir / f"wordsprobability_{slug}.json", "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
                fh.write("\n")
            verdict = "within" if summary["within_tolerance"] else "OUTSIDE"
            print(f"[{model}] {summary['n_words']} words; max |diff| uncorrected "
                  f"{summary['max_abs_diff_uncorrected_nats']:.2e}, corrected {summary['max_abs_diff_corrected_nats']:.2e} nats "
                  f"({verdict} {checks.WORDSPROBABILITY_TOLERANCE})")
            status = status or (0 if summary["within_tolerance"] else 1)
        os.remove(text_file)
    return status


if __name__ == "__main__":
    sys.exit(main())
