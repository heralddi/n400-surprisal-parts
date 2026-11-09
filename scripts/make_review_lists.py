"""Write local review files that show the words behind the type ids in data/lists/.

    python scripts/make_review_lists.py            # write data/review/*.tsv
    python scripts/make_review_lists.py --apply    # copy reviewed decisions back into data/lists/

The committed decision files (data/lists/closed_class.tsv and
data/lists/sentence_initial_case.tsv) name word types by integer id only, so
that no word of the corpus enters the repository. This script joins them with
the fetched data and writes two tab-separated files to data/review/, which git
ignores:

closed_class_review.tsv
    type_id, word, n_analysable, n_tokens, label, note: one row per analysable
    word type, most frequent first. label is the current decision (blank if
    the type has none yet).
sentence_initial_case_review.tsv
    type_id, word, n_initial, keep_case, note: one row per type that starts a
    sentence, with the word as it appears there.

Edit the label or keep_case column in the review files, then run the script
with --apply: it checks the values, drops the word columns and rewrites the
committed files, keeping the notes and the header comments except for the
Status entry, which then records the date of the review. Nothing else in the
repository is touched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

from n400parts import data, fetch, lists

REVIEW_COLUMNS = {
    "closed_class": ["type_id", "word", "n_analysable", "n_tokens", "label", "note"],
    "sentence_initial_case": ["type_id", "word", "n_initial", "keep_case", "note"],
}


def review_dir() -> Path:
    return fetch.repo_root() / "data" / "review"


def load_types() -> tuple[pd.DataFrame, pd.DataFrame]:
    eeg = data.read_eeg()
    tok = data.tokens(eeg)
    analysable = data.prepare_eeg(eeg, data.read_subjects())
    return tok, data.type_table(tok, analysable["item"])


def current_decisions(path: Path, column: str) -> pd.DataFrame:
    """The committed decisions, or an empty table when the file does not exist yet."""
    if not path.is_file():
        return pd.DataFrame(columns=["type_id", column, "note"])
    return lists.read_decisions(path, column)


def write_review(path: Path, frame: pd.DataFrame, header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for line in header:
            fh.write(f"# {line}\n")
        frame.to_csv(fh, sep="\t", index=False, lineterminator="\n")


def make_review_files(out: Path, tok: pd.DataFrame | None = None, types: pd.DataFrame | None = None,
                      closed_path: Path | None = None, initial_path: Path | None = None) -> None:
    """Write the two review files to out (defaults: the fetched data and the committed decision files)."""
    if tok is None or types is None:
        tok, types = load_types()
    closed_path = lists.closed_class_file() if closed_path is None else closed_path
    initial_path = lists.sentence_initial_case_file() if initial_path is None else initial_path

    closed = types[types["n_analysable"] > 0].merge(current_decisions(closed_path, "label"), on="type_id", how="left")
    closed = closed.sort_values(["n_analysable", "key"], ascending=[False, True])
    closed = closed.rename(columns={"key": "word"})[REVIEW_COLUMNS["closed_class"]].fillna("")
    write_review(out / "closed_class_review.tsv", closed, [
        "Review file for data/lists/closed_class.tsv (local only; never commit: it names corpus words).",
        "label: closed = determiners, pronouns (possessives included), prepositions and particles, conjunctions and",
        "subordinators, auxiliaries and modals, negation and infinitival to; open = everything else. A type with several",
        "uses gets the label of its majority use in these sentences.",
        "Edit the label column, then run: python scripts/make_review_lists.py --apply",
    ])

    first = tok[tok["word_pos"] == 1].copy()
    first["type_id"] = data.token_type_ids(first, types)
    shown = first.groupby("type_id")["word"].agg(lambda s: sorted(set(s.str.strip(".,")))[0])
    initial = types[types["n_initial"] > 0].merge(current_decisions(initial_path, "keep_case"), on="type_id", how="left")
    initial["word"] = initial["type_id"].map(shown)
    initial = initial.sort_values(["n_initial", "key"], ascending=[False, True])
    initial = initial[REVIEW_COLUMNS["sentence_initial_case"]].fillna("")
    write_review(out / "sentence_initial_case_review.tsv", initial, [
        "Review file for data/lists/sentence_initial_case.tsv (local only; never commit: it names corpus words).",
        "keep_case: 1 = the word keeps its capital when a sentence-initial token is normalised (names, I-forms);",
        "0 = its first letter is lowercased.",
        "Edit the keep_case column, then run: python scripts/make_review_lists.py --apply",
    ])
    print(f"wrote {len(closed)} analysable types to {out / 'closed_class_review.tsv'}")
    print(f"wrote {len(initial)} sentence-initial types to {out / 'sentence_initial_case_review.tsv'}")


def read_review(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the script without --apply first")
    frame = pd.read_csv(path, sep="\t", comment="#", keep_default_na=False, dtype=str)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    frame["type_id"] = frame["type_id"].astype(int)
    return frame


def apply_review(out: Path, types: pd.DataFrame | None = None, closed_path: Path | None = None,
                 initial_path: Path | None = None, today: str | None = None) -> None:
    """Write the decisions in the review files back to the decision files, without the words."""
    if types is None:
        _, types = load_types()
    closed_path = lists.closed_class_file() if closed_path is None else closed_path
    initial_path = lists.sentence_initial_case_file() if initial_path is None else initial_path
    today = dt.date.today().isoformat() if today is None else today
    closed = read_review(out / "closed_class_review.tsv", REVIEW_COLUMNS["closed_class"])
    closed["label"] = closed["label"].str.strip()
    blank = closed.loc[closed["label"] == "", "type_id"].tolist()
    if blank:
        raise ValueError(f"closed_class_review.tsv: no label for type ids {blank[:20]}")
    bad = sorted(set(closed["label"]) - set(lists.LABELS))
    if bad:
        raise ValueError(f"closed_class_review.tsv: labels must be one of {lists.LABELS}, found {bad}")
    frame = closed[["type_id", "label", "note"]].sort_values("type_id")
    header = reviewed_header(_header(closed_path), "closed_class_review.tsv", today)
    lists.write_decisions(closed_path, frame, header)
    lists.closed_class(types, closed_path)  # fails if a type is still undecided

    initial = read_review(out / "sentence_initial_case_review.tsv", REVIEW_COLUMNS["sentence_initial_case"])
    initial["keep_case"] = initial["keep_case"].str.strip()
    bad = sorted(set(initial["keep_case"]) - {"0", "1"})
    if bad:
        raise ValueError(f"sentence_initial_case_review.tsv: keep_case must be 0 or 1, found {bad}")
    frame = initial[["type_id", "keep_case", "note"]].sort_values("type_id")
    header = reviewed_header(_header(initial_path), "sentence_initial_case_review.tsv", today)
    lists.write_decisions(initial_path, frame, header)
    lists.sentence_initial_keep_case(types, initial_path)
    print(f"updated {closed_path} and {initial_path}")


def _header(path: Path) -> list[str]:
    """The comment lines of an existing decision file, without the leading '# '."""
    if not path.is_file():
        return [f"Decisions keyed by type id (see n400parts.data.type_table); written by {Path(__file__).name} --apply."]
    with open(path, encoding="utf-8") as fh:
        return [line.rstrip("\n").removeprefix("#").removeprefix(" ") for line in fh if line.startswith("#")]


def reviewed_header(lines: list[str], review_file: str, today: str) -> list[str]:
    """Replace the Status entry of a header (its line and the indented lines continuing it) by the review's outcome."""
    status = [
        f"Status: reviewed; written back from data/review/{review_file} on {today} by",
        f"  {Path(__file__).name} --apply. To revise a decision, run `make review-lists`, edit the review file and",
        "  apply it again.",
    ]
    out, i, replaced = [], 0, False
    while i < len(lines):
        if lines[i].startswith("Status:"):
            i += 1
            while i < len(lines) and lines[i].startswith(" "):
                i += 1
            out.extend(status)
            replaced = True
            continue
        out.append(lines[i])
        i += 1
    if not replaced:
        out.extend(status)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="folder for the review files (default: data/review)")
    parser.add_argument("--apply", action="store_true", help="write the reviewed decisions back to data/lists/")
    args = parser.parse_args(argv)
    out = args.out or review_dir()
    try:
        if args.apply:
            apply_review(out)
        else:
            make_review_files(out)
    except (OSError, ValueError, fetch.FetchError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
