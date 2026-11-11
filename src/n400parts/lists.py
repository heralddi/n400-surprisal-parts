"""The committed word-type decisions: closed class and sentence-initial case.

Both files live in data/lists/ and are tab-separated with comment lines that
start with '#'. They refer to word types by the integer type_id that
data.type_table derives from the fetched data, so they hold no word of the
corpus.

closed_class.tsv
    type_id, label, note. label is "closed" for determiners, pronouns
    (possessives included), prepositions and particles, conjunctions and
    subordinators, auxiliaries and modals, negation and infinitival to, and
    "open" otherwise. A type with several uses gets the label of its majority
    use in these sentences. Every analysable type needs a label.
sentence_initial_case.tsv
    type_id, keep_case, note. keep_case is 1 when a sentence-initial token of
    the type keeps its capital letter when it is normalised (names and
    I-forms) and 0 when its first letter is lowercased. Every type that
    starts a sentence needs a decision.

The loaders check the files against the type table and stop with a clear
message when a decision is missing, duplicated or refers to an unknown type.
scripts/make_review_lists.py writes local review files that show the words
behind the ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .data import prepare_eeg, read_eeg, read_subjects, token_type_ids, tokens, type_table
from .fetch import repo_root

LABELS = ("closed", "open")


class DecisionError(ValueError):
    """A decision file is missing, incomplete or inconsistent with the data."""


def lists_dir() -> Path:
    return repo_root() / "data" / "lists"


def closed_class_file() -> Path:
    return lists_dir() / "closed_class.tsv"


def sentence_initial_case_file() -> Path:
    return lists_dir() / "sentence_initial_case.tsv"


def read_decisions(path: Path | str, column: str) -> pd.DataFrame:
    """Read a decision file: columns type_id, <column> and note (note may be empty)."""
    path = Path(path)
    if not path.is_file():
        raise DecisionError(f"{path} not found")
    with open(path, encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh if line.strip() and not line.startswith("#")]
    if not lines:
        raise DecisionError(f"{path}: no table after the comment lines")
    header = lines[0].split("\t")
    if header[:2] != ["type_id", column]:
        raise DecisionError(f"{path}: expected columns type_id, {column}[, note]; found {header}")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        if len(fields) < 2 or len(fields) > len(header):
            raise DecisionError(f"{path}: line {number} has {len(fields)} fields, expected 2 or 3")
        try:
            type_id = int(fields[0])
        except ValueError as err:
            raise DecisionError(f"{path}: line {number}: type_id {fields[0]!r} is not an integer") from err
        note = fields[2] if len(fields) > 2 else ""
        rows.append((type_id, fields[1].strip(), note))
    frame = pd.DataFrame(rows, columns=["type_id", column, "note"])
    dupes = frame.loc[frame["type_id"].duplicated(), "type_id"].tolist()
    if dupes:
        raise DecisionError(f"{path}: type ids decided more than once: {sorted(set(dupes))}")
    return frame


def write_decisions(path: Path | str, frame: pd.DataFrame, header: Sequence[str]) -> None:
    """Write a decision file: comment lines, then the tab-separated table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(frame.columns)
    if columns[0] != "type_id":
        raise ValueError("the first column must be type_id")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for line in header:
            fh.write(f"# {line}".rstrip() + "\n")
        fh.write("\t".join(columns) + "\n")
        for row in frame.itertuples(index=False):
            fh.write("\t".join("" if pd.isna(v) else str(v) for v in row) + "\n")


def _check_coverage(frame: pd.DataFrame, types: pd.DataFrame, required: pd.Series, path: Path | str,
                    what: str) -> None:
    known = set(types["type_id"].astype(int))
    unknown = sorted(set(frame["type_id"]) - known)
    if unknown:
        raise DecisionError(
            f"{path}: {len(unknown)} type id(s) do not exist in the current type table: {unknown[:10]}. "
            "The file may have been written for other data; regenerate the review lists and check it.")
    needed = set(types.loc[required, "type_id"].astype(int))
    missing = sorted(needed - set(frame["type_id"]))
    if missing:
        raise DecisionError(
            f"{path}: no decision for {len(missing)} {what} type(s): {missing[:20]}"
            f"{' ...' if len(missing) > 20 else ''}. Run scripts/make_review_lists.py to see the words.")


def closed_class(types: pd.DataFrame, path: Path | str | None = None) -> pd.Series:
    """closed/open label by type_id; every analysable type must have one."""
    path = closed_class_file() if path is None else path
    frame = read_decisions(path, "label")
    bad = sorted(set(frame["label"]) - set(LABELS))
    if bad:
        raise DecisionError(f"{path}: labels must be one of {LABELS}, found {bad}")
    _check_coverage(frame, types, types["n_analysable"] > 0, path, "analysable")
    return frame.set_index("type_id")["label"]


def sentence_initial_keep_case(types: pd.DataFrame, path: Path | str | None = None) -> set[int]:
    """Type ids whose sentence-initial tokens keep their capital; every sentence-initial type must be decided."""
    path = sentence_initial_case_file() if path is None else path
    frame = read_decisions(path, "keep_case")
    bad = sorted(set(frame["keep_case"]) - {"0", "1"})
    if bad:
        raise DecisionError(f"{path}: keep_case must be 0 or 1, found {bad}")
    _check_coverage(frame, types, types["n_initial"] > 0, path, "sentence-initial")
    return set(frame.loc[frame["keep_case"] == "1", "type_id"].astype(int))


def token_labels(tok: pd.DataFrame, types: pd.DataFrame, labels: pd.Series) -> pd.Series:
    """The closed/open label of every token in a token table (tokens of unlabelled types get NaN)."""
    return token_type_ids(tok, types).map(labels).rename("label")


def analysable_labels(raw: Path | None = None) -> pd.Series:
    """The closed/open label of every analysable target, indexed by item (from closed_class.tsv)."""
    eeg = read_eeg(raw)
    tok = tokens(eeg)
    analysable = np.sort(prepare_eeg(eeg, read_subjects(raw))["item"].unique())
    types = type_table(tok, analysable)
    labels = token_labels(tok, types, closed_class(types))
    return pd.Series(labels.to_numpy(), index=tok["item"].to_numpy(), name="label").loc[analysable]
