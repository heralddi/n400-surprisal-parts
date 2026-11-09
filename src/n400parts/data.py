"""Loaders for the fetched source data, with the preprocessing of Aurnhammer & Frank (2019).

The EEG preprocessing follows read_data.jl, zscore.jl and do_lmm.jl at the
pinned commit:

1. log_freq, nr_char, word_pos and baseline are z-scored over all rows of
   data_EEG.csv, before any exclusion, using the mean and the sample SD
   (ddof=1) of the non-missing values.
2. Rows with reject_data or reject_word set are dropped, and so are EEG
   participants flagged reject in subjects.csv (there are none).
3. One RNN surprisal column is joined on item. avsurp is the mean raw
   surprisal over the analysable rows, so a token counts once for every
   participant who kept it. The surprisal is then z-scored over the same rows
   (ddof=1).

Text is read with keep_default_na=False, because pandas would otherwise turn
some real words into missing values. The reject flags are the strings "true"
and "false" and are mapped to booleans strictly.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import text
from .fetch import raw_dir

RNN_TYPES = ("SRN", "GRU", "LSTM")
# Number of training sentences behind each saved network; "epoch" 1-9 in
# lmm_EEG.csv indexes this tuple.
TRAIN_SIZES = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 6_470_000)
N_REPS = 6
ID_COLUMNS = ("sent_nr", "word_pos", "item")
COVARIATES = ("log_freq", "nr_char", "word_pos", "baseline")

_COLUMN_RE = re.compile(r"^(SRN|GRU|LSTM)_(\d+)_(\d+)_surprisal$")


class Network(NamedTuple):
    """One trained RNN, labelled as in lmm_EEG.csv (epoch 1-9, rep 1-6)."""

    rnntype: str
    epoch: int
    rep: int

    @property
    def column(self) -> str:
        return surprisal_column(self.rnntype, self.epoch, self.rep)


def surprisal_column(rnntype: str, epoch: int, rep: int) -> str:
    """Column in surprisal.csv for a network; rep 1-6 maps to the suffix 0-5."""
    if rnntype not in RNN_TYPES or not 1 <= epoch <= len(TRAIN_SIZES) or not 1 <= rep <= N_REPS:
        raise ValueError(f"no such network: {rnntype} epoch {epoch} rep {rep}")
    return f"{rnntype}_{TRAIN_SIZES[epoch - 1]}_{rep - 1}_surprisal"


def parse_surprisal_column(name: str) -> Network:
    match = _COLUMN_RE.match(name)
    if not match:
        raise ValueError(f"not an RNN surprisal column: {name!r}")
    rnntype, size, suffix = match.group(1), int(match.group(2)), int(match.group(3))
    if size not in TRAIN_SIZES or not 0 <= suffix < N_REPS:
        raise ValueError(f"not an RNN surprisal column: {name!r}")
    return Network(rnntype, TRAIN_SIZES.index(size) + 1, suffix + 1)


def networks() -> list[Network]:
    """All 3 x 9 x 6 networks, ordered by architecture, epoch and repetition."""
    return [Network(t, e, r) for t in RNN_TYPES for e in range(1, len(TRAIN_SIZES) + 1)
            for r in range(1, N_REPS + 1)]


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def af_file(name: str, raw: Path | None = None) -> Path:
    path = (raw or raw_dir()) / "af2019" / "analysis" / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `make fetch` (python scripts/fetch_data.py) first")
    return path


def devarda_file(raw: Path | None = None) -> Path:
    path = (raw or raw_dir()) / "devarda" / "all_measures.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `make fetch` (python scripts/fetch_data.py) first")
    return path


def parse_flag(values: pd.Series, name: str = "flag") -> pd.Series:
    """Map the strings "true"/"false" to booleans; anything else is an error."""
    out = values.map({"true": True, "false": False})
    if out.isna().any():
        bad = sorted(set(values[out.isna()].astype(str)))[:5]
        raise ValueError(f"{name}: expected only 'true' or 'false', found {bad}")
    return out.astype(bool)


def read_eeg(raw: Path | None = None) -> pd.DataFrame:
    """All rows of data_EEG.csv, untransformed, with boolean reject flags."""
    df = pd.read_csv(
        af_file("data_EEG.csv", raw), sep="\t", keep_default_na=False,
        na_values={"baseline": [""], "N400": [""], "log_freq": [""]},
        dtype={"word": str, "reject_data": str, "reject_word": str},
    )
    df["reject_data"] = parse_flag(df["reject_data"], "reject_data")
    df["reject_word"] = parse_flag(df["reject_word"], "reject_word")
    return df


def read_subjects(raw: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(af_file("subjects.csv", raw), sep="\t", keep_default_na=False,
                     dtype={"experiment": str, "gender": str, "hand": str, "reject": str})
    df["reject"] = parse_flag(df["reject"], "reject")
    return df


def read_surprisal(raw: Path | None = None) -> pd.DataFrame:
    """surprisal.csv: three id columns and one column (in nats) per network."""
    df = pd.read_csv(af_file("surprisal.csv", raw), sep="\t", keep_default_na=False, na_values=[""])
    expected = set(ID_COLUMNS) | {n.column for n in networks()}
    if set(df.columns) != expected or len(df.columns) != len(expected):
        extra = sorted(set(df.columns) - expected)[:5]
        missing = sorted(expected - set(df.columns))[:5]
        raise ValueError(f"surprisal.csv: unexpected columns {extra}, missing {missing}")
    if df["item"].duplicated().any():
        raise ValueError("surprisal.csv: duplicated item ids")
    return df


def read_published_fits(raw: Path | None = None) -> pd.DataFrame:
    """lmm_EEG.csv, the published N400 fits, with the matching surprisal column added."""
    df = pd.read_csv(af_file("lmm_EEG.csv", raw), sep="\t", keep_default_na=False, dtype={"rnntype": str})
    df["column"] = [surprisal_column(t, e, r) for t, e, r in zip(df.rnntype, df.epoch, df.rep, strict=True)]
    return df


def read_devarda(raw: Path | None = None) -> pd.DataFrame:
    """all_measures.csv from de Varda et al. (2024); every column is read as text."""
    return pd.read_csv(devarda_file(raw), keep_default_na=False, dtype=str)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def zscore(values) -> np.ndarray:
    """(x - mean) / SD over the non-missing values, with ddof=1; missing stays missing."""
    x = np.asarray(values, dtype=float)
    ok = ~np.isnan(x)
    return (x - x[ok].mean()) / x[ok].std(ddof=1)


def rejected_subjects(subjects: pd.DataFrame, experiment: str = "EEG") -> set[int]:
    flagged = subjects[(subjects["experiment"] == experiment) & subjects["reject"]]
    return set(flagged["subj_nr"].astype(int))


def analysable_mask(eeg: pd.DataFrame, subjects: pd.DataFrame) -> np.ndarray:
    bad = rejected_subjects(subjects)
    return (~eeg["reject_data"] & ~eeg["reject_word"] & ~eeg["subj_nr"].isin(bad)).to_numpy()


def prepare_eeg(eeg: pd.DataFrame | None = None, subjects: pd.DataFrame | None = None,
                raw: Path | None = None) -> pd.DataFrame:
    """Analysable rows with z-scored covariates, as passed to the models in do_lmm.jl.

    The covariates are z-scored over all rows first, then rows are excluded.
    The N400 itself is left in microvolts.
    """
    eeg = read_eeg(raw) if eeg is None else eeg
    subjects = read_subjects(raw) if subjects is None else subjects
    out = eeg.copy()
    for col in COVARIATES:
        out[col] = zscore(out[col])
    out = out.loc[analysable_mask(eeg, subjects)].reset_index(drop=True)
    if out[["N400", *COVARIATES]].isna().any().any():
        raise ValueError("missing values left in the analysable rows")
    return out


def attach_surprisal(frame: pd.DataFrame, surprisal: pd.DataFrame, column: str) -> tuple[pd.DataFrame, float]:
    """Join one surprisal column on item as `surp`, z-scored over the rows of frame.

    Returns the new frame and avsurp, the mean raw surprisal over those rows.
    """
    raw_surp = frame["item"].map(surprisal.set_index("item")[column])
    if raw_surp.isna().any():
        raise ValueError(f"{column}: no surprisal for {int(raw_surp.isna().sum())} rows")
    avsurp = float(raw_surp.mean())
    return frame.assign(surp=zscore(raw_surp)), avsurp


def rebuild_sentences(eeg: pd.DataFrame) -> pd.Series:
    """Sentence text by sent_nr: the words of each sentence in order, joined with spaces.

    The text is rebuilt separately for every participant and must come out
    identical for all of them.
    """
    texts = None
    for subj, rows in eeg.groupby("subj_nr", sort=True):
        rows = rows.sort_values(["sent_nr", "word_pos"])
        positions = rows.groupby("sent_nr")["word_pos"].agg(list)
        for sent_nr, pos in positions.items():
            if pos != list(range(1, len(pos) + 1)):
                raise ValueError(f"participant {subj}, sentence {sent_nr}: word positions are not 1..n")
        these = rows.groupby("sent_nr")["word"].agg(" ".join)
        if texts is None:
            texts = these
        elif not these.equals(texts):
            raise ValueError(f"participant {subj}: rebuilt sentences differ from the first participant's")
    texts.name = "sentence"
    return texts


def tokens(eeg: pd.DataFrame) -> pd.DataFrame:
    """One row per word token (item), with its sentence, position and word."""
    tok = eeg.drop_duplicates("item")[["item", "sent_nr", "word_pos", "word"]]
    return tok.sort_values("item").reset_index(drop=True)


def match_devarda(devarda: pd.DataFrame, sentences: pd.Series, token_table: pd.DataFrame) -> pd.DataFrame:
    """Attach sent_nr, word_pos and item to the rows of all_measures.csv that match the corpus.

    A row matches when its sentence text equals a rebuilt sentence and the word
    at position context_length + 1 of that sentence equals the row's word. The
    file's own sent_id is not used, because it often differs from sent_nr.
    """
    by_text = {text: sent_nr for sent_nr, text in sentences.items()}
    if len(by_text) != len(sentences):
        raise ValueError("rebuilt sentence texts are not unique")
    out = devarda.copy()
    out["sent_nr"] = out["sentence"].map(by_text)
    out = out[out["sent_nr"].notna()].copy()
    out["sent_nr"] = out["sent_nr"].astype(int)
    out["word_pos"] = out["context_length"].astype(int) + 1
    out["item"] = 100 * out["sent_nr"] + out["word_pos"]
    corpus_word = out["item"].map(token_table.set_index("item")["word"])
    out = out[corpus_word == out["word"]]
    if out["item"].duplicated().any():
        raise ValueError("several de Varda rows match the same corpus token")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Word types
# ---------------------------------------------------------------------------

def type_table(tok: pd.DataFrame, analysable_items: Collection[int] = ()) -> pd.DataFrame:
    """One row per word type of the corpus, with its integer id.

    A type is identified by its key: the normalised word (text.normalise_word,
    which strips leading and trailing punctuation) casefolded, so a word
    capitalised at the start of a sentence and the same word elsewhere are one
    type. type_id is the 1-based position of the key in the sorted list of the
    distinct keys of all tokens of the corpus. The rule depends only on the
    fetched data, so every machine derives the same ids, and the committed
    decision files in data/lists/ can refer to types by id without naming any
    word.

    Columns: type_id, key, n_tokens, n_analysable (tokens whose item is in
    analysable_items) and n_initial (sentence-initial tokens).
    """
    keys = tok["word"].map(text.type_key)
    frame = pd.DataFrame({
        "key": keys,
        "analysable": tok["item"].isin(set(analysable_items)),
        "initial": tok["word_pos"] == 1,
    })
    grouped = frame.groupby("key", sort=True).agg(
        n_tokens=("key", "size"), n_analysable=("analysable", "sum"), n_initial=("initial", "sum"))
    out = grouped.reset_index()
    out.insert(0, "type_id", np.arange(1, len(out) + 1))
    out["n_analysable"] = out["n_analysable"].astype(int)
    out["n_initial"] = out["n_initial"].astype(int)
    return out


def type_id_map(types: pd.DataFrame) -> dict[str, int]:
    """Type key -> type_id, from a type_table."""
    return dict(zip(types["key"], types["type_id"].astype(int), strict=True))


def token_type_ids(tok: pd.DataFrame, types: pd.DataFrame) -> pd.Series:
    """The type_id of every row of a token table."""
    ids = type_id_map(types)
    return tok["word"].map(lambda w: ids[text.type_key(w)]).rename("type_id")
