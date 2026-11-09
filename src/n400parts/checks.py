"""Validation checks of the scored probabilities against released values.

de Varda check (python -m n400parts.score --check devarda; no torch needed)
    de Varda et al. (2024) released GPT-2 small surprisal (s_GPT2, in nats)
    for every word of the same sentences. Their script scores the sentence
    prefix without a BOS token and takes the first token of " word", so the
    comparable quantity here is the uncorrected full_nobos value of a
    single-token word. The comparison is restricted to analysable targets
    whose sentence text matches theirs and that are single tokens for both.
    The six analysable words that GPT-2 splits into several tokens are listed
    separately: their released values add up continuation pieces scored as
    space-prefixed tokens, so they are not a reference. Analysable targets
    without a text-matched released row (the one sentence whose text differs
    in their file) are counted and listed in the summary.

by-item slope (scripts/by_item_gpt2_slope.py; no torch needed)
    The by-item regression of the mean analysable N400 on the released GPT-2
    small surprisal, an early look at these data that the analysis plan
    discloses; it uses the released values only, not our scores.

wordsprobability check (scripts/check_wordsprobability.py; laptop)
    The comparison logic for the per-word surprisals of the wordsprobability
    package lives here as well, so that it can be tested with invented data.

Only summaries and item-keyed numbers are written to results/checks/.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data, lists, wordprob
from .fetch import repo_root

DEVARDA_TOLERANCE = 1e-3  # nats; provisional, see the analysis plan
WORDSPROBABILITY_TOLERANCE = 1e-3


def checks_dir() -> Path:
    return repo_root() / "results" / "checks"


# ---------------------------------------------------------------------------
# de Varda et al. (2024)
# ---------------------------------------------------------------------------

def devarda_comparison(draws: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    """Join our full_nobos uncorrected surprisal (nats) with the released s_GPT2, item by item.

    draws is the scored table of GPT-2 small; matched is data.match_devarda's
    output (rows of all_measures.csv with item ids). The result has one row per
    analysable, text-matched target with columns item, k, n_tok,
    multitoken_released, ours_nats, released_nats, diff, single_token.
    """
    ours = draws[draws["cond"] == "full_nobos"][["item", "n_tok", "lp_tok"]].copy()
    if ours["item"].duplicated().any():
        raise ValueError("several full_nobos rows for one item")
    ours["ours_nats"] = -ours["lp_tok"]
    theirs = matched[["item", "s_GPT2", "is_multitoken_GPT2"]].copy()
    theirs["released_nats"] = pd.to_numeric(theirs["s_GPT2"])
    theirs["multitoken_released"] = pd.to_numeric(theirs["is_multitoken_GPT2"]).astype(int)
    table = ours.merge(theirs[["item", "released_nats", "multitoken_released"]], on="item", how="inner")
    table["k"] = table["item"] % 100 - 1
    table["diff"] = table["ours_nats"] - table["released_nats"]
    table["single_token"] = ((table["n_tok"] == 1) & (table["multitoken_released"] == 0)).astype(int)
    columns = ["item", "k", "n_tok", "multitoken_released", "single_token", "ours_nats", "released_nats", "diff"]
    return table[columns].sort_values("item").reset_index(drop=True)


def devarda_summary(table: pd.DataFrame, tolerance: float = DEVARDA_TOLERANCE,
                    analysable_items: Collection[int] | None = None) -> dict:
    """Counts and the largest differences; with analysable_items (the analysable targets that were scored),
    also the targets among them that have no text-matched released row."""
    single = table[table["single_token"] == 1]
    multi = table[table["single_token"] == 0]
    disagree = table[(table["n_tok"] == 1) != (table["multitoken_released"] == 0)]
    unmatched = {}
    if analysable_items is not None:
        missing = sorted(set(int(i) for i in analysable_items) - set(int(i) for i in table["item"]))
        unmatched = {"n_analysable_scored": len(set(analysable_items)), "n_unmatched_analysable": len(missing),
                     "unmatched_items": missing}
    return {
        **unmatched,
        "n_matched": int(len(table)),
        "n_single_token": int(len(single)),
        "n_multi_token": int(len(multi)),
        "multi_token_items": [int(i) for i in multi["item"]],
        "n_token_count_disagreements": int(len(disagree)),
        "max_abs_diff_nats": float(single["diff"].abs().max()) if len(single) else None,
        "mean_abs_diff_nats": float(single["diff"].abs().mean()) if len(single) else None,
        "median_released_single_token_nats": float(single["released_nats"].median()) if len(single) else None,
        "tolerance_nats": tolerance,
        "within_tolerance": bool(len(single) and single["diff"].abs().max() < tolerance),
    }


def devarda_main(config, out_root: Path | None = None, slug: str = "gpt2", log=print) -> int:
    """Run the de Varda check on derived/scores/<slug>/draws.tsv.gz (GPT-2 small) and write results/checks/."""
    from . import score

    out_root = config.out_dir if out_root is None else out_root
    eeg = data.read_eeg()
    tokens = data.tokens(eeg)
    matched = data.match_devarda(data.read_devarda(), data.rebuild_sentences(eeg), tokens)
    analysable = set(int(i) for i in data.prepare_eeg(eeg, data.read_subjects())["item"])
    keep_case = lists.sentence_initial_keep_case(data.type_table(tokens, analysable))
    draws, manifest = score.read_scores(slug, out_root, design_dir=config.design_dir, keep_case_ids=keep_case)
    scored = analysable & set(int(i) for i in draws["item"])
    table = devarda_comparison(draws[draws["item"].isin(scored)], matched)
    summary = devarda_summary(table, analysable_items=scored)
    summary["model_slug"] = slug
    summary["scores_sha256"] = manifest["output"]["sha256"]
    folder = checks_dir()
    folder.mkdir(parents=True, exist_ok=True)
    single = table[table["single_token"] == 1].drop(columns="single_token")
    multi = table[table["single_token"] == 0].drop(columns="single_token")
    single.to_csv(folder / f"devarda_{slug}.tsv", sep="\t", index=False, float_format="%.6f", lineterminator="\n")
    multi.to_csv(folder / f"devarda_{slug}_multitoken.tsv", sep="\t", index=False, float_format="%.6f",
                 lineterminator="\n")
    with open(folder / f"devarda_{slug}_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    worst = summary["max_abs_diff_nats"]
    log(f"de Varda check ({slug}): {summary['n_single_token']} single-token targets compared; "
        f"max |diff| = {worst if worst is None else f'{worst:.2e}'} nats "
        f"({'within' if summary['within_tolerance'] else 'OUTSIDE'} the provisional tolerance {DEVARDA_TOLERANCE}); "
        f"{summary['n_multi_token']} multi-token targets listed separately in {folder / f'devarda_{slug}_multitoken.tsv'}; "
        f"{summary['n_unmatched_analysable']} of the {summary['n_analysable_scored']} scored analysable targets have no "
        f"text-matched released row and are listed in {folder / f'devarda_{slug}_summary.json'}")
    return 0 if summary["within_tolerance"] else 1


# ---------------------------------------------------------------------------
# By-item regression on the released GPT-2 surprisal (an earlier look, disclosed in the analysis plan)
# ---------------------------------------------------------------------------

def by_item_slope(trials: pd.DataFrame, matched: pd.DataFrame) -> dict:
    """Ordinary least squares of the by-item mean N400 on the released GPT-2 small surprisal, in bits.

    trials are the analysable trials (data.prepare_eeg); matched is
    data.match_devarda's output. The main fit uses the text-matched targets
    that are single tokens for GPT-2; the fit over all text-matched targets
    (the six multi-token words included) is reported as well, because that is
    how the number was first looked at. Units: microvolts per bit.
    """
    by_item = trials.groupby("item")["N400"].mean()
    theirs = matched.set_index("item")
    surprisal_bits = pd.to_numeric(theirs["s_GPT2"]) / np.log(2.0)
    multi = pd.to_numeric(theirs["is_multitoken_GPT2"]).astype(int)
    common = sorted(set(by_item.index) & set(theirs.index))

    def fit(items: list[int]) -> dict:
        result = stats.linregress(surprisal_bits.loc[items].to_numpy(), by_item.loc[items].to_numpy())
        return {"n_items": len(items), "slope_uv_per_bit": float(result.slope), "se_uv_per_bit": float(result.stderr),
                "intercept_uv": float(result.intercept), "r": float(result.rvalue)}

    return {
        "single_token_items": fit([i for i in common if multi.loc[i] == 0]),
        "all_matched_items": fit(common),
        "n_analysable_trials": int(len(trials)),
        "response": "by-item mean N400 over the analysable trials (microvolts)",
        "predictor": "released s_GPT2 of de Varda et al. (2024), nats divided by ln 2",
    }


# ---------------------------------------------------------------------------
# wordsprobability
# ---------------------------------------------------------------------------

def our_full_surprisals(draws: pd.DataFrame) -> pd.DataFrame:
    """Per item, our full-pass (with BOS) surprisal in nats, corrected and uncorrected."""
    full = draws[draws["cond"] == "full"].copy()
    full["uncorrected_nats"] = -full["lp_tok"]
    full["corrected_nats"] = -wordprob.corrected_logprob(full["lp_tok"], full["lp_bow_before"], full["lp_bow_after"])
    return full[["item", "n_tok", "uncorrected_nats", "corrected_nats"]].set_index("item")


def wordsprobability_comparison(theirs: pd.DataFrame, ours: pd.DataFrame, sentences: dict[int, list[str]],
                                sentence_order: list[int], targets: pd.DataFrame) -> pd.DataFrame:
    """Align the package's per-word table with our targets.

    theirs is get_surprisal_per_word's output: a MultiIndex (text_id, word_id)
    with columns word, surprisal and surprisal_buggy, where text_id indexes the
    sentences in sentence_order and word_id = word position - 1. For every
    target, the package's word must equal the displayed word; the function
    returns item, n_tok, their two surprisals and ours, and the differences.
    """
    rows = []
    for row in targets.itertuples(index=False):
        text_id = sentence_order.index(int(row.sent_nr))
        key = (text_id, int(row.word_pos) - 1)
        if key not in theirs.index:
            raise ValueError(f"item {row.item}: no row {key} in the package's output")
        their = theirs.loc[key]
        word = sentences[int(row.sent_nr)][int(row.word_pos) - 1]
        if their["word"] != word:
            raise ValueError(f"item {row.item}: the package's word does not match the corpus word at that position")
        if int(row.item) not in ours.index:
            raise ValueError(f"item {row.item}: not scored here")
        mine = ours.loc[int(row.item)]
        rows.append({
            "item": int(row.item), "n_tok": int(mine["n_tok"]),
            "theirs_uncorrected": float(their["surprisal_buggy"]), "ours_uncorrected": float(mine["uncorrected_nats"]),
            "theirs_corrected": float(their["surprisal"]), "ours_corrected": float(mine["corrected_nats"]),
        })
    table = pd.DataFrame(rows)
    table["diff_uncorrected"] = table["ours_uncorrected"] - table["theirs_uncorrected"]
    table["diff_corrected"] = table["ours_corrected"] - table["theirs_corrected"]
    return table


def wordsprobability_summary(table: pd.DataFrame, tolerance: float = WORDSPROBABILITY_TOLERANCE) -> dict:
    return {
        "n_words": int(len(table)),
        "n_multi_token": int((table["n_tok"] > 1).sum()),
        "max_abs_diff_uncorrected_nats": float(table["diff_uncorrected"].abs().max()),
        "max_abs_diff_corrected_nats": float(table["diff_corrected"].abs().max()),
        "tolerance_nats": tolerance,
        "within_tolerance": bool(table["diff_uncorrected"].abs().max() < tolerance
                                 and table["diff_corrected"].abs().max() < tolerance),
    }


def check_word_counts(theirs: pd.DataFrame, sentences: dict[int, list[str]], sentence_order: list[int]) -> None:
    """The package must return exactly one row per whitespace-separated word of every sentence."""
    counts = theirs.groupby(level=0).size()
    for text_id, sent_nr in enumerate(sentence_order):
        expected = len(sentences[sent_nr])
        found = int(counts.get(text_id, 0))
        if found != expected:
            raise ValueError(f"sentence {sent_nr}: the package returned {found} words, the corpus has {expected}")
    if not np.array_equal(np.sort(counts.index.to_numpy()), np.arange(len(sentence_order))):
        raise ValueError("the package's text ids do not match the sentences written")
