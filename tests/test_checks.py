"""The validation checks, on invented tables."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from n400parts import checks, data, decompose


def invented_draws(items, n_tok=None):
    rows = []
    for i, item in enumerate(items):
        for cond in decompose.CONDITIONS:
            rows.append((item, cond, 0, 1, 0, (n_tok or {}).get(item, 1),
                         -2.0 - 0.1 * i - (0.5 if cond == "full_nobos" else 0.0), -0.3, -0.2))
    return pd.DataFrame(rows, columns=decompose.DRAW_COLUMNS)


def test_devarda_comparison_restricts_to_single_token_matched_items():
    items = [102, 103, 104, 205, 206]
    draws = invented_draws(items, n_tok={104: 2})
    matched = pd.DataFrame({
        "item": [102, 103, 104, 205, 999],
        "s_GPT2": ["2.5", "2.6000004", "30.1", "2.8", "1.0"],
        "is_multitoken_GPT2": ["0", "0", "1", "1", "0"],
    })
    table = checks.devarda_comparison(draws, matched)
    assert table["item"].tolist() == [102, 103, 104, 205]       # 206 unmatched, 999 not scored
    assert table["single_token"].tolist() == [1, 1, 0, 0]       # 104: two tokens for both; 205: released says multi
    assert table.loc[0, "ours_nats"] == pytest.approx(2.5)      # full_nobos, uncorrected
    assert table.loc[1, "diff"] == pytest.approx(2.6 - 2.6000004, abs=1e-9)
    assert table["k"].tolist() == [1, 2, 3, 4]
    summary = checks.devarda_summary(table, tolerance=1e-3)
    assert summary["n_matched"] == 4 and summary["n_single_token"] == 2
    assert summary["multi_token_items"] == [104, 205]
    assert summary["n_token_count_disagreements"] == 1          # 205: single token for us, multi for them
    assert summary["max_abs_diff_nats"] == pytest.approx(4e-7, abs=1e-9)
    assert summary["within_tolerance"]
    matched.loc[0, "s_GPT2"] = "2.52"
    assert not checks.devarda_summary(checks.devarda_comparison(draws, matched), tolerance=1e-3)["within_tolerance"]


def test_devarda_summary_lists_the_analysable_targets_without_a_released_row():
    items = [102, 103, 104]
    draws = invented_draws(items)
    matched = pd.DataFrame({"item": [102, 104], "s_GPT2": ["2.5", "2.6"], "is_multitoken_GPT2": ["0", "0"]})
    table = checks.devarda_comparison(draws, matched)
    summary = checks.devarda_summary(table, tolerance=1e-3, analysable_items=items + [205])
    assert summary["n_analysable_scored"] == 4 and summary["n_matched"] == 2
    assert summary["n_unmatched_analysable"] == 2 and summary["unmatched_items"] == [103, 205]
    assert "unmatched_items" not in checks.devarda_summary(table)


# --- the by-item regression on the released GPT-2 surprisal -----------------------------

def test_by_item_slope_recovers_an_invented_line():
    rng = np.random.default_rng(1)
    items = np.arange(102, 142)
    nats = rng.uniform(1, 10, len(items))
    means = 0.5 - 0.08 * nats / np.log(2)  # an exact line in bits
    trials = pd.DataFrame({"item": np.repeat(items, 3), "N400": np.repeat(means, 3) + np.tile([-1.0, 0.0, 1.0], len(items))})
    matched = pd.DataFrame({"item": items, "s_GPT2": [f"{x:.10f}" for x in nats],
                            "is_multitoken_GPT2": ["1" if i % 10 == 0 else "0" for i in items]})
    result = checks.by_item_slope(trials, matched)
    assert result["single_token_items"]["n_items"] == 36 and result["all_matched_items"]["n_items"] == 40
    assert result["single_token_items"]["slope_uv_per_bit"] == pytest.approx(-0.08, abs=1e-8)
    assert result["all_matched_items"]["intercept_uv"] == pytest.approx(0.5, abs=1e-8)
    assert result["all_matched_items"]["r"] == pytest.approx(-1.0, abs=1e-8)
    assert result["n_analysable_trials"] == 120


def test_committed_by_item_slope_matches_the_data(raw, eeg, analysable):
    path = checks.checks_dir() / "by_item_gpt2_slope.json"
    if not path.is_file():
        pytest.skip("results/checks/by_item_gpt2_slope.json has not been written")
    committed = json.loads(path.read_text())
    matched = data.match_devarda(data.read_devarda(raw), data.rebuild_sentences(eeg), data.tokens(eeg))
    result = checks.by_item_slope(analysable, matched)
    assert result["single_token_items"]["n_items"] == 1_476 and result["all_matched_items"]["n_items"] == 1_482
    assert result["n_analysable_trials"] == 32_033
    for key in ("single_token_items", "all_matched_items"):
        for name, value in result[key].items():
            assert committed[key][name] == pytest.approx(value, rel=1e-9), (key, name)


SENTENCES = {1: ["The", "red", "kite", "circled."], 2: ["A", "lamp", "stood", "beside", "it."]}
ORDER = [1, 2]
TARGETS = pd.DataFrame({"item": [102, 103, 202, 203, 204], "sent_nr": [1, 1, 2, 2, 2], "word_pos": [2, 3, 2, 3, 4]})


def package_output(words_by_text):
    index = pd.MultiIndex.from_tuples([(t, w) for t, words in words_by_text.items() for w in range(len(words))],
                                      names=["text_id", "word_id"])
    frame = pd.DataFrame(index=index)
    frame["word"] = [w for words in words_by_text.values() for w in words]
    frame["surprisal_buggy"] = np.arange(len(frame), dtype=float) + 2.0
    frame["surprisal"] = frame["surprisal_buggy"] - 0.1
    return frame


def test_wordsprobability_alignment_and_summary():
    theirs = package_output({0: SENTENCES[1], 1: SENTENCES[2]})
    checks.check_word_counts(theirs, SENTENCES, ORDER)
    draws = invented_draws(TARGETS["item"].tolist())
    ours = checks.our_full_surprisals(draws)
    # make our numbers agree with the package's up to 1e-6
    for item, (t, w) in zip(TARGETS["item"], [(0, 1), (0, 2), (1, 1), (1, 2), (1, 3)], strict=True):
        ours.loc[item, "uncorrected_nats"] = theirs.loc[(t, w), "surprisal_buggy"] + 1e-6
        ours.loc[item, "corrected_nats"] = theirs.loc[(t, w), "surprisal"] - 1e-6
    table = checks.wordsprobability_comparison(theirs, ours, SENTENCES, ORDER, TARGETS)
    assert table["item"].tolist() == TARGETS["item"].tolist()
    assert np.allclose(table["diff_uncorrected"], 1e-6) and np.allclose(table["diff_corrected"], -1e-6)
    summary = checks.wordsprobability_summary(table)
    assert summary["n_words"] == 5 and summary["within_tolerance"]
    assert summary["max_abs_diff_corrected_nats"] == pytest.approx(1e-6)

    wrong = theirs.copy()
    wrong.loc[(0, 1), "word"] = "blue"
    with pytest.raises(ValueError, match="does not match"):
        checks.wordsprobability_comparison(wrong, ours, SENTENCES, ORDER, TARGETS)
    with pytest.raises(ValueError, match="returned 4 words"):
        checks.check_word_counts(theirs.drop(index=(1, 4)), SENTENCES, ORDER)


def test_our_full_surprisals_use_the_full_pass_with_bos():
    draws = invented_draws([102])
    ours = checks.our_full_surprisals(draws)
    full = draws[draws["cond"] == "full"].iloc[0]
    assert ours.loc[102, "uncorrected_nats"] == pytest.approx(-full["lp_tok"])
    assert ours.loc[102, "corrected_nats"] == pytest.approx(-(full["lp_tok"] + full["lp_bow_after"] - full["lp_bow_before"]))
