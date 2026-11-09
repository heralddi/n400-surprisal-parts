"""The decomposition identity and the known-answer toy models, run through the full scoring path."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from n400parts import data, decompose, design, score, toylm

CORPUS = toylm.toy_corpus()


def toy_tokens() -> pd.DataFrame:
    rows = []
    for sent_nr, sentence in enumerate(CORPUS, start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def toy_corpus():
    tokens = toy_tokens()
    # targets: every word except the first and the last of a sentence (like the EEG data, where
    # sentence-initial and sentence-final words are excluded); none carries punctuation
    last = tokens.groupby("sent_nr")["word_pos"].transform("max")
    analysable = tokens.loc[(tokens["word_pos"] > 1) & (tokens["word_pos"] < last), "item"]
    types = data.type_table(tokens, analysable)
    corpus = score.corpus_from_tokens(tokens, analysable, keep_case_ids=set(), type_id_of=data.type_id_map(types))
    bag = design.make_bag_draws(corpus.targets)
    ctrl = design.make_ctrl_draws(corpus.targets, tokens)
    return tokens, corpus, bag, ctrl


def summaries(kind, toy_corpus, corrected=True):
    _, corpus, bag, ctrl = toy_corpus
    lm = toylm.ToyLM(kind, seed=5)
    draws = score.score_corpus(lm, corpus, bag, ctrl, batch_size=8, items_per_shard=7)
    return draws, decompose.summarise(draws, bag, ctrl, corrected=corrected)


# --- the identity ---------------------------------------------------------------

def test_components_and_identity_on_arbitrary_numbers():
    rng = np.random.default_rng(0)
    s = {name: rng.uniform(0, 30, 200) for name in ("S_full", "S_norm", "S_bag", "S_ctrl")}
    s["S_bag"] = s["S_norm"].copy()  # one context word: a single order
    parts = decompose.components(s["S_full"], s["S_norm"], s["S_bag"], s["S_ctrl"])
    table = pd.DataFrame({**s, **parts, "item": np.arange(200) + 102, "k": np.full(200, 1)})
    assert np.all(table["I_order"] == 0.0)
    assert np.all(np.abs(decompose.identity_gap(table)) <= 1e-12)
    decompose.check_identity(table)
    table.loc[3, "I_bag"] += 1e-9
    with pytest.raises(ValueError, match="identity fails"):
        decompose.check_identity(table)


def test_i_order_must_be_zero_with_one_context_word():
    table = pd.DataFrame({"item": [102], "k": [1], "S_full": [3.0], "S_norm": [2.5], "S_bag": [2.6], "S_ctrl": [4.0]})
    parts = decompose.components(table["S_full"], table["S_norm"], table["S_bag"], table["S_ctrl"])
    table = table.assign(**parts)
    with pytest.raises(ValueError, match="I_order must be exactly 0"):
        decompose.check_identity(table)


# --- the scoring path --------------------------------------------------------------

def test_draws_table_layout(toy_corpus):
    _, corpus, bag, ctrl = toy_corpus
    draws, _ = summaries("unigram", toy_corpus)
    assert list(draws.columns) == decompose.DRAW_COLUMNS
    assert set(draws["cond"]) == set(decompose.CONDITIONS)
    assert set(draws["item"]) == set(corpus.targets["item"])
    for cond in ("full", "full_nobos", "norm"):
        assert draws[draws["cond"] == cond].groupby("item").size().eq(1).all()
    bag_rows = draws[draws["cond"] == "bag"]
    assert bag_rows.groupby("item")["mult"].sum().eq(design.M_BAG).all()
    assert draws[draws["cond"] == "ctrl"].groupby("item")["mult"].sum().eq(design.M_CTRL).all()
    # the identity order is taken from the norm pass, with the multiplicity of the identity draws
    ident = bag_rows[bag_rows["is_identity"] == 1].set_index("item")
    norm = draws[draws["cond"] == "norm"].set_index("item")
    expected = bag[bag["is_identity"] == 1].groupby("item").size()
    assert ident["mult"].sort_index().equals(expected.sort_index().astype(ident["mult"].dtype))
    for col in ("lp_tok", "lp_bow_before", "lp_bow_after", "n_tok"):
        assert (ident[col] == norm.loc[ident.index, col]).all()
    assert (draws.loc[draws["cond"] != "bag", "is_identity"] == 0).all()
    # one context word: the bag holds the identity only
    one = corpus.targets.loc[corpus.targets["k"] == 1, "item"]
    assert bag_rows[bag_rows["item"].isin(one)].groupby("item").size().eq(1).all()
    counts = score.sequence_counts(corpus, bag, ctrl)
    assert counts["full"] == counts["norm"] == len(CORPUS)
    assert counts["bag"] == int((bag_rows["is_identity"] == 0).sum())


def test_summary_columns_and_split_halves(toy_corpus):
    _, corpus, _, _ = toy_corpus
    draws, table = summaries("bigram", toy_corpus)
    assert len(table) == len(corpus.targets)
    for col in ("S_full", "S_full_nobos", "S_norm", "S_bag", "S_ctrl", "I_bag", "I_order", "I_format",
                "se_bag", "se_ctrl", "S_bag_even", "S_bag_odd", "S_ctrl_even", "S_ctrl_odd"):
        assert table[col].notna().all(), col
    assert (table["se_bag"] >= 0).all() and (table["se_ctrl"] >= 0).all()
    assert (table.loc[table["k"] == 1, "se_bag"] == 0).all()
    # the two halves bracket nothing in particular, but their mixture is the full estimate
    assert np.allclose(table["S_bag"], -np.log2((2.0 ** -table["S_bag_even"] + 2.0 ** -table["S_bag_odd"]) / 2), atol=1e-9)


def test_uncorrected_summary_uses_token_probabilities_only(toy_corpus):
    draws, corrected = summaries("bigram", toy_corpus)
    uncorrected = decompose.summarise(draws, toy_corpus[2], toy_corpus[3], corrected=False)
    full = draws[draws["cond"] == "full"].set_index("item")
    assert np.allclose(uncorrected.set_index("item")["S_full"], -full["lp_tok"] / np.log(2))
    assert not np.allclose(corrected["S_full"], uncorrected["S_full"])


# --- known answers ------------------------------------------------------------------

def test_bag_model_has_no_order_information(toy_corpus):
    for corrected in (True, False):
        _, table = summaries("bag", toy_corpus, corrected)
        assert np.all(np.abs(table["I_order"]) <= 1e-12)
        assert (table["se_bag"] <= 1e-12).all()
        assert table["I_bag"].abs().mean() > 0.1


def test_unigram_model_has_no_context_information(toy_corpus):
    for corrected in (True, False):
        _, table = summaries("unigram", toy_corpus, corrected)
        assert np.all(np.abs(table["I_bag"]) <= 1e-12)
        assert np.all(np.abs(table["I_order"]) <= 1e-12)
        assert np.all(np.abs(table["I_format"]) <= 1e-12)
        assert (table["se_bag"] <= 1e-12).all() and (table["se_ctrl"] <= 1e-12).all()


def test_bigram_model_has_positive_order_information(toy_corpus):
    for corrected in (True, False):
        _, table = summaries("bigram", toy_corpus, corrected)
        longer = table[table["k"] >= 2]
        assert longer["I_order"].mean() > 0.3
        assert table["I_bag"].mean() > 0
        assert (table.loc[table["k"] == 1, "I_order"] == 0).all()
        assert (table.loc[table["k"] >= 2, "se_bag"] > 0).any()


# --- consistency checks in summarise -------------------------------------------------

def test_summarise_rejects_inconsistent_tables(toy_corpus):
    _, corpus, bag, ctrl = toy_corpus
    draws, _ = summaries("unigram", toy_corpus)
    broken = draws.drop(draws[draws["cond"] == "norm"].index[:1])
    with pytest.raises(ValueError, match="condition norm"):
        decompose.summarise(broken, bag, ctrl)
    broken = draws.copy()
    first_bag = broken[broken["cond"] == "bag"].index[0]
    broken.loc[first_bag, "mult"] += 1
    with pytest.raises(ValueError, match="multiplicities"):
        decompose.summarise(broken, bag, ctrl)
    broken = draws.copy()
    broken.loc[broken[broken["cond"] == "full"].index[0], "n_tok"] += 1
    with pytest.raises(ValueError, match="different number of tokens"):
        decompose.summarise(broken, bag, ctrl)
    with pytest.raises(ValueError, match="lacks columns"):
        decompose.summarise(draws.drop(columns="mult"), bag, ctrl)
