"""Invariants of the fetched data, and the loader's exclusion and z-scoring rules.

Every number below was verified against the pinned files. The tests refer to
tokens by their integer item id (100 * sent_nr + word_pos) only; no words or
sentences from the corpus appear in this file. The small made-up tables at the
end use invented sentences.
"""

from __future__ import annotations

import string

import numpy as np
import pandas as pd
import pytest

from n400parts import data

# Analysable tokens that GPT-2 splits into several tokens in de Varda et al.'s file.
MULTI_TOKEN_ITEMS = [8702, 10202, 10606, 11902, 11906, 16506]
# Analysable tokens of the one sentence whose text differs in de Varda et al.'s file.
UNMATCHED_ITEMS = [4302, 4303, 4304, 4305, 4306]
# The token that pandas' default NA handling turns into a missing value.
NA_LOOKALIKE_ITEM = 7401


@pytest.fixture(scope="module")
def tokens(eeg):
    return data.tokens(eeg)


@pytest.fixture(scope="module")
def analysable_tokens(analysable, tokens):
    return tokens[tokens["item"].isin(analysable["item"])]


@pytest.fixture(scope="module")
def sentences(eeg):
    return data.rebuild_sentences(eeg)


# --- corpus size -----------------------------------------------------------

def test_corpus_size(eeg, tokens):
    assert len(eeg) == 46_344
    assert eeg["subj_nr"].nunique() == 24
    assert len(tokens) == 1_931
    assert eeg.groupby("subj_nr").size().eq(1_931).all()
    assert (tokens["item"] == 100 * tokens["sent_nr"] + tokens["word_pos"]).all()


def test_sentence_lengths(tokens):
    length = tokens.groupby("sent_nr")["word_pos"].max()
    assert len(length) == 205
    assert length.min() == 5 and length.max() == 15
    assert round(length.mean(), 2) == 9.42


def test_sentence_initial_words(tokens):
    first = tokens.loc[tokens["word_pos"] == 1, "word"]
    assert len(first) == 205
    assert first.nunique() == 105
    assert first.str.match(r"^[A-Z]").all()


def test_sentences_rebuild_identically_for_every_participant(eeg, sentences):
    # rebuild_sentences raises if any participant's text differs; check the shape too
    assert len(sentences) == 205
    assert sentences.is_unique
    lengths = sentences.str.split(" ").str.len()
    assert (lengths == eeg.drop_duplicates("item").groupby("sent_nr").size()).all()


def test_text_is_read_without_default_na(eeg, raw):
    assert eeg["word"].notna().all()
    assert (eeg["word"] != "").all()
    naive = pd.read_csv(data.af_file("data_EEG.csv", raw), sep="\t")
    lost = naive[naive["word"].isna()]
    assert len(lost) == 24
    assert set(lost["item"]) == {NA_LOOKALIKE_ITEM}


def test_reject_flags_are_true_false_strings(raw):
    text = pd.read_csv(data.af_file("data_EEG.csv", raw), sep="\t", dtype=str, keep_default_na=False)
    for col in ("reject_data", "reject_word"):
        assert set(text[col]) == {"true", "false"}
    with pytest.raises(ValueError):
        data.parse_flag(pd.Series(["true", "TRUE"]), "x")


# --- exclusions and the analysable subset ----------------------------------

def test_no_eeg_participant_is_rejected(subjects):
    eeg_subjects = subjects[subjects["experiment"] == "EEG"]
    assert len(eeg_subjects) == 24
    assert data.rejected_subjects(subjects) == set()


def test_analysable_subset(analysable, analysable_tokens):
    assert len(analysable) == 32_033
    assert len(analysable_tokens) == 1_487
    assert analysable_tokens["word"].nunique() == 525
    assert analysable_tokens["word"].str.lower().nunique() == 525
    per_subject = analysable.groupby("subj_nr").size()
    assert per_subject.min() == 954 and per_subject.max() == 1_474


def test_analysable_tokens_have_no_punctuation(analysable_tokens):
    has_punct = analysable_tokens["word"].map(lambda w: any(c in string.punctuation for c in w))
    assert not has_punct.any()
    assert not analysable_tokens["word"].str.contains("'").any()


def test_missing_values(eeg, analysable):
    assert eeg["log_freq"].isna().sum() == 6_048
    assert analysable["log_freq"].isna().sum() == 0
    # missing N400/baseline values only occur on artefact-flagged rows
    assert eeg.loc[eeg["N400"].isna(), "reject_data"].all()
    assert analysable[["N400", "baseline"]].notna().all().all()


def test_artefact_share(eeg):
    assert round(eeg["reject_data"].mean() * 100, 2) == 11.51


def test_context_lengths(analysable_tokens):
    k = analysable_tokens["word_pos"] - 1
    expected = {1: 196, 2: 201, 3: 202, 4: 186, 5: 169, 6: 143, 7: 120,
                8: 92, 9: 77, 10: 56, 11: 28, 12: 12, 13: 5}
    assert k.value_counts().sort_index().to_dict() == expected
    assert round(k.mean(), 2) == 4.71


def test_n400_scale(eeg, subjects):
    rows = eeg.loc[data.analysable_mask(eeg, subjects)]
    n400 = rows["N400"]
    assert round(n400.mean(), 3) == -0.320
    assert round(n400.std(ddof=1), 3) == 3.668
    assert round(n400.min(), 2) == -21.77 and round(n400.max(), 2) == 25.89
    assert round(rows["baseline"].std(ddof=1), 3) == 4.484


# --- z-scoring ---------------------------------------------------------------

def test_zscore_uses_sample_sd_and_skips_missing():
    z = data.zscore([1.0, 2.0, np.nan, 3.0])
    assert np.allclose(z[[0, 1, 3]], [-1.0, 0.0, 1.0])
    assert np.isnan(z[2])


def test_covariates_are_zscored_before_exclusion(eeg, subjects, analysable):
    keep = data.analysable_mask(eeg, subjects)
    for col in data.COVARIATES:
        values = eeg[col].dropna()
        expected = (eeg[col] - values.mean()) / values.std(ddof=1)
        assert np.allclose(analysable[col].to_numpy(), expected[keep].to_numpy(), rtol=0, atol=1e-12)
        # so after exclusion they are no longer exactly standardised
        assert abs(analysable[col].mean()) > 1e-3


# --- RNN surprisal ---------------------------------------------------------

def test_surprisal_columns(surprisal):
    assert len(surprisal.columns) == 165
    surp_cols = [c for c in surprisal.columns if c not in data.ID_COLUMNS]
    assert len(surp_cols) == 162
    assert {data.parse_surprisal_column(c) for c in surp_cols} == set(data.networks())


def test_surprisal_values_are_rounded_nats(surprisal):
    values = surprisal[[n.column for n in data.networks()]].to_numpy()
    present = values[~np.isnan(values)]
    assert not np.isinf(values).any()
    assert int((present < 0).sum()) == 0
    # gated_surprisal.py rounds -log_softmax (natural log) to 4 decimals
    off_grid = np.abs(present * 1e4 - np.round(present * 1e4)) > 1e-6
    assert int(off_grid.sum()) == 0


def test_missing_surprisal_is_whole_tokens_never_analysable(surprisal, analysable_tokens):
    missing = surprisal[[n.column for n in data.networks()]].isna()
    rows_with_gaps = missing.any(axis=1)
    assert int(rows_with_gaps.sum()) == 61
    assert bool(missing[rows_with_gaps].all(axis=1).all())  # all networks or none
    gap_items = set(surprisal.loc[rows_with_gaps, "item"])
    assert gap_items.isdisjoint(analysable_tokens["item"])


def test_every_analysable_token_has_surprisal(surprisal, analysable_tokens):
    rows = surprisal.set_index("item").loc[analysable_tokens["item"]]
    assert bool(rows[[n.column for n in data.networks()]].notna().all().all())


def test_column_mapping():
    assert data.surprisal_column("GRU", 9, 1) == "GRU_6470000_0_surprisal"
    assert data.surprisal_column("LSTM", 1, 6) == "LSTM_1000_5_surprisal"
    assert data.parse_surprisal_column("SRN_30000_3_surprisal") == data.Network("SRN", 4, 4)
    with pytest.raises(ValueError):
        data.surprisal_column("GRU", 10, 1)
    with pytest.raises(ValueError):
        data.parse_surprisal_column("GRU_5000_0_surprisal")


def test_attach_surprisal(analysable, surprisal):
    frame, avsurp = data.attach_surprisal(analysable, surprisal, "GRU_6470000_0_surprisal")
    assert len(frame) == len(analysable)
    assert abs(frame["surp"].mean()) < 1e-12
    assert abs(frame["surp"].std(ddof=1) - 1) < 1e-12
    raw = analysable["item"].map(surprisal.set_index("item")["GRU_6470000_0_surprisal"])
    assert avsurp == pytest.approx(raw.mean(), abs=1e-12)


# --- published fits --------------------------------------------------------

def test_published_table(published):
    assert len(published) == 162
    assert list(published.columns[:7]) == ["rep", "epoch", "rnntype", "chi2", "b_surp", "z_surp", "avsurp"]
    labels = set(zip(published["rnntype"], published["epoch"], published["rep"]))
    assert labels == set(data.networks())


def test_avsurp_matches_published_for_every_network(analysable, surprisal, published):
    """avsurp depends only on the exclusions and the column mapping, so it must match exactly."""
    for row in published.itertuples():
        _, avsurp = data.attach_surprisal(analysable, surprisal, row.column)
        assert avsurp == pytest.approx(row.avsurp, abs=1e-9), row.column


# --- de Varda et al. join --------------------------------------------------

@pytest.fixture(scope="module")
def devarda(raw):
    return data.read_devarda(raw)


@pytest.fixture(scope="module")
def devarda_matched(devarda, sentences, tokens):
    return data.match_devarda(devarda, sentences, tokens)


def test_devarda_rows_match_rebuilt_sentences(devarda, devarda_matched, sentences):
    assert len(devarda) == 1_726
    assert devarda["sentence"].isin(set(sentences)).sum() == 1_720
    assert len(devarda_matched) == 1_720


def test_devarda_values_for_analysable_tokens(devarda_matched, analysable_tokens):
    joined = analysable_tokens.merge(devarda_matched[["item", "s_GPT2"]], on="item", how="left")
    assert joined["s_GPT2"].notna().sum() == 1_482
    assert sorted(joined.loc[joined["s_GPT2"].isna(), "item"]) == UNMATCHED_ITEMS


def test_devarda_sent_id_is_not_sent_nr(devarda_matched):
    same = devarda_matched["sent_id"].astype(int) == devarda_matched["sent_nr"]
    assert same.sum() == 1_092


def test_devarda_multi_token_words(devarda_matched, analysable_tokens):
    joined = analysable_tokens.merge(devarda_matched, on="item", how="inner")
    surprisal = pd.to_numeric(joined["s_GPT2"])
    multi = joined["is_multitoken_GPT2"] == "1"
    assert sorted(joined.loc[multi, "item"]) == MULTI_TOKEN_ITEMS
    assert round(surprisal[multi].min(), 1) == 23.4
    assert round(surprisal[multi].max(), 1) == 33.9
    assert round(surprisal[joined["is_multitoken_GPT2"] == "0"].median(), 1) == 3.9


# --- the loader on small made-up tables -------------------------------------------

INVENTED = ["The small boat drifted slowly", "A cold wind rattled the old shutters"]


def invented_eeg(subjects=(1, 2, 3)) -> pd.DataFrame:
    """Rows laid out like data_EEG.csv (after read_eeg) for a few participants and two invented sentences."""
    rows = []
    for subj in subjects:
        for sent_nr, sentence in enumerate(INVENTED, start=1):
            for pos, word in enumerate(sentence.split(), start=1):
                rows.append({"subj_nr": subj, "sent_nr": sent_nr, "word_pos": pos, "item": 100 * sent_nr + pos,
                             "word": word, "N400": float(subj * pos), "baseline": float(subj - 2 * pos),
                             "log_freq": float(len(word)) / 2 + subj, "nr_char": float(len(word)),
                             "reject_data": False, "reject_word": False})
    return pd.DataFrame(rows)


def test_flagged_eeg_participants_are_excluded_and_other_experiments_ignored():
    eeg = invented_eeg()
    eeg.loc[(eeg["subj_nr"] == 1) & (eeg["item"] == 203), "reject_word"] = True
    subjects = pd.DataFrame({"experiment": ["EEG", "EEG", "EEG", "SPR", "ET"], "subj_nr": [1, 2, 3, 1, 3],
                             "reject": [False, True, False, True, True]})
    assert data.rejected_subjects(subjects) == {2}  # the SPR and ET flags concern other people
    out = data.prepare_eeg(eeg, subjects)
    assert sorted(out["subj_nr"].unique()) == [1, 3]
    per_subject = len(eeg) // 3
    assert len(out) == 2 * per_subject - 1
    # the covariates are z-scored over every row, the excluded participant's included
    keep = data.analysable_mask(eeg, subjects)
    for col in data.COVARIATES:
        assert np.allclose(out[col], data.zscore(eeg[col])[keep])
    assert not np.allclose(out["baseline"], data.zscore(eeg.loc[keep, "baseline"]))


def test_rebuilt_sentences_must_agree_across_participants():
    eeg = invented_eeg()
    shuffled = eeg.sample(frac=1.0, random_state=0)
    assert data.rebuild_sentences(shuffled).tolist() == INVENTED
    changed = eeg.copy()
    changed.loc[(changed["subj_nr"] == 2) & (changed["item"] == 103), "word"] = "ship"
    with pytest.raises(ValueError, match="participant 2"):
        data.rebuild_sentences(changed)
    gap = eeg[~((eeg["subj_nr"] == 3) & (eeg["item"] == 202))]
    with pytest.raises(ValueError, match="not 1..n"):
        data.rebuild_sentences(gap)
