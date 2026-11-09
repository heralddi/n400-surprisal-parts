"""Normalisation, the sentence-initial case rule, type ids and the decision files.

The checks on the fetched data refer to tokens by integer ids only. The unit
tests use invented words and sentences.
"""

from __future__ import annotations

import pandas as pd
import pytest

from n400parts import data, lists, text


# --- normalisation rules ---------------------------------------------------

@pytest.mark.parametrize("word, expected", [
    ("harbour.", "harbour"),
    ("lamp,", "lamp"),
    ('"quiet"', "quiet"),
    ("(window).", "window"),
    ("didn't", "didn't"),
    ("no-one", "no-one"),
    ("I'll,", "I'll"),
    ("kite", "kite"),
])
def test_normalise_word_strips_outer_punctuation_only(word, expected):
    assert text.normalise_word(word) == expected


def test_normalise_word_rejects_pure_punctuation():
    with pytest.raises(ValueError):
        text.normalise_word("...")


def test_type_key_is_case_insensitive():
    assert text.type_key("The") == text.type_key("the.") == "the"
    assert text.type_key("I'll") == "i'll"


def test_sentence_initial_form():
    assert text.sentence_initial_form("The", keep_case=False) == "the"
    assert text.sentence_initial_form("They're", keep_case=False) == "they're"
    assert text.sentence_initial_form("No-one", keep_case=False) == "no-one"
    assert text.sentence_initial_form("Alice", keep_case=True) == "Alice"
    assert text.sentence_initial_form("I'll", keep_case=True) == "I'll"
    # only the first letter changes
    assert text.lowercase_initial("McGregor") == "mcGregor"


INVENTED = ["The red kite circled, then landed.", "Alice saw the kite.", "I'll wait by the red door."]


def invented_tokens() -> pd.DataFrame:
    rows = []
    for sent_nr, sentence in enumerate(INVENTED, start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    return pd.DataFrame(rows)


def test_normalised_words_apply_the_case_rule_to_sentence_initial_tokens_only():
    tok = invented_tokens()
    types = data.type_table(tok)
    ids = data.type_id_map(types)
    keep = {ids["alice"], ids["i'll"]}
    norm = text.normalised_words(tok, keep, ids)
    assert norm.tolist() == ["the", "red", "kite", "circled", "then", "landed",
                             "Alice", "saw", "the", "kite",
                             "I'll", "wait", "by", "the", "red", "door"]
    # without the keep_case decision the name would lose its capital
    assert text.normalised_words(tok, set(), ids).tolist()[6] == "alice"


def test_displayed_sentence_keeps_the_words_as_they_are():
    assert text.displayed_sentence(INVENTED[0].split()) == INVENTED[0]


# --- type ids ----------------------------------------------------------------

def test_type_table_ranks_casefolded_normalised_types():
    tok = invented_tokens()
    types = data.type_table(tok, analysable_items=[102, 103, 203, 204])
    assert types["type_id"].tolist() == list(range(1, len(types) + 1))
    assert types["key"].tolist() == sorted(types["key"])
    assert types["key"].is_unique
    row = types.set_index("key")
    assert row.loc["the", "n_tokens"] == 3
    assert row.loc["the", "n_initial"] == 1
    assert row.loc["the", "n_analysable"] == 1
    assert row.loc["kite", "n_analysable"] == 2
    assert row.loc["i'll", "n_initial"] == 1
    assert set(data.token_type_ids(tok, types)) == set(types["type_id"])


# --- decision files -----------------------------------------------------------

def write_closed(path, rows):
    lists.write_decisions(path, pd.DataFrame(rows, columns=["type_id", "label", "note"]), ["a comment line"])


def test_closed_class_loader_requires_every_analysable_type(tmp_path):
    tok = invented_tokens()
    types = data.type_table(tok, analysable_items=[102, 103, 203])
    ids = data.type_id_map(types)
    path = tmp_path / "closed_class.tsv"
    write_closed(path, [(ids["red"], "open", ""), (ids["kite"], "open", ""), (ids["the"], "closed", "determiner")])
    labels = lists.closed_class(types, path)
    assert labels[ids["the"]] == "closed" and labels[ids["kite"]] == "open"
    per_token = lists.token_labels(tok, types, labels)
    assert per_token[tok["item"] == 203].item() == "closed"

    write_closed(path, [(ids["red"], "open", ""), (ids["the"], "closed", "")])
    with pytest.raises(lists.DecisionError, match="no decision for 1 analysable"):
        lists.closed_class(types, path)

    write_closed(path, [(ids["red"], "open", ""), (ids["kite"], "noun", ""), (ids["the"], "closed", "")])
    with pytest.raises(lists.DecisionError, match="labels must be"):
        lists.closed_class(types, path)

    write_closed(path, [(ids["red"], "open", ""), (ids["kite"], "open", ""), (ids["the"], "closed", ""),
                        (999, "closed", "")])
    with pytest.raises(lists.DecisionError, match="do not exist"):
        lists.closed_class(types, path)

    write_closed(path, [(ids["red"], "open", ""), (ids["red"], "closed", ""), (ids["kite"], "open", ""),
                        (ids["the"], "closed", "")])
    with pytest.raises(lists.DecisionError, match="more than once"):
        lists.closed_class(types, path)


def test_keep_case_loader_requires_every_sentence_initial_type(tmp_path):
    tok = invented_tokens()
    types = data.type_table(tok)
    ids = data.type_id_map(types)
    path = tmp_path / "sentence_initial_case.tsv"
    frame = pd.DataFrame([(ids["the"], 0, ""), (ids["alice"], 1, "name"), (ids["i'll"], 1, "")],
                         columns=["type_id", "keep_case", "note"])
    lists.write_decisions(path, frame, ["header"])
    assert lists.sentence_initial_keep_case(types, path) == {ids["alice"], ids["i'll"]}
    lists.write_decisions(path, frame.iloc[:2], ["header"])
    with pytest.raises(lists.DecisionError, match="sentence-initial"):
        lists.sentence_initial_keep_case(types, path)
    frame.loc[0, "keep_case"] = 2
    lists.write_decisions(path, frame, ["header"])
    with pytest.raises(lists.DecisionError, match="0 or 1"):
        lists.sentence_initial_keep_case(types, path)


def test_decision_file_round_trip(tmp_path):
    path = tmp_path / "d.tsv"
    frame = pd.DataFrame([(3, "closed", "a note"), (5, "open", "")], columns=["type_id", "label", "note"])
    lists.write_decisions(path, frame, ["first line", "second line"])
    body = path.read_text().splitlines()
    assert body[:3] == ["# first line", "# second line", "type_id\tlabel\tnote"]
    back = lists.read_decisions(path, "label")
    assert back["type_id"].tolist() == [3, 5]
    assert back["label"].tolist() == ["closed", "open"]
    assert back["note"].tolist() == ["a note", ""]
    with pytest.raises(lists.DecisionError, match="not found"):
        lists.read_decisions(tmp_path / "missing.tsv", "label")


# --- the fetched data ------------------------------------------------------------

@pytest.fixture(scope="module")
def tokens(eeg):
    return data.tokens(eeg)


@pytest.fixture(scope="module")
def types(tokens, analysable):
    return data.type_table(tokens, analysable["item"])


def test_no_normalised_word_is_empty(tokens):
    norm = tokens["word"].map(text.normalise_word)
    assert (norm.str.len() > 0).all()
    assert not norm.str.contains(r"^[^\w]|[^\w]$", regex=True).any()


def test_analysable_targets_are_unchanged_by_normalisation(tokens, analysable, types):
    keep = lists.sentence_initial_keep_case(types)
    norm = text.normalised_words(tokens, keep, data.type_id_map(types))
    targets = tokens["item"].isin(analysable["item"])
    assert int(targets.sum()) == 1_487
    assert (norm[targets] == tokens.loc[targets, "word"]).all()
    # context words do change: punctuation is removed and sentence-initial words lowercased
    assert (norm != tokens["word"]).sum() > 0
    initial = tokens["word_pos"] == 1
    kept = data.token_type_ids(tokens[initial], types).isin(keep)
    assert norm[initial].str.match(r"^[a-z]").sum() == 205 - int(kept.sum())
    assert norm[initial][kept.to_numpy()].str.match(r"^[A-Z]").all()


def test_type_inventory_of_the_corpus(types):
    assert len(types) == 711
    assert int((types["n_analysable"] > 0).sum()) == 525
    assert int((types["n_initial"] > 0).sum()) == 105
    assert types["n_tokens"].sum() == 1_931


def test_committed_decisions_cover_the_corpus(tokens, types, analysable):
    labels = lists.closed_class(types)
    per_token = lists.token_labels(tokens, types, labels)
    targets = tokens["item"].isin(analysable["item"])
    assert per_token[targets].notna().all()
    assert set(per_token[targets]) == {"closed", "open"}
    keep = lists.sentence_initial_keep_case(types)
    assert keep <= set(types.loc[types["n_initial"] > 0, "type_id"])
