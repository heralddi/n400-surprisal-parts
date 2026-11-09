"""scripts/make_review_lists.py on an invented corpus: the review files, writing decisions back, the status entry."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

from n400parts import data, lists

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
INVENTED = ["The red kite circled, then landed.", "Alice saw the kite.", "I'll wait by the red door."]
ANALYSABLE = [102, 103, 203, 302, 303, 304]  # red, kite, the, wait, by, the
HEADER = [
    "Closed-class labels for the analysable word types, keyed by type id.",
    "Status: proposed labels (2026-11-09), to be reviewed by the author. `make review-lists` writes",
    "  the review file (not committed) with the words behind the ids; edit the labels there and",
    "  run `python scripts/make_review_lists.py --apply` to write them back here.",
    "label: closed or open.",
]


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(SCRIPTS))
    try:
        return importlib.import_module("make_review_lists")
    finally:
        sys.path.remove(str(SCRIPTS))


def invented_tokens() -> pd.DataFrame:
    rows = []
    for sent_nr, sentence in enumerate(INVENTED, start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    return pd.DataFrame(rows)


def test_reviewed_header_replaces_the_status_entry_only(script):
    out = script.reviewed_header(HEADER, "closed_class_review.tsv", "2026-11-10")
    assert out[0] == HEADER[0] and out[-1] == HEADER[-1]
    assert out[1].startswith("Status: reviewed; written back from data/review/closed_class_review.tsv on 2026-11-10")
    assert all(line.startswith(" ") for line in out[2:-1])
    assert not any("proposed" in line for line in out)
    # a header without a Status entry gets one
    assert script.reviewed_header(HEADER[:1], "x.tsv", "2026-11-10")[1].startswith("Status: reviewed")


def test_review_round_trip_writes_the_decisions_back_and_records_the_review(script, tmp_path):
    tok = invented_tokens()
    types = data.type_table(tok, ANALYSABLE)
    ids = data.type_id_map(types)
    closed_path = tmp_path / "lists" / "closed_class.tsv"
    initial_path = tmp_path / "lists" / "sentence_initial_case.tsv"
    analysable_types = types[types["n_analysable"] > 0]
    lists.write_decisions(closed_path, pd.DataFrame({"type_id": analysable_types["type_id"], "label": "open",
                                                     "note": ["a note" if k == "by" else "" for k in analysable_types["key"]]}),
                          HEADER)
    initial_types = types[types["n_initial"] > 0]
    lists.write_decisions(initial_path, pd.DataFrame({"type_id": initial_types["type_id"], "keep_case": 0, "note": ""}),
                          ["Sentence-initial case decisions.", "Status: proposed decisions, to be reviewed."])

    out = tmp_path / "review"
    script.make_review_files(out, tok, types, closed_path, initial_path)
    review = pd.read_csv(out / "closed_class_review.tsv", sep="\t", comment="#", keep_default_na=False, dtype=str)
    assert set(review["word"]) == set(analysable_types["key"]) == {"red", "kite", "the", "wait", "by"}
    assert (review["label"] == "open").all()
    assert review.loc[review["word"] == "the", "n_analysable"].item() == "2"
    initial = pd.read_csv(out / "sentence_initial_case_review.tsv", sep="\t", comment="#", keep_default_na=False,
                          dtype=str)
    assert set(initial["word"]) == {"The", "Alice", "I'll"} and (initial["keep_case"] == "0").all()

    # the reviewer changes two labels and one case decision, then applies
    review.loc[review["word"].isin(["the", "by"]), "label"] = "closed"
    review.to_csv(out / "closed_class_review.tsv", sep="\t", index=False)
    initial.loc[initial["word"] == "Alice", "keep_case"] = "1"
    initial.to_csv(out / "sentence_initial_case_review.tsv", sep="\t", index=False)
    script.apply_review(out, types, closed_path, initial_path, today="2026-11-10")

    labels = lists.closed_class(types, closed_path)
    assert labels[ids["the"]] == labels[ids["by"]] == "closed" and labels[ids["kite"]] == "open"
    assert lists.read_decisions(closed_path, "label").set_index("type_id").loc[ids["by"], "note"] == "a note"
    assert lists.sentence_initial_keep_case(types, initial_path) == {ids["alice"]}
    for path, review_file in ((closed_path, "closed_class_review.tsv"),
                              (initial_path, "sentence_initial_case_review.tsv")):
        header = [line for line in path.read_text().splitlines() if line.startswith("#")]
        assert header[0].startswith("# ") and "Status" not in header[0]
        assert header[1] == f"# Status: reviewed; written back from data/review/{review_file} on 2026-11-10 by"
        assert not any("proposed" in line for line in header)
    assert any(line.endswith("label: closed or open.") for line in closed_path.read_text().splitlines())
    # the committed files never hold a word of the corpus
    for path in (closed_path, initial_path):
        body = path.read_text().casefold()
        assert not any(word in body.split() for word in ("red", "kite", "alice", "wait", "door"))

    # a bad label is refused and nothing is written
    review.loc[review["word"] == "red", "label"] = "maybe"
    review.to_csv(out / "closed_class_review.tsv", sep="\t", index=False)
    before = closed_path.read_text()
    with pytest.raises(ValueError, match="labels must be one of"):
        script.apply_review(out, types, closed_path, initial_path, today="2026-11-11")
    assert closed_path.read_text() == before
