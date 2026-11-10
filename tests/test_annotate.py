"""The annotation: its rules, its files, the committed features and the real parsing pipeline.

Three groups of tests, all with invented sentences:

- the rules and the file handling on parses written out by hand (no spaCy);
- the committed files under derived/annotation/ against their manifest and
  the fetched data (no spaCy; the files hold numbers only);
- marked `parse`: the real spaCy and Benepar pipeline. These run in the parse
  environment only (docs/parsing.md). Elsewhere they are skipped; with
  REQUIRE_PARSE=1 a missing library or model fails them instead.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from n400parts import annotate, data
from n400parts.annotate import Node
from n400parts.fetch import load_sources, repo_root, sha256_file


def hand_parse(sentence: str, tokens: list[tuple], tree: str) -> annotate.Parse:
    """A parse written out by hand; tokens are (text, upos, tag, relation, head, vector) in sentence order."""
    out, position = [], 0
    for index, (text, upos, tag, dep, head, vector) in enumerate(tokens):
        start = sentence.index(text, position)
        position = start + len(text)
        vector = None if vector is None else np.array(vector, dtype=np.float32)
        out.append(annotate.Token(index, start, position, text, upos, tag, dep, head, vector))
    return annotate.Parse(tuple(sentence.split()), tuple(out), tree)


# The three parses below are what the pinned pipeline returns for these invented sentences (the parse-marked
# tests check that); the two-dimensional vectors are made up, and the first word is given none.
MIA = hand_parse(
    "Mia didn't stop, sadly.",
    [("Mia", "PROPN", "NNP", "nsubj", 3, None),
     ("did", "AUX", "VBD", "aux", 3, (1, 0)),
     ("n't", "PART", "RB", "neg", 3, (0, 1)),
     ("stop", "VERB", "VB", "ROOT", 3, (1, 1)),
     (",", "PUNCT", ",", "punct", 3, (5, 5)),
     ("sadly", "ADV", "RB", "advmod", 3, (1, 0)),
     (".", "PUNCT", ".", "punct", 3, (9, 9))],
    "(S (NP (NNP Mia)) (VP (VBD did) (RB n't) (VP (VB stop) (, ,) (ADVP (RB sadly)))) (. .))")
KITE = hand_parse(
    "The red kite circled over the quiet harbour.",
    [("The", "DET", "DT", "det", 2, (1, 0)),
     ("red", "ADJ", "JJ", "amod", 2, (0, 1)),
     ("kite", "NOUN", "NN", "nsubj", 3, (1, 1)),
     ("circled", "VERB", "VBD", "ROOT", 3, (1, 2)),
     ("over", "ADP", "IN", "prep", 3, (2, 1)),
     ("the", "DET", "DT", "det", 7, (1, 0)),
     ("quiet", "ADJ", "JJ", "amod", 7, (0, 1)),
     ("harbour", "NOUN", "NN", "pobj", 4, (3, 1)),
     (".", "PUNCT", ".", "punct", 3, (9, 9))],
    "(S (NP (DT The) (JJ red) (NN kite)) "
    "(VP (VBD circled) (PP (IN over) (NP (DT the) (JJ quiet) (NN harbour)))) (. .))")
ANNA = hand_parse(
    "Anna sings.",
    [("Anna", "PROPN", "NNP", "nsubj", 1, (1, 0)),
     ("sings", "VERB", "VBZ", "ROOT", 1, (0, 1)),
     (".", "PUNCT", ".", "punct", 1, (9, 9))],
    "(S (NP (NNP Anna)) (VP (VBZ sings)) (. .))")
HAND = {parse.words: parse for parse in (MIA, KITE, ANNA)}
SENTENCES = {7: MIA.words, 12: KITE.words, 30: ANNA.words}
TARGETS = [702, 1202, 1203, 1204, 1205, 1206, 1207]  # invented: no first or last word, no attached punctuation


def hand_parser(words):
    return HAND[tuple(words)]


def toy_tokens(*tokens: tuple[str, int]) -> list[annotate.Token]:
    """Tokens that carry only a text and a head, for the rules that look at nothing else."""
    return [annotate.Token(i, i, i + 1, text, "X", "XX", "dep", head) for i, (text, head) in enumerate(tokens)]


# --- bracketed trees ------------------------------------------------------------------------------------

def test_depth_and_closure_from_a_hand_drawn_bracketing():
    # leaves  The  red  kite  circled  over  the  quiet  harbour  .
    # S       [---------------------------------------------------]
    # NP      [------------]
    # VP                      [--------------------------------]
    # PP                               [-----------------------]
    # NP                                     [-----------------]
    nodes, n_leaves = annotate.phrasal_nodes(KITE.tree)
    assert n_leaves == 9
    assert nodes == [Node("S", 0, 8), Node("NP", 0, 2), Node("VP", 3, 7), Node("PP", 4, 7), Node("NP", 5, 7)]
    assert annotate.leaf_depths(nodes, n_leaves) == [2, 2, 2, 2, 3, 4, 4, 4, 1]
    assert annotate.leaf_closures(nodes, n_leaves) == [0, 0, 1, 0, 0, 0, 0, 3, 1]


def test_unary_chains_count_once_per_node_and_preterminals_never():
    nodes, n_leaves = annotate.phrasal_nodes(ANNA.tree)
    assert annotate.leaf_depths(nodes, n_leaves) == [2, 2, 1]
    assert annotate.leaf_closures(nodes, n_leaves) == [1, 1, 1]
    nodes, n_leaves = annotate.phrasal_nodes("(S (VP (VB Wait)))")
    assert nodes == [Node("S", 0, 0), Node("VP", 0, 0)]
    assert annotate.leaf_depths(nodes, n_leaves) == [2] and annotate.leaf_closures(nodes, n_leaves) == [2]
    assert annotate.phrasal_nodes("(UH Yes)") == ([], 1)


def test_escaped_brackets_and_punctuation_tags_are_leaves():
    tree = "(S (NP (PRP She)) (VP (VBD left) (PRN (-LRB- -LRB-) (ADVP (RB quietly)) (-RRB- -RRB-))) (. .))"
    nodes, n_leaves = annotate.phrasal_nodes(tree)
    assert n_leaves == 6 and [node.label for node in nodes] == ["S", "NP", "VP", "PRN", "ADVP"]
    assert annotate.leaf_depths(nodes, n_leaves) == [2, 2, 3, 4, 3, 1]
    assert annotate.leaf_closures(nodes, n_leaves) == [1, 0, 0, 1, 2, 1]


@pytest.mark.parametrize("bad", ["", "(S", "(S (NP))", "S (NP x)", "(S (NP x) y)", "(S x y)", "(S (NP x)) (S (NP y))",
                                 "((NP x))", "(S (NP x)))"])
def test_malformed_trees_are_refused(bad):
    with pytest.raises(ValueError):
        annotate.phrasal_nodes(bad)


def test_the_indented_tree_is_the_same_tree():
    text = annotate.indent_tree(KITE.tree)
    assert text.splitlines() == [
        "(S",
        "  (NP (DT The) (JJ red) (NN kite))",
        "  (VP",
        "    (VBD circled)",
        "    (PP",
        "      (IN over)",
        "      (NP (DT the) (JJ quiet) (NN harbour))))",
        "  (. .))",
    ]
    for parse in HAND.values():
        assert annotate.phrasal_nodes(annotate.indent_tree(parse.tree)) == annotate.phrasal_nodes(parse.tree)


def test_the_review_text_shows_arcs_tree_and_features_and_notes_what_a_reader_should_know():
    rows = annotate.word_features(MIA)
    text = annotate.describe(7, MIA, rows)
    assert text.startswith("=== sentence 7: 4 words, 7 tokens ===\nMia didn't stop, sadly.\n")
    assert "  3      2     n't    PART   RB   neg       4 stop" in text and "ROOT      root" in text
    assert MIA.tree in text and "      (VP\n        (VB stop)" in text
    first_word = ["1", "Mia", "1", "Mia", "PROPN", "0", "2", "2", "1", "missing", "(no", "vector)"]
    assert text.split("features of the words\n")[1].splitlines()[1].split() == first_word
    assert "note:" not in text
    # the tags of the tokens are spaCy's and those in the tree Benepar's; a difference is pointed out
    tags = ["NNP", "VBD", "RB", "VB", ",", "RB", "."]
    assert annotate.leaf_tags(MIA.tree) == [token.tag for token in MIA.tokens] == tags
    tokens = list(MIA.tokens)
    tokens[5] = annotate.Token(5, 17, 22, "sadly", "ADV", "JJ", "advmod", 3, tokens[5].vector)
    split = annotate.Parse(MIA.words, tuple(tokens), MIA.tree, n_parser_sentences=2)
    text = annotate.describe(7, split, rows)
    assert "note: token 6 has another tag in the tree than in the table" in text
    assert "note: left to itself, the dependency parser splits this sentence into 2; it was parsed as one" in text


# --- words and tokens -----------------------------------------------------------------------------------

def test_tokens_are_assigned_to_words_by_character_offsets():
    offsets = annotate.word_offsets(MIA.words)
    assert offsets == [(0, 3), (4, 10), (11, 16), (17, 23)]
    # the clitic and the attached comma and full stop stay with their words
    assert annotate.align_tokens(offsets, MIA.tokens) == [[0], [1, 2], [3, 4], [5, 6]]
    with pytest.raises(annotate.AnnotationError, match="position 2"):
        annotate.word_offsets(["Mia", "did not", "stop"])
    with pytest.raises(annotate.AnnotationError, match="position 1"):
        annotate.word_offsets(["", "stop"])


def test_an_alignment_failure_stops_the_run():
    offsets = annotate.word_offsets(["Mia", "stopped."])
    crossing = [annotate.Token(0, 0, 6, "Mia st", "X", "XX", "ROOT", 0)]
    with pytest.raises(annotate.AlignmentError, match="lies inside 0 words"):
        annotate.align_tokens(offsets, crossing)
    in_the_gap = [annotate.Token(0, 0, 3, "Mia", "X", "XX", "ROOT", 0),
                  annotate.Token(1, 3, 4, " ", "X", "XX", "dep", 0)]
    with pytest.raises(annotate.AlignmentError, match="lies inside 0 words"):
        annotate.align_tokens(offsets, in_the_gap)
    with pytest.raises(annotate.AlignmentError, match=r"positions \[2\] have no token"):
        annotate.align_tokens(offsets, in_the_gap[:1])

    def broken_parser(words):
        return annotate.Parse(tuple(words), tuple(crossing), "(X x)")

    # through a run, the error names the sentence by its number
    with pytest.raises(annotate.AlignmentError, match="sentence 41: token 0"):
        annotate.annotate_sentences(broken_parser, {41: ["Mia", "stopped."]})


# --- the per-word rules ---------------------------------------------------------------------------------

def test_word_rules_on_a_parse_written_out_by_hand():
    rows = pd.DataFrame(annotate.word_features(MIA))
    # Mia | did n't | stop , | sadly .
    assert rows["word_pos"].tolist() == [1, 2, 3, 4]
    assert rows["n_tokens"].tolist() == [1, 2, 2, 2]
    # n't ties with the auxiliary and is the later one; the comma and the full stop are set aside
    assert rows["main_token"].tolist() == [0, 2, 3, 5]
    # the verb governs the subject, both tokens of the negated auxiliary, the adverb and the final full stop,
    # which is displayed with the adverb; its own comma is not a dependent from another word
    assert rows["n_dependents"].tolist() == [0, 0, 5, 0]
    assert rows["head_distance"].tolist() == [2, 1, 0, 1]
    # S > NP for the subject; S > VP for n't; S > VP > VP for the verb; S > VP > VP > ADVP for the adverb
    assert rows["depth"].tolist() == [2, 2, 3, 4]
    # NP closes on the subject; ADVP and both VPs close on the adverb and S on its full stop
    assert rows["closure"].tolist() == [1, 0, 0, 4]
    assert rows["has_vector"].tolist() == [0, 1, 1, 1]
    assert rows["upos_code"].tolist() == [annotate.UPOS_CODE[tag] for tag in ("PROPN", "PART", "VERB", "ADV")]
    distance = rows["semantic_distance"]
    assert np.isnan(distance[0])  # the first word, which has no vector either
    assert np.isnan(distance[1])  # a vector of its own, but no vector before it
    assert distance[2] == pytest.approx(1 - 1 / np.sqrt(2))       # (1, 1) against (0, 1)
    assert distance[3] == pytest.approx(1 - 0.5 / np.sqrt(1.25))  # (1, 0) against the mean of (0, 1) and (1, 1)


def test_rules_on_the_other_hand_written_parses():
    rows = pd.DataFrame(annotate.word_features(KITE))
    assert rows["n_tokens"].tolist() == [1, 1, 1, 1, 1, 1, 1, 2]
    assert rows["n_dependents"].tolist() == [0, 0, 2, 3, 1, 0, 0, 2]
    assert rows["head_distance"].tolist() == [2, 1, 1, 0, 1, 2, 1, 3]
    assert rows["depth"].tolist() == [2, 2, 2, 2, 3, 4, 4, 4]
    assert rows["closure"].tolist() == [0, 0, 1, 0, 0, 0, 0, 4]  # NP, PP and VP on the noun, S on its full stop
    rows = pd.DataFrame(annotate.word_features(ANNA))
    assert rows[["n_tokens", "n_dependents", "head_distance", "depth", "closure"]].values.tolist() == [
        [1, 0, 1, 2, 1], [2, 1, 0, 2, 2]]
    for parse in HAND.values():
        rows = pd.DataFrame(annotate.word_features(parse))
        assert rows["closure"].sum() == len(annotate.phrasal_nodes(parse.tree)[0])
        assert (rows["head_distance"] == 0).sum() == 1


def test_main_token_is_nearest_to_the_root_with_punctuation_set_aside():
    # an auxiliary and n't that both depend on the verb: the later one
    assert annotate.main_token([0, 1], toy_tokens(("did", 2), ("n't", 2), ("stop", 2))) == 1
    # a possessive marker depends on its noun
    assert annotate.main_token([0, 1], toy_tokens(("baker", 2), ("'s", 0), ("oven", 2))) == 0
    # the token that is the root of the sentence wins, also when the other token hangs from a later word
    assert annotate.main_token([0, 1], toy_tokens(("xa", 0), ("xb", 2), ("yy", 0))) == 0
    # a hyphenated word with an attached comma: the head of the compound, not its last part
    tokens = toy_tokens(("sister", 6), ("-", 0), ("in", 0), ("-", 2), ("law", 2), (",", 0), ("waved", 6))
    assert annotate.main_token([0, 1, 2, 3, 4, 5], tokens) == 0
    # a numeral keeps the role although its comma is equally near the root
    assert annotate.main_token([0, 1], toy_tokens(("25", 2), (",", 2), ("came", 2))) == 0
    # a word of punctuation only falls back on its tokens
    assert annotate.main_token([0, 1], toy_tokens(("-", 2), ("-", 2), ("came", 2))) == 1
    with pytest.raises(annotate.AnnotationError, match="cycle"):
        annotate.main_token([0], toy_tokens(("a", 1), ("b", 0)))


def test_head_word_leaves_the_word_and_is_none_for_the_root():
    tokens = toy_tokens(("a", 1), ("-", 3), ("b", 1), ("x", 3))
    word_of_token = [0, 0, 0, 1]
    assert annotate.main_token([0, 1, 2], tokens) == 2
    assert annotate.head_word(2, tokens, word_of_token) == 1  # through the hyphen of its own word
    assert annotate.head_word(3, tokens, word_of_token) is None
    assert annotate.n_dependents([3], tokens) == 1 and annotate.n_dependents([0, 1, 2], tokens) == 0


def test_inconsistent_parses_are_refused():
    def changed(parse, **fields):
        tokens = list(parse.tokens)
        index = fields.pop("index")
        old = tokens[index]
        values = {name: getattr(old, name) for name in ("index", "start", "end", "text", "upos", "tag", "dep", "head")}
        tokens[index] = annotate.Token(**{**values, **fields}, vector=old.vector)
        return annotate.Parse(parse.words, tuple(tokens), parse.tree)

    with pytest.raises(annotate.AnnotationError, match="not in the code table"):
        annotate.word_features(changed(ANNA, index=0, upos="NOPE"))
    with pytest.raises(annotate.AnnotationError, match="head lies outside"):
        annotate.word_features(changed(ANNA, index=0, head=3))
    with pytest.raises(annotate.AnnotationError, match="2 leaves for 3 tokens"):
        annotate.word_features(annotate.Parse(ANNA.words, ANNA.tokens, "(S (NP (NNP Anna)) (VP (VBZ sings)))"))


def test_semantic_distance_and_the_missing_vector_rule():
    a, b, c = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])
    out = annotate.semantic_distances([None, a, b, None, c, a])
    assert np.isnan(out[0]) and np.isnan(out[1]) and np.isnan(out[3])
    assert out[2] == pytest.approx(1.0)                 # b against a
    assert out[4] == pytest.approx(0.0, abs=1e-12)      # c against the mean of a and b; the gap is skipped
    assert out[5] == pytest.approx(1 - 1 / np.sqrt(2))  # a against the mean of a, b and c, which is (2/3, 2/3)
    assert annotate.semantic_distances([c, c, -c])[2] == pytest.approx(2.0)
    assert np.isnan(annotate.semantic_distances([a, -a, b])[2])  # the vectors before it cancel out
    assert np.isnan(annotate.cosine_distance(np.zeros(2), a))
    # rounding never takes the distance below zero or above two, and never leaves a negative zero behind
    rng = np.random.default_rng(3)
    for vector in rng.normal(size=(300, 7)):
        same, opposite = annotate.cosine_distance(vector, vector), annotate.cosine_distance(vector, -vector)
        assert 0 <= same < 1e-12 and not str(same).startswith("-") and 2 - 1e-12 < opposite <= 2


def test_the_eye_check_sample_is_fixed_by_its_seed():
    numbers = range(1, 206)
    sample = annotate.check_sample(numbers)
    assert sample == annotate.check_sample(reversed(numbers)) == sorted(set(sample))
    assert len(sample) == annotate.N_CHECK and set(sample) <= set(numbers)
    assert annotate.check_sample(numbers, seed=1) != sample
    assert annotate.check_sample([3, 1, 2]) == [1, 2, 3]


# --- files ----------------------------------------------------------------------------------------------

def test_run_writes_numbers_only_and_the_review_files(tmp_path):
    out, review = tmp_path / "annotation", tmp_path / "review"
    status, manifest = annotate.run(hand_parser, SENTENCES, out, review, targets=TARGETS, extra={"note": "invented"})
    assert status == "written" and manifest == annotate.verify(out) == json.loads((out / "manifest.json").read_text())
    table = annotate.read_features(out)
    assert list(table.columns) == annotate.COLUMNS
    assert table["item"].tolist() == [701, 702, 703, 704, *range(1201, 1209), 3001, 3002]
    assert (table["item"] == 100 * table["sent_nr"] + table["word_pos"]).all()
    expected = pd.concat([pd.DataFrame(annotate.word_features(HAND[SENTENCES[s]])) for s in sorted(SENTENCES)])
    for column in ("n_tokens", "n_dependents", "head_distance", "depth", "closure", "has_vector", "upos_code"):
        assert table[column].tolist() == expected[column].tolist()
    np.testing.assert_allclose(table["semantic_distance"], expected["semantic_distance"], atol=5e-7, equal_nan=True)

    # the committed files hold numbers only (and tag names in the code table); a missing value is an empty field
    header, body = (out / "features.tsv").read_text().split("\n", 1)
    assert header.split("\t") == annotate.COLUMNS
    assert set(body) <= set("0123456789.\t\n")
    assert body.splitlines()[0].split("\t")[8] == "" and manifest["missing_value"].startswith("an empty")
    assert annotate.read_upos_codes(out) == {code: tag for tag, code in annotate.UPOS_CODE.items()}
    written = "".join((out / name).read_text() for name in ("features.tsv", "upos_codes.tsv", "manifest.json"))
    assert not any(word in written for word in ("Mia", "sadly", "kite", "harbour", "Anna", "sings"))

    assert manifest["note"] == "invented" and manifest["n400parts"]
    assert manifest["files"]["features.tsv"] == {"sha256": sha256_file(out / "features.tsv"), "rows": 14,
                                                 "columns": annotate.COLUMNS}
    assert manifest["files"]["upos_codes.tsv"]["rows"] == len(annotate.UPOS_TAGS)
    assert manifest["check_sample"] == {"seed": annotate.CHECK_SEED, "n": 3, "sent_nrs": [7, 12, 30]}
    counts = manifest["counts"]
    assert counts["n_sentences"] == 3 and counts["n_words"] == 14 and counts["n_spacy_tokens"] == 19
    assert counts["n_multi_token_words"] == 5 and counts["n_alignment_failures"] == 0
    assert counts["n_words_without_vector"] == 1 and counts["n_words_without_semantic_distance"] == 4
    assert counts["n_sentences_parser_would_split"] == 0 and counts["sent_nrs_parser_would_split"] == []
    assert counts["n_targets"] == 7 and counts["n_targets_multi_token"] == 1
    assert counts["n_targets_without_vector"] == 0 and counts["n_targets_without_semantic_distance"] == 1
    # (1, 0) is the vector of four main tokens, three of them written differently
    assert counts["n_distinct_main_token_forms"] == 12 and counts["n_distinct_vectors"] == 6

    # the review files hold the sentences, their arcs, their trees and the features
    parses = (review / "parses.txt").read_text()
    for number, words in SENTENCES.items():
        assert f"=== sentence {number}: {len(words)} words" in parses and " ".join(words) in parses
        assert HAND[words].tree in parses
    assert "missing (no vector)" in parses and "n't    PART" in parses
    sample = (review / "parse_check_sample.txt").read_text()
    assert "sentences: 7, 12, 30" in sample and "notes/parse_check.md" in sample and sample.count("=== sentence") == 3


def test_a_second_run_never_replaces_the_features_silently(tmp_path):
    out, review = tmp_path / "annotation", tmp_path / "review"
    annotate.run(hand_parser, SENTENCES, out, review)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    (review / "parses.txt").unlink()

    # the same features again: the files stay as they are, the review files are written again
    status, manifest = annotate.run(hand_parser, SENTENCES, out, review, extra={"note": "second run"})
    assert status == "reproduced" and "note" not in manifest
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert (review / "parses.txt").is_file()

    # other features: an error that says where they differ, and nothing is written
    def other_parser(words):
        parse = hand_parser(words)
        if parse is not ANNA:
            return parse
        tokens = (parse.tokens[0], parse.tokens[1],
                  annotate.Token(2, 10, 11, ".", "PUNCT", ".", "punct", 0, parse.tokens[2].vector))
        return annotate.Parse(parse.words, tokens, parse.tree)

    (review / "parses.txt").unlink()
    with pytest.raises(annotate.AnnotationError, match="differ from .*n_dependents in 1 rows.*Nothing was written"):
        annotate.run(other_parser, SENTENCES, out, review)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert not (review / "parses.txt").exists()

    status, manifest = annotate.run(other_parser, SENTENCES, out, review, force=True)
    assert status == "written" and manifest["files"]["features.tsv"]["sha256"] != json.loads(
        before["manifest.json"])["files"]["features.tsv"]["sha256"]
    # the full stop now hangs from the subject
    assert annotate.read_features(out)["n_dependents"].tolist()[-2:] == [1, 1]


def test_verify_catches_changed_and_missing_files(tmp_path, capsys):
    out = tmp_path / "annotation"
    annotate.run(hand_parser, SENTENCES, out, tmp_path / "review")
    assert annotate.main(["--verify", "--out", str(out)]) == 0
    assert "14 rows" in capsys.readouterr().out

    features = out / "features.tsv"
    original = features.read_text()
    features.write_text(original.replace("\t4\t", "\t5\t", 1))
    with pytest.raises(annotate.AnnotationError, match="does not match manifest.json"):
        annotate.read_features(out)
    assert annotate.main(["--verify", "--out", str(out)]) == 1
    assert "does not match" in capsys.readouterr().err
    features.write_text(original)

    manifest = json.loads((out / "manifest.json").read_text())
    manifest["counts"]["n_alignment_failures"] = 1
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(annotate.AnnotationError, match="alignment failures"):
        annotate.verify(out)
    (out / "upos_codes.tsv").unlink()
    with pytest.raises(annotate.AnnotationError, match="not found"):
        annotate.verify(out)
    with pytest.raises(annotate.AnnotationError, match="parse environment"):
        annotate.read_manifest(tmp_path / "nowhere")


def test_the_module_imports_without_the_parsing_libraries():
    code = ("import sys, n400parts.annotate; "
            "sys.exit(int(any(name in sys.modules for name in ('spacy', 'benepar', 'torch', 'transformers'))))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# --- the committed annotation ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def committed():
    """The committed features, their manifest and the code table; read_features verifies the hashes."""
    return annotate.read_features(), annotate.read_manifest(), annotate.read_upos_codes()


def test_committed_features_match_their_manifest(committed):
    table, manifest, codes = committed
    assert annotate.main(["--verify"]) == 0
    assert list(table.columns) == annotate.COLUMNS == manifest["files"]["features.tsv"]["columns"]
    assert manifest["files"]["features.tsv"]["rows"] == len(table) == 1_931
    assert codes == {code: tag for tag, code in annotate.UPOS_CODE.items()}
    counts = manifest["counts"]
    assert counts["n_alignment_failures"] == 0
    assert counts["n_sentences"] == table["sent_nr"].nunique() == 205 and counts["n_words"] == 1_931
    assert counts["n_spacy_tokens"] == table["n_tokens"].sum()
    assert counts["n_multi_token_words"] == (table["n_tokens"] > 1).sum()
    assert counts["n_words_without_vector"] == (table["has_vector"] == 0).sum()
    assert counts["n_words_without_semantic_distance"] == table["semantic_distance"].isna().sum()
    assert counts["n_sentences_parser_would_split"] == len(counts["sent_nrs_parser_would_split"])
    assert set(counts["sent_nrs_parser_would_split"]) <= set(table["sent_nr"])
    assert 0 < counts["n_distinct_vectors"] <= counts["n_distinct_main_token_forms"]
    # which libraries and models made it
    assert set(manifest["libraries"]) >= {"spacy", "benepar", "torch", "transformers"}
    assert int(manifest["libraries"]["transformers"].split(".")[0]) < 5
    assert manifest["spacy_model"]["name"] == annotate.SPACY_MODEL and manifest["spacy_model"]["version"]
    assert manifest["benepar_model"]["name"] == annotate.BENEPAR_MODEL
    for model in ("spacy_model", "benepar_model"):
        assert re.fullmatch(r"[0-9a-f]{64}", manifest[model]["sha256"])
    assert manifest["spacy_model"]["vectors"]["width"] == 300
    assert manifest["pipeline"].index("one_sentence") < manifest["pipeline"].index("parser")
    assert manifest["pipeline"][-1] == "benepar"
    source = load_sources()["af2019"]
    assert manifest["source"] == {"af2019_commit": source.commit,
                                  "data_EEG_sha256": source.files["analysis/data_EEG.csv"]}


def test_committed_files_hold_numbers_only(committed):
    folder = annotate.annotation_dir()
    header, body = (folder / "features.tsv").read_text().split("\n", 1)
    assert header.split("\t") == annotate.COLUMNS
    assert set(body) <= set("0123456789.\t\n")
    # no surface variable is stored here: they come from data_EEG.csv when the features are used
    assert not {"log_freq", "nr_char", "freq", "length"} & set(header.split("\t"))
    lines = (folder / "upos_codes.tsv").read_text().splitlines()
    assert lines == ["code\tupos", *(f"{code}\t{tag}" for code, tag in enumerate(annotate.UPOS_TAGS, start=1))]
    assert sorted(path.name for path in folder.iterdir()) == ["features.tsv", "manifest.json", "upos_codes.tsv"]


def test_committed_features_have_one_row_per_corpus_token(eeg, analysable, committed):
    table, manifest, _ = committed
    tokens = data.tokens(eeg)
    assert len(tokens) == 1_931
    assert table["item"].tolist() == tokens["item"].tolist()
    assert table["sent_nr"].tolist() == tokens["sent_nr"].tolist()
    assert table["word_pos"].tolist() == tokens["word_pos"].tolist()
    assert (table["item"] == 100 * table["sent_nr"] + table["word_pos"]).all()
    targets = set(analysable["item"])
    assert len(targets) == 1_487 and targets <= set(table["item"])
    is_target = table["item"].isin(targets)
    counts = manifest["counts"]
    assert counts["n_targets"] == 1_487
    assert counts["n_targets_multi_token"] == (is_target & (table["n_tokens"] > 1)).sum()
    assert counts["n_targets_without_vector"] == (is_target & (table["has_vector"] == 0)).sum()
    assert counts["n_targets_without_semantic_distance"] == (is_target & table["semantic_distance"].isna()).sum()
    # the sentences are the ones the annotation parses, and the sample is drawn from their numbers
    sentences = annotate.corpus_sentences(eeg)
    assert list(sentences) == sorted(set(tokens["sent_nr"])) and sum(map(len, sentences.values())) == 1_931
    assert {s: " ".join(words) for s, words in sentences.items()} == data.rebuild_sentences(eeg).to_dict()
    sample = manifest["check_sample"]
    assert sample["seed"] == annotate.CHECK_SEED and sample["n"] == annotate.N_CHECK == len(set(sample["sent_nrs"]))
    assert sample["sent_nrs"] == annotate.check_sample(sentences)


def test_committed_values_are_in_range(committed):
    table, _, codes = committed
    by_sentence = table.groupby("sent_nr")
    n_words = by_sentence["word_pos"].transform("size")
    assert (by_sentence["word_pos"].transform(lambda pos: (pos == np.arange(1, len(pos) + 1)).all())).all()
    assert (table["n_tokens"] >= 1).all()
    # every word but the one holding the root has a head in another word; a token is a dependent at most once
    dependents = by_sentence["n_dependents"].sum()
    assert (table["n_dependents"] >= 0).all()
    assert (dependents >= by_sentence.size() - 1).all() and (dependents <= by_sentence["n_tokens"].sum() - 1).all()
    assert ((table["head_distance"] >= 0) & (table["head_distance"] < n_words)).all()
    assert (by_sentence["head_distance"].agg(lambda d: (d == 0).sum()) == 1).all()  # one root per sentence
    assert (table["depth"] >= 1).all() and table["depth"].max() < 40
    assert (table["closure"] >= 0).all()
    assert (by_sentence["closure"].last() >= 1).all()                       # the top node closes on the last word
    assert (by_sentence["closure"].sum() >= by_sentence["depth"].max()).all()  # as many nodes as the deepest path
    assert set(table["has_vector"]) <= {0, 1}
    # a semantic distance is missing exactly where the word has no vector or no word with a vector precedes it
    distance = table["semantic_distance"]
    vectors_before = by_sentence["has_vector"].cumsum() - table["has_vector"]
    assert (distance.isna() == ((table["has_vector"] == 0) | (vectors_before == 0))).all()
    assert distance[table["word_pos"] == 1].isna().all()
    assert ((distance.dropna() >= 0) & (distance.dropna() <= 2)).all()
    assert set(table["upos_code"]) <= set(codes)
    assert not {codes[c] for c in set(table["upos_code"])} & {"PUNCT", "SPACE", "X"}  # a word is never punctuation


def test_the_numbers_quoted_in_the_documentation_are_those_of_the_manifest(committed):
    _, manifest, _ = committed
    counts, vectors, libraries = manifest["counts"], manifest["spacy_model"]["vectors"], manifest["libraries"]
    split = ", ".join(str(s) for s in counts["sent_nrs_parser_would_split"])
    quoted = [
        f"- words: {counts['n_words']:,} in {counts['n_sentences']} sentences, cut into "
        f"{counts['n_spacy_tokens']:,} tokens; words with more than one token: {counts['n_multi_token_words']}",
        f"- analysable targets: {counts['n_targets']:,}; with more than one token: {counts['n_targets_multi_token']}",
        f"- sentences the dependency parser would have split on its own: {counts['n_sentences_parser_would_split']} "
        f"(sentence numbers {split})",
        f"- alignment failures: {counts['n_alignment_failures']}",
        f"- words without a vector: {counts['n_words_without_vector']}; analysable targets without a vector: "
        f"{counts['n_targets_without_vector']}",
        f"- words without a semantic distance: {counts['n_words_without_semantic_distance']}; analysable targets "
        f"without one: {counts['n_targets_without_semantic_distance']}",
        f"- vector table of the model: {vectors['keys']:,} keys, {vectors['rows']:,} rows, "
        f"{vectors['distinct_rows']:,} distinct rows, {vectors['width']} dimensions",
        f"- distinct main-token forms and distinct vectors: {counts['n_distinct_main_token_forms']} and "
        f"{counts['n_distinct_vectors']} over all words, {counts['n_targets_distinct_main_token_forms']} and "
        f"{counts['n_targets_distinct_vectors']} over the analysable targets",
        f"- made with spaCy {libraries['spacy']} and {manifest['spacy_model']['name']} "
        f"{manifest['spacy_model']['version']}, Benepar {libraries['benepar']} and "
        f"{manifest['benepar_model']['name']}, torch {libraries['torch']}, transformers {libraries['transformers']}",
    ]
    docs = (repo_root() / "docs" / "parsing.md").read_text()
    for line in quoted:
        assert line in docs, line
    assert f"the seed {manifest['check_sample']['seed']}" in docs


def test_the_eye_check_notes_list_the_sample(committed):
    _, manifest, _ = committed
    notes = (repo_root() / "notes" / "parse_check.md").read_text()
    listed = re.search(r"^Sentence numbers of the sample: ([0-9, ]+)\.$", notes, flags=re.M)
    assert listed, "notes/parse_check.md must list the sample on one line"
    assert [int(n) for n in listed.group(1).split(",")] == manifest["check_sample"]["sent_nrs"]


# --- the real pipeline (parse environment only) ---------------------------------------------------------

@pytest.fixture(scope="module")
def nlp():
    try:
        return annotate.load_pipeline()
    except (ImportError, OSError, LookupError) as err:
        if os.environ.get("REQUIRE_PARSE") == "1":
            raise
        pytest.skip(f"spaCy, Benepar or one of their models is not installed (docs/parsing.md): {err}")


@pytest.fixture(scope="module")
def parser(nlp):
    return annotate.spacy_parser(nlp)


def token_records(parse):
    return [(t.index, t.start, t.end, t.text, t.upos, t.tag, t.dep, t.head) for t in parse.tokens]


@pytest.mark.parse
@pytest.mark.parametrize("hand", [MIA, KITE, ANNA], ids=["clitic-and-comma", "hand-drawn-bracketing", "two-words"])
def test_the_pipeline_returns_the_parses_written_out_by_hand(parser, hand):
    """Tokens, offsets, arcs and bracketing as drawn by hand, so the rule tests above describe real parses."""
    parse = parser(hand.words)
    assert token_records(parse) == token_records(hand)
    assert parse.tree == hand.tree and parse.n_parser_sentences == 1
    real, expected = pd.DataFrame(annotate.word_features(parse)), pd.DataFrame(annotate.word_features(hand))
    columns = ["word_pos", "n_tokens", "n_dependents", "head_distance", "depth", "closure", "upos_code", "main_token"]
    assert real[columns].values.tolist() == expected[columns].values.tolist()


@pytest.mark.parse
def test_alignment_with_clitics_hyphens_and_attached_punctuation(parser):
    parse = parser("She didn't know that the old gardener's dog, a small terrier, had run away.".split())
    rows = pd.DataFrame(annotate.word_features(parse))
    assert rows["n_tokens"].tolist() == [1, 2, 1, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 2]
    assert [parse.tokens[m].text for m in rows["main_token"]] == [
        "She", "n't", "know", "that", "the", "old", "gardener", "dog", "a", "small", "terrier", "had", "run", "away"]
    by_position = rows.set_index("word_pos")
    # the noun before the first comma governs its possessor, the apposition and the second comma, which is
    # displayed with another word; its own comma does not count
    assert by_position.loc[8, ["n_dependents", "head_distance"]].tolist() == [3, 5]
    # the apposition closes its own noun phrase, and the larger one ends in the comma attached to it
    assert by_position.loc[11, "closure"] == 2
    assert rows["closure"].sum() == len(annotate.phrasal_nodes(parse.tree)[0])
    assert (rows["head_distance"] == 0).sum() == 1 and by_position.loc[3, "head_distance"] == 0

    parse = parser("Her sister-in-law, a baker, waved.".split())
    rows = pd.DataFrame(annotate.word_features(parse))
    assert rows["n_tokens"].tolist() == [1, 6, 1, 2, 2]
    assert [parse.tokens[m].text for m in rows["main_token"]] == ["Her", "sister", "a", "baker", "waved"]
    assert rows["head_distance"].tolist() == [1, 3, 1, 2, 0]


@pytest.mark.parse
def test_missing_vectors_with_the_vectors_of_the_model(nlp, parser):
    def vector(word):
        return np.asarray(nlp.vocab[word].vector, dtype=float)

    def distance(word, previous):
        mean = np.mean([vector(w) for w in previous], axis=0)
        return 1 - vector(word) @ mean / (np.linalg.norm(vector(word)) * np.linalg.norm(mean))

    assert not nlp.vocab["Xqzvk"].has_vector and not nlp.vocab["xqzvk"].has_vector
    rows = pd.DataFrame(annotate.word_features(parser("Xqzvk painted the old fence.".split())))
    found = rows["semantic_distance"]
    assert rows["has_vector"].tolist() == [0, 1, 1, 1, 1]
    assert np.isnan(found[0]) and np.isnan(found[1])  # no vector; a vector, but none before it
    assert found[2] == pytest.approx(distance("the", ["painted"]), abs=1e-6)
    assert found[4] == pytest.approx(distance("fence", ["painted", "the", "old"]), abs=1e-6)

    rows = pd.DataFrame(annotate.word_features(parser("The painter xqzvk the old fence.".split())))
    found = rows["semantic_distance"]
    assert rows["has_vector"].tolist() == [1, 1, 0, 1, 1, 1]
    assert np.isnan(found[0]) and np.isnan(found[2])
    assert found[1] == pytest.approx(distance("painter", ["The"]), abs=1e-6)
    assert found[3] == pytest.approx(distance("the", ["The", "painter"]), abs=1e-6)  # the gap is left out of the mean
    assert ((found.dropna() >= 0) & (found.dropna() <= 2)).all()


@pytest.mark.parse
def test_a_document_is_parsed_as_one_sentence(nlp, parser):
    parse = parser("He stopped. Then he turned around and left.".split())
    assert parse.n_parser_sentences == 2
    rows = pd.DataFrame(annotate.word_features(parse))
    assert len(rows) == 8 and (rows["head_distance"] == 0).sum() == 1
    assert annotate.phrasal_nodes(parse.tree)[0][0] == Node("S", 0, len(parse.tokens) - 1)
    _, _, counts = annotate.annotate_sentences(parser, {5: parse.words, 6: KITE.words})
    assert counts["n_sentences_parser_would_split"] == 1 and counts["sent_nrs_parser_would_split"] == [5]
    # where the parser does not split anyway, the component changes nothing
    for hand in (MIA, KITE):
        with nlp.select_pipes(disable=["one_sentence", "benepar"]):
            free = [(t.head.i, t.dep_, t.pos_) for t in nlp(hand.sentence)]
        assert free == [(t.head, t.dep, t.upos) for t in hand.tokens]


@pytest.mark.parse
def test_token_tags_are_those_of_spacy_and_tree_tags_those_of_benepar(nlp, parser):
    """Benepar writes its own tags over spaCy's; the token records keep spaCy's, which the UPOS codes go with."""
    words = "They went out and sat down.".split()
    parse = parser(words)
    with nlp.select_pipes(disable=["one_sentence", "benepar"]):
        plain = [(t.tag_, t.pos_) for t in nlp(" ".join(words))]
    assert [(t.tag, t.upos) for t in parse.tokens] == plain
    in_tree = annotate.leaf_tags(parse.tree)
    assert [(a, b) for (a, _), b in zip(plain, in_tree, strict=True) if a != b] == [("RP", "RB")]  # the third token
    text = annotate.describe(1, parse, annotate.word_features(parse))
    assert "note: token 3 has another tag in the tree than in the table" in text


@pytest.mark.parse
def test_two_runs_give_identical_rows_and_files(nlp, parser, tmp_path):
    sentences = {3: "She didn't know that the old gardener's dog, a small terrier, had run away.".split(),
                 4: "Xqzvk painted the old fence.".split(), 5: "He stopped. Then he turned around and left.".split(),
                 **SENTENCES}
    first = annotate.annotate_sentences(parser, sentences, targets=TARGETS)
    second = annotate.annotate_sentences(parser, sentences, targets=TARGETS)
    pd.testing.assert_frame_equal(first[0], second[0], check_exact=True)
    assert annotate.features_text(first[0]) == annotate.features_text(second[0])
    assert first[1] == second[1] and first[2] == second[2]

    out, review = tmp_path / "annotation", tmp_path / "review"
    status, manifest = annotate.run(parser, sentences, out, review, targets=TARGETS, extra=annotate.environment(nlp))
    assert status == "written" and annotate.run(parser, sentences, out, review)[0] == "reproduced"
    assert annotate.features_text(annotate.read_features(out)) == annotate.features_text(first[0])
    assert set((out / "features.tsv").read_text().split("\n", 1)[1]) <= set("0123456789.\t\n")
    assert manifest["spacy_model"]["name"] == annotate.SPACY_MODEL
    assert manifest["benepar_model"]["name"] == annotate.BENEPAR_MODEL
    assert manifest["spacy_model"]["vectors"]["width"] == 300
    assert manifest["pipeline"][-1] == "benepar" and "one_sentence" in manifest["pipeline"]
    assert manifest["counts"]["n_words_without_vector"] == 1 and manifest["counts"]["n_alignment_failures"] == 0


@pytest.mark.parse
def test_the_example_of_the_documentation(nlp, monkeypatch, capsys):
    """docs/parsing.md shows this output; the numbers quoted there are checked here."""
    monkeypatch.setattr(annotate, "load_pipeline", lambda: nlp)
    assert annotate.main(["--sentence", MIA.sentence]) == 0
    shown = capsys.readouterr().out
    assert shown == annotate.show_sentence(MIA.sentence, annotate.spacy_parser(nlp))
    assert MIA.tree in shown and "=== sentence 1: 4 words, 7 tokens ===" in shown
    rows = [line.split() for line in shown.split("features of the words\n")[1].splitlines()[1:]]
    assert rows == [["1", "Mia", "1", "Mia", "PROPN", "0", "2", "2", "1", "missing"],
                    ["2", "didn't", "2", "n't", "PART", "0", "1", "2", "0", "1.004"],
                    ["3", "stop,", "2", "stop", "VERB", "5", "0", "3", "0", "0.415"],
                    ["4", "sadly.", "2", "sadly", "ADV", "0", "1", "4", "4", "0.532"]]
    docs = (Path(repo_root()) / "docs" / "parsing.md").read_text()
    assert all(line in docs for line in shown.splitlines())
