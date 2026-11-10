"""Linguistic annotation of the displayed sentences with spaCy and Benepar (parse environment only).

    python -m n400parts.annotate                   # parse the corpus; write or check derived/annotation/
    python -m n400parts.annotate --verify          # check the committed files against their manifest (no spaCy)
    python -m n400parts.annotate --sentence "..."  # show the parse and the features of one sentence

This module runs in its own virtual environment (docs/parsing.md): Benepar
needs transformers below version 5, and the scoring environment pins
version 5. Everything it commits is numeric and lives under
derived/annotation/, keyed by the integer item id (100 * sent_nr + word_pos).
The parses themselves contain the words of the corpus and go to data/review/,
which git ignores.

What is parsed
    Each displayed sentence (the words as shown, punctuation attached, joined
    with single spaces) is one spaCy document, processed by en_core_web_md
    with the Benepar constituency parser (benepar_en3) added at the end of the
    pipeline. A component in front of the dependency parser marks the whole
    document as one sentence, so no sentence of the corpus is cut into several
    parses; the manifest counts the sentences the parser would have split on
    its own, and a run stops if the component changes the parse of any other
    sentence. Benepar writes its own part-of-speech tags over spaCy's
    fine-grained tags; no rule uses either, and upos_code is spaCy's universal
    tag. Parses are never corrected by hand.

Words and tokens
    A word is a whitespace-delimited token of the displayed sentence. spaCy
    may cut it into several tokens: attached punctuation, clitics such as n't
    or 's, the parts of a hyphenated word. Tokens are assigned to words by
    their character offsets. A token that does not lie inside exactly one
    word, or a word without a token, is an alignment failure and stops the
    run, so the manifest's count of alignment failures is always 0.

Per-word rules
    main token      The token that stands for the word wherever a rule needs
                    one token. Punctuation tokens (no letter and no digit) are
                    set aside; of the others, the one nearest to the root of
                    the dependency tree, and the last of them when several
                    are equally near (n't after an auxiliary: both tokens
                    depend on the verb).
    n_dependents    Direct dependents of any token of the word that are tokens
                    of other words. Punctuation marks are tokens like any
                    other here: a comma or full stop is a dependent of the
                    word its arc points to.
    head_distance   |position of the word that holds the head of the main
                    token - position of the word|, in words; 0 for the word
                    that holds the root of the sentence.
    depth           Phrasal nodes above the main token's leaf in the Benepar
                    tree, the top node included. A unary chain counts once
                    per node; the preterminal (part-of-speech) node is not
                    counted.
    closure         Phrasal nodes whose last leaf is a token of the word.
                    Attached punctuation is a token of its word, so a
                    constituent that ends in a comma or a full stop closes on
                    the word that is displayed with that mark.
    semantic_distance
                    1 - cosine between the static vector of the main token and
                    the mean static vector of the main tokens of the preceding
                    words of the sentence that have a vector (the
                    300-dimensional vectors of the spaCy model). Missing, an
                    empty field, when the main token has no vector or no
                    preceding word has one, so always for the first word.
    has_vector      1 when the main token has a vector, else 0 (a vector of
                    zeros counts as none).
    upos_code       The universal part-of-speech tag of the main token as an
                    integer code; upos_codes.tsv gives the tag name of every
                    code.

    Depth and closure are read off the bracketed parse string with plain
    functions (phrasal_nodes, leaf_depths, leaf_closures) that need no spaCy.
    The surface variables of the analysis (log frequency, word length, word
    position) are not written here: they are taken from data_EEG.csv when the
    features are used.

Outputs
    derived/annotation/features.tsv     one row per word token of the corpus:
                                        sent_nr, word_pos, item, n_tokens,
                                        n_dependents, head_distance, depth,
                                        closure, semantic_distance, has_vector,
                                        upos_code; numbers only
    derived/annotation/upos_codes.tsv   code, upos (tag names, no words)
    derived/annotation/manifest.json    library and model versions and hashes,
                                        the SHA-256 and row count of both
                                        files, counts (multi-token words,
                                        words without a vector, sentences the
                                        parser would have split, alignment
                                        failures), the seed and the sentence
                                        numbers of the eye-check sample
    data/review/parses.txt              every sentence with its words, its
                                        dependency arcs, its bracketed
                                        constituency parse and the per-word
                                        features (never committed)
    data/review/parse_check_sample.txt  the same for twenty sentences drawn
                                        with a fixed seed, for the eye check
                                        of the analysis plan (never committed)

Running it again
    The committed files are the ones every analysis reads, and nothing
    regenerates them implicitly: read_features and --verify only compare them
    with the manifest. When the features already exist, a new run parses the
    corpus and compares its features with the committed ones. If they are
    identical, it writes the review files and leaves the committed files
    untouched. If they differ, it stops with an error and writes nothing,
    unless --force is given, which replaces the committed files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import __version__, data
from .fetch import load_sources, repo_root, sha256_file

SPACY_MODEL = "en_core_web_md"
BENEPAR_MODEL = "benepar_en3"
FEATURES_FILE = "features.tsv"
UPOS_FILE = "upos_codes.tsv"
MANIFEST_FILE = "manifest.json"
PARSES_FILE = "parses.txt"
SAMPLE_FILE = "parse_check_sample.txt"
CHECK_SEED = 20261109
N_CHECK = 20
# The universal part-of-speech tags that spaCy's English pipelines assign, in a fixed order; code = position + 1.
UPOS_TAGS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN",
             "PUNCT", "SCONJ", "SYM", "VERB", "X", "SPACE")
UPOS_CODE = {tag: code for code, tag in enumerate(UPOS_TAGS, start=1)}
COLUMNS = ["sent_nr", "word_pos", "item", "n_tokens", "n_dependents", "head_distance", "depth", "closure",
           "semantic_distance", "has_vector", "upos_code"]
MODEL_HASH_RULE = ("SHA-256 over one line per file of the model folder, sorted by path: "
                   "the relative path, a tab, the SHA-256 of the file, a newline")


class AnnotationError(RuntimeError):
    """The annotation cannot be computed, or the files on disk do not fit their manifest."""


class AlignmentError(AnnotationError):
    """A token does not lie inside exactly one word, or a word has no token."""


def annotation_dir() -> Path:
    return repo_root() / "derived" / "annotation"


def review_dir() -> Path:
    return repo_root() / "data" / "review"


# ---------------------------------------------------------------------------
# Bracketed constituency trees (plain functions, no spaCy)
# ---------------------------------------------------------------------------

class Node(NamedTuple):
    """A phrasal node of a constituency tree: its label and its first and last leaf (0-based, inclusive)."""

    label: str
    first: int
    last: int


_BRACKET_PIECE = re.compile(r"\(|\)|[^\s()]+")


def read_tree(bracketed: str) -> list:
    """Read a bracketed tree such as "(S (NP (DT The) (NN owl)) (VP (VBD slept)) (. .))" into nested lists.

    A leaf is a preterminal, [tag, text]; a phrasal node is [label, child,
    child, ...] with nodes as children. Brackets inside a text must be escaped
    as in the Penn Treebank (-LRB-, -RRB-), which is how Benepar writes them.
    """
    pieces = _BRACKET_PIECE.findall(bracketed)
    top: list = []
    stack = [top]
    position = 0
    while position < len(pieces):
        piece = pieces[position]
        if piece == "(":
            if position + 1 == len(pieces) or pieces[position + 1] in "()":
                raise ValueError("an opening bracket is not followed by a label")
            node = [pieces[position + 1]]
            stack[-1].append(node)
            stack.append(node)
            position += 2
            continue
        if len(stack) == 1:
            raise ValueError("text or a closing bracket outside any node")
        if piece == ")":
            node = stack.pop()
            texts = sum(isinstance(child, str) for child in node[1:])
            if len(node) == 1 or (texts and len(node) != 2):
                raise ValueError(f"the node {node[0]!r} must hold either one text or one or more nodes")
        else:
            stack[-1].append(piece)
        position += 1
    if len(stack) != 1:
        raise ValueError("a bracket is never closed")
    if len(top) != 1:
        raise ValueError(f"expected one tree, found {len(top)}")
    return top[0]


def is_leaf(node: list) -> bool:
    return isinstance(node[1], str)


def phrasal_nodes(bracketed: str) -> tuple[list[Node], int]:
    """The phrasal nodes of a bracketed tree, in the order in which they open, and the number of leaves.

    Every node that is not a preterminal is phrasal, also when it has a single
    child, so a unary chain gives one node per label.
    """
    nodes: list[Node] = []
    n_leaves = 0

    def walk(node: list) -> None:
        nonlocal n_leaves
        if is_leaf(node):
            n_leaves += 1
            return
        slot, first = len(nodes), n_leaves
        nodes.append(Node(node[0], first, first))
        for child in node[1:]:
            walk(child)
        nodes[slot] = Node(node[0], first, n_leaves - 1)

    walk(read_tree(bracketed))
    return nodes, n_leaves


def leaf_tags(bracketed: str) -> list[str]:
    """The tag of every leaf of a bracketed tree, in order."""
    tags: list[str] = []

    def walk(node: list) -> None:
        if is_leaf(node):
            tags.append(node[0])
        else:
            for child in node[1:]:
                walk(child)

    walk(read_tree(bracketed))
    return tags


def leaf_depths(nodes: Sequence[Node], n_leaves: int) -> list[int]:
    """For every leaf, the number of phrasal nodes above it."""
    out = [0] * n_leaves
    for node in nodes:
        for leaf in range(node.first, node.last + 1):
            out[leaf] += 1
    return out


def leaf_closures(nodes: Sequence[Node], n_leaves: int) -> list[int]:
    """For every leaf, the number of phrasal nodes whose last leaf it is."""
    out = [0] * n_leaves
    for node in nodes:
        out[node.last] += 1
    return out


def indent_tree(bracketed: str, step: int = 2) -> str:
    """The same tree over several lines for reading by eye: a node that holds only leaves stays on one line."""

    def flat(node: list) -> str:
        return f"({node[0]} {node[1] if is_leaf(node) else ' '.join(flat(child) for child in node[1:])})"

    def lines(node: list, level: int) -> list[str]:
        pad = " " * (level * step)
        if is_leaf(node) or all(is_leaf(child) for child in node[1:]):
            return [pad + flat(node)]
        out = [f"{pad}({node[0]}"]
        for child in node[1:]:
            out += lines(child, level + 1)
        out[-1] += ")"
        return out

    return "\n".join(lines(read_tree(bracketed), 0))


# ---------------------------------------------------------------------------
# Plain records of a parsed sentence and the per-word rules (no spaCy)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Token:
    """One token of the parser: character span in the sentence, tags, head (itself for the root) and vector."""

    index: int
    start: int
    end: int
    text: str
    upos: str
    tag: str
    dep: str
    head: int
    vector: np.ndarray | None = None  # None when the model has no vector for the token


@dataclass(frozen=True)
class Parse:
    """One parsed sentence: its words, the parser's tokens and the bracketed constituency tree over the tokens."""

    words: tuple[str, ...]
    tokens: tuple[Token, ...]
    tree: str
    n_parser_sentences: int = 1  # sentences the dependency parser finds when it is free to split

    @property
    def sentence(self) -> str:
        return " ".join(self.words)


def word_offsets(words: Sequence[str]) -> list[tuple[int, int]]:
    """Character span of every word in the sentence made by joining the words with single spaces."""
    out, start = [], 0
    for position, word in enumerate(words, start=1):
        if not word or word.split() != [word]:
            raise AnnotationError(f"the word at position {position} is empty or contains white space")
        out.append((start, start + len(word)))
        start += len(word) + 1
    return out


def align_tokens(offsets: Sequence[tuple[int, int]], tokens: Sequence[Token]) -> list[list[int]]:
    """The token indices of every word, by character offsets; every token must lie inside exactly one word."""
    spans: list[list[int]] = [[] for _ in offsets]
    for token in tokens:
        inside = [w for w, (start, end) in enumerate(offsets) if start <= token.start < token.end <= end]
        if len(inside) != 1:
            raise AlignmentError(f"token {token.index} (characters {token.start} to {token.end}) lies inside "
                                 f"{len(inside)} words")
        spans[inside[0]].append(token.index)
    empty = [w + 1 for w, span in enumerate(spans) if not span]
    if empty:
        raise AlignmentError(f"the words at positions {empty} have no token")
    return spans


def arcs_to_root(index: int, tokens: Sequence[Token]) -> int:
    """The number of dependency arcs between a token and the root of its sentence."""
    count, current = 0, index
    while tokens[current].head != current:
        current = tokens[current].head
        count += 1
        if count > len(tokens):
            raise AnnotationError("the dependency arcs form a cycle")
    return count


def main_token(span: Sequence[int], tokens: Sequence[Token]) -> int:
    """The token that stands for a word: nearest to the root, punctuation set aside, the last one on a tie."""
    candidates = [i for i in span if any(c.isalnum() for c in tokens[i].text)] or list(span)
    distances = [arcs_to_root(i, tokens) for i in candidates]
    return [i for i, d in zip(candidates, distances, strict=True) if d == min(distances)][-1]


def n_dependents(span: Sequence[int], tokens: Sequence[Token]) -> int:
    """Direct dependents of the word's tokens among the tokens of other words."""
    members = set(span)
    return sum(1 for token in tokens if token.index not in members and token.head in members)


def head_word(main: int, tokens: Sequence[Token], word_of_token: Sequence[int]) -> int | None:
    """The index of the word that holds the head of a word's main token; None for the root.

    The head of a main token lies in another word in practice. Should it be a
    token of the same word, the arcs are followed further up until they leave
    the word.
    """
    current = main
    for _ in tokens:
        if tokens[current].head == current:
            return None
        current = tokens[current].head
        if word_of_token[current] != word_of_token[main]:
            return word_of_token[current]
    raise AnnotationError("the dependency arcs form a cycle")


def cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    """1 - cosine, between 0 and 2; nan when either vector has no length."""
    norm = float(np.linalg.norm(u)) * float(np.linalg.norm(v))
    if norm == 0.0:
        return float("nan")
    return min(2.0, max(0.0, 1.0 - float(np.dot(u, v)) / norm)) + 0.0


def semantic_distances(vectors: Sequence[np.ndarray | None]) -> list[float]:
    """For every word, 1 - cosine(its vector, the mean vector of the preceding words that have one).

    vectors holds one entry per word, None where the word has no vector. The
    result is nan for a word without a vector and for a word that no vector
    precedes.
    """
    out = []
    previous: list[np.ndarray] = []
    for vector in vectors:
        own = None if vector is None else np.asarray(vector, dtype=float)
        if own is None or not previous:
            out.append(float("nan"))
        else:
            out.append(cosine_distance(own, np.mean(previous, axis=0)))
        if own is not None:
            previous.append(own)
    return out


def word_features(parse: Parse) -> list[dict]:
    """The features of every word of one sentence, in order; main_token is the index of the token used."""
    tokens = parse.tokens
    if any(token.index != i or not 0 <= token.head < len(tokens) for i, token in enumerate(tokens)):
        raise AnnotationError("the tokens are not numbered in order, or a head lies outside the sentence")
    spans = align_tokens(word_offsets(parse.words), tokens)
    word_of_token = [0] * len(tokens)
    for w, span in enumerate(spans):
        for t in span:
            word_of_token[t] = w
    nodes, n_leaves = phrasal_nodes(parse.tree)
    if n_leaves != len(tokens):
        raise AnnotationError(f"the constituency tree has {n_leaves} leaves for {len(tokens)} tokens")
    depths, closures = leaf_depths(nodes, n_leaves), leaf_closures(nodes, n_leaves)
    mains = [main_token(span, tokens) for span in spans]
    distances = semantic_distances([tokens[m].vector for m in mains])
    rows = []
    for w, (span, main) in enumerate(zip(spans, mains, strict=True)):
        if tokens[main].upos not in UPOS_CODE:
            raise AnnotationError(f"the part-of-speech tag {tokens[main].upos!r} is not in the code table")
        head = head_word(main, tokens, word_of_token)
        rows.append({
            "word_pos": w + 1,
            "n_tokens": len(span),
            "n_dependents": n_dependents(span, tokens),
            "head_distance": 0 if head is None else abs(head - w),
            "depth": depths[main],
            "closure": sum(closures[t] for t in span),
            "semantic_distance": distances[w],
            "has_vector": int(tokens[main].vector is not None),
            "upos_code": UPOS_CODE[tokens[main].upos],
            "main_token": main,
        })
    return rows


def _columns(rows: Sequence[Sequence]) -> list[str]:
    """Left-aligned text columns, the first row being the header."""
    widths = [max(len(str(row[c])) for row in rows) for c in range(len(rows[0]))]
    return ["  " + "  ".join(str(cell).ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in rows]


def describe(sent_nr: int, parse: Parse, rows: Sequence[Mapping]) -> str:
    """A readable account of one parse for the review files: words, dependency arcs, tree and features."""
    tokens = parse.tokens
    spans = align_tokens(word_offsets(parse.words), tokens)
    word_of_token = {t: w + 1 for w, span in enumerate(spans) for t in span}
    arcs = [("token", "word", "text", "upos", "tag", "relation", "head")]
    for token in tokens:
        head = "root" if token.head == token.index else f"{token.head + 1} {tokens[token.head].text}"
        arcs.append((token.index + 1, word_of_token[token.index], token.text, token.upos, token.tag, token.dep, head))
    features = [("word", "text", "n_tokens", "main_token", "upos", "n_dependents", "head_distance", "depth",
                 "closure", "semantic_distance")]
    for word, row in zip(parse.words, rows, strict=True):
        main = tokens[row["main_token"]]
        distance = "missing" if np.isnan(row["semantic_distance"]) else f"{row['semantic_distance']:.3f}"
        features.append((row["word_pos"], word, row["n_tokens"], main.text, main.upos, row["n_dependents"],
                         row["head_distance"], row["depth"], row["closure"],
                         distance + ("" if row["has_vector"] else " (no vector)")))
    lines = [f"=== sentence {sent_nr}: {len(parse.words)} words, {len(tokens)} tokens ===", parse.sentence, "",
             "dependency arcs (tokens are numbered from 1; word is the position of the word a token belongs to)",
             *_columns(arcs), "",
             "constituency parse", f"  {parse.tree}", "",
             *(f"  {line}" for line in indent_tree(parse.tree).splitlines()), "",
             "features of the words", *_columns(features)]
    other_tag = [str(t.index + 1) for t, tag in zip(tokens, leaf_tags(parse.tree), strict=True) if t.tag != tag]
    if other_tag:
        lines += ["", f"note: token {', '.join(other_tag)} has another tag in the tree than in the table (the table "
                      "shows spaCy's tags, the tree Benepar's)"]
    if parse.n_parser_sentences != 1:
        lines += ["", f"note: left to itself, the dependency parser splits this sentence into "
                      f"{parse.n_parser_sentences}; it was parsed as one"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# spaCy and Benepar
# ---------------------------------------------------------------------------

def _one_sentence(doc):
    """Pipeline component: mark the document as a single sentence before the dependency parser sees it."""
    for i, token in enumerate(doc):
        token.is_sent_start = i == 0
    return doc


def load_pipeline():
    """en_core_web_md with the one-sentence component in front of the parser and Benepar at the end."""
    import benepar  # noqa: F401  (importing it registers the "benepar" component)
    import spacy
    from spacy.language import Language

    if not Language.has_factory("one_sentence"):
        Language.component("one_sentence", func=_one_sentence)
    nlp = spacy.load(SPACY_MODEL)
    nlp.add_pipe("one_sentence", before="parser")
    nlp.add_pipe("benepar", config={"model": BENEPAR_MODEL})
    return nlp


def parse_words(nlp, words: Sequence[str]) -> Parse:
    """Run the pipeline on one sentence, given as its words, and keep plain records of the result.

    The sentence is also run through en_core_web_md alone, without the two
    additions. That pass tells whether the dependency parser would split the
    sentence, and it supplies spaCy's own fine-grained tags: Benepar writes
    its predicted tags over them, so the tags of the tokens returned here are
    spaCy's and the tags inside the tree are Benepar's. No rule uses either.
    """
    sentence = " ".join(words)
    word_offsets(words)  # refuses empty words and words with white space
    doc = nlp(sentence)
    with nlp.select_pipes(disable=["one_sentence", "benepar"]):
        plain = nlp(sentence)
    sents = list(doc.sents)
    if len(sents) != 1:
        raise AnnotationError(f"the document was parsed as {len(sents)} sentences instead of one")
    if [t.text for t in plain] != [t.text for t in doc]:
        raise AnnotationError("the two passes cut the sentence into different tokens")
    tokens = tuple(
        Token(index=t.i, start=t.idx, end=t.idx + len(t.text), text=t.text, upos=t.pos_, tag=plain[t.i].tag_,
              dep=t.dep_, head=t.head.i,
              vector=np.array(t.vector, dtype=np.float32) if t.has_vector and t.vector_norm > 0 else None)
        for t in doc)
    tree = sents[0]._.parse_string
    # The bracketed string is what the rules read; it has to describe the same tree as Benepar's own spans.
    from_spans = sorted((c.start, c.end - 1, label) for c in sents[0]._.constituents for label in c._.labels)
    nodes, n_leaves = phrasal_nodes(tree)
    if n_leaves != len(tokens) or sorted((n.first, n.last, n.label) for n in nodes) != from_spans:
        raise AnnotationError("the bracketed parse string and the constituent spans of Benepar disagree")
    # Marking the document as one sentence must not change a parse that the parser would not have split.
    n_parser_sentences = len(list(plain.sents))
    forced = [(t.head, t.dep, t.upos) for t in tokens]
    if n_parser_sentences == 1 and [(t.head.i, t.dep_, t.pos_) for t in plain] != forced:
        raise AnnotationError("marking the document as one sentence changed a parse that the parser does not split")
    return Parse(words=tuple(words), tokens=tokens, tree=tree, n_parser_sentences=n_parser_sentences)


def sha256_tree(folder: Path) -> str:
    """One SHA-256 for a folder of model files (see MODEL_HASH_RULE)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(f"{path.relative_to(folder).as_posix()}\t{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def environment(nlp) -> dict:
    """Versions, names and hashes of the libraries and models behind an annotation."""
    from benepar.integrations.downloader import locate_model

    vectors = nlp.meta["vectors"]
    table = np.asarray(nlp.vocab.vectors.data)
    libraries = ("spacy", "benepar", "torch", "transformers", "numpy", "pandas")
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "libraries": {name: importlib.metadata.version(name) for name in libraries},
        "spacy_model": {
            "name": f"{nlp.meta['lang']}_{nlp.meta['name']}",
            "version": nlp.meta["version"],
            "sha256": sha256_tree(Path(nlp.path)),
            "vectors": {"name": vectors["name"], "width": int(table.shape[1]), "keys": int(vectors["keys"]),
                        "rows": int(table.shape[0]), "distinct_rows": int(len(np.unique(table, axis=0)))},
        },
        "benepar_model": {"name": BENEPAR_MODEL, "sha256": sha256_tree(Path(locate_model(BENEPAR_MODEL)))},
        "model_hash_rule": MODEL_HASH_RULE,
        "pipeline": list(nlp.pipe_names),
    }


# ---------------------------------------------------------------------------
# A set of sentences
# ---------------------------------------------------------------------------

def corpus_sentences(eeg: pd.DataFrame) -> dict[int, list[str]]:
    """The words of every displayed sentence of the corpus, by sentence number."""
    texts = data.rebuild_sentences(eeg)  # also checks that every participant saw the same words
    out = {}
    for sent_nr, rows in data.tokens(eeg).groupby("sent_nr", sort=True):
        rows = rows.sort_values("word_pos")
        words = rows["word"].tolist()
        if rows["word_pos"].tolist() != list(range(1, len(words) + 1)) or " ".join(words) != texts[sent_nr]:
            raise AnnotationError(f"sentence {sent_nr}: the token table does not give the displayed sentence")
        out[int(sent_nr)] = words
    return out


def check_sample(sent_nrs: Collection[int], n: int = N_CHECK, seed: int = CHECK_SEED) -> list[int]:
    """The sentence numbers of the eye-check sample: n of them, drawn without replacement with a fixed seed."""
    pool = np.asarray(sorted(int(s) for s in sent_nrs))
    rng = np.random.default_rng(seed)
    return sorted(int(s) for s in rng.choice(pool, size=min(n, len(pool)), replace=False))


def annotate_sentences(parser: Callable[[Sequence[str]], Parse], sentences: Mapping[int, Sequence[str]],
                       targets: Collection[int] = (),
                       log: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, dict[int, str], dict]:
    """Parse every sentence; return the features table, the review text of every sentence and the counts.

    parser turns the words of a sentence into a Parse (spacy_parser gives the
    real one); sentences maps a sentence number to its words; targets holds
    the item ids of the analysable targets, which only enter the counts.
    """
    frames, descriptions, vector_keys, main_forms, split = [], {}, [], [], []
    n_tokens = 0
    for done, sent_nr in enumerate(sorted(sentences), start=1):
        words = list(sentences[sent_nr])
        if len(words) > 99:
            raise AnnotationError(f"sentence {sent_nr} has {len(words)} words; item ids allow 99")
        try:
            parse = parser(words)
            rows = word_features(parse)
        except AlignmentError as err:
            raise AlignmentError(f"sentence {sent_nr}: {err}") from err
        except (AnnotationError, ValueError) as err:
            raise AnnotationError(f"sentence {sent_nr}: {err}") from err
        descriptions[int(sent_nr)] = describe(int(sent_nr), parse, rows)
        n_tokens += len(parse.tokens)
        if parse.n_parser_sentences != 1:
            split.append(int(sent_nr))
        for row in rows:
            main = parse.tokens[row.pop("main_token")]
            vector_keys.append(None if main.vector is None else main.vector.tobytes())
            main_forms.append(main.text.casefold())
        frame = pd.DataFrame(rows)
        frame.insert(0, "sent_nr", int(sent_nr))
        frames.append(frame)
        if log is not None and (done % 50 == 0 or done == len(sentences)):
            log(f"parsed {done} of {len(sentences)} sentences")
    table = pd.concat(frames, ignore_index=True)
    table["item"] = 100 * table["sent_nr"] + table["word_pos"]
    table = table[COLUMNS]
    is_target = table["item"].isin(set(int(i) for i in targets)).to_numpy()
    with_vector = table["has_vector"].to_numpy() == 1
    no_distance = table["semantic_distance"].isna().to_numpy()
    keys, forms = np.array(vector_keys, dtype=object), np.array(main_forms, dtype=object)
    counts = {
        "n_sentences": len(sentences),
        "n_words": int(len(table)),
        "n_spacy_tokens": int(n_tokens),
        "n_multi_token_words": int((table["n_tokens"] > 1).sum()),
        "n_words_without_vector": int((~with_vector).sum()),
        "n_words_without_semantic_distance": int(no_distance.sum()),
        "n_distinct_main_token_forms": len(set(forms[with_vector])),
        "n_distinct_vectors": len(set(keys[with_vector])),
        "n_sentences_parser_would_split": len(split),
        "sent_nrs_parser_would_split": split,
        "n_alignment_failures": 0,
        "n_targets": int(is_target.sum()),
        "n_targets_multi_token": int((is_target & (table["n_tokens"].to_numpy() > 1)).sum()),
        "n_targets_without_vector": int((is_target & ~with_vector).sum()),
        "n_targets_without_semantic_distance": int((is_target & no_distance).sum()),
        "n_targets_distinct_main_token_forms": len(set(forms[is_target & with_vector])),
        "n_targets_distinct_vectors": len(set(keys[is_target & with_vector])),
    }
    return table.sort_values("item").reset_index(drop=True), descriptions, counts


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def features_text(table: pd.DataFrame) -> str:
    """The features table as it is written: tab-separated, six decimals, an empty field for a missing value."""
    if list(table.columns) != COLUMNS:
        raise AnnotationError(f"the features table must have the columns {COLUMNS}")
    integers = [c for c in COLUMNS if c != "semantic_distance"]
    return table.astype({c: int for c in integers}).to_csv(sep="\t", index=False, float_format="%.6f",
                                                            lineterminator="\n")


def upos_codes_text() -> str:
    return "code\tupos\n" + "".join(f"{code}\t{tag}\n" for tag, code in UPOS_CODE.items())


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def write_review(descriptions: Mapping[int, str], sample: Sequence[int], folder: Path) -> None:
    """The local review files: every parse, and the eye-check sample with its instructions."""
    everything = ("Parses of the displayed sentences. Local review file: it holds the sentences of the corpus and is "
                  "never committed.\nWritten by python -m n400parts.annotate; the parses are not corrected by "
                  "hand.\n\n")
    check = ("Eye check of the parses: the sentences below were drawn with a fixed seed. Local review file, never "
             "committed.\nRead each sentence against its dependency arcs and its constituency parse. Record every "
             "disagreement with the\nparser in notes/parse_check.md by sentence number and type of disagreement "
             "only (for example attachment,\nhead choice, label, tokenisation), without quoting the sentence. The "
             "parses are not corrected.\n\n"
             f"sentences: {', '.join(str(s) for s in sample)}\n\n")
    write_text(folder / PARSES_FILE, everything + "\n".join(descriptions[s] for s in sorted(descriptions)))
    write_text(folder / SAMPLE_FILE, check + "\n".join(descriptions[s] for s in sample))


def source_summary() -> dict[str, str]:
    """The pinned commit and hash of the EEG file that holds the sentences (from data/sources.toml)."""
    source = load_sources()["af2019"]
    return {"af2019_commit": source.commit, "data_EEG_sha256": source.files["analysis/data_EEG.csv"]}


def write_annotation(out: Path, table: pd.DataFrame, counts: Mapping, sample: Sequence[int],
                     extra: Mapping | None = None) -> dict:
    """Write features.tsv, upos_codes.tsv and the manifest that records their hashes; return the manifest."""
    features, codes = features_text(table), upos_codes_text()
    write_text(out / FEATURES_FILE, features)
    write_text(out / UPOS_FILE, codes)
    manifest = {
        "n400parts": __version__,
        "written": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
        **(extra or {}),
        "files": {
            FEATURES_FILE: {"sha256": sha256_file(out / FEATURES_FILE), "rows": int(len(table)), "columns": COLUMNS},
            UPOS_FILE: {"sha256": sha256_file(out / UPOS_FILE), "rows": len(UPOS_TAGS)},
        },
        "missing_value": "an empty semantic_distance field",
        "counts": dict(counts),
        "check_sample": {"seed": CHECK_SEED, "n": len(sample), "sent_nrs": [int(s) for s in sample]},
    }
    write_text(out / MANIFEST_FILE, json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(folder: Path | None = None) -> dict:
    folder = annotation_dir() if folder is None else folder
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise AnnotationError(f"{path} not found; the annotation is made with python -m n400parts.annotate "
                              "in the parse environment (docs/parsing.md)")
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder: Path | None = None) -> dict:
    """Check features.tsv and upos_codes.tsv against the manifest (hashes, row counts); return the manifest."""
    folder = annotation_dir() if folder is None else folder
    manifest = read_manifest(folder)
    for name in (FEATURES_FILE, UPOS_FILE):
        path, entry = folder / name, manifest["files"][name]
        if not path.is_file():
            raise AnnotationError(f"{path} not found")
        found = sha256_file(path)
        if found != entry["sha256"]:
            raise AnnotationError(f"{path} does not match {MANIFEST_FILE}: expected SHA-256 {entry['sha256']}, found "
                                  f"{found}. The committed annotation is the one every analysis reads; restore it "
                                  "from git.")
        with open(path, encoding="utf-8") as fh:
            rows = sum(1 for _ in fh) - 1
        if rows != int(entry["rows"]):
            raise AnnotationError(f"{path} has {rows} rows; {MANIFEST_FILE} records {entry['rows']}")
    if manifest["counts"]["n_alignment_failures"] != 0:
        raise AnnotationError(f"{folder / MANIFEST_FILE} records alignment failures")
    return manifest


def read_features(folder: Path | None = None) -> pd.DataFrame:
    """The features table, after verifying it against the manifest; semantic_distance is NaN where it is missing."""
    folder = annotation_dir() if folder is None else folder
    verify(folder)
    table = pd.read_csv(folder / FEATURES_FILE, sep="\t")
    if list(table.columns) != COLUMNS:
        raise AnnotationError(f"{folder / FEATURES_FILE}: expected the columns {COLUMNS}")
    return table


def read_upos_codes(folder: Path | None = None) -> dict[int, str]:
    """Code -> tag name, from upos_codes.tsv."""
    folder = annotation_dir() if folder is None else folder
    table = pd.read_csv(folder / UPOS_FILE, sep="\t", keep_default_na=False, dtype={"code": int, "upos": str})
    return dict(zip(table["code"], table["upos"], strict=True))


def differing_rows(old: pd.DataFrame, new: pd.DataFrame) -> str:
    """A short account of where two features tables differ, by column."""
    if list(old.columns) != list(new.columns) or old["item"].tolist() != new["item"].tolist():
        return "the columns or the items differ"
    parts = []
    for column in COLUMNS:
        a, b = old[column].to_numpy(dtype=float), new[column].to_numpy(dtype=float)
        n = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        if n:
            parts.append(f"{column} in {n} rows")
    return ", ".join(parts) or "the values agree, only their formatting differs"


def run(parser: Callable[[Sequence[str]], Parse], sentences: Mapping[int, Sequence[str]], out: Path, review: Path,
        targets: Collection[int] = (), force: bool = False, extra: Mapping | None = None,
        log: Callable[[str], None] | None = None) -> tuple[str, dict]:
    """Parse the sentences, then write the review files and write or check the features in out.

    Returns ("written", manifest) when the files in out were written, or
    ("reproduced", manifest) when out already held identical features, which
    are then left untouched. Features that differ from the ones in out raise
    AnnotationError before anything is written, unless force is set. extra is
    added to a newly written manifest (library and model versions, source).
    """
    table, descriptions, counts = annotate_sentences(parser, sentences, targets, log=log)
    sample = check_sample(descriptions)
    computed = hashlib.sha256(features_text(table).encode("utf-8")).hexdigest()
    status, manifest = "written", None
    if (out / MANIFEST_FILE).exists() and not force:
        status, manifest = "reproduced", verify(out)
        if computed != manifest["files"][FEATURES_FILE]["sha256"]:
            difference = differing_rows(pd.read_csv(out / FEATURES_FILE, sep="\t"), table)
            raise AnnotationError(
                f"the features computed now differ from {out / FEATURES_FILE} ({difference}). Nothing was written. "
                f"Compare the library and model versions with {out / MANIFEST_FILE}; use --force only to replace "
                "the annotation on purpose.")
    write_review(descriptions, sample, review)
    if manifest is None:
        manifest = write_annotation(out, table, counts, sample, extra)
    return status, manifest


def spacy_parser(nlp=None) -> Callable[[Sequence[str]], Parse]:
    """The parser of this project as a function from the words of a sentence to a Parse."""
    nlp = load_pipeline() if nlp is None else nlp
    return lambda words: parse_words(nlp, words)


def show_sentence(text: str, parser: Callable[[Sequence[str]], Parse]) -> str:
    """The review text of one sentence given as a string."""
    parse = parser(text.split())
    return describe(1, parse, word_features(parse))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m n400parts.annotate",
                                     description=__doc__.split("\n\nWhat is parsed")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="The rules are described in docs/parsing.md and at the top of this module.")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder of features.tsv, upos_codes.tsv and manifest.json (default: derived/annotation)")
    parser.add_argument("--review", type=Path, default=None,
                        help="folder of the local review files (default: data/review)")
    parser.add_argument("--verify", action="store_true",
                        help="check the files in --out against their manifest and stop; needs no spaCy")
    parser.add_argument("--force", action="store_true",
                        help="replace existing features that differ from the newly computed ones")
    parser.add_argument("--sentence", metavar="TEXT", default=None,
                        help="show the parse and the features of this sentence and stop; writes nothing")
    args = parser.parse_args(argv)
    out = annotation_dir() if args.out is None else args.out
    try:
        if args.verify:
            manifest = verify(out)
            print(f"{out / FEATURES_FILE}: {manifest['files'][FEATURES_FILE]['rows']} rows; this file and "
                  f"{UPOS_FILE} match the SHA-256 in {MANIFEST_FILE}")
            return 0
        if args.sentence is not None:
            print(show_sentence(args.sentence, spacy_parser()), end="")
            return 0
        review = review_dir() if args.review is None else args.review
        eeg = data.read_eeg()
        targets = eeg.loc[data.analysable_mask(eeg, data.read_subjects()), "item"].unique()
        print("loading the pipeline")
        nlp = load_pipeline()
        status, manifest = run(spacy_parser(nlp), corpus_sentences(eeg), out, review, targets=targets,
                               force=args.force, extra={**environment(nlp), "source": source_summary()}, log=print)
        print(f"wrote {review / PARSES_FILE} and {review / SAMPLE_FILE} (local review files, never committed)")
    except ImportError as err:
        print(f"error: {err}. This command needs spaCy and Benepar, which live in the parse environment "
              "(docs/parsing.md); --verify works everywhere.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, LookupError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    counts = manifest["counts"]
    summary = (f"{counts['n_words']} words in {counts['n_sentences']} sentences, {counts['n_targets']} analysable "
               f"targets, {counts['n_multi_token_words']} multi-token words, {counts['n_words_without_vector']} "
               f"without a vector, {counts['n_sentences_parser_would_split']} sentences the parser would have split")
    if status == "written":
        print(f"wrote {out / FEATURES_FILE}, {UPOS_FILE} and {MANIFEST_FILE}: {summary}")
    else:
        print(f"the features computed now are identical to {out / FEATURES_FILE}, which was left untouched: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
