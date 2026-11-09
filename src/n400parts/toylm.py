"""Toy language models with known answers, for tests and self-checks.

They are word-level models over a small invented vocabulary, exposed through
the token interface that wordprob expects (wordprob.TokenLM), so the whole
scoring path except the neural network is exercised with them.

Tokens
    Every word is split into one or more pieces. The first piece of a word
    that follows a space carries the space marker (U+0120), as in GPT-2's
    byte-level BPE; the first word of a text has no marker and may be
    capitalised. Later pieces never carry the marker. Full stops and commas
    attached to a word are separate tokens. Id 0 is <eos>, which also serves
    as BOS. A few logits beyond the vocabulary are always impossible, like
    the unused logits of some released models.

Next-word distributions
    unigram  the same distribution after every context;
    bag      depends only on the multiset of preceding complete words;
    bigram   depends on the preceding complete word, estimated with add-0.1
             smoothing from a toy corpus.
    After a complete word, a model keeps a little probability (eps, chosen
    by the model kind) for a punctuation token, which does not begin a word,
    so the beginning-of-word correction of wordprob is not trivial. Inside a
    word it always completes the word, and after a punctuation token the
    next token always begins a word or ends the text. Every generable word
    (a vocabulary word, with or without one punctuation mark) therefore has
    bounded length, and after every context the corrected probabilities of
    all generable words plus the end-of-text share sum to one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .wordprob import BOW_MARKER, bow_mask_from_vocab

EOS = "<eos>"
PUNCTUATION_TOKENS = (".", ",")
CAPITAL_SHARE = 0.7  # at the start of a text, the share of a word's probability on its capitalised form
START_EOS = 0.01     # probability of <eos> right after BOS


def default_pieces() -> dict[str, list[str]]:
    """An invented vocabulary; some words have two or three pieces."""
    return {
        "the": ["the"], "a": ["a"], "red": ["red"], "kite": ["kite"], "circled": ["circ", "led"],
        "over": ["over"], "quiet": ["quiet"], "harbour": ["har", "bour"], "tall": ["tall"],
        "lamp": ["lamp"], "stood": ["stood"], "beside": ["be", "side"], "open": ["open"],
        "window": ["win", "dow"], "rain": ["rain"], "fell": ["fell"], "on": ["on"], "tin": ["tin"],
        "roof": ["roof"], "all": ["all"], "night": ["night"], "someone": ["some", "one"],
        "left": ["left"], "garden": ["gar", "den"], "gate": ["gate"], "again": ["again"],
        "harp": ["har", "p"], "sang": ["sang"], "softly": ["soft", "ly"], "old": ["old"],
    }


def toy_corpus() -> list[str]:
    """Invented sentences over the default vocabulary, with some strongly predictive word pairs."""
    return [
        "The red kite circled over the quiet harbour.",
        "A tall lamp stood beside the open window.",
        "Rain fell on the tin roof all night.",
        "Someone left the garden gate open again.",
        "The old harp sang softly beside the open window.",
        "The quiet harbour stood open all night.",
        "A red kite fell on the garden roof.",
        "The tall lamp circled over the old gate.",
        "Rain fell softly on the quiet harbour.",
        "Someone sang beside the tin lamp again.",
        "The red kite stood on the open gate.",
        "A quiet harp fell beside the red window.",
    ]


class ToyVocab:
    """Pieces, token ids and the tokenizer of a toy vocabulary."""

    def __init__(self, pieces: dict[str, list[str]] | None = None, n_extra_logits: int = 3):
        self.pieces = dict(default_pieces() if pieces is None else pieces)
        self.words = sorted(self.pieces)
        for w in self.words:
            if not self.pieces[w] or any(p == "" for p in self.pieces[w]) or "".join(self.pieces[w]) != w:
                raise ValueError(f"the pieces of {w!r} must be non-empty and spell the word")
            for v in self.words:
                if v != w and self.pieces[v][: len(self.pieces[w])] == self.pieces[w]:
                    raise ValueError(f"the pieces of {w!r} are a prefix of those of {v!r}")
        tokens = set(PUNCTUATION_TOKENS)
        for w in self.words:
            first, rest = self.pieces[w][0], self.pieces[w][1:]
            tokens.update([first, first.capitalize(), BOW_MARKER + first, *rest])
        self.tokens = [EOS, *sorted(tokens)]
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.eos_id = self.bos_id = 0
        self.n_logits = len(self.tokens) + n_extra_logits
        self.bow_mask = bow_mask_from_vocab(self.vocab, self.n_logits, self.eos_id)
        self.first_piece_words: dict[str, list[str]] = {}
        for w in self.words:
            self.first_piece_words.setdefault(self.pieces[w][0], []).append(w)

    def encode(self, text: str, trim_offsets: bool = False) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids and character spans; with trim_offsets the leading space is left out of the span."""
        ids, offsets, pos = [], [], 0
        for i, chunk in enumerate(text.split(" ")):
            if i > 0:
                pos += 1  # the space
            word = chunk
            trailing = []
            while word and word[-1] in PUNCTUATION_TOKENS:
                trailing.insert(0, word[-1])
                word = word[:-1]
            key = word.casefold()
            if key not in self.pieces:
                raise KeyError(f"{word!r} is not in the toy vocabulary")
            pieces = list(self.pieces[key])
            if i == 0:
                if word[0].isupper():
                    pieces[0] = pieces[0].capitalize()
            else:
                if word != key:
                    raise ValueError(f"{word!r}: only the first word of a text may be capitalised")
                pieces[0] = BOW_MARKER + pieces[0]
            start = pos
            for j, piece in enumerate(pieces):
                length = len(piece) - (1 if piece.startswith(BOW_MARKER) else 0)
                span_start = start - (1 if (j == 0 and i > 0 and not trim_offsets) else 0)
                ids.append(self.vocab[piece])
                offsets.append((span_start, start + length))
                start += length
            for mark in trailing:
                ids.append(self.vocab[mark])
                offsets.append((start, start + 1))
                start += 1
            pos = start
        return ids, offsets

    def piece_word(self, token: str) -> str:
        """The lowercase first piece of a word-initial token, or None for other tokens."""
        bare = token[1:] if token.startswith(BOW_MARKER) else token
        return bare.lower()


class ToyLM:
    """A toy word-level model behind the token interface (kind: unigram, bag or bigram)."""

    def __init__(self, kind: str = "unigram", vocab: ToyVocab | None = None, seed: int = 0,
                 corpus: Sequence[str] | None = None):
        if kind not in ("unigram", "bag", "bigram"):
            raise ValueError(f"unknown toy model kind {kind!r}")
        self.kind = kind
        self.vocab = ToyVocab() if vocab is None else vocab
        self.bos_id = self.vocab.bos_id
        self.eos_id = self.vocab.eos_id
        self.bow_mask = self.vocab.bow_mask
        self.n_logits = self.vocab.n_logits
        rng = np.random.default_rng(seed)
        words = self.vocab.words
        self.theta = dict(zip(words, rng.normal(0.0, 1.0, len(words)), strict=True))
        self.pair = {(v, w): x for v, x in zip(words, rng.normal(0.0, 0.6, (len(words), len(words))), strict=True)
                     for w, x in zip(words, x, strict=True)}
        self.eps_words = set(words[::3])
        if kind == "bigram":
            self._fit_bigram(toy_corpus() if corpus is None else corpus)

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        return self.vocab.encode(text)

    # --- word-level distributions -------------------------------------------------

    def _fit_bigram(self, corpus: Sequence[str]) -> None:
        counts: dict[str, dict[str, float]] = {}
        for sentence in corpus:
            prev = "<s>"
            for chunk in sentence.split(" "):
                word = chunk.rstrip("".join(PUNCTUATION_TOKENS)).casefold()
                if word not in self.vocab.pieces:
                    raise KeyError(f"{word!r} in the toy corpus is not in the vocabulary")
                counts.setdefault(prev, {}).setdefault(word, 0.0)
                counts[prev][word] += 1.0
                prev = word
            counts.setdefault(prev, {}).setdefault(EOS, 0.0)
            counts[prev][EOS] += 1.0
        self.bigram_counts = counts

    def word_distribution(self, words: Sequence[str]) -> dict[str, float]:
        """Probabilities of the next word, and of EOS, after the complete words so far."""
        outcomes = [*self.vocab.words, EOS]
        if self.kind == "bigram":
            prev = words[-1] if words else "<s>"
            table = self.bigram_counts.get(prev, {})
            total = sum(table.values())
            k = 0.1
            return {o: (table.get(o, 0.0) + k) / (total + k * len(outcomes)) for o in outcomes}
        logits = np.array([self.theta[w] for w in self.vocab.words])
        if self.kind == "bag":
            for v in words:
                logits += np.array([self.pair[(v, w)] for w in self.vocab.words])
            p_eos = 0.02 + 0.03 * min(len(words), 4)
        else:
            p_eos = 0.05
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum() * (1.0 - p_eos)
        out = dict(zip(self.vocab.words, probs, strict=True))
        out[EOS] = p_eos
        return out

    def eps(self, words: Sequence[str]) -> float:
        """Probability of a non-word token (punctuation) after at least one complete word."""
        if self.kind == "unigram":
            return 0.1
        if self.kind == "bag":
            return 0.05 + 0.1 * len(set(words)) / len(self.vocab.words)
        return 0.05 + 0.1 * (words[-1] in self.eps_words)

    # --- token-level distributions -------------------------------------------------

    def _next_token_probs(self, words: list[str], partial: list[str], dist: dict[str, float] | None,
                          at_start: bool, after_punct: bool) -> np.ndarray:
        probs = np.zeros(self.n_logits)
        voc = self.vocab
        if partial:
            # inside a word: complete it, sharing the mass of the candidate words
            candidates = [w for w in voc.words if voc.pieces[w][: len(partial)] == partial and len(voc.pieces[w]) > len(partial)]
            weights = np.array([dist[w] for w in candidates])
            weights = weights / weights.sum()
            for w, x in zip(candidates, weights, strict=True):
                probs[voc.vocab[voc.pieces[w][len(partial)]]] += x
            return probs
        dist = self.word_distribution(words)
        if at_start:
            for w in voc.words:
                first = voc.pieces[w][0]
                probs[voc.vocab[first.capitalize()]] += CAPITAL_SHARE * dist[w]
                probs[voc.vocab[first]] += (1.0 - CAPITAL_SHARE) * dist[w]
            probs *= (1.0 - START_EOS) / (1.0 - dist[EOS])
            probs[self.eos_id] = START_EOS
            return probs
        eps = 0.0 if after_punct else self.eps(words)
        for w in voc.words:
            probs[voc.vocab[BOW_MARKER + voc.pieces[w][0]]] += (1.0 - eps) * dist[w]
        probs[self.eos_id] = (1.0 - eps) * dist[EOS]
        for mark in PUNCTUATION_TOKENS:
            probs[voc.vocab[mark]] += eps / len(PUNCTUATION_TOKENS)
        return probs

    def logprobs(self, batch: Sequence[Sequence[int]]) -> list[np.ndarray]:
        return [self._sequence_logprobs([int(i) for i in ids]) for ids in batch]

    def _sequence_logprobs(self, ids: list[int]) -> np.ndarray:
        voc = self.vocab
        words: list[str] = []
        partial: list[str] = []
        dist: dict[str, float] | None = None
        after_punct = False
        out = np.full((len(ids), self.n_logits), -np.inf)
        for t, idx in enumerate(ids):
            if idx >= len(voc.tokens):
                raise ValueError(f"id {idx} is beyond the toy vocabulary")
            token = voc.tokens[idx]
            at_start = t == 0 and idx == self.bos_id
            if idx == self.eos_id and t > 0:
                pass  # end of text: the state does not change
            elif token in PUNCTUATION_TOKENS:
                if partial:
                    raise ValueError("punctuation inside a word")
                after_punct = True
            elif idx != self.bos_id:
                piece = voc.piece_word(token) if not partial else token
                if not partial:
                    dist = self.word_distribution(words)
                partial.append(piece)
                matches = [w for w in voc.words if voc.pieces[w] == partial]
                if matches:
                    words.append(matches[0])
                    partial = []
                    after_punct = False
                elif not any(voc.pieces[w][: len(partial)] == partial for w in voc.words):
                    raise ValueError(f"pieces {partial} do not start any word")
            probs = self._next_token_probs(words, partial, dist, at_start, after_punct)
            with np.errstate(divide="ignore"):
                out[t] = np.log(probs)
        return out

    # --- helpers for tests ---------------------------------------------------------

    def word_logprob(self, words: Sequence[str], target: str) -> float:
        """log p(target | words) at the word level, as a check on the token-level factorisation."""
        return math.log(self.word_distribution(list(words))[target])
