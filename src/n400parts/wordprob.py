"""Word probabilities from a token-level language model, with the tokenisation correction.

Everything here is numpy. A language model enters only through the small
interface described by TokenLM: it turns text into token ids with character
offsets, and returns, for a batch of id sequences, the log-probabilities of
the next token at every position. The Hugging Face adapter (lm_hf.py) and the
toy models (toylm.py) both provide that interface, so all of the scoring
logic is exercised without torch.

Scored sequence
    [BOS] + context tokens + target tokens, where the target string is a
    space followed by the word. In whole-sentence passes (conditions full,
    full_nobos and norm) one sequence holds the sentence and every target of
    the sentence is read from the same pass.

Quantities per target (all in nats)
    lp_tok         sum of log p(target subword | preceding tokens)
    lp_bow_before  log p(B | context): the probability, at the position that
                   predicts the first target token, that a new word begins
    lp_bow_after   log p(B | context + target), read from the logits at the
                   last target token
    B is the beginning-of-word set: every id whose token string starts with
    the byte-level space marker (the character written as G with a dot
    above, U+0120) plus the end-of-text id, exactly as the wordsprobability
    package of Pimentel & Meister (2024) defines it. Ids beyond the
    tokenizer's vocabulary are never in B, although the softmax runs over all
    logits.

Corrected log-probability
    log p(w | c) = lp_tok + lp_bow_after - lp_bow_before. This is the word
    probability of Pimentel & Meister (2024): the token probability divided
    by the probability that a word starts here, times the probability that
    the word ends after its last token. The uncorrected value is lp_tok.

Units
    Surprisal is reported in bits: nats / ln 2.

Mixtures over draws
    S = -log2( sum_d m_d p_d / sum_d m_d ), with m_d the multiplicity of the
    distinct draw d. Its Monte Carlo standard error follows from the delta
    method, and split-half values use the even- and odd-numbered draws.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.special import logsumexp

LN2 = math.log(2.0)
BOW_MARKER = "Ġ"  # the byte-level representation of a leading space


class TokenLM(Protocol):
    """What the scoring code needs from a language model."""

    bos_id: int
    bow_mask: np.ndarray  # boolean, one entry per logit; True for the ids in B

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids of text and the character span (start, end) of every token."""

    def logprobs(self, batch: Sequence[Sequence[int]]) -> list[np.ndarray]:
        """For each id sequence, an array [len, n_logits]: row t holds log p(next token | ids[: t + 1])."""


def bow_mask_from_vocab(vocab: dict[str, int], n_logits: int, eos_id: int) -> np.ndarray:
    """The beginning-of-word mask: tokens starting with the space marker, plus end-of-text."""
    mask = np.zeros(n_logits, dtype=bool)
    for token, idx in vocab.items():
        if token.startswith(BOW_MARKER) and idx < n_logits:
            mask[idx] = True
    mask[eos_id] = True
    return mask


# ---------------------------------------------------------------------------
# One target
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scored:
    """The three log-probabilities (nats) of one target and its number of tokens."""

    n_tok: int
    lp_tok: float
    lp_bow_before: float
    lp_bow_after: float

    @property
    def corrected(self) -> float:
        return corrected_logprob(self.lp_tok, self.lp_bow_before, self.lp_bow_after)

    @property
    def uncorrected(self) -> float:
        return self.lp_tok


def corrected_logprob(lp_tok, lp_bow_before, lp_bow_after):
    """log p(w | c) = lp_tok + lp_bow_after - lp_bow_before (nats); works on arrays."""
    return lp_tok + lp_bow_after - lp_bow_before


def surprisal_bits(logprob):
    """Surprisal in bits from a log-probability in nats."""
    return -np.asarray(logprob, dtype=float) / LN2


def extract(logprobs: np.ndarray, ids: Sequence[int], span: tuple[int, int], bow_mask: np.ndarray) -> Scored:
    """Read one target from the log-probabilities of its sequence.

    span = (first, last) are the indices in ids of the target's tokens. The
    target must have at least one token before it, so that log p(B | context)
    exists.
    """
    first, last = span
    if first < 1 or last < first or last >= len(ids):
        raise ValueError(f"target span {span} does not fit a sequence of {len(ids)} tokens")
    if logprobs.shape[0] != len(ids):
        raise ValueError(f"log-probabilities have {logprobs.shape[0]} rows for {len(ids)} tokens")
    rows = np.arange(first, last + 1)
    lp_tok = float(logprobs[rows - 1, np.asarray(ids)[rows]].sum())
    lp_bow_before = float(logsumexp(logprobs[first - 1][bow_mask]))
    lp_bow_after = float(logsumexp(logprobs[last][bow_mask]))
    return Scored(n_tok=int(last - first + 1), lp_tok=lp_tok, lp_bow_before=lp_bow_before, lp_bow_after=lp_bow_after)


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------

@dataclass
class Request:
    """One id sequence with the token spans of the targets to read from it."""

    ids: list[int]
    spans: list[tuple[int, int]]
    keys: list[Hashable] = field(default_factory=list)


class AlignmentError(ValueError):
    """The tokens of a target could not be aligned with its characters."""


def target_spans(text: str, word_starts: Iterable[int]) -> list[tuple[int, int]]:
    """Character spans (start, end) of the words that start at the given indices of text.

    The start index must point at the space before the word, so that the
    span is the target string (a space followed by the word).
    """
    spans = []
    for start in word_starts:
        if start < 0 or start >= len(text) or text[start] != " ":
            raise AlignmentError(f"character {start} of the text is not the space before a word")
        end = text.find(" ", start + 1)
        spans.append((start, len(text) if end < 0 else end))
    return spans


def word_start_offsets(words: Sequence[str]) -> list[int]:
    """For words joined with single spaces, the index of the space before every word but the first."""
    out, pos = [], 0
    for i, word in enumerate(words):
        if i > 0:
            out.append(pos)
            pos += 1
        pos += len(word)
    return out


def prepare(lm: TokenLM, text: str, spans: Sequence[tuple[int, int]], bos: bool = True,
            keys: Sequence[Hashable] | None = None) -> Request:
    """Tokenise text, prepend BOS if asked, and locate the tokens of every target span.

    For each span (start, end), where text[start] is the leading space, the
    target tokens are the tokens lying inside the span. The first of them
    must begin at the space, or at the first letter when the tokenizer trims
    leading spaces from its offsets, and must be a beginning-of-word token;
    together they must cover the word with no token crossing the span's
    boundaries.
    """
    ids, offsets = lm.encode(text)
    if len(ids) != len(offsets):
        raise AlignmentError("the tokenizer returned a different number of ids and offsets")
    shift = 1 if bos else 0
    seq = ([int(lm.bos_id)] if bos else []) + [int(i) for i in ids]
    token_spans = []
    for start, end in spans:
        if not (0 <= start < end <= len(text)) or text[start] != " " or (end < len(text) and text[end] != " "):
            raise AlignmentError(f"span {(start, end)} does not run from a leading space to a word boundary")
        inside = [i for i, (a, b) in enumerate(offsets) if a >= start and b <= end and b > a]
        if not inside:
            raise AlignmentError(f"no token inside the target span {text[start:end]!r}")
        first, last = inside[0], inside[-1]
        if inside != list(range(first, last + 1)):
            raise AlignmentError(f"the tokens of {text[start:end]!r} are not contiguous")
        a0 = offsets[first][0]
        if a0 not in (start, start + 1):  # start + 1 when the tokenizer trims the leading space from the offsets
            raise AlignmentError(f"the first token of {text[start:end]!r} starts at character {a0}, "
                                 f"not at its leading space ({start})")
        adjacent = all(offsets[i][1] == offsets[i + 1][0] for i in range(first, last))
        if offsets[last][1] != end or not adjacent:
            raise AlignmentError(f"the tokens of {text[start:end]!r} do not cover the word")
        crossing = [i for i, (a, b) in enumerate(offsets) if (a < start < b) or (a < end < b)]
        if crossing:
            raise AlignmentError(f"a token crosses the boundary of {text[start:end]!r}")
        if first > 0 and offsets[first - 1][1] > start:
            raise AlignmentError(f"the token before {text[start:end]!r} overlaps its leading space")
        if not lm.bow_mask[seq[first + shift]]:
            raise AlignmentError(f"the first token of {text[start:end]!r} is not a beginning-of-word token")
        if first + shift < 1:
            raise AlignmentError(f"{text[start:end]!r} has no context token before it")
        token_spans.append((first + shift, last + shift))
    return Request(ids=seq, spans=token_spans, keys=list(keys) if keys is not None else [])


def score_requests(lm: TokenLM, requests: Sequence[Request], batch_size: int = 16,
                   progress: Callable[[int, int], None] | None = None) -> dict[Hashable, Scored]:
    """Score every target of every request; batches are formed from sequences sorted by length."""
    if any(len(r.keys) != len(r.spans) for r in requests):
        raise ValueError("every request needs one key per target span")
    order = sorted(range(len(requests)), key=lambda i: (len(requests[i].ids), i))
    out: dict[Hashable, Scored] = {}
    done = 0
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        matrices = lm.logprobs([requests[i].ids for i in chunk])
        if len(matrices) != len(chunk):
            raise ValueError("the language model returned the wrong number of log-probability arrays")
        for i, lp in zip(chunk, matrices, strict=True):
            req = requests[i]
            for key, span in zip(req.keys, req.spans, strict=True):
                if key in out:
                    raise ValueError(f"duplicate target key {key!r}")
                out[key] = extract(lp, req.ids, span, lm.bow_mask)
        done += len(chunk)
        if progress is not None:
            progress(done, len(order))
    return out


def context_request(lm: TokenLM, context_words: Sequence[str], target: str, bos: bool = True,
                    key: Hashable = None) -> Request:
    """A request for one target after a context: text is the context words and the target joined with spaces."""
    if not context_words:
        raise ValueError("a target needs at least one context word")
    text = " ".join([*context_words, target])
    span = target_spans(text, [len(text) - len(target) - 1])
    return prepare(lm, text, span, bos=bos, keys=[key])


def sentence_request(lm: TokenLM, words: Sequence[str], positions: Sequence[int], bos: bool = True,
                     keys: Sequence[Hashable] | None = None) -> Request:
    """A request for the words at the given 1-based positions (all > 1) of one sentence."""
    if any(p < 2 or p > len(words) for p in positions):
        raise ValueError("target positions must lie between 2 and the sentence length")
    text = " ".join(words)
    starts = word_start_offsets(words)  # starts[p - 2] is the space before word p
    spans = target_spans(text, [starts[p - 2] for p in positions])
    return prepare(lm, text, spans, bos=bos, keys=keys if keys is not None else list(positions))


# ---------------------------------------------------------------------------
# Mixtures over draws
# ---------------------------------------------------------------------------

def mixture_logprob(logprobs: Sequence[float], mult: Sequence[float] | None = None) -> float:
    """log( sum_d m_d p_d / sum_d m_d ) in nats, computed in log space."""
    lp = np.asarray(logprobs, dtype=float)
    m = np.ones_like(lp) if mult is None else np.asarray(mult, dtype=float)
    if lp.ndim != 1 or lp.shape != m.shape or lp.size == 0:
        raise ValueError("logprobs and mult must be non-empty vectors of the same length")
    if (m <= 0).any():
        raise ValueError("multiplicities must be positive")
    return float(logsumexp(lp + np.log(m)) - math.log(m.sum()))


def mixture_surprisal_bits(logprobs: Sequence[float], mult: Sequence[float] | None = None) -> float:
    """S = -log2 of the mixture probability."""
    return -mixture_logprob(logprobs, mult) / LN2


def mixture_se_bits(logprobs: Sequence[float], mult: Sequence[float] | None = None) -> float:
    """Monte Carlo standard error of the mixture surprisal in bits, by the delta method.

    The M = sum_d m_d draws are treated as independent samples of the
    probability under a random draw. With p_hat their mean and s^2 their
    sample variance (ddof = 1), SE(p_hat) = s / sqrt(M) and
    SE(S) = SE(p_hat) / (p_hat ln 2). The ratios p_d / p_hat are formed in
    log space, so very small probabilities do not underflow. With a single
    draw the SE is 0.
    """
    lp = np.asarray(logprobs, dtype=float)
    m = np.ones_like(lp) if mult is None else np.asarray(mult, dtype=float)
    total = m.sum()
    if total <= 1 or lp.size == 1:  # one draw, or one sequence drawn every time: no spread
        return 0.0
    ratios = np.exp(lp - mixture_logprob(lp, m))  # p_d / p_hat
    variance = float((m * (ratios - 1.0) ** 2).sum() / (total - 1))
    return math.sqrt(variance / total) / LN2


def half_multiplicities(draws: Sequence[int], reps: Sequence[int], distinct_draws: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Multiplicities of each distinct draw within the even and the odd half of the original draws.

    draws and reps list every original draw index and the index of the
    distinct draw that represents it; distinct_draws lists the representative
    indices in the order of the scored values.
    """
    position = {int(d): i for i, d in enumerate(distinct_draws)}
    even = np.zeros(len(distinct_draws))
    odd = np.zeros(len(distinct_draws))
    for d, r in zip(draws, reps, strict=True):
        target = even if int(d) % 2 == 0 else odd
        target[position[int(r)]] += 1
    return even, odd


def split_half_bits(logprobs: Sequence[float], even: np.ndarray, odd: np.ndarray) -> tuple[float, float]:
    """Mixture surprisal (bits) over the even-numbered and over the odd-numbered draws."""
    lp = np.asarray(logprobs, dtype=float)
    values = []
    for m in (even, odd):
        keep = m > 0
        values.append(mixture_surprisal_bits(lp[keep], m[keep]) if keep.any() else math.nan)
    return values[0], values[1]
