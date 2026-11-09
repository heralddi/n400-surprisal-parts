"""Word probabilities: alignment, the correction, the toy models, mixtures and the MC standard error."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from n400parts import toylm, wordprob
from n400parts.wordprob import BOW_MARKER

KINDS = ("unigram", "bag", "bigram")


@pytest.fixture(scope="module", params=KINDS)
def lm(request):
    return toylm.ToyLM(request.param, seed=3)


# --- the beginning-of-word set -------------------------------------------------

def test_bow_mask_from_vocab():
    vocab = {"<eos>": 0, "the": 1, BOW_MARKER + "the": 2, "ing": 3, BOW_MARKER + "a": 4, BOW_MARKER + "z": 9}
    mask = wordprob.bow_mask_from_vocab(vocab, n_logits=8, eos_id=0)
    assert mask.tolist() == [True, False, True, False, True, False, False, False]


def test_toy_vocab_marks_word_starts_and_leaves_extra_logits_out():
    voc = toylm.ToyVocab()
    assert voc.bow_mask[voc.eos_id]
    assert voc.bow_mask[voc.vocab[BOW_MARKER + "the"]]
    assert not voc.bow_mask[voc.vocab["the"]]
    assert not voc.bow_mask[voc.vocab["The"]]
    assert not voc.bow_mask[voc.vocab["bour"]]
    assert not voc.bow_mask[voc.vocab["."]]
    assert not voc.bow_mask[len(voc.tokens):].any()


# --- reading one target -------------------------------------------------------------

def test_extract_reads_the_right_cells():
    ids = [0, 5, 2, 7, 3]           # BOS, context, target tokens 2 and 7 at indices 2..3, then another token
    lp = np.log(np.full((5, 8), 1 / 8))
    lp[1] = np.log([0.5, 0.1, 0.2, 0.05, 0.05, 0.05, 0.03, 0.02])   # predicts ids[2]
    lp[2] = np.log([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3])        # predicts ids[3] = 7
    lp[3] = np.log([0.25, 0.25, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05])    # after the target
    mask = np.array([True, False, True, False, True, False, False, False])
    got = wordprob.extract(lp, ids, (2, 3), mask)
    assert got.n_tok == 2
    assert got.lp_tok == pytest.approx(math.log(0.2) + math.log(0.3))
    assert got.lp_bow_before == pytest.approx(math.log(0.5 + 0.2 + 0.05))
    assert got.lp_bow_after == pytest.approx(math.log(0.25 + 0.1 + 0.1))
    assert got.corrected == pytest.approx(got.lp_tok + got.lp_bow_after - got.lp_bow_before)
    assert got.uncorrected == got.lp_tok
    with pytest.raises(ValueError):
        wordprob.extract(lp, ids, (0, 1), mask)


def test_surprisal_in_bits():
    assert wordprob.surprisal_bits(math.log(0.25)) == pytest.approx(2.0)
    assert wordprob.surprisal_bits([0.0, math.log(0.5)]).tolist() == pytest.approx([0.0, 1.0])


# --- alignment --------------------------------------------------------------------

def test_toy_tokenizer_offsets_and_pieces():
    voc = toylm.ToyVocab()
    text = "The red harbour, kite."
    ids, offsets = voc.encode(text)
    tokens = [voc.tokens[i] for i in ids]
    assert tokens == ["The", BOW_MARKER + "red", BOW_MARKER + "har", "bour", ",", BOW_MARKER + "kite", "."]
    assert offsets == [(0, 3), (3, 7), (7, 11), (11, 15), (15, 16), (16, 21), (21, 22)]
    _, trimmed = voc.encode(text, trim_offsets=True)
    assert trimmed[1] == (4, 7) and trimmed[2] == (8, 11)
    with pytest.raises(KeyError):
        voc.encode("The purple kite")


def test_target_spans_and_word_starts():
    words = ["The", "red", "kite"]
    text = " ".join(words)
    starts = wordprob.word_start_offsets(words)
    assert starts == [3, 7]
    assert wordprob.target_spans(text, starts) == [(3, 7), (7, 12)]
    with pytest.raises(wordprob.AlignmentError):
        wordprob.target_spans(text, [4])


class TrimmedToy:
    """The toy model with offsets that leave out the leading space, as some fast tokenizers do."""

    def __init__(self, lm):
        self.lm = lm
        self.bos_id, self.bow_mask = lm.bos_id, lm.bow_mask

    def encode(self, text):
        return self.lm.vocab.encode(text, trim_offsets=True)

    def logprobs(self, batch):
        return self.lm.logprobs(batch)


def test_prepare_locates_targets_with_and_without_trimmed_offsets():
    lm = toylm.ToyLM("unigram")
    for model in (lm, TrimmedToy(lm)):
        req = wordprob.context_request(model, ["The", "red"], "harbour", key="x")
        assert req.ids[0] == lm.bos_id
        assert [lm.vocab.tokens[i] for i in req.ids[1:]] == ["The", BOW_MARKER + "red", BOW_MARKER + "har", "bour"]
        assert req.spans == [(3, 4)] and req.keys == ["x"]
        req = wordprob.sentence_request(model, ["The", "red", "harbour", "kite."], [2, 3, 4], bos=False)
        assert req.spans == [(1, 1), (2, 3), (4, 5)]  # a word's span includes punctuation attached to it
        assert req.keys == [2, 3, 4]
    with pytest.raises(ValueError):
        wordprob.sentence_request(lm, ["The", "red"], [1])
    with pytest.raises(ValueError):
        wordprob.context_request(lm, [], "red")


def test_prepare_rejects_misaligned_targets():
    lm = toylm.ToyLM("unigram")
    text = "The red harbour"
    with pytest.raises(wordprob.AlignmentError, match="not the space"):
        wordprob.prepare(lm, text, wordprob.target_spans(text, [4]))
    with pytest.raises(wordprob.AlignmentError, match="word boundary"):
        wordprob.prepare(lm, text, [(7, 11)])  # only the first piece of the last word
    with pytest.raises(wordprob.AlignmentError, match="word boundary"):
        wordprob.prepare(lm, text, [(0, 3)])  # the first word has no leading space

    no_markers = TrimmedToy(lm)
    no_markers.bow_mask = np.zeros_like(lm.bow_mask)
    with pytest.raises(wordprob.AlignmentError, match="beginning-of-word"):
        wordprob.prepare(no_markers, text, wordprob.target_spans(text, [3]))


# --- the toy models ------------------------------------------------------------------

def rows_are_distributions(lm, ids):
    lp = lm.logprobs([ids])[0]
    assert lp.shape == (len(ids), lm.n_logits)
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-12)
    assert np.isneginf(lp[:, len(lm.vocab.tokens):]).all()


def test_toy_rows_are_distributions(lm):
    ids, _ = lm.vocab.encode("The red kite circled over the quiet harbour.")
    rows_are_distributions(lm, [lm.bos_id, *ids])
    rows_are_distributions(lm, ids)


def test_token_probabilities_factorise_the_word_probabilities(lm):
    """Multiplying the pieces of a word gives its word-level probability, whatever the context."""
    for context, target in [(["The", "red"], "harbour"), (["Rain"], "circled"), (["A", "tall", "lamp"], "harp"),
                            (["Someone"], "the")]:
        req = wordprob.context_request(lm, context, target)
        got = wordprob.score_requests(lm, [req])[None]
        expected = lm.word_logprob([w.casefold() for w in context], target) + math.log(1 - lm.eps([w.casefold() for w in context]))
        assert got.lp_tok == pytest.approx(expected, abs=1e-12)
        assert got.n_tok == len(lm.vocab.pieces[target])
        # the probability that a word starts here is 1 - eps
        assert got.lp_bow_before == pytest.approx(math.log(1 - lm.eps([w.casefold() for w in context])), abs=1e-12)
        words_after = [w.casefold() for w in context] + [target]
        assert got.lp_bow_after == pytest.approx(math.log(1 - lm.eps(words_after)), abs=1e-12)


def test_normalisation_property(lm):
    """After every context, the corrected probabilities of all generable words plus the end-of-text share sum to one.

    A generable word is a vocabulary word with or without one attached
    punctuation mark; the toy model never produces anything longer.
    """
    generable = [*lm.vocab.words, *(w + mark for w in lm.vocab.words for mark in toylm.PUNCTUATION_TOKENS)]
    contexts = [["The"], ["The", "red"], ["A", "tall", "lamp", "stood"], ["Rain", "fell", "on", "the"],
                ["Someone", "left", "the", "garden", "gate", "open"]]
    for context in contexts:
        requests = [wordprob.context_request(lm, context, w, key=w) for w in generable]
        scored = wordprob.score_requests(lm, requests, batch_size=7)
        total = sum(math.exp(s.corrected) for s in scored.values())
        context_ids = requests[0].ids[: -requests[0].spans[0][1] + requests[0].spans[0][0] - 1]
        lp = lm.logprobs([context_ids])[0][-1]
        eos_share = math.exp(lp[lm.eos_id]) / math.exp(wordprob.logsumexp(lp[lm.bow_mask]))
        assert total + eos_share == pytest.approx(1.0, abs=1e-10)
        # plain words alone fall short by the mass of words followed by punctuation
        plain = sum(math.exp(scored[w].corrected) for w in lm.vocab.words)
        assert plain + eos_share < 1 - 1e-6


def test_correction_matters_only_when_the_boundary_probability_depends_on_the_context():
    context = ["The", "red"]
    for kind in KINDS:
        lm = toylm.ToyLM(kind)
        scored = wordprob.score_requests(lm, [wordprob.context_request(lm, context, w, key=w) for w in lm.vocab.words])
        gaps = [abs(s.corrected - s.uncorrected) for s in scored.values()]
        if kind == "unigram":   # the same boundary probability everywhere, so the two factors cancel
            assert max(gaps) < 1e-12
        else:
            assert max(gaps) > 1e-3


def test_sentence_pass_agrees_with_separate_context_passes(lm):
    words = ["The", "red", "kite", "circled", "over", "the", "quiet", "harbour"]
    whole = wordprob.score_requests(lm, [wordprob.sentence_request(lm, words, range(2, len(words) + 1))])
    for pos in range(2, len(words) + 1):
        single = wordprob.score_requests(lm, [wordprob.context_request(lm, words[: pos - 1], words[pos - 1])])[None]
        assert whole[pos].lp_tok == pytest.approx(single.lp_tok, abs=1e-12)
        assert whole[pos].lp_bow_before == pytest.approx(single.lp_bow_before, abs=1e-12)
        assert whole[pos].lp_bow_after == pytest.approx(single.lp_bow_after, abs=1e-12)
        assert whole[pos].n_tok == single.n_tok
    # with a full stop attached, the last word's span takes the punctuation token in
    punctuated = wordprob.score_requests(lm, [wordprob.sentence_request(lm, [*words[:-1], "harbour."], [8])])[8]
    assert punctuated.n_tok == whole[8].n_tok + 1


def test_unigram_ignores_the_context():
    lm = toylm.ToyLM("unigram")
    values = {tuple(c): wordprob.score_requests(lm, [wordprob.context_request(lm, c, "window")])[None]
              for c in (["The"], ["Rain", "fell"], ["A", "tall", "lamp", "stood", "beside"])}
    first = next(iter(values.values()))
    for other in values.values():
        assert other == first


def test_bag_model_is_order_invariant_and_bigram_is_not():
    context = ["The", "tall", "lamp", "stood", "beside"]
    for kind, invariant in (("bag", True), ("bigram", False)):
        lm = toylm.ToyLM(kind)
        results = []
        for perm in itertools.permutations(range(1, len(context))):
            words = [context[0]] + [context[i] for i in perm]
            results.append(wordprob.score_requests(lm, [wordprob.context_request(lm, words, "window")])[None])
        corrected = {round(r.corrected, 12) for r in results}
        uncorrected = {round(r.uncorrected, 12) for r in results}
        if invariant:
            assert len(corrected) == 1 and len(uncorrected) == 1
        else:
            assert len(corrected) > 1 and len(uncorrected) > 1


def test_score_requests_batches_sorted_by_length_and_rejects_duplicate_keys():
    lm = toylm.ToyLM("bigram")
    requests = [wordprob.context_request(lm, ["The"] + ["red"] * n, "kite", key=n) for n in (3, 1, 2, 5, 4)]
    seen = []
    done = wordprob.score_requests(lm, requests, batch_size=2, progress=lambda d, n: seen.append((d, n)))
    assert set(done) == {1, 2, 3, 4, 5}
    assert seen == [(2, 5), (4, 5), (5, 5)]
    one_by_one = {k: wordprob.score_requests(lm, [r])[k] for r in requests for k in r.keys}
    assert done == one_by_one
    with pytest.raises(ValueError, match="duplicate"):
        wordprob.score_requests(lm, [requests[0], requests[0]])


# --- mixtures -------------------------------------------------------------------------

def test_mixture_logprob_with_multiplicities():
    p = np.array([0.1, 0.4, 0.25])
    m = np.array([3, 1, 2])
    expected = math.log((3 * 0.1 + 0.4 + 2 * 0.25) / 6)
    assert wordprob.mixture_logprob(np.log(p), m) == pytest.approx(expected, abs=1e-14)
    assert wordprob.mixture_logprob(np.log(p)) == pytest.approx(math.log(p.mean()), abs=1e-14)
    assert wordprob.mixture_surprisal_bits(np.log(p), m) == pytest.approx(-expected / math.log(2))
    # tiny probabilities do not underflow
    assert wordprob.mixture_surprisal_bits([-2000.0, -2001.0]) == pytest.approx(
        (2000 - math.log((1 + math.exp(-1)) / 2)) / math.log(2))
    with pytest.raises(ValueError):
        wordprob.mixture_logprob([], [])
    with pytest.raises(ValueError):
        wordprob.mixture_logprob([-1.0], [0])


def test_mixture_se_matches_the_delta_method_on_expanded_draws():
    rng = np.random.default_rng(1)
    lp = rng.normal(-5, 1.5, 7)
    m = np.array([4, 1, 1, 2, 3, 1, 2])
    expanded = np.repeat(lp, m)
    p = np.exp(expanded)
    se_p = p.std(ddof=1) / math.sqrt(len(p))
    expected = se_p / (p.mean() * math.log(2))
    assert wordprob.mixture_se_bits(lp, m) == pytest.approx(expected, rel=1e-12)
    assert wordprob.mixture_se_bits(lp) == pytest.approx(np.exp(lp).std(ddof=1) / math.sqrt(7) / (np.exp(lp).mean() * math.log(2)))
    assert wordprob.mixture_se_bits([-3.0], [1]) == 0.0
    assert wordprob.mixture_se_bits([-3.0], [50]) == 0.0   # fifty identical draws: no spread
    assert wordprob.mixture_se_bits([-3.0, -3.0], [25, 25]) == pytest.approx(0.0, abs=1e-15)


def test_split_half_from_representatives():
    # six original draws; draws 0, 2 and 4 share one sequence, 1 and 3 another, 5 its own
    draws, reps = [0, 1, 2, 3, 4, 5], [0, 1, 0, 1, 0, 5]
    even, odd = wordprob.half_multiplicities(draws, reps, distinct_draws=[0, 1, 5])
    assert even.tolist() == [3, 0, 0] and odd.tolist() == [0, 2, 1]
    lp = np.log([0.5, 0.25, 0.125])
    s_even, s_odd = wordprob.split_half_bits(lp, even, odd)
    assert s_even == pytest.approx(1.0)
    assert s_odd == pytest.approx(-math.log2((2 * 0.25 + 0.125) / 3))
    assert math.isnan(wordprob.split_half_bits(lp, np.array([1, 0, 0]), np.array([0, 0, 0]))[1])
