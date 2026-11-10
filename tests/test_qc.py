"""Quality-control arithmetic on invented numbers, and the cut of a deeper design on a toy corpus."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from n400parts import data, decompose, design, qc, score, toylm


# --- arithmetic -----------------------------------------------------------------

def test_spearman_brown():
    assert qc.spearman_brown(0.0) == 0.0
    assert qc.spearman_brown(1.0) == 1.0
    assert qc.spearman_brown(0.5) == pytest.approx(2 / 3)


def test_error_variance_and_reliability_recover_known_noise():
    rng = np.random.default_rng(3)
    n, true_sd, v = 200_000, 2.0, 0.3            # v: error variance of the whole estimate
    truth = rng.normal(0, true_sd, n)
    even = truth + rng.normal(0, math.sqrt(2 * v), n)   # a half has twice the error variance
    odd = truth + rng.normal(0, math.sqrt(2 * v), n)
    assert qc.error_variance(even, odd) == pytest.approx(v, rel=0.02)
    expected = true_sd**2 / (true_sd**2 + v)
    assert qc.split_half(even, odd)["reliability"] == pytest.approx(expected, abs=0.005)


def test_predicted_reliability_scales_error_with_the_draws():
    now = qc.predicted_reliability(5.0, 3.0, 0.2, 0.8, (50, 20), (50, 20))
    assert now == {"I_bag": pytest.approx(5.0 / 6.0), "I_order": pytest.approx(3.0 / 3.2)}
    more = qc.predicted_reliability(5.0, 3.0, 0.2, 0.8, (50, 20), (100, 40))
    assert more == {"I_bag": pytest.approx(5.0 / 5.5), "I_order": pytest.approx(3.0 / 3.1)}
    only_ctrl = qc.predicted_reliability(5.0, 3.0, 0.2, 0.8, (50, 20), (50, 200))
    assert only_ctrl["I_order"] == pytest.approx(now["I_order"])
    assert only_ctrl["I_bag"] == pytest.approx(5.0 / 5.28)


def test_log_mean_bias_matches_a_simulation():
    assert qc.log_mean_bias(1.0) == pytest.approx(math.log(2) / 2)
    rng = np.random.default_rng(11)
    m, reps = 40, 200_000
    p = rng.lognormal(mean=-3.0, sigma=0.5, size=(reps, m))
    estimates = -np.log2(p.mean(axis=1))
    truth = -math.log2(math.exp(-3.0 + 0.5**2 / 2))
    se_bits = np.std(estimates)
    assert estimates.mean() - truth == pytest.approx(qc.log_mean_bias(se_bits), rel=0.15)
    assert estimates.mean() > truth


def test_bootstrap_mean_resamples_groups():
    rng = np.random.default_rng(5)
    values = np.r_[np.full(50, 1.0), np.full(50, 3.0)]
    groups = np.repeat(np.arange(20), 5)
    out = qc.bootstrap_mean(values, groups, 500, rng)
    assert out["mean"] == pytest.approx(2.0)
    assert out["lower"] < 2.0 < out["upper"]
    same = qc.bootstrap_mean(np.full(30, 4.0), np.repeat(np.arange(10), 3), 200, rng)
    assert same == {"mean": 4.0, "lower": 4.0, "upper": 4.0}


def test_permutation_test_separates_a_real_difference_from_none():
    rng = np.random.default_rng(7)
    first = np.r_[np.ones(60, bool), np.zeros(140, bool)]
    shifted = np.where(first, 1.0, 0.0) + rng.normal(0, 0.5, 200)
    found = qc.permutation_test(shifted, first, 2000, rng)
    assert found["difference"] == pytest.approx(shifted[first].mean() - shifted[~first].mean())
    assert found["p_two_sided"] < 0.01 and (found["n_first"], found["n_second"]) == (60, 140)
    nothing = qc.permutation_test(rng.normal(0, 1, 200), first, 2000, rng)
    assert nothing["p_two_sided"] > 0.05


def test_vif_is_one_for_uncorrelated_columns_and_large_for_near_copies():
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(50, 3)) - 0.0)
    q = q - q.mean(axis=0)
    q, _ = np.linalg.qr(q)
    flat = qc.vif(pd.DataFrame(q, columns=list("abc")))
    assert all(v == pytest.approx(1.0, abs=1e-8) for v in flat.values())
    x = np.random.default_rng(1).normal(size=500)
    near = pd.DataFrame({"x": x, "y": x + np.random.default_rng(2).normal(0, 0.05, 500)})
    assert qc.vif(near)["x"] > 100


# --- the whole summary on invented parts ----------------------------------------

def invented_parts(n_sent: int = 60, seed: int = 0, v_bag: float = 0.05, v_ctrl: float = 0.2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for sent in range(1, n_sent + 1):
        for pos in range(2, 2 + int(rng.integers(3, 9))):
            rows.append({"item": 100 * sent + pos, "k": pos - 1})
    t = pd.DataFrame(rows)
    n = len(t)
    t["n_tok"] = np.where(rng.random(n) < 0.02, 2, 1)
    s_norm = rng.gamma(4.0, 1.5, n)
    order_true = np.where(t["k"] == 1, 0.0, rng.gamma(2.0, 0.8, n))
    bag_true = rng.gamma(2.0, 1.0, n)
    s_bag_true, s_ctrl_true = s_norm + order_true, s_norm + order_true + bag_true
    one = (t["k"] == 1).to_numpy()

    def halves(truth, v, exact):
        even = truth + np.where(exact, 0.0, rng.normal(0, math.sqrt(2 * v), n))
        odd = truth + np.where(exact, 0.0, rng.normal(0, math.sqrt(2 * v), n))
        return even, odd, (even + odd) / 2

    t["S_bag_even"], t["S_bag_odd"], t["S_bag"] = halves(s_bag_true, v_bag, one)
    t["S_ctrl_even"], t["S_ctrl_odd"], t["S_ctrl"] = halves(s_ctrl_true, v_ctrl, np.zeros(n, bool))
    t["se_bag"] = np.where(one, 0.0, math.sqrt(v_bag))
    t["se_ctrl"] = math.sqrt(v_ctrl)
    t["S_norm"] = s_norm
    t["S_full"] = s_norm - rng.normal(0.05, 0.3, n)
    for name, values in decompose.components(t["S_full"], t["S_norm"], t["S_bag"], t["S_ctrl"]).items():
        t[name] = values
    t.loc[one, "I_order"] = 0.0
    return t


def test_summary_recovers_the_invented_noise_and_reports_everything():
    parts = invented_parts(n_sent=600, seed=4)
    labels = pd.Series(np.where(np.arange(len(parts)) % 3 == 0, "closed", "open"), index=parts["item"])
    comps = pd.DataFrame({"item": parts["item"], "S_surface": parts["S_full"] * 0.5,
                          "S_syntax": np.random.default_rng(1).normal(size=len(parts)),
                          "S_semantic": np.random.default_rng(2).normal(size=len(parts)),
                          "S_resid": np.random.default_rng(3).normal(size=len(parts))})
    s = qc.summary(parts, 50, 20, labels=labels, components_a=comps, n_boot=300, n_perm=300)
    assert s["n_targets"] == len(parts) and (s["m_bag"], s["m_ctrl"]) == (50, 20)
    assert s["identity_max_abs_gap_bits"] < 1e-12
    assert s["I_order_is_zero_with_one_context_word"] is True
    assert s["error_variance_bits2"]["S_ctrl"]["split_half"] == pytest.approx(0.2, rel=0.1)
    multi_share = float((parts["k"] >= 2).mean())
    assert s["error_variance_bits2"]["S_bag"]["split_half"] == pytest.approx(0.05 * multi_share, rel=0.12)
    v = s["variance_bits2"]["I_bag"]
    assert v["true"] == pytest.approx(v["observed"] - v["error"])
    first = s["predicted_reliability"][0]
    assert (first["m_bag"], first["m_ctrl"]) == (50, 20)
    assert first["I_bag"] == pytest.approx(v["reliability"])
    later = s["predicted_reliability"][-1]
    assert later["I_bag"] > first["I_bag"] and later["I_order"] > first["I_order"]
    assert s["means_positive"] == {"I_bag": True, "I_order": True}
    assert set(s["I_order_closed_vs_open"]) >= {"all_targets", "k_at_least_2"}
    assert set(s["vif"]) == {"context_parts", "structural_parts"}
    assert s["correlations"]["I_bag"]["I_bag"] == 1.0
    text = qc.to_markdown(s, "title")
    assert text.startswith("# title") and "| I_bag |" in text and "Variance inflation factors" in text


def test_summary_without_labels_or_structural_parts():
    s = qc.summary(invented_parts(n_sent=40, seed=9), 300, 500, n_boot=100)
    assert "I_order_closed_vs_open" not in s and set(s["vif"]) == {"context_parts"}
    assert qc.to_markdown(s, "t").count("Variance inflation factors") == 1


# --- a deeper design cut back to its first draws ---------------------------------

@pytest.fixture(scope="module")
def toy():
    rows = []
    for sent_nr, sentence in enumerate(toylm.toy_corpus(), start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    tokens = pd.DataFrame(rows)
    last = tokens.groupby("sent_nr")["word_pos"].transform("max")
    analysable = tokens.loc[(tokens["word_pos"] > 1) & (tokens["word_pos"] < last), "item"]
    types = data.type_table(tokens, analysable)
    corpus = score.corpus_from_tokens(tokens, analysable, keep_case_ids=set(), type_id_of=data.type_id_map(types))
    return tokens, corpus


def test_more_draws_begin_with_the_earlier_ones(toy):
    tokens, corpus = toy
    short_bag, short_ctrl = design.make_bag_draws(corpus.targets, m=12), design.make_ctrl_draws(corpus.targets, tokens, m=6)
    long_bag, long_ctrl = design.make_bag_draws(corpus.targets, m=30), design.make_ctrl_draws(corpus.targets, tokens, m=18)
    cut_bag, cut_ctrl = design.cut(long_bag, long_ctrl, 12, 6)
    assert cut_bag.equals(short_bag) and cut_ctrl.equals(short_ctrl)
    assert design.content_hashes(cut_bag, cut_ctrl) == design.content_hashes(short_bag, short_ctrl)
    whole_bag, whole_ctrl = design.cut(long_bag, long_ctrl)
    assert whole_bag.equals(long_bag) and whole_ctrl.equals(long_ctrl)


def test_restricting_deep_scores_equals_scoring_the_short_design(toy):
    tokens, corpus = toy
    lm = toylm.ToyLM("bigram", seed=5)
    long_bag, long_ctrl = design.make_bag_draws(corpus.targets, m=30), design.make_ctrl_draws(corpus.targets, tokens, m=18)
    short_bag, short_ctrl = design.cut(long_bag, long_ctrl, 12, 6)
    deep = score.score_corpus(lm, corpus, long_bag, long_ctrl, batch_size=8, items_per_shard=7)
    direct = score.score_corpus(lm, corpus, short_bag, short_ctrl, batch_size=8, items_per_shard=7)
    cut = decompose.restrict(deep, short_bag, short_ctrl)
    assert list(cut.columns) == decompose.DRAW_COLUMNS
    key = ["item", "cond", "draw"]
    a = cut.sort_values(key).reset_index(drop=True)
    b = direct.sort_values(key).reset_index(drop=True)
    assert a[["item", "cond", "draw", "mult", "is_identity", "n_tok"]].equals(
        b[["item", "cond", "draw", "mult", "is_identity", "n_tok"]])
    for column in ("lp_tok", "lp_bow_before", "lp_bow_after"):
        assert np.allclose(a[column], b[column], rtol=0, atol=1e-9)
    left = decompose.summarise(cut, short_bag, short_ctrl)
    right = decompose.summarise(direct, short_bag, short_ctrl)
    numeric = [c for c in left.columns if left[c].dtype.kind in "fi"]
    assert np.allclose(left[numeric], right[numeric], rtol=0, atol=1e-9, equal_nan=True)
    with pytest.raises(ValueError, match="were not scored"):
        decompose.restrict(direct, long_bag, long_ctrl)


def test_depth_of_recognises_the_design_and_the_one_it_extends():
    manifest = {"m_bag": 300, "m_ctrl": 500,
                "files": {"bag_draws.tsv": {"sha256": "a"}, "ctrl_draws.tsv": {"sha256": "b"}},
                "extends": {"m_bag": 50, "m_ctrl": 20, "files": {"bag_draws.tsv": "c", "ctrl_draws.tsv": "d"}}}
    assert design.depth_of(manifest, {"bag_draws.tsv": "a", "ctrl_draws.tsv": "b"}) == (300, 500)
    assert design.depth_of(manifest, {"bag_draws.tsv": "c", "ctrl_draws.tsv": "d"}) == (50, 20)
    assert design.depth_of(manifest, {"bag_draws.tsv": "a", "ctrl_draws.tsv": "d"}) is None
    del manifest["extends"]
    assert design.depth_of(manifest, {"bag_draws.tsv": "c", "ctrl_draws.tsv": "d"}) is None
