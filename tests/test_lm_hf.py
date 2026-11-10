"""The Hugging Face adapter, with a tiny random model and a tokenizer trained on invented sentences.

Nothing is downloaded. The model is a two-layer GPT-2 configuration with
random weights; the tokenizer is a byte-level BPE trained on the invented
sentences below, with the same space marker convention as GPT-2. With
REQUIRE_TORCH=1 a missing torch installation fails these tests instead of
skipping them.
"""

from __future__ import annotations

import json
import os
import tomllib

import numpy as np
import pandas as pd
import pytest

try:
    import torch
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
except ImportError:  # pragma: no cover
    if os.environ.get("REQUIRE_TORCH") == "1":
        raise
    pytest.skip("torch, transformers and tokenizers are not installed", allow_module_level=True)

from n400parts import decompose, design, lm_hf, score, wordprob
from n400parts.wordprob import BOW_MARKER

pytestmark = pytest.mark.torch

SENTENCES = [
    "The red kite circled over the quiet harbour.",
    "A tall lamp stood beside the open window.",
    "Rain fell on the tin roof all night.",
    "Someone left the garden gate open again.",
    "The old harp sang softly beside the open window.",
    "Five grey boats waited in the shallow bay.",
    "Her brother painted the fence a pale shade of green.",
    "Nobody expected the small dog to swim that far.",
    "We walked along the river until the lights came on.",
    "The baker wrapped the warm loaves in brown paper.",
]
END = "<|endoftext|>"
EXTRA_LOGITS = 5  # logits beyond the tokenizer's vocabulary, as in some released models


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny-gpt2")
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(SENTENCES * 3, vocab_size=400, min_frequency=1, special_tokens=[END])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=bpe, bos_token=END, eos_token=END, unk_token=END)
    tokenizer.save_pretrained(folder)
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=len(tokenizer) + EXTRA_LOGITS, n_positions=64, n_embd=64, n_layer=2, n_head=2,
                        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id)
    GPT2LMHeadModel(config).save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def lm(tiny_model_dir):
    return lm_hf.HFModel(str(tiny_model_dir))


def test_bow_mask_matches_the_vocabulary(lm):
    vocab = lm.tokenizer.get_vocab()
    marked = {i for t, i in vocab.items() if t.startswith(BOW_MARKER)}
    assert lm.n_logits == len(vocab) + EXTRA_LOGITS
    assert set(np.flatnonzero(lm.bow_mask)) == marked | {lm.eos_id}
    assert not lm.bow_mask[len(vocab):].any()
    assert lm.bos_id == lm.eos_id == vocab[END]
    ids, _ = lm.encode(" the")
    assert lm.token_strings(ids[:1])[0].startswith(BOW_MARKER)
    assert lm.bow_mask[ids[0]]


def test_offsets_align_targets(lm):
    req = wordprob.sentence_request(lm, SENTENCES[0].split(), [2, 3, 4, 7])
    assert req.ids[0] == lm.bos_id
    text = SENTENCES[0]
    ids, offsets = lm.encode(text)
    for (first, last), pos in zip(req.spans, [2, 3, 4, 7], strict=True):
        word = text.split()[pos - 1]
        pieces = lm.token_strings(req.ids[first:last + 1])
        assert pieces[0].startswith(BOW_MARKER)
        assert "".join(pieces).replace(BOW_MARKER, " ").strip() == word
        assert text[offsets[first - 1][0]:offsets[last - 1][1]].strip() == word
    single = wordprob.context_request(lm, ["The", "red"], "kite")
    assert single.spans == [(req.spans[1][0], req.spans[1][1])]


def test_logprob_rows_are_distributions(lm):
    ids, _ = lm.encode(SENTENCES[1])
    lp = lm.logprobs([[lm.bos_id, *ids]])[0]
    assert lp.shape == (len(ids) + 1, lm.n_logits)
    assert lp.dtype == np.float64
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-5)


def test_batched_equals_unbatched(lm):
    requests = []
    for n, sentence in enumerate(SENTENCES):
        words = sentence.rstrip(".").split()
        for pos in range(2, len(words) + 1):
            requests.append(wordprob.context_request(lm, words[: pos - 1], words[pos - 1], key=(n, pos)))
    batched = wordprob.score_requests(lm, requests, batch_size=8)
    single = wordprob.score_requests(lm, requests, batch_size=1)
    assert len(batched) == len(requests) > 50
    for key in batched:
        b, s = batched[key], single[key]
        assert b.n_tok == s.n_tok
        assert abs(b.lp_tok - s.lp_tok) < 1e-4
        assert abs(b.lp_bow_before - s.lp_bow_before) < 1e-4
        assert abs(b.lp_bow_after - s.lp_bow_after) < 1e-4


def test_sentence_pass_agrees_with_context_passes(lm):
    words = SENTENCES[2].rstrip(".").split()
    whole = wordprob.score_requests(lm, [wordprob.sentence_request(lm, words, range(2, len(words) + 1))])
    for pos in range(2, len(words) + 1):
        part = wordprob.score_requests(lm, [wordprob.context_request(lm, words[: pos - 1], words[pos - 1])])[None]
        assert abs(whole[pos].lp_tok - part.lp_tok) < 1e-4
        assert abs(whole[pos].lp_bow_after - part.lp_bow_after) < 1e-4


def test_info_describes_the_model(lm):
    info = lm.info()
    assert info["n_logits"] == lm.n_logits
    assert info["n_bow_ids"] == int(lm.bow_mask.sum())
    assert len(info["tokenizer_sha256"]) == 64
    assert info["torch"] == torch.__version__
    assert info["revision"] is None  # a local folder has no Hub revision


# --- the command line on fetched data ------------------------------------------------------

@pytest.fixture(scope="module")
def smoke_run(raw, tiny_model_dir, tmp_path_factory):
    """A 20-target scoring run with the tiny model, resumed once."""
    out = tmp_path_factory.mktemp("scores")
    config = tmp_path_factory.mktemp("config") / "tiny.toml"
    config.write_text(f'[scoring]\nmodels = ["{tiny_model_dir.as_posix()}"]\nbatch_size = 8\n')
    logs = []
    assert score.main(["--config", str(config), "--items", "20", "--out", str(out)]) == 0
    slug = score.model_slug(str(tiny_model_dir))
    first_hash = json.loads((out / slug / "manifest.json").read_text())["output"]["sha256"]
    # a second run finds every shard done and rewrites the same table
    assert score.main(["--config", str(config), "--items", "20", "--out", str(out)]) == 0
    manifest = json.loads((out / slug / "manifest.json").read_text())
    assert manifest["output"]["sha256"] == first_hash
    return out / slug, manifest, config


def test_cli_smoke_run_writes_draws_and_manifest(smoke_run):
    folder, manifest, _ = smoke_run
    draws = pd.read_csv(folder / "draws.tsv.gz", sep="\t")
    assert list(draws.columns) == decompose.DRAW_COLUMNS
    assert draws["item"].nunique() == 20
    assert set(draws["cond"]) == set(decompose.CONDITIONS)
    bag, ctrl, _ = design.read_design()
    items = set(draws["item"])
    table = decompose.summarise(draws, bag[bag["item"].isin(items)], ctrl[ctrl["item"].isin(items)])
    assert len(table) == 20
    assert np.all(np.abs(decompose.identity_gap(table)) <= 1e-12)
    for field in ("model", "revision", "tokenizer_sha256", "torch", "transformers", "platform", "cpu", "started",
                  "finished", "runs", "config_sha256", "design_sha256", "lists_sha256", "keep_case_type_ids", "items",
                  "output", "repo_commit", "repo_dirty", "sequences"):
        assert field in manifest, field
    assert manifest["design_sha256"] == design.design_hashes(design.read_manifest())
    assert manifest["output"]["rows"] == len(draws)
    assert manifest["runs"] == 2 and manifest["items"]["n"] == 20
    assert manifest["keep_case_type_ids"] == sorted(score.current_keep_case_ids())
    names = sorted(p.name for p in (folder / "work").iterdir())
    assert {"bag-000.tsv", "ctrl-000.tsv", "full.tsv", "full_nobos.tsv", "norm.tsv", score.STAMP_FILE} <= set(names)
    stamp = json.loads((folder / "work" / score.STAMP_FILE).read_text())
    assert stamp["tokenizer_sha256"] == manifest["tokenizer_sha256"] and stamp["items"] == manifest["items"]
    # the checked loader accepts the table
    loaded, back = score.read_scores(folder.name, folder.parent)
    assert back.pop("design_depth") == {"m_bag": design.M_BAG, "m_ctrl": design.M_CTRL}
    assert back == manifest and len(loaded) == len(draws)


def test_devarda_check_runs_on_the_smoke_output(smoke_run, tmp_path, monkeypatch, capsys):
    """The check needs no torch; with a random model it reports differences, but every step runs."""
    folder, manifest, config_path = smoke_run
    from n400parts import checks

    model = tomllib.loads(config_path.read_text())["scoring"]["models"][0]
    monkeypatch.setattr(checks, "checks_dir", lambda: tmp_path / "checks")
    check_config = tmp_path / "tiny.toml"
    check_config.write_text(f'[scoring]\nmodels = ["{model}"]\n')
    code = score.main(["--config", str(check_config), "--check", "devarda", "--models", model, "--out", str(folder.parent)])
    assert code in (0, 1)
    captured = capsys.readouterr()
    assert "de Varda check" in captured.out
    assert "only a smoke test" in captured.err  # the released values are GPT-2 small's, not this model's
    written = sorted(p.name for p in (tmp_path / "checks").iterdir())
    assert len(written) == 3 and any(name.endswith("_summary.json") for name in written)
    summary = json.loads(next((tmp_path / "checks").glob("*_summary.json")).read_text())
    assert summary["n_matched"] <= 20 and "multi_token_items" in summary
    assert summary["n_analysable_scored"] == 20 and "unmatched_items" in summary
    assert summary["n_matched"] + summary["n_unmatched_analysable"] == 20
    assert summary["scores_sha256"] == manifest["output"]["sha256"]


def test_resuming_the_smoke_run_with_other_targets_is_refused(smoke_run, capsys):
    folder, _, config_path = smoke_run
    assert score.main(["--config", str(config_path), "--items", "5", "--out", str(folder.parent)]) == 1
    err = capsys.readouterr().err
    assert "cannot resume" in err and "set of targets" in err and "delete the folder" in err


def test_cli_dry_run_and_selftest(raw, tiny_model_dir, tmp_path, capsys):
    config = tmp_path / "tiny.toml"
    config.write_text(f'[scoring]\nmodels = ["{tiny_model_dir.as_posix()}"]\nbatch_size = 4\n')
    assert score.main(["--config", str(config), "--dry-run", "--items", "5"]) == 0
    out = capsys.readouterr().out
    assert "sequences per model" in out and "would score" in out
    assert score.main(["--config", str(config), "--selftest", "--items", "30", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "selftest" in out and BOW_MARKER in out
    assert score.main(["--config", str(config), "--benchmark", "--items", "30", "--out", str(tmp_path)]) == 0
    assert "seconds_per_1k" in capsys.readouterr().out
