"""Resumable scoring with a toy model: the stamp, the shard checks, the manifest and the checked loader."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from n400parts import data, design, score, toylm

CORPUS = toylm.toy_corpus()
MODEL = "toy-bigram"
LP_COLUMNS = ["lp_tok", "lp_bow_before", "lp_bow_after"]


def toy_tokens() -> pd.DataFrame:
    rows = []
    for sent_nr, sentence in enumerate(CORPUS, start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def setting(tmp_path_factory):
    """A toy corpus, its design written to a temporary folder, a configuration and the toy model."""
    tokens = toy_tokens()
    last = tokens.groupby("sent_nr")["word_pos"].transform("max")
    analysable = tokens.loc[(tokens["word_pos"] > 1) & (tokens["word_pos"] < last), "item"]
    types = data.type_table(tokens, analysable)
    corpus = score.corpus_from_tokens(tokens, analysable, keep_case_ids=set(), type_id_of=data.type_id_map(types))
    bag = design.make_bag_draws(corpus.targets, m=50)
    ctrl = design.make_ctrl_draws(corpus.targets, tokens, m=20)
    design_dir = tmp_path_factory.mktemp("design")
    manifest = design.write_design(design_dir, bag, ctrl, {"source": {"note": "invented"}})
    config = score.Config(models=[MODEL], batch_size=8, out_dir=design_dir.parent / "unused", design_dir=design_dir,
                          text=f'[scoring]\nmodels = ["{MODEL}"]\nbatch_size = 8\n')
    return corpus, bag, ctrl, manifest, config, toylm.ToyLM("bigram", seed=5)


def run(setting, out, corpus=None, config=None, info=None):
    """score_model on the setting; returns the model folder, the log lines and the manifest."""
    default_corpus, bag, ctrl, manifest, default_config, lm = setting
    logs = []
    folder = score.score_model(lm, MODEL, default_corpus if corpus is None else corpus, bag, ctrl, manifest,
                               default_config if config is None else config, out, log=logs.append,
                               items_per_shard=7, model_info=info)
    return folder, logs, json.loads((folder / score.MANIFEST_FILE).read_text())


def read(setting, out, **kwargs):
    _, _, _, _, config, _ = setting
    kwargs.setdefault("design_dir", config.design_dir)
    kwargs.setdefault("keep_case_ids", ())
    return score.read_scores(MODEL, out, **kwargs)


def test_first_run_writes_the_stamp_and_a_manifest_with_provenance(setting, tmp_path):
    corpus, bag, ctrl, manifest, config, lm = setting
    out = tmp_path / "scores"
    folder, logs, written = run(setting, out)
    stamp = json.loads((folder / "work" / score.STAMP_FILE).read_text())
    assert set(score.STAMP_FIELDS) <= set(stamp)
    assert stamp["runs"] == 1 and stamp["started"] == written["started"]
    assert stamp["design_sha256"] == design.design_hashes(manifest) == written["design_sha256"]
    assert stamp["items"] == score.items_digest(corpus.targets["item"]) == written["items"]
    assert stamp["config_sha256"] == config.hash and stamp["keep_case_type_ids"] == []
    for key in ("lists_sha256", "keep_case_type_ids", "items", "repo_commit", "repo_dirty", "runs", "started",
                "finished", "output", "sequences"):
        assert key in written, key
    assert written["items"]["n"] == len(corpus.targets)
    assert set(written["lists_sha256"]) == {"closed_class.tsv", "sentence_initial_case.tsv"}
    assert written["repo_dirty"] in (True, False, None)
    assert sum("rows in" in line for line in logs) == len(score.shards(corpus, 7))
    # the table equals the in-memory scoring (up to the ten significant digits of the shard files)
    draws, back = read(setting, out)
    expected = score.score_corpus(lm, corpus, bag, ctrl, batch_size=8, items_per_shard=7)
    assert back.pop("design_depth") == {"m_bag": 50, "m_ctrl": 20}  # added by read_scores
    assert back == written
    assert draws[["item", "cond", "draw", "mult", "is_identity", "n_tok"]].equals(
        expected[["item", "cond", "draw", "mult", "is_identity", "n_tok"]])
    assert np.allclose(draws[LP_COLUMNS], expected[LP_COLUMNS], rtol=1e-9, atol=1e-9)


def test_second_run_reuses_every_shard_and_rewrites_the_same_table(setting, tmp_path):
    out = tmp_path / "scores"
    _, _, first = run(setting, out)
    _, logs, second = run(setting, out)
    shard_lines = [line for line in logs if " shard " in line]
    assert shard_lines and all(line.endswith("already done") for line in shard_lines)
    assert second["output"]["sha256"] == first["output"]["sha256"]
    assert second["runs"] == 2 and second["started"] == first["started"]


def test_resuming_with_other_inputs_is_refused(setting, tmp_path):
    corpus, _, _, _, config, _ = setting
    out = tmp_path / "scores"
    run(setting, out, corpus=score.first_targets(corpus, 5))
    with pytest.raises(ValueError, match="set of targets"):
        run(setting, out)
    out = tmp_path / "scores2"
    run(setting, out)
    with pytest.raises(ValueError, match="case decisions"):
        run(setting, out, corpus=replace(corpus, keep_case_ids=(3,)))
    with pytest.raises(ValueError, match="configuration"):
        run(setting, out, config=replace(config, text=config.text + "threads = 2\n"))
    with pytest.raises(ValueError, match="model revision"):
        run(setting, out, info={"revision": "0123abcd"})
    (out / MODEL / "work" / score.STAMP_FILE).unlink()
    with pytest.raises(ValueError, match="no stamp.json"):
        run(setting, out)


def test_a_damaged_shard_is_scored_again(setting, tmp_path):
    out = tmp_path / "scores"
    folder, _, first = run(setting, out)
    shard = folder / "work" / "ctrl-000.tsv"
    lines = shard.read_text().splitlines()
    shard.write_text("\n".join(lines[:-3]) + "\n")  # three rows lost
    _, logs, second = run(setting, out)
    assert any("ctrl-000" in line and "scoring it again" in line and "missing" in line for line in logs)
    assert second["output"]["sha256"] == first["output"]["sha256"]
    full = folder / "work" / "full.tsv"
    frame = pd.read_csv(full, sep="\t")
    pd.concat([frame, frame.iloc[[0]].assign(item=99_999)]).to_csv(full, sep="\t", index=False)  # a foreign row
    _, logs, third = run(setting, out)
    assert any(" full:" in line and "do not belong" in line for line in logs)
    assert third["output"]["sha256"] == first["output"]["sha256"]


def test_read_scores_checks_the_provenance(setting, tmp_path):
    _, bag, ctrl, _, config, _ = setting
    out = tmp_path / "scores"
    folder, _, written = run(setting, out)
    draws, back = read(setting, out)
    assert back.pop("design_depth") == {"m_bag": 50, "m_ctrl": 20}
    assert back == written and len(draws) == written["output"]["rows"]
    with pytest.raises(ValueError, match="case decisions"):
        read(setting, out, keep_case_ids=(7,))
    other = tmp_path / "other-design"
    design.write_design(other, bag.iloc[:-1], ctrl, {"source": {"note": "invented"}})
    with pytest.raises(ValueError, match="other design files"):
        read(setting, out, design_dir=other)
    with pytest.raises(FileNotFoundError, match="score the model first"):
        score.read_scores("nothing", out, design_dir=config.design_dir, keep_case_ids=())
    path = folder / score.DRAWS_FILE
    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()) + b"\n"))  # same rows, other bytes
    with pytest.raises(ValueError, match="does not match the SHA-256"):
        read(setting, out)
    (folder / score.MANIFEST_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="score the model again"):
        read(setting, out)


def test_items_digest_depends_on_the_set_only():
    assert score.items_digest([3, 1, 2]) == score.items_digest((2, 3, 1))
    assert score.items_digest([3, 1, 2])["n"] == 3
    assert score.items_digest([3, 1, 2]) != score.items_digest([3, 1])
