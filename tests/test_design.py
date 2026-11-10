"""The design files: reproducibility, counts, k matching, and control draws from other sentences only.

The unit tests use an invented corpus; the checks on the committed files use
the fetched data and refer to tokens by integer ids only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from n400parts import data, design

INVENTED = [
    "The red kite circled over the quiet harbour.",
    "A tall lamp stood beside the open window.",
    "Rain fell on the tin roof all night.",
    "Someone left the garden gate open again.",
]


def invented_tokens() -> pd.DataFrame:
    rows = []
    for sent_nr, sentence in enumerate(INVENTED, start=1):
        for pos, word in enumerate(sentence.split(), start=1):
            rows.append({"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def toy():
    tokens = invented_tokens()
    analysable = tokens.loc[tokens["word_pos"] > 1, "item"]  # every non-initial word is a target
    table = design.targets(tokens, analysable)
    bag = design.make_bag_draws(table)
    ctrl = design.make_ctrl_draws(table, tokens)
    return tokens, table, bag, ctrl


def test_targets_have_k_context_words(toy):
    tokens, table, _, _ = toy
    assert (table["k"] == table["word_pos"] - 1).all()
    assert table["k"].min() == 1
    assert len(table) == len(tokens) - len(INVENTED)
    with pytest.raises(design.DesignError, match="sentence-initial"):
        design.targets(tokens, tokens["item"])


def test_draws_are_reproducible_and_item_specific(toy):
    _, table, bag, ctrl = toy
    assert design.make_bag_draws(table).equals(bag)
    assert design.make_ctrl_draws(table, invented_tokens()).equals(ctrl)
    # a single item's draws can be regenerated on their own
    item = int(table.loc[table["k"] == 5, "item"].iloc[0])
    own = [design.format_perm(p) for p in design.bag_draws_for_item(item, 5)]
    assert own == bag.loc[bag["item"] == item, "perm"].tolist()
    # different items and conditions give different streams
    other = int(table.loc[table["k"] == 5, "item"].iloc[1])
    assert bag.loc[bag["item"] == item, "perm"].tolist() != bag.loc[bag["item"] == other, "perm"].tolist()
    assert design.generator(item, "bag").random() != design.generator(item, "ctrl").random()
    assert design.generator(item, "bag").random() == design.generator(item, "bag").random()


def test_counts_and_k_matching(toy):
    _, table, bag, ctrl = toy
    k_of = table.set_index("item")["k"]
    assert bag.groupby("item").size().eq(design.M_BAG).all()
    assert ctrl.groupby("item").size().eq(design.M_CTRL).all()
    for item, perm, flag in zip(bag["item"], bag["perm"], bag["is_identity"], strict=True):
        positions = design.parse_perm(perm)
        assert sorted(positions) == list(range(1, k_of[item] + 1))
        assert flag == int(positions == tuple(range(1, k_of[item] + 1)))
    for item, refs in zip(ctrl["item"], ctrl["refs"], strict=True):
        assert len(design.parse_refs(refs)) == k_of[item]
    # k = 1 has only the identity order; longer contexts are mostly shuffled
    assert bag.loc[bag["item"].isin(table.loc[table["k"] == 1, "item"]), "is_identity"].all()
    long = bag["item"].isin(table.loc[table["k"] >= 5, "item"])
    assert bag.loc[long, "is_identity"].mean() < 0.05
    assert bag.loc[bag["item"].isin(table.loc[table["k"] == 2, "item"]), "is_identity"].mean() == pytest.approx(0.5, abs=0.2)


def test_bag_orders_are_uniform_over_all_orders():
    counts = {}
    for perm in design.bag_draws_for_item(item=9999, k=3, m=6000):
        counts[perm] = counts.get(perm, 0) + 1
    assert len(counts) == 6
    assert max(counts.values()) - min(counts.values()) < 300  # 1000 expected per order


def test_control_draws_come_from_other_sentences_without_replacement(toy):
    tokens, table, _, ctrl = toy
    sent_of = table.set_index("item")["sent_nr"]
    valid = set(zip(tokens["sent_nr"], tokens["word_pos"], strict=True))
    for item, refs in zip(ctrl["item"], ctrl["refs"], strict=True):
        parsed = design.parse_refs(refs)
        assert len(set(parsed)) == len(parsed)
        assert all(s != sent_of[item] for s, _ in parsed)
        assert all(ref in valid for ref in parsed)
    design.check_design(*toy[2:], table, tokens)


def test_control_draws_are_in_random_order():
    pool = np.array([(s, p) for s in range(1, 20) for p in range(1, 8)])
    draws = design.control_draws_for_item(1234, 6, pool, m=40)
    sorted_fraction = np.mean([d == sorted(d) for d in draws])
    assert sorted_fraction < 0.2


def test_check_design_catches_bad_tables(toy):
    tokens, table, bag, ctrl = toy
    bad = bag.copy()
    bad.loc[0, "perm"] = "1 1"
    with pytest.raises(design.DesignError, match="not an order"):
        design.check_design(bad, ctrl, table, tokens)
    bad = ctrl.copy()
    own = int(table.loc[0, "sent_nr"])
    bad.loc[0, "refs"] = f"{own}:2"
    with pytest.raises(design.DesignError, match="own sentence"):
        design.check_design(bag, bad, table, tokens)
    bad = ctrl.copy()
    bad.loc[0, "refs"] = "99:1"
    with pytest.raises(design.DesignError, match="does not exist"):
        design.check_design(bag, bad, table, tokens)


def test_representatives_and_distinct_sequences():
    bag = pd.DataFrame({
        "item": [1, 1, 1, 1, 2, 2],
        "draw": [0, 1, 2, 3, 0, 1],
        "perm": ["2 1", "1 2", "2 1", "2 1", "1", "1"],
        "is_identity": [0, 1, 0, 0, 1, 1],
    })
    reps = design.representatives(bag, "perm")
    assert reps["rep"].tolist() == [0, 1, 0, 0, 0, 0]
    dist = design.distinct(bag, "perm")
    assert dist[["item", "draw", "mult", "is_identity"]].values.tolist() == [[1, 0, 3, 0], [1, 1, 1, 1], [2, 0, 2, 1]]


def test_write_read_and_verify(tmp_path, toy):
    tokens, table, bag, ctrl = toy
    manifest = design.write_design(tmp_path, bag, ctrl, {"source": {"note": "invented"}})
    assert set(manifest["files"]) == {design.BAG_FILE, design.CTRL_FILE}
    assert manifest["n_items"] == len(table)
    bag2, ctrl2, manifest2 = design.read_design(tmp_path)
    assert bag2.equals(bag) and ctrl2.equals(ctrl)
    assert manifest2 == json.loads((tmp_path / design.MANIFEST_FILE).read_text())
    # the files hold integers (and spaces, colons, tabs) only
    assert "extends" not in manifest  # invented tables are not an extension of the first design
    for name in (design.BAG_FILE, design.CTRL_FILE):
        assert manifest["files"][name]["stored_as"] == name + ".gz"
        body = design.read_bytes(design.stored_path(tmp_path, name)).decode().splitlines()[1:]
        assert all(set(line) <= set("0123456789 :\t") for line in body)
    # the stored files are reproducible: the same tables give the same bytes
    stored = {name: design.stored_path(tmp_path, name).read_bytes() for name in (design.BAG_FILE, design.CTRL_FILE)}
    design.write_design(tmp_path, bag, ctrl, {"source": {"note": "invented"}})
    assert stored == {name: design.stored_path(tmp_path, name).read_bytes() for name in stored}
    # the first draws only
    bag3, ctrl3, _ = design.read_design(tmp_path, m_bag=3, m_ctrl=2)
    assert bag3.groupby("item").size().eq(3).all() and ctrl3.groupby("item").size().eq(2).all()
    assert bag3.equals(bag[bag["draw"] < 3].reset_index(drop=True))
    # a changed file is caught
    path = design.stored_path(tmp_path, design.CTRL_FILE)
    changed = ctrl.copy()
    changed.loc[0, "refs"] = "9:9"
    design.write_table(path, changed)
    with pytest.raises(design.DesignError, match="does not match"):
        design.read_design(tmp_path)
    with pytest.raises(design.DesignError, match="not found"):
        design.read_manifest(tmp_path / "nowhere")


# --- the committed design files ---------------------------------------------------

@pytest.fixture(scope="module")
def committed():
    try:
        return design.read_design()
    except design.DesignError as err:
        pytest.skip(f"design files not generated: {err}")


def test_committed_files_match_their_manifest(committed):
    bag, ctrl, manifest = committed
    assert manifest["seed"] == design.SEED
    assert manifest["m_bag"] == design.M_BAG and manifest["m_ctrl"] == design.M_CTRL
    assert manifest["files"][design.BAG_FILE]["rows"] == len(bag)
    assert manifest["files"][design.CTRL_FILE]["rows"] == len(ctrl)
    assert design.content_hashes(bag, ctrl) == design.design_hashes(manifest)


def test_committed_design_begins_with_the_first_design(committed):
    """Cut to 50 bag and 20 control draws, the tables are the first design, byte for byte."""
    bag, ctrl, manifest = committed
    first = design.FIRST_DESIGN
    assert manifest["extends"] == {"m_bag": first["m_bag"], "m_ctrl": first["m_ctrl"], "files": first["files"],
                                   "note": manifest["extends"]["note"]}
    assert design.content_hashes(*design.cut(bag, ctrl, first["m_bag"], first["m_ctrl"])) == first["files"]
    assert design.extends_first_design(bag, ctrl)
    assert design.depth_of(manifest, first["files"]) == (first["m_bag"], first["m_ctrl"])
    assert design.depth_of(manifest, design.design_hashes(manifest)) == (design.M_BAG, design.M_CTRL)


def test_committed_files_fit_the_data(eeg, analysable, committed):
    bag, ctrl, manifest = committed
    tokens = data.tokens(eeg)
    table = design.targets(tokens, analysable["item"])
    assert len(table) == 1_487
    assert len(bag) == 1_487 * design.M_BAG
    assert len(ctrl) == 1_487 * design.M_CTRL
    assert manifest["n_items"] == 1_487
    design.check_design(bag, ctrl, table, tokens)


def test_committed_draws_of_some_targets_are_regenerated_exactly(eeg, analysable, committed):
    """The seeds fix every draw; a different result would mean numpy changed its algorithms."""
    bag, ctrl, _ = committed
    tokens = data.tokens(eeg)
    table = design.targets(tokens, analysable["item"])
    some = table.iloc[::37]
    items = set(some["item"])
    assert design.make_bag_draws(some).equals(bag[bag["item"].isin(items)].reset_index(drop=True))
    assert design.make_ctrl_draws(some, tokens).equals(ctrl[ctrl["item"].isin(items)].reset_index(drop=True))


@pytest.mark.slow
def test_committed_files_are_regenerated_exactly(eeg, analysable, committed):
    bag, ctrl, _ = committed
    tokens = data.tokens(eeg)
    table = design.targets(tokens, analysable["item"])
    assert design.make_bag_draws(table).equals(bag)
    assert design.make_ctrl_draws(table, tokens).equals(ctrl)
