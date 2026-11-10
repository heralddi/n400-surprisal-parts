"""The predictors and the block regression of decomposition A on invented numbers, the bridge and its script
on a toy corpus, and the committed results against a recomputation."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from n400parts import data, decompose, design, features, fetch, score, toylm

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# Invented coefficients (bits per SD) and the invented location and spread of every predictor.
BETA = {"log_freq": 2.0, "nr_char": 0.5, "word_pos": -0.75, "n_dependents": 0.3, "head_distance": -0.2,
        "depth": -0.4, "closure": 0.6, "semantic_distance": 0.9}
LOCATION = dict(zip(BETA, [-11.0, 4.0, 5.5, 1.2, 1.6, 4.2, 0.5, 0.52], strict=True))
SPREAD = dict(zip(BETA, [2.5, 1.7, 2.8, 1.6, 1.4, 1.8, 0.9, 0.2], strict=True))
INTERCEPT, NOISE = 6.0, 1.5
N_SENTENCES, PER_SENTENCE = 20, 6
N = N_SENTENCES * PER_SENTENCE


def load_script(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(SCRIPTS))


def item_frame() -> pd.DataFrame:
    sent_nr = np.repeat(np.arange(1, N_SENTENCES + 1), PER_SENTENCE)
    word_pos = np.tile(np.arange(2, PER_SENTENCE + 2), N_SENTENCES)
    return pd.DataFrame({"item": 100 * sent_nr + word_pos, "sent_nr": sent_nr})


def orthogonal_columns(n_columns: int, seed: int) -> np.ndarray:
    """Centred, mutually orthogonal columns with sample SD 1."""
    a = np.random.default_rng(seed).normal(size=(N, n_columns))
    q, _ = np.linalg.qr(a - a.mean(axis=0))
    return q * np.sqrt(N - 1)


@pytest.fixture(scope="module")
def exact():
    """A table whose predictors are orthogonal, so that every number of the fit is known in advance."""
    z = orthogonal_columns(len(BETA) + 1, seed=3)
    table = item_frame()
    for j, name in enumerate(BETA):
        table[name] = LOCATION[name] + SPREAD[name] * z[:, j]
    signal = z[:, :len(BETA)] @ np.array(list(BETA.values()))
    table["S_full"] = INTERCEPT + signal + NOISE * z[:, -1]
    return table, z


@pytest.fixture(scope="module")
def correlated():
    """A table with correlated predictors, as real ones are."""
    rng = np.random.default_rng(11)
    mix = rng.normal(size=(len(BETA), len(BETA))) + 2.0 * np.eye(len(BETA))
    x = rng.normal(size=(N, len(BETA))) @ mix
    table = item_frame()
    for j, name in enumerate(BETA):
        table[name] = LOCATION[name] + SPREAD[name] * x[:, j]
    table["S_full"] = INTERCEPT + x @ np.array(list(BETA.values())) / 3.0 + rng.normal(scale=NOISE, size=N)
    return table


def by_hand(table: pd.DataFrame, names, response="S_full"):
    """Least squares on the z-scored columns, written out independently of the module."""
    x = table[list(names)].to_numpy(dtype=float)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    design_matrix = np.column_stack([np.ones(len(z)), z])
    y = table[response].to_numpy(dtype=float)
    beta = np.linalg.solve(design_matrix.T @ design_matrix, design_matrix.T @ y)
    residual = y - design_matrix @ beta
    return beta, residual, 1.0 - residual @ residual / ((y - y.mean()) ** 2).sum()


# --- standardising and the block regression ---------------------------------------------

def test_standardise_uses_the_present_values_and_puts_missing_ones_at_the_mean():
    x = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [6.0, 50.0]])
    z, mean, sd = features.standardise(x)
    assert mean == pytest.approx([3.0, 30.0]) and sd == pytest.approx([np.std([1, 2, 3, 6], ddof=1), 20.0])
    assert z[:, 0] == pytest.approx(data.zscore(x[:, 0]))
    assert z[:, 1] == pytest.approx([-1.0, 0.0, 0.0, 1.0])
    with pytest.raises(features.FeatureError, match="constant"):
        features.standardise(np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]))
    loose, _, _ = features.standardise(np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]), strict=False)
    assert np.array_equal(loose[:, 0], np.zeros(3)) and loose[:, 1] == pytest.approx([-1.0, 0.0, 1.0])


def test_known_coefficients_r_squared_and_increments_are_recovered(exact):
    table, _ = exact
    fit = features.block_regression(table, "S_full")
    assert fit.names == features.PREDICTORS == tuple(BETA)
    assert fit.beta == pytest.approx([INTERCEPT, *BETA.values()], abs=1e-9)
    assert fit.centre == pytest.approx(list(LOCATION.values())) and fit.scale == pytest.approx(list(SPREAD.values()))
    explained = sum(b ** 2 for b in BETA.values())
    assert fit.r2 == pytest.approx(explained / (explained + NOISE ** 2))
    for block, names in features.BLOCKS.items():
        assert fit.increments[block] == pytest.approx(sum(BETA[n] ** 2 for n in names) / (explained + NOISE ** 2))
    # with orthogonal predictors the standard errors have a closed form too
    df = N - len(BETA) - 1
    sigma = NOISE * np.sqrt((N - 1) / df)
    assert fit.df_residual == df and fit.sigma == pytest.approx(sigma)
    assert fit.se == pytest.approx([sigma / np.sqrt(N)] + [sigma / np.sqrt(N - 1)] * len(BETA))
    half = stats.t.ppf(0.975, df) * fit.se
    assert fit.ci_low == pytest.approx(fit.beta - half) and fit.ci_high == pytest.approx(fit.beta + half)
    assert fit.vif == pytest.approx(np.ones(len(BETA)))
    assert fit.r2_adjusted == pytest.approx(1.0 - (1.0 - fit.r2) * (N - 1) / df)
    assert fit.missing_items == {"semantic_distance": []}


def test_block_regression_agrees_with_least_squares_by_hand_on_correlated_predictors(correlated):
    fit = features.block_regression(correlated, "S_full")
    beta, residual, r2 = by_hand(correlated, features.PREDICTORS)
    assert fit.beta == pytest.approx(beta) and fit.residual == pytest.approx(residual, abs=1e-9)
    assert fit.r2 == pytest.approx(r2)
    for block, names in features.BLOCKS.items():
        others = [n for n in features.PREDICTORS if n not in names]
        assert fit.increments[block] == pytest.approx(r2 - by_hand(correlated, others)[2])
        assert fit.increments[block] > 0
    # the variance inflation factor of a predictor is 1 / (1 - R-squared on the other predictors)
    for j, name in enumerate(features.PREDICTORS):
        others = [n for n in features.PREDICTORS if n != name]
        assert fit.vif[j] == pytest.approx(1.0 / (1.0 - by_hand(correlated, others, response=name)[2]))


def test_increments_do_not_depend_on_the_order_of_the_blocks(correlated):
    fit = features.block_regression(correlated, "S_full")
    reordered = {"semantic": features.SEMANTIC, "syntactic": features.SYNTACTIC[::-1], "surface": features.SURFACE}
    other = features.block_regression(correlated, "S_full", reordered)
    assert other.r2 == pytest.approx(fit.r2)
    for block in features.BLOCKS:
        assert other.increments[block] == pytest.approx(fit.increments[block])
        assert other.contributions[block] == pytest.approx(fit.contributions[block], abs=1e-9)


def test_one_predictor_gives_the_textbook_line(correlated):
    fit = features.block_regression(correlated, "S_full", {"surface": ("log_freq",)})
    line = stats.linregress(correlated["log_freq"], correlated["S_full"])
    sd = correlated["log_freq"].std(ddof=1)
    assert fit.beta[1] == pytest.approx(line.slope * sd) and fit.se[1] == pytest.approx(line.stderr * sd)
    assert fit.beta[0] == pytest.approx(correlated["S_full"].mean())
    assert fit.r2 == pytest.approx(line.rvalue ** 2) and fit.increments == pytest.approx({"surface": fit.r2})


def test_coefficient_table_and_summary(exact):
    table, _ = exact
    fit = features.block_regression(table, "S_full")
    coefficients = fit.coefficient_table()
    assert list(coefficients.columns) == ["term", "block", "estimate", "se", "ci_low", "ci_high", "vif", "mean", "sd"]
    assert coefficients["term"].tolist() == ["intercept", *features.PREDICTORS]
    assert coefficients["block"].tolist() == ["", *["surface"] * 3, *["syntactic"] * 4, "semantic"]
    assert coefficients.loc[0, ["vif", "mean", "sd"]].isna().all()
    assert coefficients["mean"].iloc[1:].to_numpy() == pytest.approx(list(LOCATION.values()))
    summary = json.loads(json.dumps(fit.summary()))  # everything in it can be written as JSON
    assert summary["n_targets"] == N and summary["n_predictors"] == 8 and summary["df_residual"] == N - 9
    assert summary["mean_bits"] == pytest.approx(INTERCEPT) and summary["interval_level"] == 0.95
    assert set(summary["r2_increment_last"]) == {"surface", "syntactic", "semantic"}
    assert summary["set_to_mean"] == {"semantic_distance": {"n_targets": 0, "items": []}}


def test_block_regression_refuses_tables_it_cannot_fit(exact):
    table, _ = exact
    with pytest.raises(features.FeatureError, match="depth has 1 missing"):
        features.block_regression(table.assign(depth=table["depth"].where(table.index != 4)), "S_full")
    with pytest.raises(features.FeatureError, match="S_full has missing values"):
        features.block_regression(table.assign(S_full=table["S_full"].where(table.index != 4)), "S_full")
    with pytest.raises(features.FeatureError, match="linearly dependent"):
        features.block_regression(table.assign(closure=2.0 * table["depth"] - table["nr_char"] + 1.0), "S_full")
    with pytest.raises(features.FeatureError, match="several rows for one item"):
        features.block_regression(pd.concat([table, table.iloc[:1]]), "S_full")
    with pytest.raises(features.FeatureError, match="exactly one block"):
        features.block_regression(table, "S_full", {"a": ("depth",), "b": ("depth", "closure")})


# --- the components -----------------------------------------------------------------------

def test_components_add_up_to_the_surprisal_of_every_target(exact, correlated):
    table, z = exact
    fit, parts, summary = features.decomposition_a(table)
    assert list(parts.columns) == ["item", *features.COMPONENT_COLUMNS]
    assert parts["item"].tolist() == table["item"].tolist()
    assert parts["S_full"].to_numpy() == pytest.approx(table["S_full"].to_numpy())
    # known parts: each block's coefficients times its orthogonal columns, and the noise column
    index = {name: j for j, name in enumerate(BETA)}
    for block, column in features.COMPONENT_OF_BLOCK.items():
        expected = sum(BETA[name] * z[:, index[name]] for name in features.BLOCKS[block])
        assert parts[column].to_numpy() == pytest.approx(expected, abs=1e-9)
        assert summary["component_sd_bits"][column] == pytest.approx(
            np.sqrt(sum(BETA[name] ** 2 for name in features.BLOCKS[block])))
    assert parts["S_resid"].to_numpy() == pytest.approx(NOISE * z[:, -1], abs=1e-9)
    assert summary["component_sd_bits"]["S_resid"] == pytest.approx(NOISE)
    assert summary["component_correlations"]["S_surface"]["S_syntax"] == 0.0
    assert summary["identity_max_abs_gap_bits"] < 1e-12

    for frame in (table, correlated):
        fit, parts, summary = features.decomposition_a(frame)
        total = fit.mean + parts["S_surface"] + parts["S_syntax"] + parts["S_semantic"] + parts["S_resid"]
        assert total.to_numpy() == pytest.approx(parts["S_full"].to_numpy(), abs=1e-12)
        assert np.abs(features.identity_gap(parts)).max() < 1e-12
        for column in ("S_surface", "S_syntax", "S_semantic", "S_resid"):
            assert abs(parts[column].mean()) < 1e-12
        assert np.abs(fit.z.T @ parts["S_resid"].to_numpy()).max() < 1e-9  # the residual is orthogonal to all
        assert parts["S_full_minus_syntax"].to_numpy() == pytest.approx((parts["S_full"] - parts["S_syntax"]).to_numpy())
        assert parts["S_full_minus_struct"].to_numpy() == pytest.approx(
            (parts["S_full"] - parts["S_syntax"] - parts["S_semantic"]).to_numpy())
        assert summary["component_correlations"]["S_resid"]["S_syntax"] == 0.0
        assert summary["component_correlations"]["S_full"]["S_full"] == 1.0
        assert summary["r2"] == pytest.approx(1.0 - parts["S_resid"].var() / parts["S_full"].var())


def test_identity_check_notices_a_changed_component_and_a_dropped_mean(exact):
    table, _ = exact
    fit, parts, _ = features.decomposition_a(table)
    features.check_identity(parts, fit.mean)
    assert features.identity_gap(parts, mean=0.0) == pytest.approx(np.full(N, INTERCEPT))
    changed = parts.copy()
    changed.loc[7, "S_syntax"] += 1e-6
    with pytest.raises(features.FeatureError, match=f"item {int(parts.loc[7, 'item'])}"):
        features.check_identity(changed, fit.mean)
    with pytest.raises(features.FeatureError, match="no semantic block"):
        features.components(features.block_regression(table, "S_full", {"surface": features.SURFACE,
                                                                        "syntactic": features.SYNTACTIC}))


# --- the rule for a missing semantic distance ---------------------------------------------------

def test_a_missing_semantic_distance_is_put_at_the_mean_and_the_target_stays_in(correlated):
    gone = [5, 77]
    table = correlated.copy()
    table.loc[gone, "semantic_distance"] = np.nan
    fit, parts, summary = features.decomposition_a(table)
    items = [int(i) for i in table.loc[gone, "item"]]
    assert fit.missing_items == {"semantic_distance": items}
    assert summary["set_to_mean"] == {"semantic_distance": {"n_targets": 2, "items": items}}
    assert summary["n_targets"] == N and len(parts) == N

    present = table["semantic_distance"].dropna()
    assert fit.centre[-1] == pytest.approx(present.mean()) and fit.scale[-1] == pytest.approx(present.std(ddof=1))
    assert np.array_equal(fit.z[gone, -1], [0.0, 0.0]) and abs(fit.z[:, -1].mean()) < 1e-12
    # the semantic term adds nothing for these targets; what the other blocks leave over stays in the residual
    assert parts.loc[gone, "S_semantic"].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-12)
    assert (parts.loc[gone, "S_resid"].abs() > 1e-3).all()

    # the same fit as with the mean of the present values written into the gaps
    filled = table.fillna({"semantic_distance": present.mean()})
    other_fit, other_parts, _ = features.decomposition_a(filled)
    assert fit.r2 == pytest.approx(other_fit.r2)
    assert fit.increments == pytest.approx(other_fit.increments)
    assert parts[features.COMPONENT_COLUMNS].to_numpy() == pytest.approx(
        other_parts[features.COMPONENT_COLUMNS].to_numpy(), abs=1e-9)
    assert fit.beta[:-1] == pytest.approx(other_fit.beta[:-1])
    assert fit.beta[-1] / fit.scale[-1] == pytest.approx(other_fit.beta[-1] / other_fit.scale[-1])


# --- reading the annotation and the surface variables ------------------------------------------

ANNOTATION_COLUMNS = ["sent_nr", "word_pos", "item", "n_tokens", "n_dependents", "head_distance", "depth", "closure",
                      "semantic_distance", "has_vector", "upos_code"]
ANNOTATION_TEXT = ("\t".join(ANNOTATION_COLUMNS) + "\n"
                   "1\t1\t101\t1\t0\t1\t2\t0\t\t1\t6\n"
                   "1\t2\t102\t1\t2\t0\t1\t0\t0.412500\t1\t8\n"
                   "1\t3\t103\t2\t0\t1\t3\t2\t0.730000\t1\t16\n"
                   "2\t1\t201\t1\t1\t1\t2\t0\t\t0\t11\n"
                   "2\t2\t202\t1\t0\t1\t2\t1\t\t1\t16\n"
                   "2\t3\t203\t1\t0\t2\t4\t3\t0.250000\t1\t8\n")


def write_annotation(folder: Path, text: str = ANNOTATION_TEXT, **entry) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "features.tsv").write_text(text, encoding="utf-8")
    record = {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "rows": text.count("\n") - 1,
              "columns": ANNOTATION_COLUMNS, **entry}
    (folder / "manifest.json").write_text(json.dumps({"files": {"features.tsv": record}}), encoding="utf-8")
    return folder


def test_read_annotation_checks_the_file_against_its_manifest(tmp_path):
    table, manifest = features.read_annotation(write_annotation(tmp_path / "good"))
    assert list(table.columns) == ANNOTATION_COLUMNS and len(table) == 6
    assert table["semantic_distance"].isna().tolist() == [True, False, False, True, True, False]
    assert manifest["files"]["features.tsv"]["rows"] == 6

    changed = write_annotation(tmp_path / "changed")
    (changed / "features.tsv").write_text(ANNOTATION_TEXT.replace("0.412500", "0.412501"), encoding="utf-8")
    with pytest.raises(features.FeatureError, match="does not match manifest.json"):
        features.read_annotation(changed)
    with pytest.raises(features.FeatureError, match="has 6 rows"):
        features.read_annotation(write_annotation(tmp_path / "rows", rows=7))
    with pytest.raises(features.FeatureError, match="records"):
        features.read_annotation(write_annotation(tmp_path / "columns", columns=ANNOTATION_COLUMNS[::-1]))
    with pytest.raises(features.FeatureError, match="lacks the columns"):
        features.read_annotation(write_annotation(tmp_path / "lacks", ANNOTATION_TEXT.replace("closure", "closing"),
                                                  columns=[c.replace("closure", "closing")
                                                           for c in ANNOTATION_COLUMNS]))
    with pytest.raises(features.FeatureError, match="not keyed by item"):
        features.read_annotation(write_annotation(tmp_path / "key", ANNOTATION_TEXT.replace("\t203\t", "\t204\t")))
    with pytest.raises(features.FeatureError, match="does not describe"):
        folder = write_annotation(tmp_path / "manifest")
        (folder / "manifest.json").write_text("{}", encoding="utf-8")
        features.read_annotation(folder)
    with pytest.raises(FileNotFoundError):
        features.read_annotation(tmp_path / "nothing")


def invented_trials() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two participants, six word tokens; there is no N400 column at all."""
    words = pd.DataFrame({"sent_nr": [1, 1, 1, 2, 2, 2], "word_pos": [1, 2, 3, 1, 2, 3],
                          "log_freq": [-3.5, -9.25, -12.0, -4.0, -8.5, -11.0], "nr_char": [3, 5, 8, 1, 4, 6],
                          "reject_word": [True, False, False, True, False, False]})
    words["item"] = 100 * words["sent_nr"] + words["word_pos"]
    trials = pd.concat([words.assign(subj_nr=1, reject_data=False), words.assign(subj_nr=2, reject_data=False)],
                       ignore_index=True)
    trials.loc[(trials["subj_nr"] == 1) & (trials["item"] == 102), "reject_data"] = True   # still a target
    trials.loc[trials["item"] == 203, "reject_data"] = True                                 # no trial left
    subjects = pd.DataFrame({"subj_nr": [1, 2], "experiment": ["EEG", "EEG"], "reject": [False, False]})
    return trials, subjects


def test_surface_table_takes_the_raw_columns_of_the_analysable_targets():
    trials, subjects = invented_trials()
    assert "N400" not in trials.columns
    surface = features.surface_table(trials, subjects)
    assert surface["item"].tolist() == [102, 103, 202]
    assert surface["log_freq"].tolist() == [-9.25, -12.0, -8.5] and surface["nr_char"].tolist() == [5, 8, 4]
    assert surface["word_pos"].tolist() == [2, 3, 2]
    differing = trials.copy()
    differing.loc[(differing["subj_nr"] == 2) & (differing["item"] == 103), "log_freq"] = -1.0
    with pytest.raises(ValueError, match="differs between the trials"):
        features.surface_table(differing, subjects)
    with pytest.raises(ValueError, match="missing surface values"):
        features.surface_table(trials.assign(log_freq=trials["log_freq"].where(trials["item"] != 202)), subjects)


def test_predictor_table_joins_the_annotation_by_item(tmp_path):
    trials, subjects = invented_trials()
    surface = features.surface_table(trials, subjects)
    annotation, _ = features.read_annotation(write_annotation(tmp_path))
    table = features.predictor_table(surface, annotation)
    assert list(table.columns) == ["item", "sent_nr", *features.PREDICTORS]
    assert table["item"].tolist() == [102, 103, 202]
    assert table["closure"].tolist() == [0.0, 2.0, 1.0] and table["log_freq"].tolist() == [-9.25, -12.0, -8.5]
    assert table["semantic_distance"].isna().tolist() == [False, False, True]
    assert table["semantic_distance"].iloc[1] == 0.73
    with pytest.raises(features.FeatureError, match=r"no annotation for the items \[202\]"):
        features.predictor_table(surface, annotation[annotation["item"] != 202])
    moved = annotation.assign(word_pos=annotation["word_pos"].where(annotation["item"] != 103, 4))
    with pytest.raises(features.FeatureError, match="word_pos differs"):
        features.predictor_table(surface, moved)


# --- the responses ------------------------------------------------------------------------

def test_full_surprisal_reads_the_full_pass_in_bits():
    rows = [(item, cond, 0, 1, 0, 1, lp - (0.5 if cond == "full_nobos" else 0.0), -0.3, -0.2)
            for item, lp in ((102, -2.0), (103, -3.5)) for cond in ("full", "full_nobos", "norm")]
    draws = pd.DataFrame(rows, columns=decompose.DRAW_COLUMNS)
    corrected = features.full_surprisal(draws)
    assert corrected.index.tolist() == [102, 103] and corrected.name == "S_full"
    assert corrected.to_numpy() == pytest.approx(np.array([2.0 - 0.1, 3.5 - 0.1]) / np.log(2.0))
    assert features.full_surprisal(draws, corrected=False).to_numpy() == pytest.approx(np.array([2.0, 3.5]) / np.log(2))
    with pytest.raises(ValueError, match="several full-pass rows"):
        features.full_surprisal(pd.concat([draws, draws.iloc[:1]]))
    with pytest.raises(ValueError, match="no rows of the full pass"):
        features.full_surprisal(draws[draws["cond"] != "full"])


def test_devarda_surprisal_keeps_the_single_token_words_in_bits():
    matched = pd.DataFrame({"item": [203, 102, 103], "s_GPT2": ["1.5", "2.0", "4.0"],
                            "is_multitoken_GPT2": ["0", "0", "1"]})
    values = features.devarda_surprisal(matched)
    assert values.index.tolist() == [102, 203]
    assert values.to_numpy() == pytest.approx(np.array([2.0, 1.5]) / np.log(2.0))


def test_attach_response_by_item():
    predictors = pd.DataFrame({"item": [102, 103, 202], "sent_nr": [1, 1, 2], "depth": [1.0, 2.0, 3.0]})
    values = pd.Series([7.0, 5.0, 6.0], index=[202, 102, 103])
    assert features.attach_response(predictors, values)["S_full"].tolist() == [5.0, 6.0, 7.0]
    partial = features.attach_response(predictors, pd.Series([4.0, 9.0], index=[103, 999]), "x", complete=False)
    assert partial["item"].tolist() == [103] and partial["x"].tolist() == [4.0]
    with pytest.raises(ValueError, match="1 targets have no value and 1 values belong to no target"):
        features.attach_response(predictors, pd.Series([4.0, 9.0, 1.0], index=[103, 999, 102]))
    with pytest.raises(ValueError, match="several values"):
        features.attach_response(predictors, pd.Series([4.0, 9.0], index=[103, 103]), complete=False)


# --- the bridge ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bridge_table(correlated):
    """I_order follows the syntactic block and I_bag does not; one semantic distance is missing."""
    rng = np.random.default_rng(23)
    table = correlated.drop(columns="S_full")
    z = (table[list(features.PREDICTORS)] - table[list(features.PREDICTORS)].mean()) / table[
        list(features.PREDICTORS)].std(ddof=1)
    table["I_order"] = 1.0 + 0.8 * z["depth"] - 0.6 * z["closure"] + 0.3 * z["log_freq"] + rng.normal(scale=0.7, size=N)
    table["I_bag"] = 2.0 + 0.9 * z["log_freq"] + 0.5 * z["semantic_distance"] + rng.normal(scale=0.7, size=N)
    table.loc[9, "semantic_distance"] = np.nan
    return table


def increments_by_hand(table: pd.DataFrame, rows: np.ndarray) -> float:
    """The difference of the syntactic increments on a sample of rows, with the missing-value rule written out."""
    sample = table.iloc[rows]
    sample = sample.fillna({"semantic_distance": sample["semantic_distance"].mean()})
    others = [n for n in features.PREDICTORS if n not in features.SYNTACTIC]
    order = by_hand(sample, features.PREDICTORS, "I_order")[2] - by_hand(sample, others, "I_order")[2]
    bag = by_hand(sample, features.PREDICTORS, "I_bag")[2] - by_hand(sample, others, "I_bag")[2]
    return order - bag


def test_sentence_bootstrap_keeps_the_rows_of_a_sentence_together():
    sent_nr = np.array([3, 3, 3, 5, 5, 8, 8, 8, 8, 9])
    samples = list(features.sentence_bootstrap(sent_nr, n_boot=50, seed=1))
    assert len(samples) == 50
    for rows in samples:
        times = np.bincount(rows, minlength=len(sent_nr))
        per_sentence = [set(times[sent_nr == s]) for s in (3, 5, 8, 9)]
        assert all(len(counts) == 1 for counts in per_sentence)      # every row of a sentence equally often
        assert sum(counts.pop() for counts in per_sentence) == 4        # as many sentences as there are
    assert len({len(rows) for rows in samples}) > 1                     # so the number of rows varies
    again = list(features.sentence_bootstrap(sent_nr, n_boot=50, seed=1))
    assert all(np.array_equal(a, b) for a, b in zip(samples, again, strict=True))
    other = list(features.sentence_bootstrap(sent_nr, n_boot=50, seed=2))
    assert not all(np.array_equal(a, b) for a, b in zip(samples, other, strict=True))


def test_bridge_difference_and_its_sentence_bootstrap_interval(bridge_table):
    result = features.bridge(bridge_table, n_boot=300, seed=4)
    everything = np.arange(N)
    assert result.block == "syntactic" and list(result.fits) == ["I_order", "I_bag"]
    assert result.difference == pytest.approx(increments_by_hand(bridge_table, everything))
    assert result.difference == pytest.approx(result.fits["I_order"].increments["syntactic"]
                                              - result.fits["I_bag"].increments["syntactic"])
    assert result.fits["I_order"].missing_items == {"semantic_distance": [int(bridge_table.loc[9, "item"])]}

    # every replicate repeats the whole procedure on the resampled sentences
    samples = list(features.sentence_bootstrap(bridge_table["sent_nr"], n_boot=300, seed=4))
    by_hand_replicates = [increments_by_hand(bridge_table, rows) for rows in samples]
    assert result.replicates == pytest.approx(by_hand_replicates, abs=1e-9)
    low, high = np.quantile(by_hand_replicates, [0.025, 0.975])
    assert (result.ci_low, result.ci_high) == pytest.approx((low, high), abs=1e-9)
    assert result.n_boot == 300 and result.seed == 4 and result.level == 0.95

    # the syntactic block matters for I_order only, and the interval says so
    assert result.fits["I_order"].increments["syntactic"] > 0.3 > 0.05 > result.fits["I_bag"].increments["syntactic"]
    assert 0 < result.ci_low < result.difference < result.ci_high

    # the other way round is the mirror image
    mirrored = features.bridge(bridge_table, responses=("I_bag", "I_order"), n_boot=300, seed=4)
    assert mirrored.difference == pytest.approx(-result.difference)
    assert (mirrored.ci_low, mirrored.ci_high) == pytest.approx((-result.ci_high, -result.ci_low))

    summary = json.loads(json.dumps(result.summary()))
    assert summary["increment_difference"]["estimate"] == pytest.approx(result.difference)
    assert summary["increment_difference"]["n_boot"] == 300 and summary["increment_difference"]["seed"] == 4
    assert set(summary["regressions"]) == {"I_order", "I_bag"}
    coefficients = result.coefficient_table()
    assert coefficients["response"].tolist() == ["I_order"] * 9 + ["I_bag"] * 9
    assert coefficients.columns[0] == "response" and coefficients["term"].tolist()[:2] == ["intercept", "log_freq"]


def test_bridge_defaults_are_fixed():
    assert features.N_BOOT == 2000 and features.BOOT_SEED == 20261110
    assert (features.BRIDGE_MIN_BAG_DRAWS, features.BRIDGE_MIN_CTRL_DRAWS) == (300, 500)


def invented_draws(n_bag: int, n_ctrl: int) -> pd.DataFrame:
    """Two targets; the draws of a condition are spread over two scored sequences with multiplicities."""
    rows = []
    for item in (102, 103):
        rows += [(item, cond, 0, 1, 0, 1, -2.0, -0.3, -0.2) for cond in ("full", "full_nobos", "norm")]
        rows += [(item, "bag", 0, n_bag - 7, 1, 1, -2.0, -0.3, -0.2), (item, "bag", 3, 7, 0, 1, -2.5, -0.3, -0.2)]
        rows += [(item, "ctrl", 0, 1, 0, 1, -4.0, -0.3, -0.2), (item, "ctrl", 1, n_ctrl - 1, 0, 1, -4.5, -0.3, -0.2)]
    return pd.DataFrame(rows, columns=decompose.DRAW_COLUMNS)


def test_bridge_is_refused_on_scores_with_too_few_draws():
    counts = features.draws_per_target(invented_draws(50, 20))
    assert counts.to_dict("list") == {"item": [102, 103], "bag": [50, 50], "ctrl": [20, 20]}
    with pytest.raises(features.FeatureError, match="50 bag and 20 control draws.*at least 300 and 500"):
        features.check_bridge_draws(invented_draws(50, 20))
    with pytest.raises(features.FeatureError, match="299 bag and 500 control"):
        features.check_bridge_draws(invented_draws(299, 500))
    with pytest.raises(features.FeatureError, match="300 bag and 499 control"):
        features.check_bridge_draws(invented_draws(300, 499))
    assert features.check_bridge_draws(invented_draws(300, 500)) == {"min_bag_draws": 300, "min_ctrl_draws": 500}
    one_short = invented_draws(300, 500)
    one_short = one_short[~((one_short["item"] == 103) & (one_short["cond"] == "ctrl"))]
    with pytest.raises(features.FeatureError, match="300 bag and 0 control"):
        features.check_bridge_draws(one_short)


# --- scripts/fit_bridge.py on a toy corpus scored with a toy model -----------------------------------

@pytest.fixture(scope="module")
def toy():
    """The toy corpus with its first-round design (50 bag and 20 control draws), bigram scores and invented predictors."""
    rows = [{"item": 100 * sent_nr + pos, "sent_nr": sent_nr, "word_pos": pos, "word": word}
            for sent_nr, sentence in enumerate(toylm.toy_corpus(), start=1)
            for pos, word in enumerate(sentence.split(), start=1)]
    tokens = pd.DataFrame(rows)
    last = tokens.groupby("sent_nr")["word_pos"].transform("max")
    analysable = tokens.loc[(tokens["word_pos"] > 1) & (tokens["word_pos"] < last), "item"]
    types = data.type_table(tokens, analysable)
    corpus = score.corpus_from_tokens(tokens, analysable, keep_case_ids=set(), type_id_of=data.type_id_map(types))
    bag = design.make_bag_draws(corpus.targets, m=50)
    ctrl = design.make_ctrl_draws(corpus.targets, tokens, m=20)
    draws = score.score_corpus(toylm.ToyLM("bigram", seed=5), corpus, bag, ctrl, batch_size=8, items_per_shard=7)
    rng = np.random.default_rng(31)
    predictors = corpus.targets[["item", "sent_nr"]].reset_index(drop=True)
    for name in features.PREDICTORS:
        predictors[name] = LOCATION[name] + SPREAD[name] * rng.normal(size=len(predictors))
    predictors.loc[3, "semantic_distance"] = np.nan
    return bag, ctrl, draws, predictors


@pytest.fixture
def bridge_script(toy, monkeypatch):
    bag, ctrl, draws, predictors = toy
    script = load_script("fit_bridge")
    manifest = {"model": "toy-bigram", "revision": None, "output": {"sha256": "0" * 64}}
    monkeypatch.setattr(script.score, "read_scores", lambda slug: (draws, manifest))
    monkeypatch.setattr(script.design, "read_design", lambda: (bag, ctrl, {}))
    monkeypatch.setattr(script, "load_predictors",
                        lambda: (predictors, {"files": {"features.tsv": {"sha256": "1" * 64}}}))
    return script


def test_fit_bridge_writes_nothing_from_first_round_scores(bridge_script, tmp_path, capsys):
    assert bridge_script.main(["toy-bigram", "--out", str(tmp_path / "out")]) == 1
    assert "50 bag and 20 control draws" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_fit_bridge_on_a_toy_corpus(bridge_script, toy, tmp_path, capsys, monkeypatch):
    bag, ctrl, draws, predictors = toy
    monkeypatch.setattr(features, "BRIDGE_MIN_BAG_DRAWS", 50)   # as if the toy design were the extended one
    monkeypatch.setattr(features, "BRIDGE_MIN_CTRL_DRAWS", 20)
    assert bridge_script.main(["toy-bigram", "--out", str(tmp_path)]) == 0
    assert "bridge (toy-bigram)" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bridge_toy-bigram_coefficients.tsv",
                                                          "bridge_toy-bigram_summary.json"]

    parts = decompose.summarise(draws, bag, ctrl).set_index("item")
    table = predictors.assign(I_order=parts["I_order"].reindex(predictors["item"]).to_numpy(),
                              I_bag=parts["I_bag"].reindex(predictors["item"]).to_numpy())
    expected = features.bridge(table)
    summary = json.loads((tmp_path / "bridge_toy-bigram_summary.json").read_text())
    assert summary["source"] == "toy-bigram" and summary["corrected"] is True
    assert (summary["min_bag_draws"], summary["min_ctrl_draws"]) == (50, 20)
    found = summary["increment_difference"]
    assert found["estimate"] == pytest.approx(expected.difference)
    assert (found["ci_low"], found["ci_high"]) == pytest.approx((expected.ci_low, expected.ci_high))
    assert found["n_boot"] == 2000 and found["seed"] == 20261110
    assert summary["regressions"]["I_bag"]["n_targets"] == len(predictors)
    assert summary["regressions"]["I_order"]["set_to_mean"]["semantic_distance"]["items"] == [
        int(predictors.loc[3, "item"])]
    written = pd.read_csv(tmp_path / "bridge_toy-bigram_coefficients.tsv", sep="\t")
    assert written["response"].tolist() == ["I_order"] * 9 + ["I_bag"] * 9
    assert written["estimate"].to_numpy() == pytest.approx(expected.coefficient_table()["estimate"].to_numpy(),
                                                           abs=1e-6)

    assert bridge_script.main(["toy-bigram", "--uncorrected", "--out", str(tmp_path)]) == 0
    uncorrected = json.loads((tmp_path / "bridge_toy-bigram_uncorrected_summary.json").read_text())
    assert uncorrected["corrected"] is False
    assert uncorrected["increment_difference"]["estimate"] != pytest.approx(found["estimate"])


# --- the committed results -------------------------------------------------------------------

def assert_same(found, committed, where=""):
    """Equal structure; numbers equal up to the last digits a different linear-algebra library may change."""
    if isinstance(committed, dict):
        assert isinstance(found, dict) and set(found) == set(committed), where
        for key in committed:
            assert_same(found[key], committed[key], f"{where}/{key}")
    elif isinstance(committed, list):
        assert isinstance(found, list) and len(found) == len(committed), where
        for i, (a, b) in enumerate(zip(found, committed, strict=True)):
            assert_same(a, b, f"{where}[{i}]")
    elif isinstance(committed, float):
        assert found == pytest.approx(committed, rel=1e-9, abs=1e-9), where
    else:
        assert found == committed, where


def assert_same_table(found: Path, committed: Path):
    a, b = pd.read_csv(found, sep="\t"), pd.read_csv(committed, sep="\t")
    assert list(a.columns) == list(b.columns) and len(a) == len(b), committed.name
    for column in b.columns:
        if pd.api.types.is_numeric_dtype(b[column]):
            # both files are rounded to six decimals
            assert np.allclose(a[column], b[column], rtol=0.0, atol=2e-6, equal_nan=True), (committed.name, column)
        else:
            assert a[column].fillna("").tolist() == b[column].fillna("").tolist(), (committed.name, column)


def test_the_eeg_table_is_read_without_its_n400_column(raw):
    blind = features.read_eeg_blind(raw)
    assert "N400" not in blind.columns and {"item", "log_freq", "nr_char", "word_pos"} <= set(blind.columns)
    predictors, manifest = features.read_predictors(raw)
    assert len(predictors) == 1_487 and list(predictors.columns) == ["item", "sent_nr", *features.PREDICTORS]
    assert predictors["sent_nr"].nunique() <= 205 and manifest["counts"]["n_words"] == 1_931
    assert int(predictors["semantic_distance"].isna().sum()) == manifest["counts"]["n_targets_without_semantic_distance"]
    assert not predictors[list(features.SURFACE + features.SYNTACTIC)].isna().any().any()


@pytest.mark.parametrize("source, n_targets, n_set_to_mean", [("devarda", 1_476, 0), ("gpt2", 1_487, 1)])
def test_committed_decomposition_a_results_match_a_recomputation(raw, tmp_path, capsys, source, n_targets,
                                                                 n_set_to_mean):
    committed = fetch.repo_root() / "results"
    names = [f"decompA_{source}_{suffix}" for suffix in ("coefficients.tsv", "summary.json", "components.tsv")]
    if not all((committed / name).is_file() for name in names):
        message = f"results/decompA_{source}_* have not been written; run `make decomp-a`"
        if os.environ.get("REQUIRE_DATA") == "1":
            pytest.fail(message)
        pytest.skip(message)
    script = load_script("fit_surprisal_features")
    assert script.main([source, "--out", str(tmp_path)]) == 0
    assert f"decomposition A ({source}): {n_targets} targets" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names)

    summary = json.loads((committed / names[1]).read_text())
    assert_same(json.loads((tmp_path / names[1]).read_text()), summary)
    assert_same_table(tmp_path / names[0], committed / names[0])
    assert_same_table(tmp_path / names[2], committed / names[2])

    assert summary["source"] == source and summary["n_targets"] == n_targets
    assert summary["n_analysable_targets"] == 1_487 and summary["n_predictors"] == 8
    assert summary["set_to_mean"]["semantic_distance"]["n_targets"] == n_set_to_mean
    assert 0 < summary["r2_increment_last"]["syntactic"] < summary["r2"] < 1
    assert 0 < summary["r2_increment_last"]["semantic"] < summary["r2"]
    if source == "devarda":
        slope = json.loads((committed / "checks" / "by_item_gpt2_slope.json").read_text())
        assert n_targets == slope["single_token_items"]["n_items"]   # the same targets as the earlier look
        assert summary["n_without_text_match"] + summary["n_multi_token"] == 1_487 - n_targets
    else:
        assert summary["corrected"] is True
        assert summary["scores_sha256"] == json.loads(
            (score.scores_dir(source) / score.MANIFEST_FILE).read_text())["output"]["sha256"]

    # the committed components are numbers by item, and they add up to the committed surprisal
    parts = pd.read_csv(committed / names[2], sep="\t")
    assert list(parts.columns) == ["item", *features.COMPONENT_COLUMNS] and len(parts) == n_targets
    assert parts["item"].is_unique and all(pd.api.types.is_numeric_dtype(parts[c]) for c in parts.columns)
    assert np.abs(features.identity_gap(parts, summary["mean_bits"])).max() < 5e-6
    coefficients = pd.read_csv(committed / names[0], sep="\t")
    assert coefficients["term"].tolist() == ["intercept", *features.PREDICTORS]
    for column, sd in summary["component_sd_bits"].items():
        assert parts[column].std(ddof=1) == pytest.approx(sd, abs=1e-5)


def test_a_missing_source_is_an_error_not_a_traceback(tmp_path, capsys):
    script = load_script("fit_surprisal_features")
    assert script.main(["no-such-model", "--out", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err and not list(tmp_path.iterdir())
    assert script.main(["devarda", "--uncorrected", "--out", str(tmp_path)]) == 1
    assert "no corrected and uncorrected version" in capsys.readouterr().err
    assert script.file_stem("gpt2") == "decompA_gpt2" and script.file_stem("gpt2", False) == "decompA_gpt2_uncorrected"
