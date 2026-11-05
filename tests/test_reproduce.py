"""scripts/reproduce_af2019.py: one network's row, the output files, resuming, and (marked slow)
one real network end to end."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from n400parts import data, lmm

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
COLUMN = "GRU_6470000_0_surprisal"


def import_script(name: str):
    """A script as a module. Importing it sets the BLAS thread variables, so os.environ is restored."""
    with mock.patch.dict(os.environ):
        sys.path.insert(0, str(SCRIPTS))
        try:
            return importlib.import_module(name)
        finally:
            sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def script():
    return import_script("reproduce_af2019")


@pytest.fixture(scope="module")
def mismatches():
    return import_script("check_af2019_mismatches")


def test_term_and_column_names(script):
    frame, _ = synthetic_frame(np.random.default_rng(0))
    assert script.TERMS == lmm.af_design(frame.assign(surp=frame["baseline"])).term_names
    assert script.theta_column("(1|subj_nr)") == "theta_subj_nr"
    assert script.theta_column("(0+surp|subj_nr)") == "theta_surp_subj_nr"
    assert script.theta_column("(1|item)") == "theta_item"
    assert len(script.COLUMNS) == 16 and script.COLUMNS[-2:] == ["seconds", "converged"]


# --- one network, on simulated data -----------------------------------------------

def synthetic_frame(rng, n_subj: int = 8, n_item: int = 40) -> tuple[pd.DataFrame, np.ndarray]:
    """Analysable rows in the shape prepare_eeg returns, and the raw surprisal of every item.
    The effect of surprisal varies by participant (mean -0.6, SD 0.4)."""
    item_ids = 100 * (np.arange(n_item) // 8 + 1) + np.arange(n_item) % 8 + 1
    item_index = np.tile(np.arange(n_item), n_subj)
    subj = np.repeat(np.arange(1, n_subj + 1), n_item)
    raw_surp = rng.gamma(2.0, 2.0, size=n_item)
    surp = (raw_surp - raw_surp.mean()) / raw_surp.std()
    frame = pd.DataFrame({
        "subj_nr": subj, "item": item_ids[item_index],
        "baseline": rng.normal(size=subj.size),
        "log_freq": rng.normal(size=n_item)[item_index],
        "nr_char": rng.normal(size=n_item)[item_index],
        "word_pos": rng.normal(size=n_item)[item_index],
    })
    slope = -0.6 + rng.normal(scale=0.4, size=n_subj)
    frame["N400"] = (slope[subj - 1] * surp[item_index] + 0.3 * frame["baseline"] - 0.2 * frame["log_freq"]
                     + rng.normal(scale=0.5, size=n_subj)[subj - 1] + rng.normal(scale=0.3, size=n_item)[item_index]
                     + rng.normal(size=subj.size))
    return frame, raw_surp


@pytest.fixture(scope="module")
def synthetic(script):
    rng = np.random.default_rng(2026)
    frame, raw_surp = synthetic_frame(rng)
    items = frame.drop_duplicates("item")["item"].to_numpy()
    surprisal = pd.DataFrame({"item": items, COLUMN: raw_surp})
    published = pd.DataFrame({"rep": [1], "epoch": [9], "rnntype": ["GRU"], "chi2": [12.5], "b_surp": [-0.35],
                              "z_surp": [-4.2], "avsurp": [4.0], "column": [COLUMN]})
    base = lmm.LinearMixedModel.from_design(lmm.af_design(frame, surprisal=False)).fit()
    script.set_state(frame, surprisal, published, dict(zip(base.term_names, base.theta)), base.deviance)
    return frame, surprisal, base, published


def test_fit_network_row(script, synthetic):
    frame, surprisal, base, _ = synthetic
    row, details = script.fit_network(data.Network("GRU", 9, 1))
    assert (row["rnntype"], row["epoch"], row["rep"]) == ("GRU", 9, 1)
    assert (details["rnntype"], details["epoch"], details["rep"]) == ("GRU", 9, 1)
    assert set(row) == set(script.COLUMNS) and set(details) == set(script.FIT_COLUMNS)
    # the kept fit is the better of the two starts, and chi2 is the drop in deviance from the baseline
    assert details["deviance"] == min(details["deviance_warm"], details["deviance_cold"])
    assert row["chi2_rep"] == base.deviance - details["deviance"]
    assert row["chi2_rep"] > 10  # surprisal has a clear effect in these data
    for name, published in (("chi2", 12.5), ("b", -0.35), ("z", -4.2)):
        assert row[f"{name}_pub"] == published
        assert row[f"d_{name}"] == row[f"{name}_rep"] - published
    # b and z of surprisal, from an independent fit of the same model
    joined, avsurp = data.attach_surprisal(frame, surprisal, COLUMN)
    fit = lmm.LinearMixedModel.from_design(lmm.af_design(joined)).fit()
    assert row["b_rep"] == pytest.approx(fit.coef("surp"), abs=1e-6)
    assert row["z_rep"] == pytest.approx(fit.zvalue("surp"), abs=1e-5)
    assert row["b_rep"] < 0 and row["z_rep"] < -3
    assert row["avsurp_rep"] == avsurp and row["avsurp_pub"] == 4.0
    assert row["converged"] is True and details["max_abs_gradient"] <= 1e-2
    theta = [details[script.theta_column(t)] for t in script.TERMS]
    assert lmm.LinearMixedModel.from_design(lmm.af_design(joined)).deviance(theta) == pytest.approx(
        details["deviance"], abs=1e-8)


def test_fit_network_keeps_the_better_start(script, synthetic, monkeypatch):
    real_fit = lmm.LinearMixedModel.fit

    def warm_start_stops_early(self, theta0=None, **kwargs):
        fit = real_fit(self, theta0, **kwargs)
        if theta0 is not None:
            fit.deviance += 1.0  # as if the warm start had stopped well short of the optimum
        return fit

    monkeypatch.setattr(lmm.LinearMixedModel, "fit", warm_start_stops_early)
    _, details = script.fit_network(data.Network("GRU", 9, 1))
    assert details["kept"] == "cold" and details["deviance"] == details["deviance_cold"]
    assert details["deviance_warm"] - details["deviance_cold"] == pytest.approx(1.0, abs=1e-6)


# --- the output files -----------------------------------------------------------

def fake_row(script, net: data.Network, converged: bool = True) -> tuple[dict, dict]:
    value = 10.0 * net.epoch + net.rep + 0.123456789
    row = {col: 0.0 for col in script.COLUMNS}
    row.update(rnntype=net.rnntype, epoch=net.epoch, rep=net.rep, chi2_pub=value, chi2_rep=value + 1e-7,
               d_chi2=1e-7, seconds=1.5, converged=converged)
    details = {col: 0.25 for col in script.FIT_COLUMNS}
    details.update(rnntype=net.rnntype, epoch=net.epoch, rep=net.rep, deviance=1000.0 - value - 1e-7,
                   deviance_warm=1000.0 - value - 1e-7, deviance_cold=1000.0 - value, kept="warm", rounds=2)
    return row, details


def test_rows_round_trip_sorted(script, tmp_path):
    nets = [data.Network("LSTM", 1, 1), data.Network("SRN", 9, 2), data.Network("GRU", 2, 6),
            data.Network("SRN", 1, 3)]
    rows = [fake_row(script, net, converged=net.rnntype != "GRU") for net in nets]
    out, fits = tmp_path / "out.tsv", tmp_path / "fits.tsv"
    script.write_table(out, pd.DataFrame([r for r, _ in rows]), script.COLUMNS)
    script.write_table(fits, pd.DataFrame([d for _, d in rows]), script.FIT_COLUMNS)
    lines = out.read_text().splitlines()
    assert lines[0].split("\t") == script.COLUMNS
    table = script.read_table(out, script.COLUMNS)
    assert script.net_keys(table) == [("SRN", 1, 3), ("SRN", 9, 2), ("GRU", 2, 6), ("LSTM", 1, 1)]
    assert table["converged"].tolist() == [True, True, False, True]
    assert table["chi2_rep"].tolist() == pytest.approx([r["chi2_rep"] for r in (rows[3][0], rows[1][0],
                                                                                 rows[2][0], rows[0][0])], rel=1e-9)
    details = script.read_table(fits, script.FIT_COLUMNS)
    assert details["kept"].tolist() == ["warm"] * 4
    # deviances are written with every digit
    assert details["deviance"].tolist() == [d["deviance"] for d in (rows[3][1], rows[1][1], rows[2][1], rows[0][1])]


def test_read_table_repairs_what_an_interrupted_run_leaves(script, tmp_path):
    out = tmp_path / "out.tsv"
    assert script.read_table(out).empty  # missing
    out.write_text("")
    assert script.read_table(out).empty  # empty
    header = "\t".join(script.COLUMNS) + "\n"
    out.write_text(header)
    table = script.read_table(out)  # the header alone
    assert table.empty and list(table.columns) == script.COLUMNS
    first = script.format_row(fake_row(script, data.Network("SRN", 1, 1))[0])
    second = script.format_row(fake_row(script, data.Network("GRU", 1, 1))[0])
    # a second header (earlier code wrote one when resuming), a blank line, and a last line cut short
    out.write_text(header + first + header + "\n" + second + second[:25])
    table = script.read_table(out)
    assert script.net_keys(table) == [("SRN", 1, 1), ("GRU", 1, 1)]
    out.write_text("something else\n" + first)
    with pytest.raises(SystemExit, match="expected header"):
        script.read_table(out)


class FakeBaseline:
    """What main() uses of the baseline fit."""

    deviance, converged, nobs, sigma2 = 1000.0, True, 10, 1.0
    term_names, theta = ["(1|subj_nr)"], np.array([0.5])
    xnames, beta, gradient = ["(Intercept)"], np.array([0.0]), np.zeros(1)


@pytest.fixture
def stubbed(script, monkeypatch):
    """main() without data or fits: every 'fit' is recorded and returns fake_row."""
    calls = []
    failing = set()

    def fake_fit(net):
        calls.append(tuple(net))
        if tuple(net) in failing:
            raise RuntimeError("no luck")
        return fake_row(script, net)

    monkeypatch.setattr(script.fetch, "verify", lambda source, dest: None)
    monkeypatch.setattr(script.data, "prepare_eeg", lambda raw=None: None)
    monkeypatch.setattr(script, "fit_baseline", lambda frame: (FakeBaseline(), 0.1))
    monkeypatch.setattr(script, "init_worker", lambda *args: None)
    monkeypatch.setattr(script, "fit_network", fake_fit)
    return calls, failing


def run(script, out: Path, *nets: str, extra=()) -> int:
    return script.main(["--nets", ",".join(nets), "--workers", "0", "--out", str(out), *extra])


def test_resume(script, stubbed, tmp_path):
    calls, failing = stubbed
    out = tmp_path / "af2019_reproduction.tsv"
    fits = tmp_path / script.FITS_NAME
    header = "\t".join(script.COLUMNS) + "\n"
    out.write_text(header)  # the header alone, as left by a run stopped before its first fit
    assert run(script, out, "GRU_1000_0_surprisal", "SRN_3000_1_surprisal") == 0
    assert out.read_text().count(header) == 1 and len(out.read_text().splitlines()) == 3
    assert len(fits.read_text().splitlines()) == 3
    assert (tmp_path / script.BASELINE_NAME).exists()
    assert script.net_keys(script.read_table(out)) == [("SRN", 2, 2), ("GRU", 1, 1)]

    # only the new network is fitted on the next run
    calls.clear()
    assert run(script, out, "GRU_1000_0_surprisal", "SRN_3000_1_surprisal", "LSTM_1000_0_surprisal") == 0
    assert calls == [("LSTM", 1, 1)]

    # a row cut short is fitted again; a failure is reported and left out
    with open(out, "a") as fh:
        fh.write(script.format_row(fake_row(script, data.Network("GRU", 9, 6))[0])[:30])
    failing.add(("SRN", 9, 1))
    calls.clear()
    assert run(script, out, "GRU_6470000_5_surprisal", "SRN_6470000_0_surprisal") == 1
    assert sorted(calls) == [("GRU", 9, 6), ("SRN", 9, 1)]
    table, details = script.load_outputs(out, repair=False)
    assert len(table) == len(details) == 4 and ("SRN", 9, 1) not in script.net_keys(table)

    # a row without details (here the last one, LSTM epoch 1 rep 1) is fitted again
    fits.write_text("".join(fits.read_text().splitlines(keepends=True)[:-1]))
    calls.clear()
    failing.clear()
    assert run(script, out, "LSTM_1000_0_surprisal", "GRU_6470000_5_surprisal") == 0
    assert calls == [("LSTM", 1, 1)]
    table, details = script.load_outputs(out, repair=False)
    assert script.net_keys(table) == script.net_keys(details) == [("SRN", 2, 2), ("GRU", 1, 1), ("GRU", 9, 6),
                                                                   ("LSTM", 1, 1)]

    # the summary changes nothing
    before = out.read_bytes(), fits.read_bytes()
    assert script.main(["--summary", "--out", str(out)]) == 0
    assert (out.read_bytes(), fits.read_bytes()) == before


def test_resume_refuses_an_unknown_or_different_baseline(script, stubbed, tmp_path):
    out = tmp_path / "af2019_reproduction.tsv"
    assert run(script, out, "GRU_1000_0_surprisal") == 0
    baseline = tmp_path / script.BASELINE_NAME
    stored = json.loads(baseline.read_text())
    baseline.write_text(json.dumps({**stored, "deviance": stored["deviance"] + 0.01}))
    with pytest.raises(SystemExit, match="differs from the stored"):
        run(script, out, "GRU_1000_1_surprisal")
    baseline.unlink()
    with pytest.raises(SystemExit, match="missing"):
        run(script, out, "GRU_1000_1_surprisal")


def test_data_are_verified_before_fitting(script, tmp_path):
    empty = tmp_path / "raw"
    empty.mkdir()
    out = tmp_path / "af2019_reproduction.tsv"
    assert script.main(["--nets", COLUMN, "--workers", "0", "--out", str(out), "--raw-dir", str(empty)]) == 1
    assert not out.exists()


# --- end to end ------------------------------------------------------------------

@pytest.mark.slow
def test_one_network_end_to_end(script, raw, tmp_path, monkeypatch):
    """GRU epoch 9 rep 1 in a worker process, starting from a file that holds only the header."""
    monkeypatch.syspath_prepend(str(SCRIPTS))  # so that the worker process can import the script
    out = tmp_path / "af2019_reproduction.tsv"
    out.write_text("\t".join(script.COLUMNS) + "\n")
    args = ["--nets", COLUMN, "--workers", "1", "--out", str(out), "--raw-dir", str(raw)]
    assert script.main(args) == 0
    lines = out.read_text().splitlines()
    assert lines[0].split("\t") == script.COLUMNS and len(lines) == 2
    row = script.read_table(out).iloc[0]
    assert (row.rnntype, row.epoch, row.rep) == ("GRU", 9, 1)
    assert abs(row.chi2_rep - 40.38988) < 0.05 and abs(row.b_rep - -0.243821) < 0.001
    assert abs(row.z_rep - -5.852409) < 0.01 and row.converged
    assert abs(row.chi2_pub - 40.38988) < 1e-5
    assert row.d_chi2 == pytest.approx(row.chi2_rep - row.chi2_pub, abs=1e-7)
    details = script.read_table(out.with_name(script.FITS_NAME), script.FIT_COLUMNS).iloc[0]
    baseline = json.loads(out.with_name(script.BASELINE_NAME).read_text())
    assert row.chi2_rep == pytest.approx(baseline["deviance"] - details.deviance, abs=1e-6)
    assert abs(details.deviance_warm - details.deviance_cold) < 1e-6
    # nothing left to do on a second run
    before = out.read_bytes()
    assert script.main(args) == 0
    assert out.read_bytes() == before


# --- scripts/check_af2019_mismatches.py ------------------------------------------------

def test_mismatched_networks_are_chosen_from_the_table(mismatches):
    table = pd.DataFrame({"rnntype": ["SRN", "SRN", "GRU", "LSTM"], "epoch": [1, 9, 6, 5], "rep": [3, 5, 5, 1],
                          "d_chi2": [0.08, 0.0013, 0.0018, -2e-5], "d_b": [-6e-4, 4e-5, 3e-5, 1e-6],
                          "d_z": [-0.03, 0.015, -0.008, 1e-5]})
    chosen = mismatches.select(table, 1e-3, None)
    assert chosen == [(data.Network("SRN", 1, 3), "outside tolerance"),
                      (data.Network("SRN", 9, 5), "outside tolerance"),
                      (data.Network("GRU", 6, 5), "|d chi2| >= 0.001")]
    assert mismatches.select(table, 1e-2, [data.Network("LSTM", 5, 1)]) == [(data.Network("LSTM", 5, 1), "chosen")]


def test_published_ml_and_zero_variance_fits_are_compared(mismatches, script, synthetic):
    frame, surprisal, base, published = synthetic
    net = data.Network("GRU", 9, 1)
    rows = mismatches.compare(net, "chosen", frame, surprisal, published.set_index("column"), base)
    assert [r["fit"] for r in rows] == ["published", "ml", "zero"]
    pub, ml, zero = rows
    assert all((r["rnntype"], r["epoch"], r["rep"], r["reason"]) == ("GRU", 9, 1, "chosen") for r in rows)
    assert set(pub) == set(mismatches.COLUMNS)
    # the published deviance follows from chi2; the d columns are differences from the published values
    assert pub["deviance_minus_ml"] == pytest.approx(ml["chi2"] - pub["chi2"], abs=1e-8)
    assert pub["d_chi2"] == pub["d_b"] == pub["d_z"] == 0 and np.isnan(pub["theta_surp"])
    assert ml["deviance_minus_ml"] == 0 and ml["d_z"] == ml["z"] - pub["z"]
    # the same ML fit as reproduce_af2019.py
    row, _ = script.fit_network(net)
    assert ml["chi2"] == pytest.approx(row["chi2_rep"], abs=1e-6)
    assert ml["z"] == pytest.approx(row["z_rep"], abs=1e-5)
    assert ml["theta_surp"] > 0.1  # these data have a real by-participant surprisal slope...
    # ...so holding its variance at zero costs deviance, and changes b and z
    assert zero["theta_surp"] == 0 and zero["deviance_minus_ml"] > 1.0
    assert zero["chi2"] == pytest.approx(ml["chi2"] - zero["deviance_minus_ml"], abs=1e-8)
    joined, _ = data.attach_surprisal(frame, surprisal, COLUMN)
    no_slope = lmm.LinearMixedModel.from_design(lmm.af_design(joined, surprisal_slope=False)).fit()
    assert zero["chi2"] == pytest.approx(base.deviance - no_slope.deviance, abs=1e-6)
    assert zero["b"] == pytest.approx(no_slope.coef("surp"), abs=1e-6)
    assert zero["z"] == pytest.approx(no_slope.zvalue("surp"), abs=1e-5)
    assert abs(zero["z"] - ml["z"]) > 0.1
