"""Metric self-tests on synthetic reference energies (no model), mirroring validation_regression/tests/test_metric.py:
reference reportable with gain 1; known smearing recovered; a compressed scale caught by the local gain; shuffled
predictions not reportable; curve headline; residual statistics (reference 0, constant = floor)."""
import numpy as np
import pytest

from validation_regression.resolution import FWHM_PER_SIGMA
from validation_cuore.score import score
from validation_cuore.tests.synthetic import LINES, energies, filled_benchmark

N = 40000


@pytest.fixture(scope="module")
def table():
    _, e_ref = energies(N, np.random.default_rng(3))
    return {"energy_keV": e_ref}


def test_reference_reportable_gain_one(table):
    m = score(table["energy_keV"], table, filled_benchmark())
    assert m["headline"]["reportable"], m["headline"]
    assert all(abs(r["local_gain"] - 1) < 1e-9 for r in m["lines"].values())
    assert abs(m["headline"]["value"] - FWHM_PER_SIGMA * 2.0) < 0.1 * FWHM_PER_SIGMA * 2.0
    s = m["secondary"]
    assert s["rmse_keV"] == 0 and s["residual_fwhm_keV"] == 0 and s["median_bias_keV"] == 0


@pytest.mark.parametrize("smear", [2.0, 6.0])
def test_smearing_recovered(table, smear):
    b = filled_benchmark(); e = table["energy_keV"]
    ref = score(e, table, b)["headline"]["value"]
    r = score(e + np.random.default_rng(5).normal(0, smear, len(e)), table, b)["headline"]
    expect = np.hypot(ref, FWHM_PER_SIGMA * smear)
    assert r["reportable"] and abs(r["value"] - expect) < 0.05 * expect + 3 * r["err"], (r, expect)


def test_compressed_scale_caught(table):
    e = table["energy_keV"].copy(); line = LINES[-1][1]
    near = np.abs(e - line) < 60; e[near] = line + 0.7 * (e[near] - line)
    r = score(e, table, filled_benchmark())["lines"][LINES[-1][0]]
    assert not r["reportable"] and abs(r["local_gain"] - 0.7) < 0.03, r["reasons"]


def test_shuffled_not_reportable(table):
    m = score(np.random.default_rng(0).permutation(table["energy_keV"]), table, filled_benchmark())
    assert not m["headline"]["reportable"]


def test_curve_headline(table):
    m = score(table["energy_keV"], table, filled_benchmark(headline="curve"))
    assert m["headline"]["reportable"] and m["headline"]["kind"] == "curve"
    assert abs(m["headline"]["value"] - FWHM_PER_SIGMA * 2.0) < 0.15 * FWHM_PER_SIGMA * 2.0


def test_constant_prediction_equals_floor(table):
    e = table["energy_keV"]; s = score(np.full(len(e), np.median(e)), table, filled_benchmark())["secondary"]
    assert abs(s["rmse_keV"] - s["rmse_constant_floor_keV"]) < 1e-9
    assert abs(s["residual_fwhm_keV"] - s["residual_fwhm_constant_floor_keV"]) < 1e-9
