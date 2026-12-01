"""The amplitude-proxy declaration (benchmark_amplitude.json): complete, residual (regression) headline, ADC units in
the strings, and an end-to-end smoke run; the energy declaration is untouched."""
import argparse
from pathlib import Path

import numpy as np
import pytest

from validation_cuore.config import HERE, load_benchmark, missing, target_units
from validation_cuore.evaluate import evaluate, headline_line
from validation_cuore.tests.synthetic import make_amplitude_dataset
from validation_cuore.views import get_view

TINY_FM = Path(__file__).with_name("tiny_fm_cuore.py")


@pytest.fixture(scope="module")
def amp(tmp_path_factory):
    root = tmp_path_factory.mktemp("cuore_amp")
    b, path, raw = make_amplitude_dataset(root, n_test=3000)   # ~2100 clean test pulses: sigma estimate good to ~3 %
    return {"root": root, "benchmark": b, "path": path, "raw": raw}


@pytest.fixture
def amp_env(amp, monkeypatch, tmp_path):
    monkeypatch.setenv("NLDBD_CUORE_BENCHMARK", str(amp["path"]))
    monkeypatch.setenv("NLDBD_CUORE_DATA", str(amp["root"]))
    monkeypatch.setenv("NLDBD_REGRESSION_RUNS", str(tmp_path / "runs_regression"))
    return amp


def _evaluate(tmp, e_pred_fn):
    v = get_view(); t = v.table("test")
    p = tmp / "predictions.npz"; ids = tmp / "training_ids.npz"
    np.savez_compressed(p, event_id=t["event_id"], energy_keV=e_pred_fn(t["energy_keV"]))
    np.savez_compressed(ids, event_id=v.table("train")["event_id"][:20])
    return evaluate("test", p, ids)


def test_amplitude_declaration_complete():
    spec = load_benchmark(HERE / "benchmark_amplitude.json")["datasets"]["cuore"]
    for s in ("table", "score"):
        assert missing(spec, s) == []
    assert spec["headline"]["kind"] == "residual" and target_units(spec) == "ADC"
    assert spec["fields"]["energy_keV"] == "amplitudeOF" and spec["fields"]["channel"] is None


def test_energy_declaration_untouched():
    spec = load_benchmark(HERE / "benchmark.json")["datasets"]["cuore"]
    assert spec["fields"]["energy_keV"] is None and "target_units" not in spec
    assert any("lines" in m for m in missing(spec, "score"))
    assert target_units(spec) == "keV"


def test_residual_headline_value(amp_env, tmp_path):
    m = _evaluate(tmp_path, lambda e: e)           # perfect predictions first
    assert m["headline"]["value"] == 0 and m["headline"]["reportable"] is True
    rng = np.random.default_rng(1)
    m = _evaluate(tmp_path, lambda e: e * (1 + 0.01 * rng.standard_normal(len(e))))
    h = m["headline"]
    assert h["kind"] == "residual" and h["reportable"] is True and m["lines"] == {}
    assert h["value"] == m["secondary"]["relative_residual_sigma"]
    assert abs(h["value"] - 0.01) < 0.001   # within 10 %
    assert h["err"] == pytest.approx(1.166 * h["value"] / np.sqrt(m["secondary"]["n"]))
    assert m["target_units"] == "ADC"


def test_residual_nonfinite_not_reportable(amp_env, tmp_path):
    def with_nan(e):
        e = e.copy(); e[3] = np.nan
        return e
    m = _evaluate(tmp_path, with_nan)
    h = m["headline"]
    assert h["reportable"] is False and any("non-finite" in r for r in h["reasons"])
    assert h["value"] is None and h["err"] is None
    s = headline_line(m)
    assert "not reportable" in s and f"{h['name']} =" not in s
    assert s.split("; secondary:")[0].count("%") == 0  # no %-formatted headline value


def test_units_in_strings(amp_env, tmp_path):
    rng = np.random.default_rng(2)
    m = _evaluate(tmp_path, lambda e: e * (1 + 0.01 * rng.standard_normal(len(e))))
    s = headline_line(m)
    assert "%" in s and "ADC" in s and "keV" not in s


def test_amplitude_smoke_probe(amp_env):
    from validation_cuore import finetune
    import json
    a = argparse.Namespace(fm_module=str(TINY_FM), name="tiny", label_fraction=1.0, mode="probe", seed=42,
                           max_hours=1e-6, pretraining_ids=None)
    run = finetune.main(a)
    m = json.loads((run / "metrics.json").read_text())
    assert m["benchmark"].startswith("nldbd-cuore-amplitude-proxy") and m["headline"]["kind"] == "residual"
    assert np.isfinite(np.load(run / "predictions.npz")["energy_keV"]).all()
