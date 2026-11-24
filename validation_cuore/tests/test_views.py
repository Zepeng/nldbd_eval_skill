"""Reader/view: split rule, clean-only selection, losslessness of view + scale, channel mapping; and, when the real
files are present, that the data provider's stored normalisation fields match their stated definitions."""
import copy
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from validation_cuore.config import ConfigIncomplete, HERE, load_benchmark
from validation_cuore.views import get_view

REAL = Path(os.environ.get("NLDBD_CUORE_DATA", "/vast/pvenkata/vis224/CUORE"))


def _view(synth, **changes):
    b = copy.deepcopy(synth["benchmark"])
    for k, v in changes.items():
        b["datasets"]["cuore"]["preprocessing"][k] = v
    return get_view(root=synth["root"], benchmark=b)


def test_split_rule_and_clean_selection(synth):
    v = _view(synth); raw = synth["raw"]
    lab = np.concatenate([raw["synthTrain_0.h5"]["label"], raw["synthTrain_1.h5"]["label"]]); n = len(lab)
    perm = np.random.default_rng(42).permutation(n); n_val = int(round(0.1 * n))
    tr, va, te = v.table("train"), v.table("validation"), v.table("test")
    off = np.where(tr["file_index"] == 1, len(raw["synthTrain_0.h5"]["label"]), 0)
    assert np.array_equal(tr["row"] + off, perm[n_val:][lab[perm[n_val:]] == 0])          # canonical = permutation order
    offv = np.where(va["file_index"] == 1, len(raw["synthTrain_0.h5"]["label"]), 0)
    assert np.array_equal(va["row"] + offv, perm[:n_val][lab[perm[:n_val]] == 0])
    assert len(set(tr["event_id"]) & set(va["event_id"])) == 0
    assert len(tr["event_id"]) + len(va["event_id"]) == int((lab == 0).sum())
    assert np.array_equal(te["row"], np.flatnonzero(raw["synthTest.h5"]["label"] == 0))
    assert set(te["file"]) == {"synthTest.h5"} and not set(te["event_id"]) & set(tr["event_id"])
    assert te["event_id"][0].startswith("CUORE::synthTest.h5::row=")
    assert np.array_equal(te["energy_keV"], raw["synthTest.h5"]["energy"][te["row"]]) and te["energy_keV"].dtype == np.float64


@pytest.mark.parametrize("norm", ["file", "max_abs"])
def test_view_plus_scale_is_lossless(synth, norm):
    v = _view(synth, normalization=norm); t = v.table("test"); raw = synth["raw"]["synthTest.h5"]
    idx = np.random.default_rng(1).permutation(len(t["event_id"]))[:70]
    seen = 0
    for p, x, aux in v.iter_regression("test", batch_size=32, indices=idx, table=t):
        assert x.dtype == np.float32 and x.shape[1:] == (1, 1500)
        w = raw["w"][t["row"][p]]
        off = raw["off"][t["row"][p]] if norm == "file" else w[:, :500].mean(axis=1)
        back = np.exp(aux["log_scale"].astype(np.float64))[:, None] * x[:, 0, :].astype(np.float64)
        assert np.allclose(back, w - off[:, None], rtol=2e-6, atol=0.05 * np.abs(w - off[:, None]).max() * 1e-4 + 1e-2)
        assert np.array_equal(aux["detector"], t["detector"][p]); seen += len(p)
    assert seen == len(idx)


def test_channel_index_and_unknown_channel(synth):
    v = _view(synth); t = v.table("test"); raw = synth["raw"]["synthTest.h5"]
    assert np.array_equal(np.asarray([11, 23, 47])[t["detector"]], raw["channel"][t["row"]])
    b = copy.deepcopy(synth["benchmark"]); b["datasets"]["cuore"]["channels"] = [11, 23]
    with pytest.raises(ValueError, match="channel ids not in"):
        get_view(root=synth["root"], benchmark=b).table("test")


def test_no_channel_field_means_one_detector(synth):
    b = copy.deepcopy(synth["benchmark"]); b["datasets"]["cuore"]["fields"]["channel"] = None; b["datasets"]["cuore"]["channels"] = None
    t = get_view(root=synth["root"], benchmark=b).table("train")
    assert (t["detector"] == 0).all()


@pytest.mark.skipif(not (REAL / "cuoreTraining.h5").exists(), reason="real CUORE files not present")
def test_real_files_normalisation_fields_match_their_definitions():
    """cuore*.h5 attrs: offset = mean of the first 2500 samples, scale = max raw value - offset."""
    for name in ("cuoreTraining.h5", "cuoreTest.h5"):
        with h5py.File(REAL / name, "r") as f:
            w = f["Waveform"][:200]; off = f["normalizationOffset"][:200, 0]; sc = f["normalizationScale"][:200, 0]
            assert f.attrs["baselineSamples"] == 2500
        assert np.allclose(off, w[:, :2500].mean(axis=1), rtol=0, atol=1e-6)
        assert np.allclose(sc, w.max(axis=1) - off, rtol=0, atol=1e-6)


@pytest.mark.skipif(not (REAL / "cuoreTraining.h5").exists(), reason="real CUORE files not present")
def test_real_files_refused_until_energy_field_is_declared():
    spec = load_benchmark(HERE / "benchmark.json")["datasets"]["cuore"]
    if spec["fields"]["energy_keV"] is not None:
        pytest.skip("energy field declared")
    with pytest.raises(ConfigIncomplete):
        get_view(root=REAL, benchmark=load_benchmark(HERE / "benchmark.json")).table("train")
