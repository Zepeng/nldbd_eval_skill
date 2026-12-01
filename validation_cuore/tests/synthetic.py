"""Synthetic CUORE-layout files and a filled-in benchmark declaration for the tests.

The files mirror /vast/pvenkata/vis224/CUORE/cuore*.h5 (Waveform raw ADC with a negative baseline, eventId,
normalizationOffset/Scale/Maximum as (N, 1), Labels 0 = clean / 1 = pileup) and add the two fields the real
dataset is expected to carry: a keV energy (``energyKeV``) and a channel (``channel``). Pulses are
A (exp(-t/tau_d) - exp(-t/tau_r)) with A = gain[channel] x E_true; the reference energy is E_true smeared by the
reference resolution. Energies: Th-like lines on a flat continuum.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import h5py
import numpy as np

from validation_cuore.config import load_benchmark, HERE

N_SAMPLES, BASELINE, T0 = 1500, 500, 600
LINES = [("L600", 600.0), ("L1200", 1200.0), ("L2000", 2000.0), ("L2600", 2600.0)]
SIGMA_REF = 2.0                                  # keV, reference-energy resolution at every line
CHANNELS = [11, 23, 47]
GAINS = {11: 10.0, 23: 8.0, 47: 12.0}            # ADC per keV
OFFSETS = {11: -62000.0, 23: -71000.0, 47: -77000.0}


def energies(n, rng, line_fraction=0.6):
    """(E_true, E_ref) keV: line_fraction of events on the LINES (equal shares), the rest flat on 100-3000 keV."""
    on = rng.random(n) < line_fraction
    e = np.where(on, np.array([v for _, v in LINES])[rng.integers(0, len(LINES), n)], rng.uniform(100, 3000, n))
    return e, e + rng.normal(0, SIGMA_REF, n)


def pulse(t, t0, tau_r=20.0, tau_d=300.0):
    s = np.clip(t - t0, 0, None)
    p = np.exp(-s / tau_d) - np.exp(-s / tau_r)
    return p / p.max()


def write_file(path, n, rng, start_id, pileup_fraction=0.3, amplitude=False):
    t = np.arange(N_SAMPLES, dtype=np.float64)
    e_true, e_ref = energies(n, rng)
    ch = np.array(CHANNELS)[rng.integers(0, len(CHANNELS), n)]
    lab = (rng.random(n) < pileup_fraction).astype(np.int64)
    w = np.empty((n, N_SAMPLES))
    shape = pulse(t, T0)
    for i in range(n):
        amp = GAINS[ch[i]] * e_true[i]
        wi = OFFSETS[ch[i]] + amp * shape + rng.normal(0, 15.0, N_SAMPLES)
        if lab[i]:
            wi += GAINS[ch[i]] * rng.uniform(100, 2000) * pulse(t, T0 + rng.uniform(60, 600))
        w[i] = np.round(wi)
    off = w[:, :BASELINE].mean(axis=1, keepdims=True); mx = w.max(axis=1, keepdims=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("Waveform", data=w, compression="gzip")
        f.create_dataset("eventId", data=np.arange(start_id, start_id + n, dtype=np.int64))
        f.create_dataset("Labels", data=lab)
        f.create_dataset("normalizationOffset", data=off); f.create_dataset("normalizationMaximum", data=mx)
        f.create_dataset("normalizationScale", data=mx - off)
        if amplitude:   # amplitude proxy: regression target is the OF amplitude in ADC, no channel field
            f.create_dataset("amplitudeOF", data=np.array([GAINS[c] for c in ch]) * e_ref)
        else:
            f.create_dataset("energyKeV", data=e_ref); f.create_dataset("channel", data=ch)
        f.create_dataset("pulseFinder/nPulses", data=1 + lab)   # a label proxy that must never be read
    target = np.array([GAINS[c] for c in ch]) * e_ref if amplitude else e_ref
    return {"w": w, "off": off[:, 0], "scale": (mx - off)[:, 0], "label": lab, "energy": target, "channel": ch}


def filled_benchmark(headline="line", channel=True):
    b = copy.deepcopy(load_benchmark(HERE / "benchmark.json"))
    s = b["datasets"]["cuore"]
    s["files"] = {"train": ["synthTrain_*.h5"], "test": ["synthTest.h5"]}
    s["fields"]["energy_keV"] = "energyKeV"
    s["fields"]["channel"] = "channel" if channel else None
    s["channels"] = CHANNELS if channel else None
    s["preprocessing"]["baseline_samples"] = BASELINE
    s["peak_model"] = "gauss"; s["window_sigma"] = 8.0; s["min_window_keV"] = 6.0
    s["known_lines_keV"] = [v for _, v in LINES]
    s["lines"] = [{"name": n, "keV": v, "sigma_ref_keV": SIGMA_REF, "role": "curve"} for n, v in LINES]
    if headline == "line":
        s["lines"][-1]["role"] = "headline"
        s["headline"] = {"kind": "line", "line": LINES[-1][0]}
    else:
        s["headline"] = {"kind": "curve", "at_keV": 2527.515, "min_lines": 4, "min_high_keV": 1500.0}
    return b


def make_dataset(root: Path, n_train=(700, 600), n_test=500, seed=0, **kw):
    """Two train files + one test file under ``root``; writes root/benchmark.json and returns (benchmark, path, raw)."""
    rng = np.random.default_rng(seed); root.mkdir(parents=True, exist_ok=True); raw = {}
    sid = 0
    for k, n in enumerate(n_train):
        raw[f"synthTrain_{k}.h5"] = write_file(root / f"synthTrain_{k}.h5", n, rng, sid); sid += n
    raw["synthTest.h5"] = write_file(root / "synthTest.h5", n_test, rng, 100000)
    b = filled_benchmark(**kw)
    path = root / "benchmark.json"; path.write_text(json.dumps(b, indent=2))
    return b, path, raw


def amplitude_benchmark():
    """benchmark_amplitude.json with the synthetic file patterns: residual headline, target amplitudeOF in ADC."""
    b = copy.deepcopy(load_benchmark(HERE / "benchmark_amplitude.json"))
    s = b["datasets"]["cuore"]
    s["files"] = {"train": ["synthTrain_*.h5"], "test": ["synthTest.h5"]}
    s["preprocessing"]["baseline_samples"] = BASELINE
    return b


def make_amplitude_dataset(root: Path, n_train=(700, 600), n_test=500, seed=0):
    """Like make_dataset, but the files carry ``amplitudeOF`` (ADC) instead of ``energyKeV``/``channel``."""
    rng = np.random.default_rng(seed); root.mkdir(parents=True, exist_ok=True); raw = {}
    sid = 0
    for k, n in enumerate(n_train):
        raw[f"synthTrain_{k}.h5"] = write_file(root / f"synthTrain_{k}.h5", n, rng, sid, amplitude=True); sid += n
    raw["synthTest.h5"] = write_file(root / "synthTest.h5", n_test, rng, 100000, amplitude=True)
    b = amplitude_benchmark()
    path = root / "benchmark.json"; path.write_text(json.dumps(b, indent=2))
    return b, path, raw
