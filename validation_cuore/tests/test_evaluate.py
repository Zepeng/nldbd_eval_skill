"""Integrity refusals of the evaluator (I1 ids, I2 contamination, I3 clean train/validation only), the baselines,
and an end-to-end fine-tune smoke run (probe and scratch) with the tiny FM module on synthetic files."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pytest

from validation_cuore.evaluate import evaluate
from validation_cuore.views import get_view

TINY_FM = Path(__file__).with_name("tiny_fm_cuore.py")


def _write(tmp, t, train_ids, e=None):
    p = tmp / "predictions.npz"; ids = tmp / "training_ids.npz"
    np.savez_compressed(p, event_id=t["event_id"], energy_keV=t["energy_keV"] if e is None else e)
    np.savez_compressed(ids, event_id=np.asarray(train_ids, dtype=str))
    return p, ids


def test_valid_evaluation(synth_env, tmp_path):
    v = get_view(); t = v.table("test")
    p, ids = _write(tmp_path, t, v.table("train")["event_id"][:50])
    m = evaluate("test", p, ids)
    assert m["integrity"]["all_clean_train_validation"] and m["headline"]["name"].startswith("FWHM")


def test_I1_wrong_order_refused(synth_env, tmp_path):
    v = get_view(); t = dict(v.table("test")); t["event_id"] = t["event_id"][::-1]
    p, ids = _write(tmp_path, t, [])
    with pytest.raises(SystemExit, match="I1"):
        evaluate("test", p, ids)


def test_I2_test_id_in_training_refused(synth_env, tmp_path):
    t = get_view().table("test"); p, ids = _write(tmp_path, t, t["event_id"][:1])
    with pytest.raises(SystemExit, match="I2"):
        evaluate("test", p, ids)


def test_I3_pileup_or_unknown_refused(synth_env, tmp_path):
    with h5py.File(synth_env["root"] / "synthTrain_0.h5", "r") as f:
        r = int(np.flatnonzero(f["Labels"][()] == 1)[0]); sid = int(f["eventId"][r])
    pileup_id = f"CUORE::synthTrain_0.h5::row={r}::id={sid}"
    t = get_view().table("test")
    for bad in (pileup_id, "CUORE::nowhere.h5::row=0::id=0"):
        p, ids = _write(tmp_path, t, [bad])
        with pytest.raises(SystemExit, match="I3"):
            evaluate("test", p, ids)


def test_baselines(synth_env):
    from validation_cuore.baselines import main
    out = main(0.1, ["reference", "constant", "amplitude_gain"])
    assert out["reference"]["headline"]["reportable"] is not None
    assert out["reference"]["secondary"]["rmse_keV"] == 0
    amp = out["amplitude_gain"]["secondary"]; const = out["constant"]["secondary"]
    assert amp["rmse_keV"] < 0.2 * const["rmse_keV"]      # per-channel gain calibration explains the amplitude


@pytest.mark.parametrize("mode", ["probe", "scratch"])
def test_finetune_smoke(synth_env, mode):
    from validation_cuore import finetune
    a = argparse.Namespace(fm_module=str(TINY_FM), name="tiny", label_fraction=1.0, mode=mode, seed=42,
                           max_hours=1e-6, pretraining_ids=None)
    run = finetune.main(a)
    z = np.load(run / "predictions.npz")
    assert np.isfinite(z["energy_keV"]).all() and len(z["event_id"]) == len(get_view().table("test")["event_id"])
    for f in ("metrics.json", "finetune.json", "regressor.pt", "training_ids.npz"):
        assert (run / f).exists()


def test_finetune_refuses_pileup_pretraining_ids(synth_env, tmp_path):
    from validation_cuore import finetune
    with h5py.File(synth_env["root"] / "synthTrain_0.h5", "r") as f:
        r = int(np.flatnonzero(f["Labels"][()] == 1)[0]); sid = int(f["eventId"][r])
    pre = tmp_path / "pre.npz"; np.savez_compressed(pre, event_id=np.array([f"CUORE::synthTrain_0.h5::row={r}::id={sid}"]))
    a = argparse.Namespace(fm_module=str(TINY_FM), name="tiny_bad", label_fraction=1.0, mode="probe", seed=42,
                           max_hours=1e-6, pretraining_ids=pre)
    with pytest.raises(SystemExit, match="I3"):
        finetune.main(a)
