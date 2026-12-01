#!/usr/bin/env python3
"""Evaluate predicted energies of the CUORE test (or validation) split (nldbd-cuore-energy-resolution).

Input: predictions.npz with ``event_id`` (the split's table in canonical order, all clean events) and ``energy_keV``
(predicted); training_ids.npz with ``event_id`` (every event whose inputs or energies were used in ANY training step,
including pretraining and selection). Integrity, each a refusal (no metrics written):
* I1 ids: prediction ids equal the evaluated table in canonical order;
* I2 no contamination: no training id is an evaluated event;
* I3 clean only: every training id is a CLEAN train or validation pulse (pileup pulses and unknown ids are refused:
  user 2026-11-03, clean pulses only everywhere, pretraining included).
Output: metrics.json beside the predictions (or --output).

Usage: python -m validation_cuore.evaluate --split test --predictions run/predictions.npz \
           --training-ids run/training_ids.npz [--model NAME] [--output DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import validation_cuore  # noqa: F401  (puts nldbd_eval_skill on sys.path when run standalone)
from validation_cuore.config import DATASET, benchmark_path, load_benchmark
from validation_cuore.score import score
from validation_cuore.views import get_view


def check_training_ids(used, evaluated_ids, allowed_ids):
    used = np.asarray(used).astype(str)
    overlap = int(np.isin(evaluated_ids, used).sum())
    if overlap:
        raise SystemExit(f"I2: {overlap} evaluated events appear in the training ids: not a valid evaluation")
    outside = used[~np.isin(used, allowed_ids)]
    if len(outside):
        raise SystemExit(f"I3: {len(outside)} training ids are not clean train/validation pulses "
                         f"(pileup, test, or unknown), e.g. {outside[:3].tolist()}")
    return {"n_training_ids": int(len(used)), "overlap_with_split": 0, "all_clean_train_validation": True}


def evaluate(split, pred_file, training_ids, model=None, view=None, benchmark=None):
    benchmark = benchmark or load_benchmark()
    view = view or get_view(benchmark=benchmark)
    t = view.table(split)
    z = np.load(pred_file, allow_pickle=False)
    ids, e = z["event_id"].astype(str), z["energy_keV"].astype(np.float64)
    if not np.array_equal(ids, t["event_id"]):
        raise SystemExit(f"I1: {pred_file}: event_id must be the cuore {split} table in canonical order ({len(t['event_id'])} events)")
    integrity = {"ids_match_split": True, "training_ids": str(training_ids)}
    if training_ids is None:
        raise SystemExit("training ids are required (I2/I3); pass --training-ids")
    allowed = np.concatenate([view.table("train")["event_id"], view.table("validation")["event_id"]])
    if split == "validation":
        allowed = view.table("train")["event_id"]
    integrity.update(check_training_ids(np.load(training_ids, allow_pickle=False)["event_id"], t["event_id"], allowed))
    m = score(e, t, benchmark)
    m.update({"benchmark": f"{benchmark['name']} {benchmark['version']}", "benchmark_file": str(benchmark_path()),
              "split": split, "model": model, "predictions": str(pred_file),
              "predictions_sha256": hashlib.sha256(Path(pred_file).read_bytes()).hexdigest(), "integrity": integrity,
              "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return m


def headline_line(m):
    h = m["headline"]; s = m["secondary"]; u = m.get("target_units", "keV")
    sec = f"; secondary: RMSE {s['rmse_keV']:.2f} {u} (floor {s['rmse_constant_floor_keV']:.1f}), rel. sigma {100 * s['relative_residual_sigma']:.3f} %"
    if not h.get("reportable") or h.get("value") is None:
        return f"{DATASET}: {h['name']} not reportable {h.get('reasons', '')}{sec}"
    if h.get("kind") == "residual":
        return f"{DATASET}: {h['name']} = {100 * h['value']:.3f} +- {100 * h['err']:.3f} %{sec}"
    return f"{DATASET}: {h['name']} = {h['value']:.3f} +- {h['err']:.3f}{sec}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=("validation", "test"))
    ap.add_argument("--predictions", required=True, type=Path); ap.add_argument("--training-ids", required=True, type=Path)
    ap.add_argument("--model"); ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    m = evaluate(a.split, a.predictions, a.training_ids, a.model)
    out = (a.output or a.predictions.parent) / "metrics.json"
    out.write_text(json.dumps(m, indent=2, default=float) + "\n")
    print(headline_line(m)); print(f"wrote {out}")
