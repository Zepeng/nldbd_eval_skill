#!/usr/bin/env python3
"""Simple reference fits on the CUORE test split (context, never the comparison):
* reference: E_pred = E_ref (the ceiling; local gain exactly 1);
* constant: E_pred = median labeled E_ref (the floor);
* amplitude_gain: log E = c[channel] + a log_scale, least squares on the labeled subset (the regression head's
  calibration start, validation_regression.finetune.calibration).

Output: $NLDBD_REGRESSION_RUNS/baseline_<kind>/cuore/L<fraction>/s<seed>/{predictions.npz,training_ids.npz,metrics.json}.
Usage: python -m validation_cuore.baselines --label-fraction 0.1 [--kinds reference constant amplitude_gain]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import validation_cuore  # noqa: F401
from validation.freeze_splits import labeled_subset_positions
from validation_regression.finetune import calibration
from validation_cuore.config import DATASET, load_benchmark, require
from validation_cuore.evaluate import evaluate, headline_line
from validation_cuore.views import get_view, n_detectors

KINDS = ("reference", "constant", "amplitude_gain")


def log_scale_and_det(view, split, table, positions=None):
    pos = np.arange(len(table["event_id"])) if positions is None else np.asarray(positions)
    where = {p: i for i, p in enumerate(pos)}; ls = np.zeros(len(pos)); det = np.zeros(len(pos), np.int64)
    for p, _, aux in view.iter_regression(split, indices=pos, table=table):
        idx = [where[q] for q in p]; ls[idx] = aux["log_scale"]; det[idx] = aux["detector"]
    return ls, det


def main(label_fraction, kinds, seed=42, runs=None):
    benchmark = load_benchmark(); spec = benchmark["datasets"][DATASET]; require(spec, "table", "score")
    runs = Path(runs or os.environ.get("NLDBD_REGRESSION_RUNS", validation_cuore.ROOT / "runs_regression"))
    view = get_view(benchmark=benchmark); train_t = view.table("train"); test_t = view.table("test")
    pos = labeled_subset_positions(len(train_t["event_id"]), label_fraction, benchmark["label_regimes"]["seed"])
    pos = pos[train_t["energy_keV"][pos] > 1.0]
    out = {}
    for kind in kinds:
        e_ref = test_t["energy_keV"]
        if kind == "reference":
            e_pred, used = e_ref.copy(), np.array([], dtype=str)
        elif kind == "constant":
            e_pred, used = np.full(len(e_ref), np.median(train_t["energy_keV"][pos])), train_t["event_id"][pos]
        elif kind == "amplitude_gain":
            ls, det = log_scale_and_det(view, "train", train_t, pos)
            c, a = calibration(ls, det, np.log(train_t["energy_keV"][pos]), n_detectors(spec), True)
            ls_t, det_t = log_scale_and_det(view, "test", test_t)
            e_pred, used = np.exp(c[det_t] + a * ls_t), train_t["event_id"][pos]
        else:
            raise ValueError(kind)
        run = runs / f"baseline_{kind}" / DATASET / f"L{label_fraction}" / f"s{seed}"; run.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run / "predictions.npz", event_id=test_t["event_id"], energy_keV=e_pred)
        np.savez_compressed(run / "training_ids.npz", event_id=np.asarray(used, dtype=str), labeled_event_id=np.asarray(used, dtype=str))
        m = evaluate("test", run / "predictions.npz", run / "training_ids.npz", f"baseline_{kind}", view=view, benchmark=benchmark)
        (run / "metrics.json").write_text(json.dumps(m, indent=2, default=float) + "\n")
        print(f"{kind:15s} {headline_line(m)}", flush=True)
        out[kind] = m
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-fraction", type=float, required=True, choices=(0.01, 0.1, 1.0))
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    a = ap.parse_args()
    main(a.label_fraction, a.kinds)
