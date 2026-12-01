#!/usr/bin/env python3
"""Train an energy regressor on a foundation model (validation/fm_contract.md, unchanged) under the frozen CUORE
regression recipe (recipe.json = validation_regression/recipe.json + a cuore selection entry) for one label regime,
predict the test split once, and evaluate it.

The training loop is the one of validation_regression/finetune.py (head, calibration start, loss, schedule, early
stopping, probe embedding cache), whose building blocks are imported unchanged; only the data view is CUORE's and the
research options (--raw-input, --scale-header, --train-window-keV, --resume) are not offered.

Output: $NLDBD_REGRESSION_RUNS (default <root>/runs_regression)/<name>__<mode>/cuore/L<fraction>/s<seed>/ with
finetune.json, training_ids.npz, regressor.pt, predictions.npz (test) and metrics.json.

Usage:
  python -m validation_cuore.finetune --fm-module my_fm.py --name myfm --label-fraction 0.1 --mode probe \
      [--seed 42] [--max-hours 3] [--pretraining-ids ids.npz]
The FM module receives dataset name "cuore" and a float32 array [B, 1, n_samples] in to_tensors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

import validation_cuore  # noqa: F401  (puts nldbd_eval_skill on sys.path when run standalone)
from validation.finetune import load_module  # noqa: E402
from validation.freeze_splits import labeled_subset_positions  # noqa: E402
from validation_regression.finetune import Regressor, calibration, collect, loss_fn, stream  # noqa: E402
from validation_cuore.config import DATASET, load_benchmark, load_recipe, require  # noqa: E402
from validation_cuore.evaluate import check_training_ids, evaluate, headline_line  # noqa: E402
from validation_cuore.views import get_view, n_detectors  # noqa: E402

RECIPE = load_recipe()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RAM_BUDGET_GB = float(os.environ.get("NLDBD_FINETUNE_RAM_GB", "8"))
RUNS = Path(os.environ.get("NLDBD_REGRESSION_RUNS", validation_cuore.ROOT / "runs_regression"))


def pack(fm, items):
    """Reader items -> encoder tensors on DEVICE (validation.finetune.pack stacks only for mjd/exo200)."""
    return [t.to(DEVICE) for t in fm.to_tensors(DATASET, np.stack(items))]


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    benchmark = load_benchmark(); spec = benchmark["datasets"][DATASET]
    require(spec, "table", "score")            # refuse before any training if the metric could not be computed
    fm, fm_sha = load_module(a.fm_module)
    view = get_view(benchmark=benchmark); n_det = n_detectors(spec)
    train_t = view.table("train"); val_t = view.table("validation")
    pos = labeled_subset_positions(len(train_t["event_id"]), a.label_fraction, benchmark["label_regimes"]["seed"])
    pos = pos[train_t["energy_keV"][pos] > 1.0]
    sel_cfg = RECIPE["selection_subset"]; n_sel = min(sel_cfg["events"][DATASET], len(val_t["event_id"]))
    spos = np.sort(np.random.default_rng(sel_cfg["seed"]).permutation(len(val_t["event_id"]))[:n_sel])
    spos = spos[val_t["energy_keV"][spos] > 1.0]
    if len(pos) < 2 or len(spos) < 2:
        sys.exit(f"[cuore] too few events: {len(pos)} labeled, {len(spos)} selection")
    run = RUNS / f"{a.name}__{a.mode}" / DATASET / f"L{a.label_fraction}" / f"s{a.seed}"; run.mkdir(parents=True, exist_ok=True)
    pre = np.load(a.pretraining_ids, allow_pickle=False)["event_id"].astype(str) if a.pretraining_ids else np.array([], dtype=str)
    check_training_ids(pre, view.table("test")["event_id"], np.concatenate([train_t["event_id"], val_t["event_id"]]))  # refuse before training
    np.savez_compressed(run / "training_ids.npz", event_id=np.unique(np.concatenate([train_t["event_id"][pos], val_t["event_id"][spos], pre])),
                        labeled_event_id=train_t["event_id"][pos])
    y_tr = np.log(train_t["energy_keV"][pos]).astype(np.float32); y_sel = np.log(val_t["energy_keV"][spos]).astype(np.float32)

    t0 = time.time()
    p64, x64, _ = next(view.iter_regression("train", indices=pos[:64], table=train_t))
    per = np.asarray(x64).nbytes / len(p64)
    in_memory = per * len(pos) <= RAM_BUDGET_GB * 1e9
    tr_items, tr_ls, tr_det = collect(view, "train", train_t, pos, keep_inputs=in_memory)
    sel_items, sel_ls, sel_det = collect(view, "validation", val_t, spos, keep_inputs=True)
    print(f"[cuore] {len(pos)} labeled events ({per * len(pos) / 1e9:.2f} GB, {'in memory' if in_memory else 'streamed'}), "
          f"{len(spos)} selection events; read in {time.time() - t0:.0f} s", flush=True)
    c0, a0 = calibration(tr_ls.astype(np.float64), tr_det, y_tr.astype(np.float64), n_det, True)
    ls_mean, ls_std = float(tr_ls.mean()), float(tr_ls.std() + 1e-6)

    encoder = fm.load_encoder(DATASET, pretrained=(a.mode != "scratch"))
    dim = fm.EMBED_DIM[DATASET] if isinstance(fm.EMBED_DIM, dict) else int(fm.EMBED_DIM)
    model = Regressor(encoder, dim, n_det, ls_mean, ls_std, c0, a0).to(DEVICE)
    opt_cfg = RECIPE["optimizer"]
    groups = [{"params": model.head_params(), "lr": opt_cfg["lr_head"]}]
    if a.mode == "probe":
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    else:
        groups.append({"params": model.encoder.parameters(), "lr": opt_cfg["lr_encoder_full"] if a.mode == "full" else opt_cfg["lr_encoder_scratch"]})
    opt = torch.optim.AdamW(groups, weight_decay=opt_cfg["weight_decay"], betas=tuple(opt_cfg["betas"]))
    bs = RECIPE["batch_size"]; steps_per_pass = math.ceil(len(pos) / bs)
    passes = max(1, math.ceil(RECIPE["min_steps"] / (RECIPE["early_stopping"]["patience"] * steps_per_pass)))
    planned = RECIPE["epochs_max"] * passes * steps_per_pass; warm = int(RECIPE["schedule"]["warmup_fraction"] * planned)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, planned - warm)))))
    rng = np.random.default_rng(a.seed)
    n_params = sum(p.numel() for p in model.parameters()); n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[cuore] {a.name}__{a.mode} L{a.label_fraction} s{a.seed}: {n_params} params ({n_train} trainable), "
          f"calibration start a={a0:.4f}, {passes} pass(es)/epoch", flush=True)

    T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=DEVICE)
    def embed_all(items):
        with torch.no_grad():
            return torch.cat([model.embed(pack(fm, items[s:s + 256])).float() for s in range(0, len(items), 256)])
    emb_tr = emb_sel = None
    if a.mode == "probe":
        t0 = time.time(); model.eval()
        if in_memory:
            emb_tr = embed_all(tr_items)
        else:
            e = torch.zeros(len(pos), dim, device=DEVICE); where = {p: i for i, p in enumerate(pos)}
            with torch.no_grad():
                for p_, x_, _ in view.iter_regression("train", batch_size=256, indices=pos, table=train_t):
                    e[[where[q] for q in p_]] = model.embed(pack(fm, list(x_))).float()
            emb_tr = e
        emb_sel = embed_all(sel_items); tr_items = None
        print(f"[cuore] probe: {len(emb_tr)} + {len(emb_sel)} embeddings cached in {time.time() - t0:.0f} s", flush=True)

    def selection_loss():
        model.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(spos), 256):
                ls_, dt_ = T(sel_ls[s:s + 256]), T(sel_det[s:s + 256], torch.long)
                emb = emb_sel[s:s + 256] if emb_sel is not None else model.embed(pack(fm, sel_items[s:s + 256]), ls_)
                out.append(model.from_embedding(emb, ls_, dt_).float())
        p = torch.cat(out); y = T(y_sel)
        rel = (p - y).cpu().numpy()
        return float(loss_fn(p, y)), float(1.482602 * np.median(np.abs(rel - np.median(rel)))), bool(torch.isfinite(p).all())

    def train_batches():
        if emb_tr is not None or in_memory:
            order = rng.permutation(len(pos))
            for s in range(0, len(order), bs):
                i = order[s:s + bs]
                x = emb_tr[i] if emb_tr is not None else [tr_items[k] for k in i]
                yield x, tr_ls[i], tr_det[i], y_tr[i]
        else:
            yield from stream(view, "train", train_t, pos, y_tr, bs, rng)

    best, best_state, bad, step, history, t_start, best_epoch, finished = float("inf"), None, 0, 0, [], time.time(), 0, False
    params = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(RECIPE["epochs_max"]):
        model.train()
        if a.mode == "probe":
            model.encoder.eval()
        t0 = time.time(); total = 0.0; n = 0
        for _ in range(passes):
            for x, ls_, dt_, y in train_batches():
                ls_, dt_, y = T(ls_), T(dt_, torch.long), T(y)
                pred = model.from_embedding(x, ls_, dt_) if emb_tr is not None else model(pack(fm, x), ls_, dt_)
                opt.zero_grad(); loss = loss_fn(pred, y); loss.backward()
                nn.utils.clip_grad_norm_(params, opt_cfg["gradient_clip_norm"]); opt.step(); sched.step()
                step += 1; total += float(loss.detach()) * len(y); n += len(y)
        v, rel_sigma, finite = selection_loss()
        if not finite:
            sys.exit(f"[cuore] non-finite predictions on the selection subset (epoch {epoch + 1})")
        history.append({"epoch": epoch + 1, "steps": step, "train_loss": total / n, "selection_loss": v,
                        "selection_rel_sigma": rel_sigma, "seconds": round(time.time() - t0, 1)})
        print(f"[cuore] epoch {epoch + 1} ({step} steps): loss {total / n:.4f} selection {v:.4f} "
              f"(robust rel. sigma {100 * rel_sigma:.3f} %) ({time.time() - t0:.0f} s)", flush=True)
        if v < best - RECIPE["early_stopping"]["min_delta"]:
            best, bad, best_epoch = v, 0, epoch + 1; best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        elif step >= RECIPE["min_steps"]:
            bad += 1
            if bad >= RECIPE["early_stopping"]["patience"]:
                print("[cuore] early stop", flush=True); finished = True
        if (time.time() - t_start) / 3600 > a.max_hours and not finished:
            print("[cuore] wall-clock cap reached", flush=True); finished = True
        if finished:
            break
    model.load_state_dict(best_state); model.eval(); torch.save(best_state, run / "regressor.pt")
    test_t = view.table("test"); e_pred = np.full(len(test_t["event_id"]), np.nan)
    with torch.no_grad():
        for p_, x_, aux in view.iter_regression("test", batch_size=256, table=test_t):
            e_pred[p_] = torch.exp(model(pack(fm, list(x_)), T(aux["log_scale"]), T(aux["detector"], torch.long))).double().cpu().numpy()
    np.savez_compressed(run / "predictions.npz", event_id=test_t["event_id"], energy_keV=e_pred)
    m = evaluate("test", run / "predictions.npz", run / "training_ids.npz", f"{a.name}__{a.mode}", view=view, benchmark=benchmark)
    (run / "metrics.json").write_text(json.dumps(m, indent=2, default=float) + "\n")
    (run / "finetune.json").write_text(json.dumps({
        "recipe_version": RECIPE["version"], "recipe": RECIPE, "benchmark": f"{benchmark['name']} {benchmark['version']}", "mode": a.mode,
        "name": a.name, "fm_module": str(a.fm_module), "fm_module_sha256": fm_sha, "fm_info": getattr(fm, "MODEL_INFO", None), "embed_dim": dim,
        "parameters": n_params, "trainable_parameters": n_train, "dataset": DATASET, "label_fraction": a.label_fraction, "seed": a.seed,
        "labeled_events": int(len(pos)), "selection_events": int(len(spos)), "calibration_start": {"a": a0, "c": list(map(float, c0))},
        "n_pretraining_ids": int(len(pre)), "history": history, "selected_epoch": best_epoch, "best_selection_loss": best,
        "hours": round((time.time() - t_start) / 3600, 3), "device": DEVICE,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2, default=str) + "\n")
    print(headline_line(m), flush=True)
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fm-module", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--label-fraction", type=float, required=True, choices=tuple(RECIPE["label_regimes"]))
    ap.add_argument("--mode", required=True, choices=("probe", "full", "scratch"))
    ap.add_argument("--seed", type=int, default=RECIPE["seeds"]["default"])
    ap.add_argument("--max-hours", type=float, default=RECIPE["wall_clock_cap_hours_default"])
    ap.add_argument("--pretraining-ids", type=Path, default=None,
                    help="npz with event_id: every event whose inputs pretraining used (clean train/validation pulses only)")
    main(ap.parse_args())
