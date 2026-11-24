---
name: nldbd-cuore-energy-regression
description: Reproducible energy-regression evaluation of a pretrained encoder (or any regressor) on CUORE-like bolometer pulses, extending the NLDBD validation harness (validation/, validation_regression/) without modifying it. Frozen split rule (official test file, seeded 90/10 of the train files), clean pulses only everywhere, nested 1/10/100 % label regimes, the frozen regression recipe (probe, full, scratch), peak-resolution headline (gain-corrected FWHM at a calibration line, or the resolution curve at Q_bb) with residual statistics as secondary, and integrity refusals. Use it whenever a model of CUORE-like pulses has to be fine-tuned for energy, scored, compared or reported.
---

# CUORE energy-regression skill, nldbd-cuore-energy-resolution 0.1.0-dev

This folder (`validation_cuore/`) is a third packet beside `validation/` (classification, nldbd-energy-matched-auc
v1.2) and `validation_regression/` (nldbd-energy-resolution 1.0.0-dev) in the nldbd_eval_skill root. It imports
both **read-only** and changes none of their files. One foundation-model module (`validation/fm_contract.md`) serves
all three packets.

**Status (2026-11-03).** The real CUORE-like dataset is not available yet. Its keV energy field, its calibration
lines and whether it has a channel field are unknown. They are `null` in `benchmark.json`, and every command refuses
to run until the fields it needs are filled in (section 7). Everything else is tested on synthetic files in the
CUORE layout.

## 1. Task

Predict each clean pulse's energy (keV) from its waveform. The encoder sees only the amplitude-normalised waveform.
The regression head also sees `log_scale` (log of the normalisation scale) and, if declared, the channel index. With
`log_scale`, the view is lossless: `exp(log_scale) * x = Waveform - offset` (tested). The predicted spectrum is scored
on its **physics resolution**, not on MSE.

## 2. Dataset card (`views.py`, `benchmark.json["datasets"]["cuore"]`)

| | |
|---|---|
| Files | `files.train` / `files.test` glob patterns under `NLDBD_CUORE_DATA` (or `NLDBD_DATA_ROOT/CUORE`), each sorted lexicographically and concatenated. Stand-in today: `cuoreTraining.h5` (9,000 rows), `cuoreTest.h5` (1,000 rows) in `/vast/pvenkata/vis224/CUORE` |
| Selection | **clean pulses only, in every split and every stage** (pretraining, labels, selection, test metric). Clean means `fields.clean == clean_value` (stand-in: `Labels == 0`). Pileup pulses are never used (user 2026-11-03) |
| Split | test = all rows of the test files. Train/validation = `default_rng(42).permutation` of all rows of the train files: the first `round(0.10 N)` rows are validation, the rest train. The clean selection is applied inside each split, so split membership does not depend on the label. Canonical order = permutation order (as in `readers/mjd.py`) |
| Target | `fields.energy_keV`, read as float64 (**TBD**). Training and selection events need E > 1 keV (the log is undefined below that) |
| Channel | `fields.channel` (**TBD**, optional). If set, `channels` lists every id; the head gets `c[channel]` (per-channel calibration start, as MJD's `c[detector]`). Otherwise one global (c, a), as for EXO-200 |
| `event_id` | `CUORE::<file>::row=<row>::id=<stored eventId>` |
| Model input | float32 `[B, 1, n_samples]` (stand-in: 10,000 samples, 1 ms, 2,500 pretrigger) |
| Normalisation | `file` (default): `(Waveform - normalizationOffset) / normalizationScale`, the data provider's stated equation (offset = mean of the first 2,500 samples; scale = max raw value - offset; checked on the real files). `max_abs`: MJD convention, divide by max \|x\| after baseline subtraction |
| Forbidden as input | energy, the clean/pileup label, `pulseFinder/*` (pulse counts and times are pileup proxies), event id, channel, the normalisation offset/scale/maximum (the scale reaches the head only as `log_scale`) |

The stand-in files have no energy field and their test file has no `Labels`, so the clean selection cannot be applied
to it. Nothing beyond the input checks runs on them.

## 3. Metrics (`score.py`, reusing `validation_regression/resolution.py` unchanged)

* **Headline: peak resolution.** A binned Poisson-likelihood fit of the predicted spectrum around each declared line
  (`peak_model`: gauss, gauss_step or gauss_tail_step). Neighbour lines from `known_lines_keV` are fitted with the same
  shape. The FWHM is divided by the **local gain**, the slope of E_pred against E_ref in the reference-energy
  sidebands, so a regressor cannot narrow a peak by compressing the energy scale around it. Two headline kinds:
  * `line`: the gain-corrected FWHM (keV) and sigma/E at the role-`headline` line;
  * `curve`: FWHM(E) = sqrt(a + bE + cE^2) through the reportable role-`curve` lines, evaluated at `at_keV`
    (130Te Q_bb = 2527.5 keV). It needs at least `min_lines` lines, one of them at or above `min_high_keV`.
* **Reportability gates** (`benchmark.json["gates"]`, copied from validation_regression): signal >= 300 events, fit
  converged, chi2/ndf < 3, |centroid - line| < 3 FWHM, local gain within 1 ± 0.2, and >= 50 events in each sideband.
  A failed gate makes the line "not reportable". It is never filled in with another value.
* **Secondary** (always reported, never the headline): computed over all clean test events. RMSE (keV) beside the
  constant-prediction floor, robust sigma of (E_pred - E_ref)/E_ref, median bias, residual FWHM (2.3548 × 1.4826 × MAD)
  beside its floor, and Pearson r.

**Test-split size matters.** With about 300 events per line and a few thousand clean test pulses, even the reference
energy is not reportable: the sidebands hold fewer than 50 continuum events. The 500 clean pulses of the stand-in
test file are far too few. Review the gates against the real test-split size before freezing.

## 4. Integrity (`evaluate.py`; each failure is a refusal, no metrics written)

* **I1**: the prediction `event_id` equals the evaluated table in canonical order.
* **I2**: no training id is an evaluated event.
* **I3**: every training id (labels, selection, **pretraining**) is a clean train or validation pulse. Pileup, test
  and unknown ids are refused. `finetune.py` applies I2/I3 to `--pretraining-ids` before it trains.

## 5. Protocol (`recipe.json` = `validation_regression/recipe.json` unchanged, plus a cuore selection entry; `finetune.py`)

* **Modes**: `probe` (frozen encoder, embeddings cached once), `full` (encoder lr 1e-4), `scratch` (same
  architecture, random weights, encoder lr 5e-4: the control).
* **Head**: `log E = c[ch] + a·log_scale + MLP([LayerNorm(pooled emb), standardised log_scale, channel emb(8)])`. c and
  a start at the least-squares amplitude calibration on the labeled events, and the MLP's last layer starts at zero.
* **Training**: Huber loss (delta 1) in units of 1 % relative error; AdamW (head lr 1e-3, wd 1e-4); 5 % warm-up then
  cosine; batch 128; fp32; at most 30 epochs; at least 3,000 steps (small label sets are cycled); early stopping with
  patience 4 on the loss over the validation selection subset (min(20,000, all clean validation pulses), seed 7).
* **Regimes**: `labeled_subset_positions(n_train, f, seed=42)`, f in {0.01, 0.1, 1.0}, nested, over the clean train table.
* **The test split is touched once**, after training.
* `tests/test_config.py` fails if the recipe drifts from validation_regression's.

## 6. Procedure

```bash
export NLDBD_EVAL_SKILL_ROOT=/ihome/pvenkata/vis224/nldbd_eval_skill   # only while this folder is standalone
export NLDBD_CUORE_DATA=/path/to/cuore_like_data                     # or NLDBD_DATA_ROOT/CUORE
export NLDBD_REGRESSION_RUNS=/path/to/runs_regression                # default <root>/runs_regression
python -m pytest validation_cuore/tests                              # ~1 min on CPU; must pass
python -m validation_cuore.baselines --label-fraction 0.1            # reference ceiling, constant floor, amplitude x gain
for f in 0.01 0.1 1.0; do for m in probe full scratch; do
  python -m validation_cuore.finetune --fm-module my_fm.py --name myfm --label-fraction $f --mode $m \
      --pretraining-ids pretraining_ids.npz
done; done
python -m validation_cuore.evaluate --split test --predictions <run>/predictions.npz --training-ids <run>/training_ids.npz
```

* **FM module**: the unchanged `validation/fm_contract.md`. `to_tensors("cuore", x)` receives the float32 array
  `[B, 1, n_samples]` (here `validation_cuore.finetune.pack` stacks the arrays itself, because `validation.finetune.pack`
  stacks only for mjd and exo200). `load_encoder("cuore", pretrained)` returns tokens `[B, N, D]` plus a mask, or an
  embedding `[B, D]`. Example: `tests/tiny_fm_cuore.py`.
* **Runs**: `runs_regression/<name>__<mode>/cuore/L<f>/s<seed>/` with `finetune.json`, `training_ids.npz`,
  `regressor.pt`, `predictions.npz` and `metrics.json` (the same layout as validation_regression).
* **Reporting checklist**: headline per regime and mode (`full - scratch` is what pretraining buys; `probe` is
  representation quality), non-reportable lines with their reasons, the secondary residual statistics beside their
  floors, the baselines as context only, the benchmark version and the filled `benchmark.json`, model description and
  parameter count, the pretraining events (all clean train/validation), and the seeds.

## 7. Before the first real run: fill in `benchmark.json["datasets"]["cuore"]`

`python -m validation_cuore.baselines --label-fraction 0.1` lists whatever is still missing. You need:

1. `files.train` / `files.test` patterns, and the field names (`waveform`, `event_id`, `offset`, `scale`, `clean`, `clean_value`).
2. `fields.energy_keV`: the calibrated keV energy.
3. `fields.channel` + `channels`, or leave both null.
4. `lines` (name, keV, `sigma_ref_keV` of the reference energy, role), `known_lines_keV`, `peak_model`, `window_sigma`,
   `min_window_keV`, `headline`.
5. Review `preprocessing` (`baseline_samples`, `normalization`) and `gates` against the real data.

Then bump `version`. Results from different versions are never mixed.

## 8. Merging into nldbd_eval_skill

Copy `validation_cuore/` into the nldbd_eval_skill root next to `validation/` and `validation_regression/`. No
existing file changes: the new packet has its own `benchmark.json` and `recipe.json` and only imports the other two.
Once it is merged, `NLDBD_EVAL_SKILL_ROOT` is unnecessary. Optionally add a line to the root `README.md`, and install
this file as `~/.claude/skills/nldbd-cuore-regression/SKILL.md`.

## 9. Files

```
validation_cuore/
  SKILL.md         this protocol
  benchmark.json   declaration: files, fields, split, preprocessing, lines, headline, gates (null = TBD)
  recipe.json      frozen regression recipe (validation_regression's + cuore selection entry)
  config.py        loads the declaration (NLDBD_CUORE_BENCHMARK overrides); require() refuses incomplete steps
  views.py         CUOREReader (reader contract) + CUORERegression (iter_regression with log_scale, detector)
  score.py         headline (line / curve) + secondary residual statistics
  evaluate.py      I1-I3 refusals + score -> metrics.json
  finetune.py      probe / full / scratch under the recipe -> predictions, metrics
  baselines.py     reference, constant, amplitude x gain
  tests/           synthetic CUORE-layout files, tiny FM module, 29 tests (config, views, metric, integrity, smoke)
```
