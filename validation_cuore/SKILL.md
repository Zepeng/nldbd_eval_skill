---
name: nldbd-cuore-energy-regression
description: Reproducible regression evaluation of a pretrained encoder (or any regressor) on CUORE-like bolometer pulses, extending the NLDBD validation harness (validation/, validation_regression/) without modifying it. Two evaluation paths share one protocol (frozen split rule, clean pulses only everywhere, nested 1/10/100 % label regimes, the frozen regression recipe with probe/full/scratch modes, integrity refusals). Path A, the amplitude proxy (benchmark_amplitude.json), runs today on prepared CUORE pulses: the target is an optimal-filter amplitude (ADC) and the headline is the robust relative residual sigma. Path B, energy regression (benchmark.json), is for the real keV dataset when it arrives: the headline is peak resolution (gain-corrected FWHM at a calibration line, or the resolution curve at Q_bb). Use it whenever a model of CUORE-like pulses has to be fine-tuned for amplitude or energy, scored, compared or reported.
---

# CUORE regression skill (nldbd-cuore-energy-resolution / nldbd-cuore-amplitude-proxy)

This folder (`validation_cuore/`) is a third packet beside `validation/` (classification, nldbd-energy-matched-auc
v1.2) and `validation_regression/` (nldbd-energy-resolution 1.0.0-dev) in the nldbd_eval_skill root. It imports
both **read-only** and changes none of their files. One foundation-model module (`validation/fm_contract.md`) serves
all three packets.

## 0. Two evaluation paths

|  | **Path A: amplitude proxy** (use now) | **Path B: energy regression** (future real data) |
|---|---|---|
| Declaration | `benchmark_amplitude.json`, selected with `NLDBD_CUORE_BENCHMARK` | `benchmark.json` (the default) |
| Benchmark id | `nldbd-cuore-amplitude-proxy 0.1.0-dev` | `nldbd-cuore-energy-resolution 0.1.0-dev` |
| Data | derived CUORE pulses in `/global/homes/v/vsharma2/CUORE_amplitude/` on NERSC Perlmutter (built 2026-12-01, section A.2) | the real CUORE-like dataset, **not available yet** |
| Target | `amplitudeOF`, an optimal-filter pulse amplitude, in ADC | calibrated energy in keV (field name TBD) |
| Headline | `residual`: robust relative residual sigma over all clean test pulses (section A.3) | peak resolution: gain-corrected FWHM at a line, or the curve at Q_bb (section B.2) |
| Gates | none on the headline | signal >= 300 events, sidebands >= 50, fit quality (section B.2) |
| Status | runnable; baselines in section A.5 | data commands refuse until `benchmark.json` is filled in (section B.1) |
| Runs folder | its own `NLDBD_REGRESSION_RUNS` (required; nothing enforces it, section A.1) | `NLDBD_REGRESSION_RUNS` or the default `<root>/runs_regression` |

**Which path?** Use Path A now to develop and compare models (pretrained vs scratch, probe vs full). Switch to Path B
when the real data arrives. Path A numbers measure agreement with the optimal-filter amplitude, not energy
resolution, so they do not carry over to Path B.

**Never mix results from the two paths.** Each `metrics.json` records its benchmark name and version, and the two
paths write runs with the same folder layout, so give Path A its own runs folder.

Sections 1-5 are shared by both paths. Section A is Path A only, section B is Path B only. Sections 6-7 cover
installing and the file list.

## 1. Task and inputs (both paths)

Predict each clean pulse's target (Path A: amplitude in ADC; Path B: energy in keV) from its waveform. The encoder sees
only the amplitude-normalised waveform. The regression head also sees `log_scale` (log of the normalisation scale)
and, if declared, the channel index. With `log_scale`, the view is lossless: `exp(log_scale) * x = Waveform - offset`
(tested).

| | |
|---|---|
| Files | `files.train` / `files.test` glob patterns under `NLDBD_CUORE_DATA` (or `NLDBD_DATA_ROOT/<folder>`), each sorted lexicographically and concatenated |
| Selection | **clean pulses only, in every split and every stage** (pretraining, labels, selection, test metric). Clean means `fields.clean == clean_value` (Path A: `Labels == 0`; Path B: as declared, the stand-in files use `Labels == 0`). Pileup pulses are never used (user 2026-11-03) |
| Split | test = all rows of the test files. Train/validation = `default_rng(42).permutation` of all rows of the train files: the first `round(0.10 N)` rows are validation, the rest train. The clean selection is applied inside each split, so split membership does not depend on the label. Canonical order = permutation order (as in `readers/mjd.py`) |
| Target | `fields.energy_keV`, read as float64 (the key keeps this name in both paths; Path A: `amplitudeOF`). Training and selection events need a target > 1 (the log is undefined below that) |
| Channel | `fields.channel` (optional). If set, `channels` lists every id; the head gets `c[channel]` (per-channel calibration start, as MJD's `c[detector]`). Otherwise one global (c, a), as for EXO-200. Path A has no channel field |
| `event_id` | `CUORE::<file>::row=<row>::id=<stored eventId>` |
| Model input | float32 `[B, 1, n_samples]` (CUORE files today: 10,000 samples at 1 ms per sample, 2,500 pretrigger) |
| Normalisation | `file` (default): `(Waveform - normalizationOffset) / normalizationScale`, the data provider's stated equation (offset = mean of the first 2,500 samples; scale = max raw value - offset; checked on the real files). `max_abs`: MJD convention, divide by max \|x\| after baseline subtraction |
| Forbidden as input | the target (energy or amplitude), the clean/pileup label, `pulseFinder/*` (pulse counts and times are pileup proxies), event id, channel, the normalisation offset/scale/maximum (the scale reaches the head only as `log_scale`) |

## 2. Integrity (both paths; `evaluate.py`; each failure is a refusal, no metrics written)

* **I1**: the prediction `event_id` equals the evaluated table in canonical order.
* **I2**: no training id is an evaluated event.
* **I3**: every training id (labels, selection, **pretraining**) is a clean train or validation pulse. Pileup, test
  and unknown ids are refused. `finetune.py` applies I2/I3 to `--pretraining-ids` before it trains.

## 3. Protocol (both paths; `recipe.json` = `validation_regression/recipe.json` unchanged, plus a cuore selection entry; `finetune.py`)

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

## 4. Secondary statistics (both paths; `score.py`)

Always reported, over all clean test events, beside the headline of the path: RMSE beside the constant-prediction
floor, robust sigma of (pred - ref)/ref, median bias, residual FWHM (2.3548 × 1.4826 × MAD) beside its floor, and
Pearson r. Metric keys keep their `_keV` names in both paths; `metrics.json["target_units"]` says whether the values
are keV or ADC, and the printed headline line carries the unit.

## 5. Running (both paths)

Run every command from the nldbd_eval_skill root, after setting the exports of your path (section A.1 or B.3).
`finetune.py` uses a GPU if one is visible (else CPU) and stops a run at `--max-hours` (default 3 h).

**Step 1: your FM module.** A Python file implementing the unchanged `validation/fm_contract.md`.
`to_tensors("cuore", x)` receives the float32 array `[B, 1, n_samples]` (here `validation_cuore.finetune.pack` stacks
the arrays itself, because `validation.finetune.pack` stacks only for mjd and exo200). `load_encoder("cuore",
pretrained)` returns tokens `[B, N, D]` plus a mask, or an embedding `[B, D]`. Working example:
`validation_cuore/tests/tiny_fm_cuore.py`. Below it is called `my_fm.py`.

**Step 2: your pretraining ids.** `pretraining_ids.npz` holds `event_id`: exactly the CUORE pulses your encoder saw
during pretraining, written in the path's id namespace (`CUORE::<file>::row=<row>::id=<eventId>`, the files of the
path's declaration). I2/I3 refuse the run if any of them is a test, pileup or unknown pulse, so ids from files outside
the declaration (for example the original stand-in files in Path A) are refused. If the encoder was pretrained on
all clean train and validation pulses of the path, with the path's exports set:
```python
import numpy as np
from validation_cuore.views import get_view
v = get_view()
np.savez("pretraining_ids.npz", event_id=np.concatenate([v.table("train")["event_id"], v.table("validation")["event_id"]]))
```
If it saw a subset, list that subset. If it saw no CUORE pulses at all (e.g. pretrained on another detector only),
omit `--pretraining-ids`.

**Step 3: check, baselines, fine-tune.**
```bash
python -m pytest validation_cuore/tests                              # ~1 min on CPU; must pass
python -m validation_cuore.baselines --label-fraction 0.1            # reference, constant, amplitude x gain
for f in 0.01 0.1 1.0; do for m in probe full scratch; do
  python -m validation_cuore.finetune --fm-module my_fm.py --name myfm --label-fraction $f --mode $m \
      --pretraining-ids pretraining_ids.npz                          # add --seed N for more seeds (default 42)
done; done
```
Each `finetune` run trains, predicts the test split once, evaluates it (I1-I3 and the metrics) and writes everything
to its run folder. `baselines` does the same for its three baselines.

**Step 4: read the results.**
* **Runs**: `$NLDBD_REGRESSION_RUNS/<name>__<mode>/cuore/L<f>/s<seed>/` (e.g. `myfm__full/cuore/L0.1/s42/`) with
  `finetune.json`, `training_ids.npz`, `regressor.pt`, `predictions.npz` and `metrics.json` (the same layout as
  validation_regression). Baselines: `$NLDBD_REGRESSION_RUNS/baseline_<kind>/cuore/L<f>/s42/`.
* **The number**: `metrics.json["headline"]` has `value`, `err`, `reportable` and `reasons` (`value` is `None` when
  not reportable); `metrics.json["secondary"]` has the secondary statistics; `metrics.json["benchmark"]` names the path.
* **Re-scoring** predictions made elsewhere (optional; the runs above are already evaluated):
  `python -m validation_cuore.evaluate --split test --predictions <run>/predictions.npz --training-ids <run>/training_ids.npz`.
* **Reporting checklist**: the path and benchmark id; headline per regime and mode (`full - scratch` is what
  pretraining buys; `probe` is representation quality); non-reportable headlines with their reasons; the secondary
  statistics beside their floors; the baselines (in Path A, `amplitude_gain` is the floor to beat); the declaration
  file used; model description and parameter count; the pretraining events; the seeds.

---

## A. Path A: amplitude proxy (`benchmark_amplitude.json`)

A proxy for energy regression until the real CUORE-like data exists. The target is a pulse amplitude in ADC. It
exercises the pipeline and the pretrained model, not the physics resolution.

### A.1 Select it

Three exports (no file in the packet changes):

```bash
export NLDBD_CUORE_BENCHMARK=$PWD/validation_cuore/benchmark_amplitude.json
export NLDBD_CUORE_DATA=/global/homes/v/vsharma2/CUORE_amplitude           # NERSC Perlmutter
export NLDBD_REGRESSION_RUNS=$SCRATCH/runs_regression_cuore_amp              # Path A's own runs folder
```

Equivalently, `export NLDBD_DATA_ROOT=/global/homes/v/vsharma2` instead of `NLDBD_CUORE_DATA` (the declaration's
`folder` is `CUORE_amplitude`). Then run section 5. Any Python environment with numpy, scipy, h5py and torch works;
the baseline runs on 2026-12-01 used `/ix/pvenkata/vis224/envs/pyT/bin/python` on Pitt CRC. Example headline line (the `amplitude_gain` baseline, as printed):

```
amplitude_gain  cuore: robust relative residual sigma = 0.324 +- 0.010 %; secondary: RMSE 37.49 ADC (floor 7025.1), rel. sigma 0.324 %
```

### A.2 Data (prepared outside the skill)

* **Files**: `/global/homes/v/vsharma2/CUORE_amplitude/` on NERSC Perlmutter holds `cuoreTraining_amp.h5`,
  `cuoreTest_amp.h5`, `of_filter.npz` and `build_report.json`. It is an rsync copy of the build folder on Pitt CRC
  (`/vast/pvenkata/vis224/CUORE_amplitude/`). To check a copy: `proxyFilterSha256` in both `.h5` files must equal the
  SHA-256 of `of_filter.npz`. Target field `amplitudeOF` (ADC); `Labels` (0 = clean) in both files; no
  channel field.
* **Build** (done on Pitt CRC; rebuilding is optional and reproduces the labels bit for bit): from the CUORE stand-in files (`/vast/pvenkata/vis224/CUORE/cuoreTraining.h5`, 9,000 rows, and
  `cuoreTest.h5`, 1,000 rows) by `scripts/make_cuore_amplitude_proxy.py` in the nldbd-fm checkout (nldbd-fm commits
  d017419, filter; d50d7bd, builder; branch `contrastive`; the earlier builder commits 6e7a4cc and 1e1ce31 are
  superseded). The builder needs the nldbd-fm package installed (`pip install -e .` in that checkout). Run from that
  checkout:
  ```bash
  python scripts/make_cuore_amplitude_proxy.py --src /vast/pvenkata/vis224/CUORE \
      --out /vast/pvenkata/vis224/CUORE_amplitude --n-move 1000
  ```
* **Label**: `amplitudeOF` is a frequency-domain optimal-filter amplitude. The template and the noise PSD come from the
  derived training file's clean pulses only. The delay search is +-25 samples. Also stored: `ofDelay`, `ofChi2`,
  `sourceFile`, `sourceRow`.
* **Provenance attributes** (both derived files): `proxySourceSha256`, `proxyGitCommit`, `proxyNMove`, `proxySeed`,
  `proxyMaxShift`, and `proxyFilterFile` / `proxyFilterSha256` (the file name and SHA-256 of the `of_filter.npz` that
  produced the labels). `build_report.json` has the build statistics.
* **The 1,000-pulse move.** The stand-in test file has only 500 clean pulses, too few for a useful headline error.
  (It has no `Labels` field; its attributes say its first 500 rows are clean and the rest pileup, and the builder
  writes that as `Labels`.) The
  builder moved 1,000 clean pulses (seed 42, uniform) from the training file to the test file. Derived training file:
  8,000 rows (3,500 clean, 4,500 pileup). Derived test file: 2,000 rows (1,500 clean = 500 original + 1,000 moved,
  500 pileup). The split rule of section 1 is unchanged: test = the test file; train/validation = the seeded 90/10
  split of the training file.
* **Important: pretraining contamination.** The original stand-in `cuoreTraining.h5` (Pitt CRC
  `/vast/pvenkata/vis224/CUORE/`, or any copy of it) still contains 1,000 of this path's 1,500 clean test pulses (they were moved into `cuoreTest_amp.h5`). Pretrain only on
  clean rows of `cuoreTraining_amp.h5`, never on the original training file, and always pass `--pretraining-ids`
  listing the pulses actually used (section 5, step 2), so that I3 checks them. I2 cannot catch this, because event ids are
  file-qualified.
* **Keep the derived files out of Path B's data folder.** Path B's `cuoreTraining*.h5` glob also matches
  `cuoreTraining_amp.h5`.

### A.3 Headline: robust relative residual sigma (`headline.kind = "residual"`)

No peak fit. The headline is the robust relative residual sigma, 1.4826 x MAD of (pred - ref)/ref over all clean test
pulses, with err = 1.166 x value / sqrt(N). It is not reportable if any prediction is non-finite (then the headline
`value` and `err` are `None`; the number stays in `secondary`). There are no gates on it. The spread is
median-centred, so a constant gain error (pred = k x ref) scores 0: check `median_bias_keV` and the RMSE in the
secondary statistics for scale errors.

### A.4 How to read it

* `reference` (the label itself) scores 0: the best possible value.
* `amplitude_gain` (amplitude x gain from `log_scale`, max - baseline) is the floor a model must beat: 0.324 % on the
  test split (section A.5). For reference, the raw max - baseline (gain 1, unfitted) matches the OF label to 0.474 %
  on the training file.
* `full - scratch` is what pretraining buys. `probe` is representation quality.
* The number measures agreement with the OF amplitude, not resolution.

### A.5 Baselines

`baselines --label-fraction 0.1`, run 2026-12-01 on the Pitt CRC copy of the same files; test split, 1,500 clean pulses; lower is better:

| baseline | robust relative residual sigma | RMSE (floor 7025.1 ADC) |
|---|---|---|
| `reference` | 0.000 +- 0.000 % | 0.00 ADC |
| `constant` | 54.872 +- 1.652 % | 6937.11 ADC |
| `amplitude_gain` | 0.324 +- 0.010 % | 37.49 ADC |

The RMSE floor is the test-split median predicted for every pulse; the `constant` baseline predicts the labeled-train
median, so its RMSE can fall slightly below the floor.

### A.6 Why the headline is a residual and not a peak width

The apparent peaks at about 10,200 and 28,400 ADC are clusters of several narrow sub-peaks. They are most likely the
same gamma lines in channels with different gains, and there is no channel field to confirm it. Measured on the
derived training file's clean pulses (3,500; count within +-60 ADC of the centre, robust sigma = 1.4826 x MAD):

| peak (ADC) | clean pulses within +-60 ADC | robust sigma (%) |
|---|---|---|
| 6,467 | 167 | 0.273 |
| 10,070 | 137 | 0.170 |
| 10,700 | 102 | 0.225 |
| 28,405 | 88 | 0.094 |
| 29,118 | 31 | 0.126 |

The largest count is 167, below Path B's 300-event signal gate, so a peak width would not be reportable.

### A.7 Limits

* The headline's statistical uncertainty on the test split is about 3 % of its value (1.166/sqrt(1500)).
* The 1 % label regime has about 31 labels (1 % of the 3,140 clean train pulses; 360 clean pulses are validation).
* It is agreement with the OF amplitude, not resolution. The OF label has its own error. That error sets no floor on
  the metric (`reference` scores 0), but it limits how physically meaningful very small values are.

---

## B. Path B: energy regression on the real data (`benchmark.json`)

**Status (2026-12-01).** The real CUORE-like dataset is not available yet. Its keV energy field, its calibration
lines and whether it has a channel field are unknown. They are `null` in `benchmark.json`, and every command refuses
to run until the fields it needs are filled in (section B.1). Path B is tested on synthetic files in the CUORE layout.
The predicted spectrum is scored on its **physics resolution**, not on MSE.

### B.1 Before the first real run: fill in `benchmark.json["datasets"]["cuore"]`

`python -m validation_cuore.baselines --label-fraction 0.1` lists whatever is still missing. You need:

1. `files.train` / `files.test` patterns, and the field names (`waveform`, `event_id`, `offset`, `scale`, `clean`, `clean_value`).
2. `fields.energy_keV`: the calibrated keV energy.
3. `fields.channel` + `channels`, or leave both null.
4. `lines` (name, keV, `sigma_ref_keV` of the reference energy, role), `known_lines_keV`, `peak_model`, `window_sigma`,
   `min_window_keV`, `headline`.
5. Review `preprocessing` (`baseline_samples`, `normalization`) and `gates` against the real data.

Worked examples of filled-in values: `validation_cuore/tests/synthetic.py::filled_benchmark` (both headline kinds) and
the MJD and EXO-200 entries of `validation_regression/benchmark.json`. `headline_options` in `benchmark.json`
lists the keys each headline kind needs. To try a filled-in copy without editing the shipped file, point
`NLDBD_CUORE_BENCHMARK` at it.

Then bump `version` (e.g. 0.1.0-dev -> 0.1.0). Results from different versions are never mixed.

The current file patterns point at the CUORE stand-in files (Pitt CRC `/vast/pvenkata/vis224/CUORE`: `cuoreTraining.h5`, 9,000
rows; `cuoreTest.h5`, 1,000 rows). They have no energy field and their test file has no `Labels`, so nothing beyond
the input checks runs on them in Path B.

**Lessons from Path A for the real data.** If the real files mix channels with different gains, a declared line will
be a cluster of per-channel peaks: declare `fields.channel` so the head gets a per-channel calibration, and check
the line widths per channel before choosing the headline line.

### B.2 Headline: peak resolution (`score.py`, reusing `validation_regression/resolution.py` unchanged)

* A binned Poisson-likelihood fit of the predicted spectrum around each declared line (`peak_model`: gauss,
  gauss_step or gauss_tail_step). Neighbour lines from `known_lines_keV` are fitted with the same shape. The FWHM is
  divided by the **local gain**, the slope of E_pred against E_ref in the reference-energy sidebands, so a regressor
  cannot narrow a peak by compressing the energy scale around it. Two headline kinds:
  * `line`: the gain-corrected FWHM (keV) and sigma/E at the role-`headline` line;
  * `curve`: FWHM(E) = sqrt(a + bE + cE^2) through the reportable role-`curve` lines, evaluated at `at_keV`
    (130Te Q_bb = 2527.5 keV). It needs at least `min_lines` lines, one of them at or above `min_high_keV`.
* **Reportability gates**: signal >= 300 events, chi2/ndf < 3, |centroid - line| < 3 FWHM, fit half-window >= 4 sigma, local
  gain within 1 ± 0.2 (`benchmark.json["gates"]`, copied from validation_regression), plus a converged fit and >= 50
  events in each sideband (fixed in `validation_regression/resolution.py`).
  A failed gate makes the line "not reportable". It is never filled in with another value.
* **Test-split size matters.** With about 300 events per line and a few thousand clean test pulses, even the reference
  energy is not reportable: the sidebands hold fewer than 50 continuum events. Review the gates against the real
  test-split size before freezing.

### B.3 Run it

```bash
unset NLDBD_CUORE_BENCHMARK                                          # benchmark.json (or point it at a filled copy)
export NLDBD_CUORE_DATA=/path/to/cuore_like_data                     # or NLDBD_DATA_ROOT/CUORE
export NLDBD_REGRESSION_RUNS=/path/to/runs_regression                # default <root>/runs_regression
```

Then run section 5. Report the filled `benchmark.json` with the results.

---

## 6. Installing

`validation_cuore/` lives in the nldbd_eval_skill root next to `validation/` and `validation_regression/`, which it
imports read-only; each path has its own declaration and shares `recipe.json`. A standalone copy elsewhere needs
`export NLDBD_EVAL_SKILL_ROOT=<nldbd_eval_skill checkout>` so those two packets can be imported. Optionally install
this file as `~/.claude/skills/nldbd-cuore-regression/SKILL.md`.

## 7. Files

```
validation_cuore/
  SKILL.md                  this protocol
  benchmark.json            Path B declaration: files, fields, split, preprocessing, lines, headline, gates (null = TBD)
  benchmark_amplitude.json  Path A declaration (residual headline, target amplitudeOF, ADC); select with NLDBD_CUORE_BENCHMARK
  recipe.json               frozen regression recipe (validation_regression's + cuore selection entry), both paths
  config.py                 loads the declaration (NLDBD_CUORE_BENCHMARK overrides); require() refuses incomplete steps
  views.py                  CUOREReader (reader contract) + CUORERegression (iter_regression with log_scale, detector)
  score.py                  headline (line / curve / residual) + secondary residual statistics
  evaluate.py               I1-I3 refusals + score -> metrics.json
  finetune.py               probe / full / scratch under the recipe -> predictions, metrics
  baselines.py              reference, constant, amplitude x gain
  tests/                    synthetic CUORE-layout files, tiny FM module, 35 tests (config, views, metric, integrity, smoke, amplitude path)
```
