"""Score predicted energies of the CUORE test split against the reference energies (benchmark.json definitions).

Headline: peak resolution, with ``fit_line`` / ``resolution_curve`` of validation_regression/resolution.py unchanged
(binned Poisson fit, gain correction from the sidebands, reportability gates):
* ``headline.kind = line``  -> gain-corrected FWHM (keV) and sigma/E at the role-headline line;
* ``headline.kind = curve`` -> FWHM(E) = sqrt(a + b E + c E^2) through the reportable role-curve lines, at ``at_keV``;
* ``headline.kind = residual`` (amplitude proxy) -> the robust relative residual sigma, no line fits.
The unit in the strings is ``target_units`` (keV for the energy profile; metric keys keep their ``_keV`` names).
Secondary (never the headline): residual statistics over all clean test events, beside a constant-prediction floor.
"""
from __future__ import annotations

import math

import numpy as np

from validation_regression.resolution import FWHM_PER_SIGMA, fit_line, residual_summary, resolution_curve, robust_sigma
from validation_regression.score import _initial_sigma

from .config import DATASET, require, target_units


def residual_stats(e_pred, e_ref):
    """Residual statistics on finite predictions; the floor is the constant prediction median(E_ref)."""
    e_pred = np.asarray(e_pred, dtype=np.float64); e_ref = np.asarray(e_ref, dtype=np.float64)
    ok = np.isfinite(e_pred) & np.isfinite(e_ref) & (e_ref > 0)
    d = e_pred[ok] - e_ref[ok]
    const = np.full(ok.sum(), np.median(e_ref[ok])) if ok.any() else np.array([])
    res = residual_summary(e_pred[ok], e_ref[ok], n_boot=0)
    return {
        "n": int(ok.sum()),
        "rmse_keV": float(math.sqrt(np.mean(d ** 2))) if len(d) else float("nan"),
        "rmse_constant_floor_keV": float(math.sqrt(np.mean((const - e_ref[ok]) ** 2))) if len(d) else float("nan"),
        "relative_residual_sigma": robust_sigma(d / e_ref[ok]) if len(d) else float("nan"),
        "median_bias_keV": res["bias_keV"],
        "residual_fwhm_keV": res["fwhm_keV"],
        "residual_fwhm_constant_floor_keV": FWHM_PER_SIGMA * robust_sigma(const - e_ref[ok]) if len(d) else float("nan"),
        "pearson_r": float(np.corrcoef(e_pred[ok], e_ref[ok])[0, 1]) if len(d) > 1 and np.std(e_pred[ok]) > 0 else 0.0,
    }


def score(e_pred, table, benchmark):
    spec = benchmark["datasets"][DATASET]; require(spec, "score")
    gates = benchmark["gates"]
    e_pred = np.asarray(e_pred, dtype=np.float64); e_ref = np.asarray(table["energy_keV"], dtype=np.float64)
    u = target_units(spec); residual = spec["headline"]["kind"] == "residual"
    out = {"dataset": DATASET, "n_events": int(len(e_pred)), "n_nonfinite": int((~np.isfinite(e_pred)).sum()), "lines": {},
           "target_units": u}
    for ln in ([] if residual else spec["lines"]):
        s0 = _initial_sigma(e_pred, e_ref, ln["keV"], ln["sigma_ref_keV"])
        r = fit_line(e_pred, ln["keV"], s0, spec["peak_model"], all_lines=spec["known_lines_keV"], e_ref=e_ref,
                     sigma_ref=ln["sigma_ref_keV"], min_window_keV=spec["min_window_keV"], window_sigma=spec["window_sigma"],
                     gates=gates)
        r["role"] = ln["role"]; out["lines"][ln["name"]] = r
    h = spec["headline"]
    if residual:
        out["secondary"] = residual_stats(e_pred, e_ref); sec = out["secondary"]; n = sec["n"]
        value = sec["relative_residual_sigma"]; k = out["n_nonfinite"]
        reasons = ([f"{k} non-finite predictions"] if k else []) + ([] if n else ["no finite predictions with a positive reference"])
        ok = k == 0 and n > 0   # not reportable: no headline number (it stays in `secondary`)
        out["headline"] = {"name": "robust relative residual sigma", "kind": "residual",
                           "value": value if ok else None, "err": 1.166 * value / math.sqrt(n) if ok else None,
                           "n": n, "reportable": ok, "reasons": reasons}
        return out
    if h["kind"] == "line":
        r = out["lines"][h["line"]]; ok = bool(r["reportable"])
        out["headline"] = {"name": f"FWHM at {r['line_keV']:g} {u} ({u})", "kind": "line",
                           "value": r["fwhm_keV"] if ok else None, "err": r["fwhm_err_keV"] if ok else None,
                           "sigma_over_E": r["fwhm_rel"] / FWHM_PER_SIGMA if ok else None,
                           "reportable": ok, "reasons": r["reasons"]}
    else:
        pts = [(r["line_keV"], r["fwhm_keV"], r["fwhm_err_keV"]) for r in out["lines"].values() if r["role"] == "curve" and r["reportable"]]
        high = any(e >= h["min_high_keV"] for e, _, _ in pts)
        name = f"FWHM at {h['at_keV']:g} {u} from the resolution curve ({u})"
        if len(pts) >= h["min_lines"] and high:
            c = resolution_curve(pts, h["at_keV"])
            out["headline"] = {"name": name, "kind": "curve", "value": c["fwhm_keV"], "err": c["fwhm_err_keV"], "curve": c,
                               "reportable": True, "reasons": []}
        else:
            out["headline"] = {"name": name, "kind": "curve", "value": None, "reportable": False,
                               "reasons": [f"{len(pts)} reportable curve lines (need >= {h['min_lines']})"
                                           + ("" if high else f"; none at or above {h['min_high_keV']} keV")]}
    out["secondary"] = residual_stats(e_pred, e_ref)
    return out
