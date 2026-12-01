"""Benchmark declaration for the CUORE regression task, and the completeness check.

``benchmark.json`` beside this file is the declaration; ``NLDBD_CUORE_BENCHMARK`` may point to another copy (used by
the tests, and for trying a filled-in declaration before editing the shipped one). Fields that are not known yet are
``null``; :func:`require` names every missing field a step needs and refuses to continue, so nothing runs on a
silently guessed value.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = "cuore"

# what each step needs (dotted paths into datasets.cuore)
NEEDS = {
    "table": ("fields.energy_keV", "fields.clean", "clean_value"),
    "score": ("peak_model", "window_sigma", "min_window_keV", "lines", "known_lines_keV", "headline"),
}


class ConfigIncomplete(SystemExit):
    """Raised (as a clean exit with a message) when a step needs a field that is still null."""


def benchmark_path() -> Path:
    return Path(os.environ.get("NLDBD_CUORE_BENCHMARK", HERE / "benchmark.json"))


def load_benchmark(path: Path | None = None) -> dict:
    return json.loads(Path(path or benchmark_path()).read_text())


def load_recipe() -> dict:
    return json.loads((HERE / "recipe.json").read_text())


def target_units(spec: dict) -> str:
    """Unit of the regression target (``fields.energy_keV``): keV for the energy profile, e.g. ADC for the amplitude proxy."""
    return spec.get("target_units", "keV")


def _get(spec: dict, dotted: str):
    v = spec
    for k in dotted.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return v


def missing(spec: dict, step: str) -> list[str]:
    """Dotted names of the fields ``step`` needs that are null or empty."""
    residual = step == "score" and isinstance(spec.get("headline"), dict) and spec["headline"].get("kind") == "residual"
    needs = ("headline",) if residual else NEEDS[step]      # a residual headline needs no peak fit, lines or windows
    out = [k for k in needs if _get(spec, k) in (None, [], "")]
    if step == "table" and spec["fields"].get("channel") and not spec.get("channels"):
        out.append("channels (fields.channel is set)")
    if step == "score" and not out and not residual:
        roles = {ln.get("role") for ln in spec["lines"]}
        kind = spec["headline"].get("kind")
        if kind == "line":
            names = [ln["name"] for ln in spec["lines"] if ln.get("role") == "headline"]
            if spec["headline"].get("line") not in names:
                out.append("headline.line (must name a lines[] entry with role 'headline')")
        elif kind == "curve":
            for k in ("at_keV", "min_lines", "min_high_keV"):
                if spec["headline"].get(k) is None:
                    out.append(f"headline.{k}")
            if "curve" not in roles:
                out.append("lines[] with role 'curve'")
        else:
            out.append("headline.kind ('line', 'curve' or 'residual')")
    return out


def require(spec: dict, *steps: str) -> None:
    gaps = [f"{s}: {m}" for s in steps for m in missing(spec, s)]
    if gaps:
        raise ConfigIncomplete(
            f"{benchmark_path()}: datasets.cuore is incomplete; fill in before running ->\n  " + "\n  ".join(gaps))


def data_root(spec: dict) -> Path:
    """``NLDBD_CUORE_DATA`` overrides ``NLDBD_DATA_ROOT/<folder>`` (the convention of validation.readers.common)."""
    specific = os.environ.get("NLDBD_CUORE_DATA")
    if specific:
        return Path(specific)
    return Path(os.environ.get("NLDBD_DATA_ROOT", "/home/klz/Data/zeronu_benchmark")) / spec["folder"]
