"""nldbd-cuore-energy-resolution: energy-regression evaluation for CUORE-like bolometer pulses.

Sits beside ``validation/`` (classification, nldbd-energy-matched-auc) and ``validation_regression/``
(nldbd-energy-resolution) in the nldbd_eval_skill root and imports both read-only; it never modifies them.
The same foundation-model module (``validation/fm_contract.md``) serves it unchanged. See SKILL.md.

Standalone use (before the folder is copied into nldbd_eval_skill): set ``NLDBD_EVAL_SKILL_ROOT`` to the
nldbd_eval_skill checkout so ``validation`` and ``validation_regression`` can be imported.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _add_eval_skill_to_path() -> None:
    for candidate in (ROOT, os.environ.get("NLDBD_EVAL_SKILL_ROOT")):
        if candidate and (Path(candidate) / "validation").is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
            return


_add_eval_skill_to_path()
