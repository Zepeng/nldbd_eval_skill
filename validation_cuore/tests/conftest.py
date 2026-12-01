import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import validation_cuore  # noqa: E402,F401  (adds NLDBD_EVAL_SKILL_ROOT to sys.path when standalone)

try:
    import validation.freeze_splits  # noqa: F401
    import validation_regression.resolution  # noqa: F401
except ImportError as exc:  # pragma: no cover
    pytest.exit(f"validation/ and validation_regression/ not importable ({exc}); copy validation_cuore/ into the "
                f"nldbd_eval_skill root or set NLDBD_EVAL_SKILL_ROOT", returncode=2)

from validation_cuore.tests.synthetic import make_dataset  # noqa: E402


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """Synthetic CUORE-layout dataset with a filled-in declaration (line headline, 3 channels)."""
    root = tmp_path_factory.mktemp("cuore_synth")
    b, path, raw = make_dataset(root)
    return {"root": root, "benchmark": b, "path": path, "raw": raw}


@pytest.fixture
def synth_env(synth, monkeypatch, tmp_path):
    monkeypatch.setenv("NLDBD_CUORE_BENCHMARK", str(synth["path"]))
    monkeypatch.setenv("NLDBD_CUORE_DATA", str(synth["root"]))
    monkeypatch.setenv("NLDBD_REGRESSION_RUNS", str(tmp_path / "runs_regression"))
    return synth
