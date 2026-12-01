"""The shipped declaration refuses to run while the unknown fields are null; a filled one passes; the recipe is
the validation_regression recipe unchanged."""
import copy
import json

import pytest

from validation_cuore import ROOT
from validation_cuore.config import ConfigIncomplete, HERE, load_benchmark, load_recipe, missing, require
from validation_cuore.tests.synthetic import filled_benchmark


def test_shipped_declaration_lists_what_is_missing():
    spec = load_benchmark(HERE / "benchmark.json")["datasets"]["cuore"]
    gaps = missing(spec, "table") + missing(spec, "score")
    if not gaps:
        pytest.skip("shipped declaration has been filled in")
    assert "fields.energy_keV" in gaps
    with pytest.raises(ConfigIncomplete) as e:
        require(spec, "table", "score")
    assert "fields.energy_keV" in str(e.value)


def test_reader_refuses_incomplete_declaration(synth):
    b = copy.deepcopy(synth["benchmark"]); b["datasets"]["cuore"]["fields"]["energy_keV"] = None
    from validation_cuore.views import get_view
    with pytest.raises(ConfigIncomplete):
        get_view(root=synth["root"], benchmark=b).table("train")


@pytest.mark.parametrize("kind", ["line", "curve"])
def test_filled_declaration_complete(kind):
    spec = filled_benchmark(headline=kind)["datasets"]["cuore"]
    assert missing(spec, "table") == [] and missing(spec, "score") == []


def test_headline_must_name_a_headline_line():
    spec = filled_benchmark()["datasets"]["cuore"]; spec["headline"]["line"] = "nope"
    assert any("headline.line" in m for m in missing(spec, "score"))


def test_channel_field_needs_channel_list():
    spec = filled_benchmark()["datasets"]["cuore"]; spec["channels"] = None
    assert any("channels" in m for m in missing(spec, "table"))


def test_recipe_is_regression_recipe_unchanged():
    base = json.loads((ROOT / "validation_regression" / "recipe.json").read_text()) if (ROOT / "validation_regression").is_dir() else None
    if base is None:
        import validation_regression
        from pathlib import Path
        base = json.loads((Path(validation_regression.__file__).parent / "recipe.json").read_text())
    ours = load_recipe()
    for k, v in base.items():
        if k in ("version", "description"):
            continue
        if k == "selection_subset":
            assert {kk: vv for kk, vv in ours[k].items() if kk not in ("events", "note")} == {kk: vv for kk, vv in v.items() if kk not in ("events", "note")}
            assert all(ours[k]["events"][d] == n for d, n in v["events"].items()) and "cuore" in ours[k]["events"]
        else:
            assert ours[k] == v, k
