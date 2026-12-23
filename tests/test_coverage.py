"""The coverage of the saved runs: runs and layouts per zone, and the Good-Turing chance of a new layout."""
import json

import pytest

from poe2layout.coverage import MIN_RUNS, NOTE, OTHER, ZoneCoverage, as_text, coverage, zone_coverage


def add_runs(runs_dir, zone, letters: str, ungrouped=(), cut_short=()):
    """Run folders with a map.png, and layouts.json with the grouped ones: one run "0", "1", ... per layout letter."""
    folder = runs_dir / zone
    layouts = {str(i): letter for i, letter in enumerate(letters)}
    for run_id in [*layouts, *ungrouped, *cut_short]:
        (folder / run_id).mkdir(parents=True)
        (folder / run_id / "map.png").write_bytes(b"")
    (folder / "layouts.json").write_text(json.dumps(
        {k: {"layout": v, "orientation": "id", "mirrored": False} for k, v in layouts.items()}), encoding="utf-8")
    return folder


@pytest.fixture
def zones_file(tmp_path):
    p = tmp_path / "zones.json"
    p.write_text(json.dumps({
        "Act1": [{"name": "The Riverbank"}, {"name": "Clearfell Encampment"}, {"name": "The Grelwood"}],
        "Act2": [{"name": "Deshar"}],
    }), encoding="utf-8")
    return p


def test_chance_is_the_share_of_runs_whose_layout_was_seen_once(tmp_path):
    # A A A B C: B and C seen once -> 2 of 5 runs
    folder = add_runs(tmp_path, "Deshar", "AAABC")
    c = zone_coverage("Deshar", folder)
    assert (c.runs, c.layouts, c.new_chance) == (5, 3, 0.4)
    assert c.describe() == "~40%"


def test_every_layout_seen_twice_means_probably_complete(tmp_path):
    c = zone_coverage("Deshar", add_runs(tmp_path, "Deshar", "AABB"))
    assert c.new_chance == 0 and c.describe() == "~0%"


def test_too_few_runs_to_tell(tmp_path):
    assert MIN_RUNS == 3
    c = zone_coverage("Deshar", add_runs(tmp_path, "Deshar", "AB"))
    assert c.new_chance is None and c.describe() == "too few runs to tell"
    assert ZoneCoverage("Deshar", 0, 0, None).describe() == "needs runs"


def test_saves_cut_short_and_ungrouped_runs(tmp_path):
    # the ungrouped run counts as a run, but the chance comes from the grouped ones; .new/.old aren't runs
    folder = add_runs(tmp_path, "Deshar", "AAB", ungrouped=["3"], cut_short=["4.new", "0.old"])
    (folder / "6").mkdir()                       # no map.png
    c = zone_coverage("Deshar", folder)
    assert (c.runs, c.layouts, c.new_chance) == (4, 2, pytest.approx(1 / 3))


def test_too_few_grouped_runs_to_tell(tmp_path):
    # 3 runs, but only 1 of them grouped yet: one run says nothing about the chance
    c = zone_coverage("Deshar", add_runs(tmp_path, "Deshar", "A", ungrouped=["1", "2"]))
    assert (c.runs, c.layouts, c.new_chance) == (3, 1, None)


def test_broken_layouts_json_counts_the_runs_only(tmp_path):
    folder = add_runs(tmp_path, "Deshar", "ABC")
    (folder / "layouts.json").write_text("{", encoding="utf-8")
    c = zone_coverage("Deshar", folder)
    assert (c.runs, c.layouts, c.new_chance) == (3, 0, None)


@pytest.mark.parametrize("contents", ['[]', '{"0": "A", "1": {}, "2": {"layout": "A"}}'])
def test_unusable_layouts_json_counts_the_runs_only(tmp_path, contents):
    folder = add_runs(tmp_path, "Deshar", "ABC")
    (folder / "layouts.json").write_text(contents, encoding="utf-8")
    c = zone_coverage("Deshar", folder)
    assert (c.runs, c.layouts, c.new_chance) == (3, 0, None)


def test_acts_in_order_without_towns_and_other_zones_last(tmp_path, zones_file):
    runs = tmp_path / "runs"
    add_runs(runs, "Grelwood", "A")              # found without "The"
    add_runs(runs, "The Excavation", "ABC")
    add_runs(runs, "Clearfell Encampment", "A")  # a town
    (runs / "Empty Zone").mkdir()                # no runs: not listed under Other
    out = coverage(runs, zones_file)
    assert list(out) == ["Act1", "Act2", OTHER]
    assert [(c.zone, c.runs) for c in out["Act1"]] == [("The Riverbank", 0), ("The Grelwood", 1)]
    assert [(c.zone, c.runs, c.describe()) for c in out["Act2"]] == [("Deshar", 0, "needs runs")]
    assert [(c.zone, c.layouts, c.new_chance) for c in out[OTHER]] == [("The Excavation", 3, 1.0)]


def test_without_a_runs_folder_every_zone_needs_runs(tmp_path, zones_file):
    out = coverage(tmp_path / "missing", zones_file)
    assert OTHER not in out
    assert all(c.runs == 0 for zones in out.values() for c in zones)


def test_as_text_lists_acts_zones_and_the_note(tmp_path, zones_file):
    runs = tmp_path / "runs"
    add_runs(runs, "Deshar", "AAABC")
    text = as_text(coverage(runs, zones_file))
    assert text.splitlines()[:3] == [
        "Zone                            Runs  Layouts  Next run new layout",
        "Act1",
        "  The Riverbank                    0        0  needs runs",
    ]
    assert "  Deshar                           5        3  ~40%" in text
    assert text.endswith(NOTE)
