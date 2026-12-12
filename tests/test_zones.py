import json

import pytest

from poe2layout.config import ZONES_PATH
from poe2layout.files import read_json
from poe2layout.zones import Instance, ZoneData, is_town, normalize, suggested_additions, zone_key


def test_normalize_and_zone_key():
    assert normalize("  The  Grelwood! ") == "the grelwood"
    assert normalize("Lost’s Rest") == "losts rest"
    assert zone_key("The Excavation") == "excavation"
    assert zone_key("Theatre") == "theatre"


def test_instance():
    inst = Instance("G1_2", 1628456714)
    assert inst.id == "G1_2_1628456714"
    assert Instance.from_json(inst.to_json()) == inst
    assert Instance.from_json(json.loads(json.dumps(inst.to_json()))) == inst


@pytest.mark.parametrize("zone, code, town", [
    ("Clearfell Encampment", None, True),
    ("Kingsmarch", None, True),
    ("Felled Hideout", None, True),
    ("Clearfell", None, False),
    ("Some Zone", "G1_town", True),
    ("Shrine", "HideoutFelled", True),
    ("Clearfell", "G1_2", False),
    (None, None, False),
])
def test_is_town(zone, code, town):
    assert is_town(zone, Instance(code, 1) if code else None) is town


@pytest.fixture
def zones_file(tmp_path):
    p = tmp_path / "zones.json"
    p.write_text(json.dumps({"Act 1": [
        {"name": "Clearfell", "connections": ["Clearfell Encampment", "The Grelwood"],
         "points_of_interest": [{"name": "Beira of the Rotten Pack"}]},
        {"name": "The Grelwood", "connections": []},
    ]}), encoding="utf-8")
    return p


def test_gates_are_symmetric(zones_file):
    z = ZoneData(zones_file)
    assert z.exits("Clearfell") == {"clearfell encampment", "grelwood"}
    assert z.exits("The Grelwood") == {"clearfell"}           # only listed on Clearfell's side
    assert z.exits("Clearfell Encampment") == {"clearfell"}
    assert z.points_of_interest("clearfell") == ["Beira of the Rotten Pack"]
    assert z.exits(None) == set() and z.exits("Unknown") == set()


def test_learn_exit_saves_both_directions(zones_file, tmp_path):
    learned = tmp_path / "data" / "learned_exits.json"
    z = ZoneData(zones_file, learned)
    assert z.learn_exit("Red Vale", "The Grelwood")
    assert "red vale" in z.exits("The Grelwood")
    assert z.exits("Red Vale") == {"grelwood"}
    assert read_json(learned) == {"grelwood": ["Red Vale"], "red vale": ["The Grelwood"]}
    assert not z.learn_exit("Red Vale", "The Grelwood")       # nothing new
    assert not z.learn_exit("Clearfell", "The Grelwood")      # already in zones.json
    # a new ZoneData reads the learned gates back in
    assert ZoneData(zones_file, learned).exits("Red Vale") == {"grelwood"}


@pytest.mark.parametrize("zone, came_from", [
    ("Clearfell", "Clearfell"),
    ("Felled Hideout", "Clearfell"),
    ("Clearfell", "Felled Hideout"),
    ("Clearfell", None),
])
def test_learn_exit_ignores(zones_file, zone, came_from):
    assert not ZoneData(zones_file).learn_exit(zone, came_from)


def test_suggested_additions(zones_file, tmp_path):
    learned = tmp_path / "learned_exits.json"
    learned.write_text(json.dumps({"excavation": ["Kingsmarch"], "kingsmarch": ["The Excavation"],
                                   "grelwood": ["Red Vale", "Clearfell"]}), encoding="utf-8")
    run = tmp_path / "runs" / "The Excavation" / "G4_10_1"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"zone": "The Excavation", "zone_code": "G4_10"}), encoding="utf-8")
    assert suggested_additions(zones_file, learned, tmp_path / "runs") == {
        "new_zones": [{"name": "The Excavation", "id": "G4_10", "act": 4, "connections": ["Kingsmarch"]},
                      {"name": "Kingsmarch", "id": None, "act": None, "connections": ["The Excavation"]},
                      {"name": "Red Vale", "id": None, "act": None, "connections": []}],
        # Clearfell is already listed, on Clearfell's side only
        "new_connections": {"The Grelwood": ["Red Vale"]}}


def test_suggested_additions_skips_unreadable_files(zones_file, tmp_path, caplog):
    learned = tmp_path / "learned_exits.json"
    learned.write_text('{"grelwood": ["Red', encoding="utf-8")                   # cut short
    broken = tmp_path / "runs" / "The Grelwood" / "G1_5_1" / "meta.json"
    good = tmp_path / "runs" / "The Excavation" / "G4_10_1" / "meta.json"
    broken.parent.mkdir(parents=True)
    good.parent.mkdir(parents=True)
    broken.write_text('{"zone": "The Grel', encoding="utf-8")
    good.write_text(json.dumps({"zone": "The Excavation", "zone_code": "G4_10"}), encoding="utf-8")
    assert suggested_additions(zones_file, learned, tmp_path / "runs") == {
        "new_zones": [{"name": "The Excavation", "id": "G4_10", "act": 4, "connections": []}],
        "new_connections": {}}
    assert str(learned) in caplog.text and str(broken) in caplog.text


def test_suggested_additions_without_files(zones_file, tmp_path):
    assert suggested_additions(zones_file, tmp_path / "none.json", tmp_path / "runs") == \
        {"new_zones": [], "new_connections": {}}


def test_orientations(tmp_path, caplog):
    p = tmp_path / "zones.json"
    p.write_text(json.dumps({"Act 3": [
        {"name": "Jungle Ruins", "orientations": "turns"},
        {"name": "Temple of Kopec", "orientations": "upright"},
        {"name": "Deshar"},
        {"name": "Odd Zone", "orientations": "sideways"},
    ]}), encoding="utf-8")
    z = ZoneData(p)
    assert z.orientations("Jungle Ruins") == "turns"
    assert z.orientations("temple of kopec") == "upright"
    assert z.orientations("Deshar") == "any" and z.orientations("Unknown") == "any" and z.orientations(None) == "any"
    assert z.orientations("Odd Zone") == "any" and "sideways" in caplog.text


def test_shipped_orientations_are_valid(caplog):
    z = ZoneData()                                   # data/zones.json as shipped
    assert "orientations" not in caplog.text          # a typo there would only log a warning
    assert z.orientations("The Excavation") == z.orientations("The Molten Vault") == "upright"
    assert z.orientations("Jungle Ruins") == "turns" and z.orientations("Deshar") == "any"


def test_shipped_towns_are_towns_by_name():
    # coverage only has the name to leave towns out
    for zones in read_json(ZONES_PATH).values():
        for z in zones:
            assert is_town(z["name"]) == z["id"].lower().endswith("_town"), z["name"]


def test_missing_or_corrupt_files(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    z = ZoneData(tmp_path / "none.json", bad)
    assert z.gates("Clearfell") == []
