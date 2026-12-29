"""The run browser: merging, splitting and deleting runs in layouts.json, that the automatic grouping keeps those
decisions, and the window itself (built hidden, driven through its widgets)."""
import threading
import time
import tkinter as tk

import cv2
import numpy as np
import pytest

from conftest import make_f_map, make_map
from poe2layout import browse, library
from poe2layout.browse import (
    TRASH,
    Browser,
    ask_fit,
    delete_run,
    forget_run,
    merge_layouts,
    move_run,
    overlay,
    regroup_zone,
    regrouping_changes,
    split_run,
    write_regrouped,
    zone_runs,
)
from poe2layout.files import write_json_atomic
from poe2layout.layouts import DEFAULT_THRESHOLDS, TRANSFORMS, MapVariants, transform_map, transform_then
from poe2layout.library import RunLibrary, read_layouts
from poe2layout.zones import ZoneData


def entry(layout, orientation="id", mirrored=False, **more):
    return {"layout": layout, "orientation": orientation, "mirrored": mirrored, **more}


def save_run(zone_dir, run_id, m):
    """A saved run as the library writes it, as far as the browser and grouping read it."""
    folder = zone_dir / run_id
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "map.png"), cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
    write_json_atomic(folder / "meta.json", {"instance": run_id, "came_from": "Town", "frames": 30,
                                             "screen": [1920, 1080], "game_version": "0.5.5h", "labels": [],
                                             "other_floors": []})


@pytest.fixture
def zone(tmp_path):
    """Zone with layouts A (r1, and r2 mirrored), B (r3: r1's map turned a quarter, so wrongly apart) and C (r4)."""
    d = tmp_path / "runs" / "Zone"
    m = make_map(1)
    save_run(d, "r1", m)
    save_run(d, "r2", m[:, ::-1].copy())
    save_run(d, "r3", transform_map(m, "rot90"))
    save_run(d, "r4", make_map(2))
    write_json_atomic(d / "layouts.json", {"r1": entry("A"), "r2": entry("A", "flip_h", True), "r3": entry("B"),
                                           "r4": entry("C")})
    return d


def test_merge_works_out_the_turn_against_the_kept_layout(zone):
    out = merge_layouts(zone, "A", "B")
    assert out["r3"] == entry("A", "rot270", False, manual=True)     # r3 turned back onto r1
    assert out["r1"]["manual"] and out["r2"]["manual"] and "manual" not in out["r4"]
    assert read_layouts(zone) == out


def test_merge_turns_every_run_of_the_merged_layout(zone):
    # B's reference is r3's map flipped. B's other run r5 has r1's map, so it's r3's turn and then that flip in B, and
    # has to end up unturned in A
    layouts = read_layouts(zone)
    layouts["r3"] = entry("B", "flip_h", True)
    save_run(zone, "r5", make_map(1))
    layouts["r5"] = entry("B", transform_then("rot90", "flip_h"), True)
    write_json_atomic(zone / "layouts.json", layouts)
    out = merge_layouts(zone, "A", "B")
    assert out["r5"]["orientation"] == "id" and out["r3"]["orientation"] == "rot270"


def test_merge_shows_the_fit_first(zone):
    seen = []
    assert merge_layouts(zone, "A", "C", lambda found: seen.append(found) or False) is None
    assert read_layouts(zone)["r4"] == entry("C")                    # said no: nothing written
    assert not DEFAULT_THRESHOLDS.same_layout(seen[0].agreement, seen[0].shape) and seen[0].turn in TRANSFORMS
    assert merge_layouts(zone, "A", "B", lambda found: seen.append(found) or True)["r3"]["layout"] == "A"
    assert DEFAULT_THRESHOLDS.same_layout(seen[1].agreement, seen[1].shape) and seen[1].turn == "rot270"
    assert (seen[1].run, seen[1].against) == ("r3", "r1") and share(seen[1].picture, BOTH) > 0.9


BLUE, ORANGE, BOTH = browse.BASE_COLOR, browse.MOVED_COLOR, browse.BOTH_COLOR


def share(picture, color) -> float:
    """How much of the drawn lines of an overlay has this colour."""
    drawn = sum(int((picture == c).all(axis=2).sum()) for c in (BLUE, ORANGE, BOTH))
    return int((picture == color).all(axis=2).sum()) / drawn


def test_overlay_puts_the_turned_map_onto_the_other():
    m = make_f_map()
    turned = MapVariants(transform_map(m, "rot90"))
    assert share(overlay(MapVariants(m), turned, "rot270"), BOTH) > 0.9
    part = MapVariants(m[90:, 90:].copy())                           # all its walls are on the whole map
    assert share(overlay(part, turned, "rot270"), BLUE) < 0.02 < share(overlay(part, turned, "rot270"), ORANGE)
    assert share(overlay(turned, part, "rot90"), ORANGE) < 0.02 < share(overlay(turned, part, "rot90"), BLUE)


def test_overlay_leaves_out_the_empty_edges():
    m = make_map(1)
    wide = MapVariants(cv2.copyMakeBorder(m, 300, 200, 100, 400, cv2.BORDER_CONSTANT, value=0))
    picture = overlay(wide, MapVariants(m), "id")
    assert share(picture, BOTH) > 0.9
    assert picture.shape[0] <= m.shape[0] + 40 and picture.shape[1] <= m.shape[1] + 40


def test_overlay_shows_where_maps_differ():
    picture = overlay(MapVariants(make_map(1)), MapVariants(make_map(2)), "id")
    assert share(picture, BLUE) > 0.1 and share(picture, ORANGE) > 0.1


def test_merge_skips_the_entry_of_a_deleted_run(zone):
    # a delete whose layouts.json update failed leaves the run's entry behind: it must not block merging its layout
    layouts = read_layouts(zone)
    layouts["r0"] = entry("A")                            # sorts first in A, but its folder is gone
    write_json_atomic(zone / "layouts.json", layouts)
    out = merge_layouts(zone, "A", "B")
    assert out["r3"] == entry("A", "rot270", False, manual=True)


def test_merge_tries_only_the_zones_orientations(zone, tmp_path):
    zones = tmp_path / "zones.json"
    zones.write_text('{"Act": [{"name": "Zone", "orientations": "upright"}]}', encoding="utf-8")
    seen = []
    merge_layouts(zone, "A", "B", lambda found: seen.append(found) or False, ZoneData(zones))
    move_run(zone, "r3", "A", lambda found: seen.append(found) or False, ZoneData(zones))
    for found in seen:
        assert found.turn in ("id", "flip_h")             # r3 fits A turned, but this zone never turns (r2 is flip_h)
        assert not DEFAULT_THRESHOLDS.same_layout(found.agreement, found.shape)


@pytest.mark.parametrize("broken", [{}, "A", {"layout": "A"}, {"layout": 1, "orientation": "id"},
                                    {"layout": "A", "orientation": ["id"]}])
def test_an_unusable_layouts_json_entry_counts_as_not_sorted(zone, broken):
    layouts = {**read_layouts(zone), "r4": broken}
    write_json_atomic(zone / "layouts.json", layouts)
    assert "r4" not in read_layouts(zone) and zone_runs(zone)["r4"]["layout"] == "?"
    assert merge_layouts(zone, "A", "B")["r3"]["layout"] == "A"
    out = RunLibrary(zone.parent).layouts("Zone")         # sorted again, and the others keep their place
    assert out["r4"]["layout"] == "B" and out["r3"]["manual"]


def test_layouts_json_that_is_not_an_object_is_corrupt(zone):
    (zone / "layouts.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        read_layouts(zone)


def test_merge_needs_two_layouts(zone):
    with pytest.raises(ValueError):
        merge_layouts(zone, "A", "A")
    with pytest.raises(ValueError):
        merge_layouts(zone, "A", "Q")


def test_split_makes_a_new_layout(zone):
    assert split_run(zone, "r2") == "D"
    assert read_layouts(zone)["r2"] == entry("D", manual=True)
    assert split_run(zone, "r4") == "C"           # alone in its layout: it keeps its letter, now placed by hand


def test_split_keeps_the_rest_of_the_layout_by_hand_too(zone):
    # otherwise sorting them again would put them together with the run they were just told apart from
    split_run(zone, "r2")
    assert read_layouts(zone)["r1"] == entry("A", manual=True) and "manual" not in read_layouts(zone)["r4"]


def test_move_puts_one_run_into_another_layout(zone):
    seen = []
    save_run(zone, "r5", make_map(2))
    layouts = {**read_layouts(zone), "r5": entry("B", "flip_v", True)}
    write_json_atomic(zone / "layouts.json", layouts)
    out = move_run(zone, "r3", "A", lambda found: seen.append(found) or True)
    assert out == read_layouts(zone) and out["r3"] == entry("A", "rot270", manual=True)
    assert out["r1"]["manual"] and out["r2"]["manual"]              # both layouts are sorted by hand now
    assert out["r5"] == entry("B", "flip_v", True, manual=True) and out["r4"] == entry("C")
    assert (seen[0].run, seen[0].against, seen[0].turn) == ("r3", "r1", "rot270")
    assert share(seen[0].picture, BOTH) > 0.9


def test_move_compares_with_the_run_of_the_layout_that_fits(zone):
    # A's first run doesn't look like r5 at all, but r4 (turned in A) does
    save_run(zone, "r5", make_map(2)[:, ::-1].copy())
    layouts = {**read_layouts(zone), "r4": entry("A", "flip_v", True), "r5": entry("B")}
    write_json_atomic(zone / "layouts.json", layouts)
    seen = []
    out = move_run(zone, "r5", "A", lambda found: seen.append(found) or True)
    assert seen[0].against == "r4" and out["r5"] == entry("A", transform_then("flip_h", "flip_v"), manual=True)


def test_move_takes_a_run_that_is_not_sorted_yet(zone):
    save_run(zone, "r9", make_map(2))
    assert move_run(zone, "r9", "C")["r9"] == entry("C", manual=True)


def test_move_writes_nothing_when_you_say_no(zone):
    before = read_layouts(zone)
    assert move_run(zone, "r3", "A", lambda found: False) is None and read_layouts(zone) == before


@pytest.mark.parametrize("run_id, to", [("r1", "A"), ("r1", "Q"), ("r4", "C"), ("nope", "A")])
def test_move_needs_a_run_and_another_layout(zone, run_id, to):
    with pytest.raises(ValueError):
        move_run(zone, run_id, to)


@pytest.mark.parametrize("meanwhile", [lambda zone: split_run(zone, "r3"),
                                       lambda zone: merge_layouts(zone, "C", "A"),
                                       lambda zone: delete_run(zone, "r3", zone.parent.parent / TRASH)])
def test_move_stops_when_the_runs_changed_during_its_question(zone, meanwhile):
    def ask(found):
        meanwhile(zone)
        before.update(read_layouts(zone))
        return True

    before = {}
    with pytest.raises(ValueError, match="changed"):
        move_run(zone, "r3", "A", ask)
    assert read_layouts(zone) == before


def test_delete_moves_the_run_to_the_trash(zone, tmp_path):
    (zone / "layouts.json").write_text("{", encoding="utf-8")   # a broken layouts.json doesn't stop the move
    target = delete_run(zone, "r4", tmp_path / TRASH)
    assert target == tmp_path / TRASH / "Zone" / "r4" and (target / "map.png").is_file()
    assert not (zone / "r4").exists()
    write_json_atomic(zone / "layouts.json", {"r1": entry("A"), "r4": entry("C")})
    forget_run(zone, "r4")
    assert read_layouts(zone) == {"r1": entry("A")}
    save_run(zone, "r4", make_map(2))                     # the same run saved and deleted again
    assert delete_run(zone, "r4", tmp_path / TRASH).name.startswith("r4_")


def test_split_run_stays_apart_when_regrouped(zone):
    lib = RunLibrary(zone.parent)
    split_run(zone, "r2")
    save_run(zone, "r6", make_map(1))                     # fits A and r2's new layout D, which would join them
    out = lib.layouts("Zone")
    assert out["r6"]["layout"] == "A"
    assert out["r2"] == entry("D", manual=True) and out["r1"]["layout"] == "A"


def test_without_a_split_the_same_new_run_joins_the_layouts(zone):
    layouts = read_layouts(zone)
    layouts["r2"] = entry("D", "flip_h", True)
    write_json_atomic(zone / "layouts.json", layouts)
    save_run(zone, "r6", make_map(1))
    assert RunLibrary(zone.parent).layouts("Zone")["r2"]["layout"] == "A"


def test_regrouping_uses_the_zones_orientations(tmp_path):
    zones = tmp_path / "zones.json"
    zones.write_text('{"Act": [{"name": "Zone", "orientations": "turns"}]}', encoding="utf-8")
    d = tmp_path / "runs" / "Zone"
    m = make_f_map()
    for run_id, turn in (("r1", "id"), ("r2", "rot90"), ("r3", "flip_h")):
        save_run(d, run_id, transform_map(m, turn))
    assert len({g["layout"] for g in RunLibrary(d.parent).layouts("Zone").values()}) == 1
    (d / "layouts.json").unlink()
    out = RunLibrary(d.parent, zones=ZoneData(zones)).layouts("Zone")
    assert out["r2"]["layout"] == out["r1"]["layout"]     # turned a quarter: the same layout
    assert out["r3"]["layout"] != out["r1"]["layout"]     # mirrored: another one, in a zone that only turns


def test_merge_survives_regrouping_and_a_bigger_save(zone):
    lib = RunLibrary(zone.parent)
    merge_layouts(zone, "A", "B")
    lib._forget_layout("Zone", "r3")                     # what a save with a bigger map of r3 does
    out = lib.layouts("Zone")
    assert out["r3"] == entry("A", "rot270", False, manual=True)
    assert out == read_layouts(zone)


def test_regroup_sorts_the_runs_again_by_todays_rules(zone):
    before = read_layouts(zone)
    save_run(zone, "r9", make_map(2))                     # not sorted yet
    notes = []
    known, new = regroup_zone(zone, None, notes)
    assert known == before == read_layouts(zone)          # nothing written yet
    # r3 was wrongly apart; the others keep their letter and turn, although C is only the second layout now
    assert new == {**before, "r3": entry("A", "rot270"), "r9": entry("C")}
    assert len(notes) == 5                                # one for each run, for the progress
    assert regrouping_changes(known, new) == ["r3: layout B -> A", "r9: not sorted -> layout C"]
    write_regrouped(zone, known, new)
    assert read_layouts(zone) == new


def test_regroup_leaves_runs_placed_by_hand(zone):
    split_run(zone, "r2")                                 # same map as r1, but told apart by hand
    known, new = regroup_zone(zone, None, [])
    assert new["r1"] == entry("A", manual=True) and new["r2"] == entry("D", manual=True)
    assert new["r3"]["layout"] in "AD" and new["r4"] == entry("C")      # r3's map fits r1 and r2 equally well


def test_regroup_tries_only_the_zones_orientations(zone, tmp_path):
    zones = tmp_path / "zones.json"
    zones.write_text('{"Act": [{"name": "Zone", "orientations": "upright"}]}', encoding="utf-8")
    known, new = regroup_zone(zone, ZoneData(zones), [])
    assert len({g["layout"] for g in new.values()}) == 4      # r2 (mirrored) and r3 (turned) are layouts of their own


def test_regroup_writes_nothing_over_a_change_made_meanwhile(zone):
    known, new = regroup_zone(zone, None, [])
    split_run(zone, "r4")
    with pytest.raises(ValueError, match="changed"):
        write_regrouped(zone, known, new)
    assert read_layouts(zone)["r4"]["manual"]


def test_regrouping_changes_names_a_turn():
    known = {"r1": entry("A"), "r2": entry("A"), "gone": entry("B")}
    assert regrouping_changes(known, {"r1": entry("A"), "r2": entry("A", "rot180")}) == ["r2: turned id -> rot180"]


def test_deleted_run_stays_gone_while_the_capture_has_the_zone_loaded(zone, tmp_path):
    lib = RunLibrary(zone.parent)
    lib.layouts("Zone")                                   # the capture loaded the zone's runs
    delete_run(zone, "r4", tmp_path / TRASH)
    assert "r4" not in lib.layouts("Zone")


def test_split_while_the_capture_groups_is_kept(zone, monkeypatch):
    # the capture compares a new run's map for seconds; a split in the run browser meanwhile must not be written over
    real = library.group_runs
    calls = []

    def slow_group_runs(*a, **k):
        if not calls:
            split_run(zone, "r2")
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(library, "group_runs", slow_group_runs)
    save_run(zone, "r6", make_map(3))
    out = RunLibrary(zone.parent).layouts("Zone")
    assert read_layouts(zone)["r2"] == entry("D", manual=True) and out["r2"] == entry("D", manual=True)
    assert "r6" in read_layouts(zone)


def test_capture_compares_maps_again_without_holding_the_lock(zone, monkeypatch):
    # after a split meanwhile the capture groups again; the browser must not wait for that comparison
    import os
    import sys

    real = library.group_runs
    free = []

    def lock_held_elsewhere(fd) -> bool:
        """True while another open file holds the layouts.json.lock."""
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            return True
        return False

    def group_runs(*a, **k):
        if not free:
            split_run(zone, "r2")
        fd = os.open(zone / "layouts.json.lock", os.O_RDWR | os.O_CREAT)
        try:
            free.append(not lock_held_elsewhere(fd))
        finally:
            os.close(fd)
        return real(*a, **k)

    monkeypatch.setattr(library, "group_runs", group_runs)
    save_run(zone, "r6", make_map(3))
    RunLibrary(zone.parent).layouts("Zone")
    assert free == [True, True]
    assert read_layouts(zone)["r2"] == entry("D", manual=True) and "r6" in read_layouts(zone)


def test_a_run_grouped_again_after_a_split_is_logged_once(zone, monkeypatch, caplog):
    # the capture groups again after the browser's change; only the grouping that is written goes into the log
    real = library.group_runs
    calls = []

    def group_runs(*a, **k):
        if not calls:
            split_run(zone, "r2")
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(library, "group_runs", group_runs)
    caplog.set_level("INFO", logger="poe2")
    save_run(zone, "r6", make_map(3))
    out = RunLibrary(zone.parent).layouts("Zone")
    lines = [m for m in caplog.messages if m.startswith("run r6 ")]
    assert len(calls) == 2 and lines == [f"run r6 of 'Zone' is layout {out['r6']['layout']} (new layout)"]


def test_merge_keeps_what_the_capture_grouped_during_its_questions(zone):
    save_run(zone, "r6", make_map(3))
    lib = RunLibrary(zone.parent)
    out = merge_layouts(zone, "A", "B", lambda found: lib.layouts("Zone") and True)   # a run saved meanwhile
    assert out["r3"]["layout"] == "A" and out["r6"] == entry("D")
    assert read_layouts(zone) == out


def test_merge_keeps_a_split_made_during_its_questions(zone):
    out = merge_layouts(zone, "A", "B", lambda found: split_run(zone, "r2") and True)
    assert out["r2"] == entry("D", manual=True) and out["r3"] == entry("A", "rot270", False, manual=True)
    assert read_layouts(zone) == out


def test_merge_stops_when_the_compared_runs_moved_during_its_questions(zone):
    with pytest.raises(ValueError, match="changed"):
        merge_layouts(zone, "A", "B", lambda found: split_run(zone, "r3") and split_run(zone, "r1") and True)
    assert read_layouts(zone)["r1"] == entry("D", manual=True) and read_layouts(zone)["r3"] == entry("B", manual=True)


def test_layouts_lock_makes_another_thread_wait(zone):
    done = threading.Event()
    with library.layouts_lock(zone):
        t = threading.Thread(target=lambda: split_run(zone, "r2") and done.set())
        t.start()
        assert not done.wait(0.5)                         # the browser waits while the capture writes
    t.join(15)
    assert done.is_set() and read_layouts(zone)["r2"] == entry("D", manual=True)


def test_zone_runs_lists_unsorted_runs(zone):
    save_run(zone, "r9", make_map(3))
    (zone / "r1.old").mkdir()                             # a save cut short isn't a run
    runs = zone_runs(zone)
    assert list(runs) == ["r1", "r2", "r3", "r4", "r9"] and runs["r9"]["layout"] == "?"


# ---------------------------------------------------------------- the window

@pytest.fixture
def questions(monkeypatch):
    """The questions the window asks, answered with the answers put in here (yes once they run out)."""
    asked, answers = [], []

    def answer(text) -> bool:
        asked.append(text)
        return answers.pop(0) if answers else True

    monkeypatch.setattr(browse.messagebox, "askyesno", lambda title, text, **k: answer(text))
    monkeypatch.setattr(browse, "ask_fit", lambda parent, title, text, warning, picture: answer(text + warning))
    return asked, answers


@pytest.fixture
def window(zone, tk_root, questions, tmp_path):
    top = tk.Toplevel(tk_root)
    top.withdraw()
    yield Browser(top, zone.parent, tmp_path / TRASH)
    top.destroy()


def test_buttons_have_tooltips(window):
    assert all(b.bind("<Enter>") for b in window.buttons.values())


def test_window_lists_zones_layouts_and_runs(window, zone):
    assert window.tree.get_children() == ("Zone",)
    assert window.tree.get_children("Zone") == ("Zone|A", "Zone|B", "Zone|C")
    assert window.tree.get_children("Zone|A") == ("Zone|A|r1", "Zone|A|r2")


def test_window_shows_a_run(window, zone):
    cv2.imwrite(str(zone / "r1" / "path.png"), np.full((900, 1600, 3), 80, np.uint8))
    window.tree.selection_set("Zone|A|r1")
    window.show_selected()
    assert "came from: Town" in window.facts.cget("text") and "screen: 1920x1080" in window.facts.cget("text")
    assert "game version: 0.5.5h" in window.facts.cget("text")
    assert window.pictures["path.png"] is not None and window.pictures["floors.png"] is None
    assert window.tabs.tab(window.images["floors.png"], "state") == "hidden"


def test_window_actions(window, zone, questions, tmp_path):
    asked, _ = questions
    window.tree.selection_set(("Zone|A", "Zone|B"))
    window.merge()
    assert len(asked) == 1 and "Layout B fits A turned rot270 (agreement 1.00" in asked[0]     # they fit: one question
    assert read_layouts(zone)["r3"]["layout"] == "A" and not window.tree.exists("Zone|B")
    window.tree.selection_set("Zone|A|r2")
    window.split()
    assert read_layouts(zone)["r2"]["layout"] == "B" and window.tree.selection() == ("Zone|B|r2",)
    window.delete()
    assert "r2" not in read_layouts(zone) and not window.tree.exists("Zone|B")
    assert (tmp_path / TRASH / "Zone" / "r2").is_dir() and str(tmp_path / TRASH / "Zone") in asked[-1]
    window.tree.selection_set("Zone|A")
    window.merge()
    assert "two layouts" in window.status.cget("text")


def test_window_moves_a_run_into_the_selected_layout(window, zone, questions):
    asked, _ = questions
    window.tree.selection_set(("Zone|B|r3", "Zone|A"))
    window.move()
    assert "Run r3 fits A turned rot270 (agreement 1.00" in asked[0] and "don't look" not in asked[0]
    assert read_layouts(zone)["r3"]["layout"] == "A" and window.tree.selection() == ("Zone|A|r3",)
    assert window.tree.item("Zone|A", "open") and "moved to layout A" in window.status.cget("text")


@pytest.mark.parametrize("selected", [("Zone|A|r1",), ("Zone|A|r1", "Zone|A|r2"), ("Zone|A|r1", "Zone|B", "Zone|C"),
                                      ("Zone|A", "Zone|B"), ("Zone|A|r1", "Zone|?")])
def test_window_move_needs_a_run_and_a_layout(window, zone, questions, selected):
    save_run(zone, "r9", make_map(3))                    # not sorted yet: layout ?
    window.refresh()
    window.tree.selection_set(selected)
    window.move()
    assert questions[0] == [] and "one run and one layout" in window.status.cget("text")


def wait_until_regrouped(window):
    end = time.monotonic() + 30
    while str(window.buttons["regroup"].cget("state")) == "disabled":
        assert time.monotonic() < end
        window.root.update()
        time.sleep(0.01)


def test_window_regroups_a_zone_in_the_background(window, zone, questions):
    asked, answers = questions
    answers += [False, True]
    window.tree.selection_set("Zone")
    window.regroup()
    assert all(str(b.cget("state")) == "disabled" for b in window.buttons.values())    # until it's done
    assert window.status.cget("text") == "Sorting the runs of Zone again: 0 of 4 done..."
    wait_until_regrouped(window)
    assert "r3: layout B -> A" in asked[0] and "r1" not in asked[0]
    assert read_layouts(zone)["r3"]["layout"] == "B" and window.status.cget("text") == "Not regrouped."   # said no
    window.regroup()
    wait_until_regrouped(window)
    assert read_layouts(zone)["r3"]["layout"] == "A" and not window.tree.exists("Zone|B")
    window.tree.selection_set("Zone")
    window.regroup()                                     # sorted by today's rules already
    wait_until_regrouped(window)
    assert len(asked) == 2 and "stay as they are" in window.status.cget("text")


def test_window_says_at_once_when_layouts_json_is_broken(window, zone):
    (zone / "layouts.json").write_text("{", encoding="utf-8")
    window.tree.selection_set("Zone")
    window.regroup()
    assert window.status.cget("text").startswith("Not regrouped: ")


def test_window_says_why_a_zone_could_not_be_regrouped(window, monkeypatch):
    def broken(*args):
        raise OSError("disk gone")

    monkeypatch.setattr(browse, "regroup_zone", broken)
    window.tree.selection_set("Zone")
    window.regroup()
    wait_until_regrouped(window)
    assert window.status.cget("text") == "Not regrouped: disk gone"


@pytest.mark.parametrize("selected", [(), ("Zone|A",), ("Zone", "Zone|A")])
def test_window_regroup_needs_a_zone(window, selected):
    window.tree.selection_set(selected)
    window.regroup()
    assert "one zone" in window.status.cget("text") and str(window.buttons["regroup"].cget("state")) != "disabled"


def test_long_list_of_changes_is_cut(window, zone, questions, monkeypatch):
    known = {f"r{i}": entry("A") for i in range(50)}
    monkeypatch.setattr(browse, "regroup_zone", lambda *a: (known, {n: entry("B") for n in known}))
    questions[1].append(False)
    window.tree.selection_set("Zone")
    window.regroup()
    wait_until_regrouped(window)
    assert questions[0][0].count("layout A -> B") == browse.MAX_CHANGES_SHOWN and "... and 30 more" in questions[0][0]


@pytest.mark.parametrize("press, answer", [("Merge", True), ("Cancel", False), (None, False)])
def test_ask_fit_shows_the_maps_and_waits_for_a_button(tk_root, press, answer):
    parent = tk.Toplevel(tk_root)
    parent.geometry("200x100+-5000+-5000")               # where nobody sees it; the question opens next to it
    parent.update()
    texts = []

    def widgets(w):
        return [w, *(x for c in w.winfo_children() for x in widgets(c))]

    def click():
        dialog = next(w for w in parent.winfo_children() if isinstance(w, tk.Toplevel))
        inside = widgets(dialog)
        labels = [w for w in inside if w.winfo_class() == "TLabel"]
        texts.extend(w.cget("text") for w in labels)
        assert any(w.cget("image") for w in labels)
        if press is None:
            dialog.tk.call(dialog.protocol("WM_DELETE_WINDOW"))        # the window's X
        else:
            next(w for w in inside if w.winfo_class() == "TButton" and w.cget("text") == press).invoke()

    parent.after(200, click)
    got = ask_fit(parent, "Merge", "Really?", "Careful.", np.full((900, 3000, 3), 80, np.uint8))
    parent.destroy()
    assert got is answer and "Really?" in texts and "Careful." in texts


def test_ask_fit_closed_before_it_shows_is_a_no(tk_root):
    parent = tk.Toplevel(tk_root)
    parent.geometry("200x100+-5000+-5000")
    parent.update()
    parent.after(0, lambda: next(w for w in parent.winfo_children() if isinstance(w, tk.Toplevel)).destroy())
    assert ask_fit(parent, "Merge", "Really?", "", np.zeros((50, 50, 3), np.uint8)) is False
    parent.destroy()


def test_split_run_is_in_view_afterwards(window):
    window.tree.selection_set("Zone|A|r2")
    window.split()
    assert window.tree.item("Zone", "open") and window.tree.item("Zone|D", "open")


def test_run_list_has_a_scrollbar(window):
    assert window.tree.cget("yscrollcommand")


def test_window_says_a_run_was_trashed_when_layouts_json_is_broken(window, zone, tmp_path):
    window.tree.selection_set("Zone|A|r2")
    (zone / "layouts.json").write_text("{", encoding="utf-8")
    window.delete()
    assert (tmp_path / TRASH / "Zone" / "r2").is_dir() and not (zone / "r2").exists()
    text = window.status.cget("text")
    assert text.startswith("Run r2 moved to ") and "layouts.json" in text and "Not deleted" not in text


def test_window_warns_before_merging_maps_that_do_not_fit(window, zone, questions):
    asked, answers = questions
    answers += [False]
    window.tree.selection_set(("Zone|A", "Zone|C"))
    window.merge()
    assert len(asked) == 1 and "(agreement 0." in asked[0] and "don't look like one layout" in asked[0]
    assert read_layouts(zone)["r4"]["layout"] == "C" and window.status.cget("text") == "Not merged."


def test_main_prints_config_problems(monkeypatch, capsys, tmp_path):
    # e.g. the runs an older version left in the project folder, moved into userdata/ by load_config
    from poe2layout import winapi
    from poe2layout.config import config_from_dict

    class FakeTk:
        def title(self, text): pass
        def mainloop(self): pass

    cfg, _ = config_from_dict({"data_dir": str(tmp_path)})
    monkeypatch.setattr(browse, "load_config", lambda: (cfg, ["moved runs from the project folder into userdata/"]))
    monkeypatch.setattr(winapi, "set_dpi_aware", lambda: None)
    monkeypatch.setattr(browse.tk, "Tk", FakeTk)
    monkeypatch.setattr(browse, "Browser", lambda *a: None)
    assert browse.main() == 0
    assert "moved runs from the project folder into userdata/" in capsys.readouterr().out


def test_main_with_the_capture_folders_does_not_read_config(monkeypatch, tmp_path):
    # started by the capture's Runs button: its folders, not config.json's (which may have been saved since)
    from poe2layout import winapi

    class FakeTk:
        def title(self, text): pass
        def mainloop(self): pass

    def no_config():
        raise AssertionError("config.json read")

    opened = []
    monkeypatch.setattr(browse, "load_config", no_config)
    monkeypatch.setattr(winapi, "set_dpi_aware", lambda: None)
    monkeypatch.setattr(browse.tk, "Tk", FakeTk)
    monkeypatch.setattr(browse, "Browser", lambda root, runs, trash: opened.append((runs, trash)))
    assert browse.main(tmp_path / "runs", tmp_path / "trash") == 0
    assert opened == [(tmp_path / "runs", tmp_path / "trash")]


def test_browse_command_passes_the_folders(monkeypatch, tmp_path):
    import runpy
    import sys
    calls = []
    monkeypatch.setattr(browse, "main", lambda runs=None, trash=None: calls.append((runs, trash)) or 0)
    monkeypatch.setattr(sys, "argv", ["poe2layout", "browse", "--runs-dir", str(tmp_path / "r"),
                                      "--trash-dir", str(tmp_path / "t")])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("poe2layout", run_name="__main__")
    assert stop.value.code == 0 and calls == [(tmp_path / "r", tmp_path / "t")]
    monkeypatch.setattr(sys, "argv", ["poe2layout", "browse"])
    with pytest.raises(SystemExit):
        runpy.run_module("poe2layout", run_name="__main__")
    assert calls[-1] == (None, None)
