import itertools

import cv2
import numpy as np
import pytest

from conftest import make_f_map, make_map
from poe2layout import layouts
from poe2layout.layouts import (
    DEFAULT_THRESHOLDS,
    ORIENTATIONS,
    TRANSFORMS,
    MapVariants,
    MapView,
    group_runs,
    is_mirrored,
    layout_names,
    layout_order,
    run_fit,
    transform_inverse,
    transform_map,
    transform_then,
    with_old_letters,
)


def test_transforms_form_a_group():
    for a, b in itertools.product(TRANSFORMS, repeat=2):
        assert transform_then(a, b) in TRANSFORMS
    for a in TRANSFORMS:
        assert transform_then(a, transform_inverse(a)) == "id"
    assert [n for n in TRANSFORMS if is_mirrored(n)] == ["flip_h", "flip_v", "diag", "anti_diag"]
    assert transform_then("rot90", "rot90") == "rot180"


def test_transform_map_exact_flips():
    m = make_map(1)
    assert np.array_equal(transform_map(m, "flip_h"), m[:, ::-1])
    assert np.array_equal(transform_map(transform_map(m, "rot180"), "rot180"), m)
    assert transform_map(m, "rot90").dtype == np.uint8


@pytest.mark.parametrize("name", ["diag", "anti_diag", "rot90", "rot270"])
def test_transform_map_keeps_the_whole_map(name):
    m = np.zeros((200, 300), np.uint8)
    for y in (0, 197):
        for x in (0, 297):
            m[y:y + 3, x:x + 3] = 255                         # a dot in every corner
    out = transform_map(m, name)
    assert cv2.connectedComponents((out > 0).astype(np.uint8))[0] - 1 == 4      # no corner cut off
    assert out[0].any() and out[-1].any() and out[:, 0].any() and out[:, -1].any()   # cropped tight
    assert set(np.unique(out)) == {0, 255}
    assert set(np.unique(transform_map(m // 255, name))) == {0, 1}           # a 0/1 map stays 0/1


@pytest.mark.parametrize("name", ["diag", "anti_diag", "rot90", "rot270"])
@pytest.mark.parametrize("h, w", [(50, 70), (101, 333), (240, 617), (512, 899)])
def test_transform_map_adds_no_empty_edge(name, h, w):
    m = np.zeros((h, w), np.uint8)
    m[0] = m[-1] = m[:, 0] = m[:, -1] = 255                  # a 1 pixel frame around the map
    out = transform_map(m, name)
    assert out[0].any() and out[-1].any() and out[:, 0].any() and out[:, -1].any()


def test_footprint_fills_the_space_inside_the_walls():
    ring = np.zeros((400, 400), np.uint8)
    cv2.circle(ring, (200, 200), 150, 255, 3)
    f = MapView(ring).footprint
    assert f.shape == ring.shape
    assert f[200, 200] and f[200, 60]                         # inside the wall, far from it
    assert not f[5, 5] and not f[200, 5]                      # outside


def test_layout_names_and_order():
    names = list(itertools.islice(layout_names(set()), 28))
    assert names[:3] == ["A", "B", "C"] and names[25:28] == ["Z", "AA", "AB"]
    assert list(itertools.islice(layout_names({"A", "C"}), 2)) == ["B", "D"]
    assert sorted(["AA", "B", "Z", "A"], key=layout_order) == ["A", "B", "Z", "AA"]
    assert min({"AA", "Z"}, key=layout_order) == "Z"


def test_run_fit_same_mirrored_and_different():
    m = make_map(1)
    same, shape, orient = run_fit(MapVariants(m), MapVariants(m[:, ::-1].copy()))
    assert DEFAULT_THRESHOLDS.same_layout(same, shape)
    assert orient == "flip_h"
    other, shape2, _ = run_fit(MapVariants(m), MapVariants(make_map(2)))
    assert not DEFAULT_THRESHOLDS.same_layout(other, shape2)


def test_run_fit_either_way_round():
    m = make_map(1)
    small = transform_map(m[60:, 80:].copy(), "rot90")
    assert run_fit(MapVariants(m), MapVariants(small))[2] == "rot90"
    assert run_fit(MapVariants(small), MapVariants(m))[2] == "rot270"     # the turn back


def test_run_fit_tries_only_the_zones_orientations():
    m = make_f_map()
    mirrored = MapVariants(transform_map(m, "flip_h"))
    assert run_fit(MapVariants(m), mirrored)[2] == "flip_h"
    ag, shape, orient = run_fit(MapVariants(m), mirrored, ORIENTATIONS["turns"])
    assert orient in ORIENTATIONS["turns"] and not DEFAULT_THRESHOLDS.same_layout(ag, shape)
    small = transform_map(m[60:, 80:].copy(), "rot90")
    assert run_fit(MapVariants(small), MapVariants(m), ORIENTATIONS["turns"])[2] == "rot270"
    assert run_fit(MapVariants(small), MapVariants(m), ORIENTATIONS["upright"])[2] == "id"
    assert set(ORIENTATIONS["any"]) == set(TRANSFORMS)


@pytest.fixture(scope="module")
def maps():
    a, b = make_map(1), make_map(2)
    return {"r1": MapVariants(a), "r2": MapVariants(b), "r3": MapVariants(a[::-1].copy()),
            "r4": MapVariants(a[60:, 80:].copy())}


def test_group_runs_from_scratch(maps):
    out, changed = group_runs("Zone", list(maps.items()), {})
    assert changed
    assert out["r1"] == {"layout": "A", "orientation": "id", "mirrored": False}
    assert out["r2"]["layout"] == "B"
    assert out["r3"] == {"layout": "A", "orientation": "flip_v", "mirrored": True}
    assert out["r4"]["layout"] == "A" and out["r4"]["orientation"] == "id"


def test_group_runs_keeps_mirrors_apart_where_the_zone_only_turns():
    m = make_f_map()
    runs = [("r1", MapVariants(m)), ("r2", MapVariants(transform_map(m, "rot90"))),
            ("r3", MapVariants(transform_map(m, "flip_h"))), ("r4", MapVariants(transform_map(m, "diag")))]
    out, _ = group_runs("Zone", runs, {})
    assert {g["layout"] for g in out.values()} == {"A"}
    out, _ = group_runs("Zone", runs, {}, orientations="turns")
    assert out["r2"] == {"layout": "A", "orientation": "rot270", "mirrored": False}   # turned back onto r1
    assert out["r3"]["layout"] == out["r4"]["layout"] == "B"       # the mirror image, in both of its turns


def test_group_runs_keeps_known(maps):
    known = {"r1": {"layout": "C", "orientation": "id", "mirrored": False},
             "r2": {"layout": "A", "orientation": "id", "mirrored": False}}
    out, changed = group_runs("Zone", [("r1", maps["r1"]), ("r2", maps["r2"])], known)
    assert not changed and out == known
    out, changed = group_runs("Zone", [("r1", maps["r1"]), ("r2", maps["r2"]), ("r3", maps["r3"])], known)
    assert changed and out["r3"]["layout"] == "C"
    # a run that's gone from disk gets dropped
    out, changed = group_runs("Zone", [("r1", maps["r1"])], known)
    assert changed and set(out) == {"r1"}


def test_run_linking_two_groups_merges_into_oldest():
    # two runs that explored different ends of one zone, and a third one that saw all of it
    full = np.hstack([make_map(5), make_map(6)])
    left, right = full[:, :1000].copy(), full[:, 400:].copy()
    assert not DEFAULT_THRESHOLDS.same_layout(*run_fit(MapVariants(left), MapVariants(right))[:2])
    known = {"L": {"layout": "B", "orientation": "id", "mirrored": False},
             "R": {"layout": "A", "orientation": "id", "mirrored": False}}
    runs = [("L", MapVariants(left)), ("R", MapVariants(right)), ("X", MapVariants(full))]
    out, _ = group_runs("Zone", runs, known)
    assert {g["layout"] for g in out.values()} == {"A"}


def entry(layout, orientation="id", **more):
    return {"layout": layout, "orientation": orientation, "mirrored": is_mirrored(orientation), **more}


def test_old_letters_stay_with_most_of_their_runs():
    old = {"r1": entry("B"), "r2": entry("B"), "r3": entry("A"), "r4": entry("A"), "r5": entry("A")}
    new = {"r1": entry("A"), "r2": entry("A"), "r3": entry("B"), "r4": entry("B"), "r5": entry("C"), "r6": entry("D")}
    out = with_old_letters(new, old)
    assert [out[n]["layout"] for n in ("r1", "r2", "r3", "r4", "r5", "r6")] == ["B", "B", "A", "A", "C", "D"]
    # a letter whose runs all went elsewhere isn't given to another layout
    out = with_old_letters({"r1": entry("A"), "r2": entry("A"), "r3": entry("B")},
                           {"r1": entry("A"), "r2": entry("B")})
    assert {n: g["layout"] for n, g in out.items()} == {"r1": "A", "r2": "A", "r3": "C"}


def test_old_turns_stay_where_the_runs_still_fit_the_same_way():
    # the same turns against each other, counted from another run: nothing changed
    old = {"r1": entry("A", "rot90"), "r2": entry("A"), "r3": entry("A", "flip_h")}
    back = transform_inverse("rot90")
    new = {n: entry("A", transform_then(g["orientation"], back)) for n, g in old.items()}
    assert new["r1"]["orientation"] == "id" and with_old_letters(new, old) == old
    new["r3"] = entry("A", "rot180")                      # one run is turned another way now: only that one changes
    out = with_old_letters(new, old)
    assert out["r1"] == old["r1"] and out["r2"] == old["r2"] and out["r3"] != old["r3"]


def test_layouts_placed_by_hand_keep_letter_and_turns():
    old = {"r1": entry("B", "flip_h", manual=True), "r2": entry("A"), "r3": entry("A")}
    new = {"r1": entry("B", "flip_h", manual=True), "r2": entry("B", "rot180"), "r3": entry("A")}
    assert with_old_letters(new, old) == new


def test_limits_tell_real_layouts_apart():
    # scores of saved runs without scraps around their maps (Dec 2026)
    same = DEFAULT_THRESHOLDS.same_layout
    assert same(0.52, 0.91) and same(0.57, 0.89)                    # Jungle Ruins, one layout
    assert same(0.86, 0.99) and same(0.73, 0.70)                    # Temple of Kopec, Deshar
    assert not same(0.44, 0.77) and not same(0.43, 0.72)            # Freythorn, different layouts
    assert not same(0.48, 0.73) and not same(0.83, 0.13)            # Jungle Ruins, Deshar


def grouped(monkeypatch, known: dict[str, str], fits: dict[str, tuple], by_hand: str) -> dict[str, str]:
    """{run: layout} after a new run "X" is sorted in. known: {run: its layout}; fits: {run: X's (agreement, shape)
    against it}; by_hand: the layouts whose runs were placed by hand."""
    monkeypatch.setattr(layouts, "run_fit", lambda a, b, orientations: (*fits[b], "id"))
    entries = {n: {"layout": g, "orientation": "id", "mirrored": False, **({"manual": True} if g in by_hand else {})}
               for n, g in known.items()}
    out, _ = group_runs("Zone", [(n, n) for n in [*known, "X"]], entries)
    return {n: g["layout"] for n, g in out.items()}


def test_run_that_fits_layouts_sorted_by_hand_joins_the_best_match(monkeypatch):
    known = {"r1": "A", "r2": "B"}
    out = grouped(monkeypatch, known, {"r1": (0.7, 0.9), "r2": (0.9, 0.8)}, by_hand="AB")
    assert out == {**known, "X": "B"}
    out = grouped(monkeypatch, known, {"r1": (0.8, 0.8), "r2": (0.8, 0.8)}, by_hand="AB")
    assert out == {**known, "X": "A"}                     # equally good: the oldest
    # only one of them was sorted by hand
    out = grouped(monkeypatch, known, {"r1": (0.7, 0.9), "r2": (0.9, 0.8)}, by_hand="B")
    assert out == {**known, "X": "B"}


def test_best_match_counts_every_run_of_a_layout(monkeypatch):
    known = {"r1": "A", "r2": "B", "r3": "B"}             # B's first run fits worse than A's, its second one best
    out = grouped(monkeypatch, known, {"r1": (0.8, 0.8), "r2": (0.7, 0.8), "r3": (0.95, 0.8)}, by_hand="AB")
    assert out == {**known, "X": "B"}


def test_layouts_not_sorted_by_hand_still_merge_next_to_one_that_is(monkeypatch):
    known = {"r1": "A", "r2": "B", "r3": "C"}
    fits = {"r1": (0.7, 0.8), "r2": (0.8, 0.8), "r3": (0.9, 0.8)}
    assert grouped(monkeypatch, known, fits, by_hand="A") == {"r1": "A", "r2": "B", "r3": "B", "X": "B"}
    assert grouped(monkeypatch, known, fits, by_hand="C") == {**known, "X": "C"}
    assert grouped(monkeypatch, known, fits, by_hand="") == {n: "A" for n in [*known, "X"]}
