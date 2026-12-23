"""Groups the saved runs of a zone into layouts, even when one is a mirrored or turned copy of another.

The Tab map shows the ground squashed vertically: walls that run along the world axes show up at +-38.66 deg on
screen instead of +-45: the ground is squashed to 0.8, and atan(0.8) = 38.66 deg. On saved runs, turned copies of one
layout fit each other better at this angle than at the 39.5 deg used before. So a mirror or quarter turn in the
world is only a plain flip along the screen axes. Along the diagonals it's a transpose stretched by k = 0.8.
TRANSFORMS holds the world's 8 mirrors and rotations as they look on screen.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from .logs import get_logger
from .matching import locate

log = get_logger("layouts")

_K = 0.8                            # the Tab map squashes the ground vertically to 0.8
TRANSFORMS = {                      # name -> 2x2 matrix on (x, y) screen pixels; det < 0 means mirrored
    "id": ((1, 0), (0, 1)),
    "flip_h": ((-1, 0), (0, 1)),
    "flip_v": ((1, 0), (0, -1)),
    "rot180": ((-1, 0), (0, -1)),
    "diag": ((0, 1 / _K), (_K, 0)),
    "anti_diag": ((0, -1 / _K), (-_K, 0)),
    "rot90": ((0, -1 / _K), (_K, 0)),
    "rot270": ((0, 1 / _K), (-_K, 0)),
}
# Which of them one run of a zone can show against another (data/zones.json, "orientations"). The game's zone data says
# how each zone may turn its maps: some never turn (upright), Jungle Ruins only turns and never mirrors, most allow
# all 8. Trying only those keeps a mirrored map of a zone that never mirrors from passing as the same layout.
ORIENTATIONS = {
    "any": tuple(TRANSFORMS),
    "turns": ("id", "rot90", "rot180", "rot270"),
    "upright": ("id",),
}


@dataclass(frozen=True)
class LayoutThresholds:
    """Two runs are the same layout in two cases. The first is when one map fits into the other with an outline
    agreement of at least `same` (same layout is about 0.85-0.95 in tests, different about 0.3) and their footprints
    overlap by at least `same_min_shape`. Zones built from shared pieces score 0.65-0.85 on a single common room or
    town alone (Excavation 0.66 / 0.20, Deshar's town up to 0.85 / 0.10). The second is when their footprints overlap
    by at least `same_shape` with an outline agreement of at least `shape_floor`. That covers zones that shuffle the
    obstacles inside one outer shape. On maps without scraps (see outline.finished_map), such runs overlap by 0.87-0.95
    (Jungle Ruins, The Grelwood) and different layouts by 0.79 at most (Deshar, Freythorn)."""
    same: float = 0.65
    same_min_shape: float = 0.5
    same_shape: float = 0.82
    shape_floor: float = 0.4

    def same_layout(self, agreement: float, shape: float) -> bool:
        return ((agreement >= self.same and shape >= self.same_min_shape)
                or (agreement >= self.shape_floor and shape >= self.same_shape))


DEFAULT_THRESHOLDS = LayoutThresholds()

# ---------------------------------------------------------------- orientations

def _matrix(name: str) -> np.ndarray:
    return np.array(TRANSFORMS[name], np.float64)


def transform_name(A) -> str:
    """The TRANSFORMS entry with matrix A."""
    return next(n for n in TRANSFORMS if np.allclose(_matrix(n), A, atol=1e-6))


def transform_then(first: str, second: str) -> str:
    """The orientation you get by applying `first`, then `second`."""
    return transform_name(_matrix(second) @ _matrix(first))


def transform_inverse(name: str) -> str:
    return transform_name(np.linalg.inv(_matrix(name)))


def is_mirrored(name: str) -> bool:
    return bool(np.linalg.det(_matrix(name)) < 0)


def transform_map(m: np.ndarray, name: str) -> np.ndarray:
    """The map image as seen through one of the TRANSFORMS."""
    if name == "id":
        return m
    if name in ("flip_h", "flip_v", "rot180"):     # exact, no resampling
        out = m[:, ::-1] if name == "flip_h" else m[::-1] if name == "flip_v" else m[::-1, ::-1]
        return np.ascontiguousarray(out)
    h, w = m.shape
    A = _matrix(name)
    corners = A @ np.array([[0, w - 1, 0, w - 1], [0, 0, h - 1, h - 1]], np.float64)
    lo = corners.min(axis=1)
    # The last pixel centre lands at corners.max: one more pixel past it would stay empty.
    size = np.floor(corners.max(axis=1) - lo + 1e-6).astype(int) + 1
    out = cv2.warpAffine(m, np.hstack([A, -lo[:, None]]), (int(size[0]), int(size[1])), flags=cv2.INTER_LINEAR)
    return (out > 64).astype(np.uint8) * 255 if m.max() > 1 else (out > 0).astype(np.uint8)


# ---------------------------------------------------------------- map comparison

class MapView:
    """One orientation of a saved map, plus what the comparisons compute from it (computed only once)."""

    def __init__(self, image: np.ndarray):
        self.image = image
        self.coarse_cache: dict[int, np.ndarray] = {}     # see matching.coarse_features
        self._footprint: np.ndarray | None = None

    @property
    def footprint(self) -> np.ndarray:
        """The filled area the map covers: walls thickened, gaps closed and enclosed space filled in."""
        if self._footprint is None:
            f = cv2.dilate(self.image, np.ones((31, 31), np.uint8))
            f = cv2.morphologyEx(f, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8))
            f = cv2.copyMakeBorder(f, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            outside = f.copy()
            cv2.floodFill(outside, None, (0, 0), 255)
            self._footprint = ((f > 0) | (outside == 0))[1:-1, 1:-1]
        return self._footprint


class MapVariants:
    """A saved map in all orientations, built the first time it's needed."""

    def __init__(self, image: np.ndarray):
        self._views = {"id": MapView(image)}
        self.pixels = int((image > 0).sum())

    @property
    def base(self) -> MapView:
        return self._views["id"]

    def view(self, name: str) -> MapView:
        if name not in self._views:
            self._views[name] = MapView(transform_map(self.base.image, name))
        return self._views[name]


def footprint_iou(fa: np.ndarray, fb: np.ndarray, dx: int, dy: int) -> float:
    """IoU of footprint fa placed at (dx, dy) in fb's coordinates, so fa pixel (x, y) is fb pixel (x+dx, y+dy)."""
    x0, y0 = min(0, dx), min(0, dy)
    x1, y1 = max(fb.shape[1], dx + fa.shape[1]), max(fb.shape[0], dy + fa.shape[0])
    A = np.zeros((y1 - y0, x1 - x0), bool)
    B = A.copy()
    A[dy - y0:dy - y0 + fa.shape[0], dx - x0:dx - x0 + fa.shape[1]] = fa
    B[-y0:-y0 + fb.shape[0], -x0:-x0 + fb.shape[1]] = fb
    union = int((A | B).sum())
    return float((A & B).sum()) / union if union else 0.0


def run_fit(a: MapVariants, b: MapVariants, orientations: tuple[str, ...] = ORIENTATIONS["any"]
            ) -> tuple[float, float, str]:
    """Returns (outline agreement, shape overlap, orientation) of two maps at their best fit. We look for the smaller
    map inside the bigger one in each of the given orientations (an ORIENTATIONS entry: each holds the inverse of
    every turn in it, so swapping the maps keeps them valid). The orientation is the TRANSFORMS entry that turns a's
    map into b's.

    Shape overlap is the IoU of the two filled footprints at that placement. Some zones (Clearfell) keep their outer
    shape but shuffle the obstacles inside. Then the walls only agree about 0.5, just like different layouts that
    share one stretch of path, but the footprints still cover each other (0.79 against at most 0.62)."""
    # We refine one peak per orientation. In all 222 pairs of saved runs (Nov 2026), the winning placement of every
    # same-layout pair was its orientation's strongest coarse peak; weaker peaks only ever won between different
    # layouts. Doing 8 full-size refinements instead of 24 sorted a new Deshar run (with 18 saved) in about a third of
    # the time.
    swapped = a.pixels > b.pixels
    if swapped:
        a, b = b, a
    best = None
    for name in orientations:
        v = a.view(name)
        dx, dy, ag = locate(v.image, b.base.image, cache=b.base.coarse_cache, partial_cache=v.coarse_cache)
        if best is None or ag > best[0]:
            best = (ag, v, dx, dy, name)
    ag, v, dx, dy, name = best
    shape = footprint_iou(v.footprint, b.base.footprint, dx, dy)
    return ag, shape, transform_inverse(name) if swapped else name


# ---------------------------------------------------------------- grouping

def layout_names(used: set[str]) -> Iterator[str]:
    """A, B, ..., Z, AA, AB, ..., skipping names that are taken."""
    i = 0
    while True:
        s, k = "", i
        while True:
            s = chr(65 + k % 26) + s
            k = k // 26 - 1
            if k < 0:
                break
        if s not in used:
            yield s
        i += 1


def layout_order(name: str) -> tuple[int, str]:
    """Sort key for the order the names were handed out in: A < Z < AA."""
    return len(name), name


def group_runs(zone: str, runs: list[tuple[str, MapVariants]], known: dict,
               thresholds: LayoutThresholds = DEFAULT_THRESHOLDS,
               notes: list[str] | None = None, orientations: str = "any") -> tuple[dict[str, dict], bool]:
    """Sort runs [(instance id, maps)] into layouts. `known` is the previous result (layouts.json): runs found there
    keep their group, so each new run is only compared against the others once. A run that fits several groups joins
    them together (two runs that explored different halves get linked by a third one that saw both).

    The maps must have one scale: library.load_run brings runs filmed at other screen sizes to one.

    A run with "manual": true was placed by hand in the run browser. Its layout is never joined to another one here,
    so a run split out by hand stays apart. A new run that fits such a layout and others joins the one it fits best:
    the highest outline agreement with any of its runs, then the highest shape overlap, then the oldest.

    notes: when given, the line about each new run goes there instead of into the log (see RunLibrary.layouts).

    orientations: the ORIENTATIONS key of the zone. Only those turns are tried when a new run is compared.

    Returns ({instance id: {"layout", "orientation", "mirrored"[, "manual"]}}, changed)."""
    ids = {n for n, _ in runs}
    maps = dict(runs)
    allowed = ORIENTATIONS[orientations]
    groups = {n: g["layout"] for n, g in known.items()
              if n in ids and isinstance(g, dict) and g.get("orientation") in TRANSFORMS}
    orient = {n: known[n]["orientation"] for n in groups}
    manual = {n for n in groups if known[n].get("manual")}
    pinned = {groups[n] for n in manual}        # these layouts keep their letter, since they never merge
    changed = len(groups) != len(known)
    for n, variants in runs:
        if n in groups:
            continue
        hits: dict[str, str] = {}               # group -> orientation of this run against that group
        fits: dict[str, tuple[float, float]] = {}   # group -> (agreement, shape) of the run in it that gave the hit
        for m, g in list(groups.items()):
            if g in hits and not pinned:        # one hit is enough, unless we need each group's best one
                continue
            ag, shape, tf = run_fit(variants, maps[m], allowed)
            if thresholds.same_layout(ag, shape) and (g not in fits or (ag, shape) > fits[g]):
                hits[g], fits[g] = transform_then(tf, orient[m]), (ag, shape)
        if hits:
            # join the pinned group if that's the best fit; else merge every other group this run links to into the
            # oldest one
            best = max(sorted(hits, key=layout_order), key=fits.get)
            keep = best if best in pinned else min(hits.keys() - pinned, key=layout_order)
            for g, tf in hits.items():
                if g == keep or g in pinned or keep in pinned:
                    continue
                # turns group g's reference into keep's: undo this run's turn against g, then apply keep's
                d = transform_then(transform_inverse(tf), hits[keep])
                for m in [m for m, mg in groups.items() if mg == g]:
                    groups[m], orient[m] = keep, transform_then(orient[m], d)
            groups[n], orient[n] = keep, hits[keep]
        else:
            groups[n], orient[n] = next(layout_names(set(groups.values()))), "id"
        changed = True
        turn = f", {orient[n]}{' (mirrored)' if is_mirrored(orient[n]) else ''}" if orient[n] != "id" else ""
        note = f"run {n} of {zone!r} is layout {groups[n]}{'' if hits else ' (new layout)'}{turn}"
        if notes is None:
            log.info(note)
        else:
            notes.append(note)
    out = {n: {"layout": groups[n], "orientation": orient[n], "mirrored": is_mirrored(orient[n]),
               **({"manual": True} if n in manual else {})} for n in sorted(groups)}
    changed |= any(known.get(n) != g for n, g in out.items())
    return out, changed


def with_old_letters(new: dict[str, dict], old: dict[str, dict]) -> dict[str, dict]:
    """The result `new` of sorting the runs again, written like `old` where they say the same, so that only real
    changes differ: a layout takes the old letter most of its runs had, and its turns are counted from the same run
    as before. A letter whose runs all went elsewhere isn't given to another layout. Layouts with runs placed by hand
    keep the letter and turns they have in `new`."""
    by_hand = {g["layout"] for g in new.values() if g.get("manual")}
    letters = {name: name for name in by_hand}                      # new letter -> letter to write
    shared = Counter((g["layout"], old[n]["layout"]) for n, g in new.items() if n in old)
    for (name, was), _ in sorted(shared.items(), key=lambda kv: (-kv[1], *map(layout_order, reversed(kv[0])))):
        if name not in letters and was not in letters.values():
            letters[name] = was
    taken = {*letters.values(), *(g["layout"] for g in old.values())}
    for name in sorted({g["layout"] for g in new.values()} - letters.keys(), key=layout_order):
        letters[name] = next(layout_names(taken))
        taken.add(letters[name])
    turns = {}                                                      # new letter -> turn onto the old reference
    for name in letters.keys() - by_hand:
        back = Counter(transform_then(transform_inverse(g["orientation"]), old[n]["orientation"])
                       for n, g in new.items()
                       if g["layout"] == name and n in old and old[n]["layout"] == letters[name])
        turns[name] = back.most_common(1)[0][0] if back else "id"
    out = {}
    for n, g in new.items():
        turn = transform_then(g["orientation"], turns.get(g["layout"], "id"))
        out[n] = {**g, "layout": letters[g["layout"]], "orientation": turn, "mirrored": is_mirrored(turn)}
    return out
