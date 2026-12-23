"""The run browser (python -m poe2layout browse): the saved runs by zone and layout, with their pictures, and fixing
a wrong grouping by hand: merge two layouts, move a run into another layout, split a run out into a layout of its own,
or move a run to the trash.

All runs of the layouts it changes get "manual": true in layouts.json, so the automatic grouping leaves them where you
put them (see layouts.group_runs). It's a program of its own, so it works with or without a capture running, and
comparing maps never holds up the capture's window.
"""
from __future__ import annotations

import base64
import shutil
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np

from .config import ConfigError, MoveError, load_config
from .files import imread, read_json, write_json_atomic
from .layouts import (
    DEFAULT_THRESHOLDS,
    ORIENTATIONS,
    MapVariants,
    group_runs,
    is_mirrored,
    layout_names,
    layout_order,
    run_fit,
    transform_inverse,
    transform_then,
    with_old_letters,
)
from .library import LAYOUTS, layouts_lock, load_run, read_layouts, saved_run_folders
from .matching import locate
from .render import BACKGROUND_GRAY, WALL_COLOR
from .tooltip import Tooltip
from .winapi import lower_thread_priority
from .zones import ZoneData

TRASH = "trash"                        # <data_dir>/trash/<zone>/<instance id>: deleted runs, for you to empty. Not
                                       # in runs/, which gets published as it is
PICTURES = ("labels.png", "path.png", "map.png", "floors.png")
UNSORTED = "?"                         # the layout shown for a run that layouts.json doesn't have (yet)
BUTTON_HELP = {
    "merge": "Select two layouts of one zone (Ctrl+click): moves the runs of the later one into the earlier one. "
             "You see both maps on top of each other before anything is written.",
    "move": "Select a run and another layout of its zone (Ctrl+click): moves the run into that layout. You see both "
            "maps on top of each other before anything is written.",
    "split": "Puts the selected run into a new layout of its own. The automatic grouping leaves it there.",
    "delete": "Moves the selected run's folder to trash/<Zone>/ in data_dir, after asking. Empty that folder "
              "yourself.",
    "regroup": "Sorts all runs of the selected zone into layouts again, by the rules this version uses. That can take "
               "minutes for many runs. Runs placed by hand stay where they are, and you see what would change before "
               "anything is written.",
    "refresh": "Reads the saved runs again, e.g. after the capture saved a new one.",
}

BASE_COLOR, MOVED_COLOR, BOTH_COLOR = WALL_COLOR, (40, 140, 255), (255, 255, 255)     # BGR, see overlay
SAME_WALL_PX = 7                       # walls this close count as the same, like in matching.agreement
MAX_CHANGES_SHOWN = 20                 # a longer list of changes is cut in the question before regrouping
POLL_MS = 200                          # how often the window looks how far regrouping is
QUESTION_SIZE = (900, 600)             # the most room the overlay gets in a question (px)


@dataclass
class Comparison:
    """How well a run fits a layout, for you to judge before anything is written."""
    agreement: float           # see layouts.run_fit
    shape: float
    turn: str                  # how what gets moved is turned against the layout
    run: str                   # the run that was compared
    against: str               # the run of the layout it was compared with
    picture: np.ndarray        # both maps on top of each other (see overlay)


def overlay(base: MapVariants, moved: MapVariants, turn: str) -> np.ndarray:
    """The map `moved`, turned by `turn` (a TRANSFORMS entry), on top of the map `base` where it fits best. Walls only
    base has are BASE_COLOR, walls only moved has are MOVED_COLOR, and walls both have are BOTH_COLOR."""
    a, b = base.base.image, moved.view(turn).image
    if moved.pixels <= base.pixels:                       # like run_fit: the smaller map is looked for in the bigger
        dx, dy, _ = locate(b, a)
    else:
        dx, dy, _ = locate(a, b)
        dx, dy = -dx, -dy
    x0, y0 = min(0, dx), min(0, dy)
    w, h = max(a.shape[1], dx + b.shape[1]) - x0, max(a.shape[0], dy + b.shape[0]) - y0
    walls = []
    line = np.ones((1 + max(w, h) // 700,) * 2, np.uint8)     # thicker on big maps, which are shown scaled down
    for m, x, y in ((a, -x0, -y0), (b, dx - x0, dy - y0)):
        whole = np.zeros((h, w), np.uint8)
        whole[y:y + m.shape[0], x:x + m.shape[1]] = m
        walls.append(cv2.dilate(whole, line))
    wall_a, wall_b = walls
    near = np.ones((SAME_WALL_PX, SAME_WALL_PX), np.uint8)
    img = np.full((h, w, 3), BACKGROUND_GRAY, np.uint8)
    img[wall_a > 0], img[wall_b > 0] = BASE_COLOR, MOVED_COLOR
    img[((wall_a > 0) & (cv2.dilate(wall_b, near) > 0)) | ((wall_b > 0) & (cv2.dilate(wall_a, near) > 0))] = BOTH_COLOR
    x, y, w, h = cv2.boundingRect(wall_a | wall_b)            # the maps have wide empty edges
    return img[max(0, y - 10):y + h + 10, max(0, x - 10):x + w + 10]


# ---------------------------------------------------------------- layouts.json


def _entry(layout: str, orientation: str) -> dict:
    return {"layout": layout, "orientation": orientation, "mirrored": is_mirrored(orientation)}


def _by_hand(known: dict, *layouts: str) -> None:
    """Mark every run of these layouts as placed by hand. That covers the runs that stayed where they were: you looked
    at the layout and told them apart from the run you took out, or together with the one you put in."""
    for g in known.values():
        if g["layout"] in layouts:
            g["manual"] = True


def zone_runs(zone_dir: Path) -> dict[str, dict]:
    """{instance id: its layouts.json entry} of every run saved in the zone, sorted by id. A run that layouts.json
    doesn't have yet gets layout UNSORTED."""
    known = read_layouts(zone_dir)
    ids = [p.name for p in saved_run_folders(zone_dir)]
    return {n: known.get(n) or {"layout": UNSORTED, "orientation": "id", "mirrored": False} for n in ids}


def merge_layouts(zone_dir: Path, keep: str, other: str, ask=None, zones: ZoneData | None = None) -> dict | None:
    """Move the runs of layout `other` into layout `keep`. How `other` is turned against `keep` comes from comparing
    the first run of each (layouts.run_fit). ask(Comparison), if given, sees that fit and the turn found first; when
    it returns False nothing is written. Returns the new layouts.json (None when ask said no). zones says
    which turns the zone allows; without it all are tried.

    The maps are compared and ask() waits for you outside layouts_lock, so the capture can change layouts.json
    meanwhile. The merge is then done on the file as it is now. If the two runs that were compared are no longer the
    first of their layouts, or were turned, the turn found doesn't hold any more, and it raises ValueError."""
    def firsts(known: dict) -> tuple:
        # only saved runs: a deleted run's entry stays behind when forget_run failed
        saved = {n: g for n, g in known.items() if (zone_dir / n / "map.png").is_file()}
        keep_runs = sorted(n for n, g in saved.items() if g["layout"] == keep)
        other_runs = sorted(n for n, g in saved.items() if g["layout"] == other)
        if not keep_runs or not other_runs or keep == other:
            return None
        return (keep_runs[0], known[keep_runs[0]]["orientation"]), (other_runs[0], known[other_runs[0]]["orientation"])

    compared = firsts(read_layouts(zone_dir))
    if compared is None:
        raise ValueError(f"layouts {keep} and {other} can't be merged")
    (a, a_orient), (b, b_orient) = compared
    run_a, run_b = load_run(zone_dir / a), load_run(zone_dir / b)
    if run_a is None or run_b is None:
        raise ValueError(f"the map of {a if run_a is None else b} could not be read")
    allowed = ORIENTATIONS[zones.orientations(zone_dir.name) if zones else "any"]
    agreement, shape, tf = run_fit(run_b.maps, run_a.maps, allowed)   # b's map -> a's map
    to_keep = transform_then(tf, a_orient)                            # b's map -> keep's
    d = transform_then(transform_inverse(b_orient), to_keep)          # other's -> keep's
    if ask and not ask(Comparison(agreement, shape, d, b, a, overlay(run_a.maps, run_b.maps, tf))):
        return None
    with layouts_lock(zone_dir):
        known = read_layouts(zone_dir)
        if firsts(known) != compared:
            raise ValueError(f"layouts {keep} and {other} changed meanwhile - try the merge again")
        for n, g in known.items():
            if g["layout"] == other:
                known[n] = _entry(keep, transform_then(g["orientation"], d))
        _by_hand(known, keep)
        write_json_atomic(zone_dir / LAYOUTS, known)
    return known


def move_run(zone_dir: Path, run_id: str, to: str, ask=None, zones: ZoneData | None = None) -> dict | None:
    """Move one run into layout `to`. How it's turned there comes from comparing it with the layout's runs, one after
    another until one fits (or else the one that fits best). ask, zones and the result are those of merge_layouts, and
    it raises ValueError in the same cases."""
    known = read_layouts(zone_dir)
    was = known[run_id]["layout"] if run_id in known else None
    others = sorted(n for n, g in known.items() if g["layout"] == to and (zone_dir / n / "map.png").is_file())
    if was == to or not others:
        raise ValueError(f"run {run_id} can't be moved to layout {to}")
    run = load_run(zone_dir / run_id)
    if run is None:
        raise ValueError(f"the map of {run_id} could not be read")
    allowed = ORIENTATIONS[zones.orientations(zone_dir.name) if zones else "any"]
    best = None
    for other in filter(None, (load_run(zone_dir / n) for n in others)):
        agreement, shape, tf = run_fit(run.maps, other.maps, allowed)
        fits = DEFAULT_THRESHOLDS.same_layout(agreement, shape)
        if fits or best is None or (agreement, shape) > best[:2]:
            best = agreement, shape, tf, other
        if fits:
            break
    if best is None:
        raise ValueError(f"no map of layout {to} could be read")
    agreement, shape, tf, other = best
    against = other.folder.name
    turn = transform_then(tf, known[against]["orientation"])
    if ask and not ask(Comparison(agreement, shape, turn, run_id, against, overlay(other.maps, run.maps, tf))):
        return None
    with layouts_lock(zone_dir):
        now = read_layouts(zone_dir)
        if (any(now.get(n) != known.get(n) for n in (run_id, against))
                or not (zone_dir / run_id / "map.png").is_file()):
            raise ValueError(f"run {run_id} or layout {to} changed meanwhile - try again")
        now[run_id] = _entry(to, turn)
        _by_hand(now, to, was)
        write_json_atomic(zone_dir / LAYOUTS, dict(sorted(now.items())))
    return now


def split_run(zone_dir: Path, run_id: str) -> str:
    """Put a run into a new layout of its own, and return the layout's letter."""
    with layouts_lock(zone_dir):
        known = read_layouts(zone_dir)
        was = known[run_id]["layout"] if run_id in known else None
        name = next(layout_names({g["layout"] for n, g in known.items() if n != run_id}))
        known[run_id] = _entry(name, "id")
        _by_hand(known, name, was)
        write_json_atomic(zone_dir / LAYOUTS, dict(sorted(known.items())))
    return name


def regroup_zone(zone_dir: Path, zones: ZoneData | None, notes: list[str]) -> tuple[dict, dict]:
    """Sort all runs of a zone again, except those placed by hand, as if layouts.json only had these. Returns
    (layouts.json as it is, as it would be) and writes nothing (see write_regrouped). notes gets a line for each run
    that's done, so another thread can tell how far it is. zones: see merge_layouts."""
    known = read_layouts(zone_dir)
    runs = [(r.id, r.maps) for r in map(load_run, saved_run_folders(zone_dir)) if r is not None]
    by_hand = {n: g for n, g in known.items() if g.get("manual")}
    turns = zones.orientations(zone_dir.name) if zones else "any"
    new, _ = group_runs(zone_dir.name, runs, by_hand, notes=notes, orientations=turns)
    return known, with_old_letters(new, known)


def regrouping_changes(known: dict, new: dict) -> list[str]:
    """A line for each run that regroup_zone puts somewhere else or turns another way."""
    out = []
    for n, g in new.items():
        was = known.get(n)
        if was is None:
            out.append(f"{n}: not sorted -> layout {g['layout']}")
        elif was["layout"] != g["layout"]:
            out.append(f"{n}: layout {was['layout']} -> {g['layout']}")
        elif was["orientation"] != g["orientation"]:
            out.append(f"{n}: turned {was['orientation']} -> {g['orientation']}")
    return out


def write_regrouped(zone_dir: Path, known: dict, new: dict) -> None:
    """Write what regroup_zone returned. Raises ValueError if layouts.json isn't `known` any more (the capture saved a
    run meanwhile, say)."""
    with layouts_lock(zone_dir):
        if read_layouts(zone_dir) != known:
            raise ValueError("the layouts changed meanwhile - try again")
        write_json_atomic(zone_dir / LAYOUTS, new)


def delete_run(zone_dir: Path, run_id: str, trash_dir: Path) -> Path:
    """Move a run's folder to trash_dir/<zone>/. Returns where it went. Then forget_run drops it from layouts.json."""
    target = trash_dir / zone_dir.name / run_id
    if target.exists():
        target = target.with_name(f"{run_id}_{time.strftime('%Y%m%d_%H%M%S')}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(zone_dir / run_id, target)    # runs_dir may be on another drive than data_dir
    return target


def forget_run(zone_dir: Path, run_id: str) -> None:
    """Drop a run from layouts.json. If this fails, the entry is harmless: the next grouping drops runs that are
    gone."""
    with layouts_lock(zone_dir):
        known = read_layouts(zone_dir)
        if known.pop(run_id, None) is not None:
            write_json_atomic(zone_dir / LAYOUTS, known)


# ---------------------------------------------------------------- the window


def fit(img, width: int, height: int):
    """img scaled down (never up) to fit width x height."""
    s = min(1.0, width / img.shape[1], height / img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA) if s < 1 else img


def photo(img, master: tk.Misc) -> tk.PhotoImage:
    _, buf = cv2.imencode(".png", img)
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()), master=master)


def ask_fit(parent: tk.Misc, title: str, text: str, warning: str, picture: np.ndarray) -> bool:
    """A question with the overlay of the two maps. Waits for the answer: True for the button named like the title,
    False for Cancel, Escape or closing the window."""
    top = tk.Toplevel(parent)
    top.title(title)
    top.transient(parent)
    frame = ttk.Frame(top, padding=10)
    frame.pack()
    ttk.Label(frame, text=text, justify="left").pack(anchor="w")
    if warning:
        ttk.Label(frame, text=warning, foreground="red").pack(anchor="w", pady=(4, 0))
    width, height = QUESTION_SIZE
    shown = photo(fit(picture, width, min(height, top.winfo_screenheight() // 2)), top)
    ttk.Label(frame, image=shown).pack(pady=8)
    answer = []

    def yes() -> None:
        answer.append(True)
        top.destroy()

    ttk.Button(frame, text="Cancel", command=top.destroy).pack(side="right")
    ttk.Button(frame, text=title, command=yes).pack(side="right", padx=(0, 4))
    top.protocol("WM_DELETE_WINDOW", top.destroy)
    top.bind("<Escape>", lambda e: top.destroy())
    top.geometry(f"+{parent.winfo_rootx() + 40}+{parent.winfo_rooty() + 40}")
    top.bind("<Visibility>", lambda e: top.grab_set())     # the browser's own buttons wait for the answer
    top.focus_set()
    parent.wait_window(top)
    return bool(answer)


def runs_text(n: int) -> str:
    return f"{n} run" if n == 1 else f"{n} runs"


def run_facts(meta: dict, entry: dict) -> str:
    turn = entry["orientation"] + (" (mirrored)" if entry.get("mirrored") else "")
    screen = "x".join(map(str, meta["screen"])) if meta.get("screen") else "unknown"
    floors = 1 + len(meta.get("other_floors", []))
    return (f"came from: {meta.get('came_from') or 'unknown'}\nframes: {meta.get('frames')}\nscreen: {screen}\n"
            f"game version: {meta.get('game_version') or 'unknown'}\n"
            f"labels: {len(meta.get('labels', []))}\nfloors: {floors}\nturned: {turn}"
            + ("\nplaced by hand" if entry.get("manual") else ""))


class Browser:
    """The widgets are kept as attributes so the tests can use them. Tree item ids: "zone", "zone|layout" and
    "zone|layout|run"."""

    def __init__(self, root: tk.Misc, runs_dir: Path, trash_dir: Path):
        self.root, self.runs_dir, self.trash_dir = root, runs_dir, trash_dir
        self.zone_data = ZoneData()                 # which turns a merge may try
        self.pictures: dict[str, object] = {}       # the run's pictures as read, scaled again when the window resizes
        self._photos: list[tk.PhotoImage] = []      # Tk drops a picture nothing in Python refers to
        frame = ttk.Frame(root, padding=10)
        frame.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(0, weight=1)

        left = ttk.Frame(frame)
        left.grid(row=0, column=0, sticky="ns")
        self.tree = ttk.Treeview(left, show="tree", selectmode="extended", height=25)
        self.tree.column("#0", width=280)
        scroll = ttk.Scrollbar(left, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="y")
        scroll.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_selected())
        right = ttk.Frame(frame, padding=(10, 0, 0, 0))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        self.facts = ttk.Label(right, text="", justify="left")
        self.facts.grid(row=0, column=0, sticky="w")
        self.tabs = ttk.Notebook(right, width=900, height=650)
        self.tabs.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.images: dict[str, ttk.Label] = {}
        for name in PICTURES:
            self.images[name] = ttk.Label(self.tabs, anchor="center")
            self.tabs.add(self.images[name], text=name.removesuffix(".png"))
        self.tabs.bind("<Configure>", lambda e: self._draw())

        controls = ttk.Frame(frame)
        controls.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.buttons = {
            "merge": ttk.Button(controls, text="Merge 2 layouts", command=self.merge),
            "move": ttk.Button(controls, text="Move run", command=self.move),
            "split": ttk.Button(controls, text="Split run out", command=self.split),
            "delete": ttk.Button(controls, text="Delete run", command=self.delete),
            "regroup": ttk.Button(controls, text="Regroup zone", command=self.regroup),
            "refresh": ttk.Button(controls, text="Refresh", command=self.refresh),
        }
        for name, b in self.buttons.items():
            b.pack(side="left", padx=(0, 4))
            Tooltip(b, BUTTON_HELP[name])
        self.status = ttk.Label(controls, text="Select a run, or two layouts of a zone to merge them.")
        self.status.pack(side="left", padx=(10, 0))
        self.refresh()

    def zones(self) -> list[Path]:
        if not self.runs_dir.is_dir():
            return []
        return sorted(p for p in self.runs_dir.iterdir() if p.is_dir())

    def refresh(self) -> None:
        """Read the runs folder again; open zones and the selection stay as they were."""
        open_ = {i for i in self._all_items() if self.tree.item(i, "open")}
        selected = set(self.tree.selection())
        self.tree.delete(*self.tree.get_children())
        for zone_dir in self.zones():
            zone = zone_dir.name
            try:
                runs = zone_runs(zone_dir)
            except (OSError, ValueError) as e:
                self.tree.insert("", "end", zone, text=f"{zone} (layouts.json unreadable: {e})")
                continue
            self.tree.insert("", "end", zone, text=f"{zone} ({runs_text(len(runs))})", open=zone in open_)
            layouts: dict[str, list[str]] = {}
            for n, g in runs.items():
                layouts.setdefault(g["layout"], []).append(n)
            for name in sorted(layouts, key=layout_order):
                lid = f"{zone}|{name}"
                self.tree.insert(zone, "end", lid, text=f"layout {name} ({runs_text(len(layouts[name]))})",
                                 open=lid in open_)
                for n in layouts[name]:
                    g = runs[n]
                    turn = "" if g["orientation"] == "id" else f"  {g['orientation']}"
                    by_hand = "  (by hand)" if g.get("manual") else ""
                    self.tree.insert(lid, "end", f"{lid}|{n}", text=f"{n}{turn}{by_hand}")
        self.tree.selection_set([i for i in selected if self.tree.exists(i)])

    def _all_items(self, parent: str = "") -> list[str]:
        out = []
        for i in self.tree.get_children(parent):
            out += [i, *self._all_items(i)]
        return out

    def _selected(self, depth: int) -> list[list[str]]:
        """The selected items that are zones (depth 1), layouts (2) or runs (3), split into their parts."""
        return [i.split("|") for i in self.tree.selection() if i.count("|") == depth - 1]

    def show_selected(self) -> None:
        runs = self._selected(3)
        if len(runs) != 1 or len(self.tree.selection()) != 1:
            return
        zone, _, run_id = runs[0]
        folder = self.runs_dir / zone / run_id
        try:
            meta = read_json(folder / "meta.json", default={})
            self.facts.configure(text=f"{zone} / {run_id}\n" + run_facts(meta, zone_runs(self.runs_dir / zone)[run_id]))
        except (OSError, ValueError, KeyError) as e:
            self.facts.configure(text=f"{zone} / {run_id}\ncould not be read: {e}")
        self.pictures = {name: imread(folder / name) for name in PICTURES}
        for name in PICTURES:                   # floors.png only exists for runs with several floors
            self.tabs.tab(self.images[name], state="normal" if self.pictures[name] is not None else "hidden")
        self._draw()

    def _draw(self) -> None:
        w, h = max(50, self.tabs.winfo_width() - 10), max(50, self.tabs.winfo_height() - 30)
        self._photos = []
        for name, label in self.images.items():
            img = self.pictures.get(name)
            if img is None:
                label.configure(image="")
                continue
            self._photos.append(photo(fit(img, w, h), self.root))
            label.configure(image=self._photos[-1])

    def _say(self, text: str, error: bool = False) -> None:
        self.status.configure(text=text, foreground="red" if error else "")

    def _show_run(self, zone: str, layout: str, run_id: str) -> None:
        """Read the runs again and select this one, with its layout opened."""
        self.refresh()
        item = f"{zone}|{layout}|{run_id}"
        self.tree.selection_set(item)
        self.tree.see(item)

    def _ask(self, title: str, question: str, what: str, to: str, found: Comparison) -> bool:
        turned = "the same way round" if found.turn == "id" else (
            f"turned {found.turn}{' (mirrored)' if is_mirrored(found.turn) else ''}")
        text = (f"{question}\n\n{what} fits {to} {turned} (agreement {found.agreement:.2f}, overlap "
                f"{found.shape:.2f}).\nBlue: run {found.against} of layout {to}. Orange: run {found.run}. White: both.")
        warning = "" if DEFAULT_THRESHOLDS.same_layout(found.agreement, found.shape) else (
            "These maps don't look like one layout, so the turn may be wrong too.")
        return ask_fit(self.root, title, text, warning, found.picture)

    def merge(self) -> None:
        layouts = self._selected(2)
        if len(layouts) != 2 or layouts[0][0] != layouts[1][0] or UNSORTED in (layouts[0][1], layouts[1][1]):
            self._say("Select exactly two layouts of one zone to merge.", error=True)
            return
        zone = layouts[0][0]
        keep, other = sorted((layouts[0][1], layouts[1][1]), key=layout_order)
        question = f"Move the runs of layout {other} into layout {keep} ({zone})?"
        self._say("Comparing the maps...")
        self.root.update_idletasks()
        try:
            done = merge_layouts(self.runs_dir / zone, keep, other,
                                 lambda found: self._ask("Merge", question, f"Layout {other}", keep, found),
                                 self.zone_data)
        except (OSError, ValueError, KeyError) as e:
            self._say(f"Not merged: {e}", error=True)
            return
        if done is None:
            self._say("Not merged.")
            return
        self.refresh()
        self._say(f"Layout {other} of {zone} merged into {keep}.")

    def move(self) -> None:
        runs, layouts = self._selected(3), self._selected(2)
        if (len(runs) != 1 or len(layouts) != 1 or len(self.tree.selection()) != 2 or runs[0][0] != layouts[0][0]
                or layouts[0][1] == UNSORTED):
            self._say("Select one run and one layout of its zone to move it there.", error=True)
            return
        (zone, _, run_id), to = runs[0], layouts[0][1]
        question = f"Move run {run_id} into layout {to} ({zone})?"
        self._say("Comparing the maps...")
        self.root.update_idletasks()
        try:
            done = move_run(self.runs_dir / zone, run_id, to,
                            lambda found: self._ask("Move", question, f"Run {run_id}", to, found), self.zone_data)
        except (OSError, ValueError) as e:
            self._say(f"Not moved: {e}", error=True)
            return
        if done is None:
            self._say("Not moved.")
            return
        self._show_run(zone, to, run_id)
        self._say(f"Run {run_id} of {zone} moved to layout {to}.")

    def split(self) -> None:
        runs = self._selected(3)
        if len(runs) != 1:
            self._say("Select one run to split it out.", error=True)
            return
        zone, _, run_id = runs[0]
        try:
            name = split_run(self.runs_dir / zone, run_id)
        except (OSError, ValueError) as e:
            self._say(f"Not split: {e}", error=True)
            return
        self._show_run(zone, name, run_id)
        self._say(f"Run {run_id} is layout {name} of {zone} now.")

    def regroup(self) -> None:
        """Comparing all maps can take minutes, so that happens on a thread; the buttons are off until it's done."""
        zones = self._selected(1)
        if len(zones) != 1 or len(self.tree.selection()) != 1:
            self._say("Select one zone to sort its runs again.", error=True)
            return
        zone = zones[0][0]
        zone_dir = self.runs_dir / zone
        try:
            total = sum(not g.get("manual") for g in zone_runs(zone_dir).values())
        except (OSError, ValueError) as e:
            self._say(f"Not regrouped: {e}", error=True)
            return
        notes, result = [], []

        def work() -> None:
            lower_thread_priority()                  # the game gets the CPU first
            try:
                result.append(regroup_zone(zone_dir, self.zone_data, notes))
            except Exception as e:                   # shown in the status line, or the buttons would stay off
                result.append(e)

        def look() -> None:
            if thread.is_alive():
                self._say(f"Sorting the runs of {zone} again: {len(notes)} of {total} done...")
                self.root.after(POLL_MS, look)
                return
            for b in self.buttons.values():
                b.configure(state="normal")
            self._finish_regroup(zone, result[0])

        for b in self.buttons.values():
            b.configure(state="disabled")
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        look()

    def _finish_regroup(self, zone: str, result: tuple[dict, dict] | Exception) -> None:
        if isinstance(result, Exception):
            self._say(f"Not regrouped: {result}", error=True)
            return
        known, new = result
        changes = regrouping_changes(known, new)
        if not changes:
            self._say(f"The layouts of {zone} stay as they are.")
            return
        more = len(changes) - MAX_CHANGES_SHOWN
        lines = changes[:MAX_CHANGES_SHOWN] + ([f"... and {more} more"] if more > 0 else [])
        if not messagebox.askyesno("Regroup", f"{zone}: {len(changes)} of {len(new)} runs change:\n\n"
                                   + "\n".join(lines) + "\n\nWrite this?", parent=self.root):
            self._say("Not regrouped.")
            return
        try:
            write_regrouped(self.runs_dir / zone, known, new)
        except (OSError, ValueError) as e:
            self._say(f"Not regrouped: {e}", error=True)
            return
        self.refresh()
        self._say(f"The runs of {zone} are sorted again.")

    def delete(self) -> None:
        runs = self._selected(3)
        if len(runs) != 1:
            self._say("Select one run to delete it.", error=True)
            return
        zone, _, run_id = runs[0]
        if not messagebox.askyesno("Delete", f"Move run {run_id} of {zone} to {self.trash_dir / zone}?",
                                   parent=self.root):
            return
        try:
            target = delete_run(self.runs_dir / zone, run_id, self.trash_dir)
        except OSError as e:                    # a file of it is open in another program, say
            self._say(f"Not deleted: {e}", error=True)
            return
        try:
            forget_run(self.runs_dir / zone, run_id)
            problem = ""
        except (OSError, ValueError) as e:      # layouts.json broken or locked: the run is in the trash all the same
            problem = f", but layouts.json could not be updated ({e})"
        self.pictures = {}
        self._draw()
        self.facts.configure(text="")
        self.refresh()
        self._say(f"Run {run_id} moved to {target}{problem}.", error=bool(problem))


def main(runs_dir: Path | None = None, trash_dir: Path | None = None) -> int:
    """runs_dir and trash_dir: the capture's folders when its Runs button starts the browser (config.json may have
    been saved with others since); otherwise they come from config.json."""
    if runs_dir is None or trash_dir is None:
        try:
            cfg, problems = load_config()
        except ConfigError as e:
            print(f"config.json: {e}")
            return 2
        except MoveError as e:
            print(e)
            return 1
        for problem in problems:                # no log file for the browser
            print(problem)
        runs_dir, trash_dir = cfg.runs_root, cfg.data_root / TRASH
    try:
        from .winapi import set_dpi_aware
        set_dpi_aware()                         # sharp on scaled displays, like the capture's window
        root = tk.Tk()
    except tk.TclError as e:
        print(f"no window: Tcl/Tk doesn't work ({e}) - reinstalling Python with Tcl/Tk may help")
        return 1
    root.title(f"poe2layout runs - {runs_dir}")
    Browser(root, runs_dir, trash_dir)
    root.mainloop()
    return 0
