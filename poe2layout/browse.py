"""The run browser (python -m poe2layout browse): the saved runs by zone and layout, with their pictures, and fixing
a wrong grouping by hand: merge two layouts, split a run out into a layout of its own, or move a run to the trash.

The runs it changes get "manual": true in layouts.json, so the automatic grouping leaves them where you put them (see
layouts.group_runs). It's a program of its own, so it works with or without a capture running, and comparing two
maps for a merge never holds up the capture's window.
"""
from __future__ import annotations

import base64
import shutil
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

from .config import ConfigError, MoveError, load_config
from .files import imread, read_json, write_json_atomic
from .layouts import (
    DEFAULT_THRESHOLDS,
    is_mirrored,
    layout_names,
    layout_order,
    run_fit,
    transform_inverse,
    transform_then,
)
from .library import LAYOUTS, layouts_lock, load_run, read_layouts, saved_run_folders
from .tooltip import Tooltip

TRASH = "trash"                        # <data_dir>/trash/<zone>/<instance id>: deleted runs, for you to empty. Not
                                       # in runs/, which gets published as it is
PICTURES = ("labels.png", "path.png", "map.png", "floors.png")
UNSORTED = "?"                         # the layout shown for a run that layouts.json doesn't have (yet)
BUTTON_HELP = {
    "merge": "Select two layouts of one zone (Ctrl+click): moves the runs of the later one into the earlier one. "
             "You see how well they fit before anything is written.",
    "split": "Puts the selected run into a new layout of its own. The automatic grouping leaves it there.",
    "delete": "Moves the selected run's folder to trash/<Zone>/ in data_dir, after asking. Empty that folder "
              "yourself.",
    "refresh": "Reads the saved runs again, e.g. after the capture saved a new one.",
}

# ---------------------------------------------------------------- layouts.json


def zone_runs(zone_dir: Path) -> dict[str, dict]:
    """{instance id: its layouts.json entry} of every run saved in the zone, sorted by id. A run that layouts.json
    doesn't have yet gets layout UNSORTED."""
    known = read_layouts(zone_dir)
    ids = [p.name for p in saved_run_folders(zone_dir)]
    return {n: known.get(n) or {"layout": UNSORTED, "orientation": "id", "mirrored": False} for n in ids}


def merge_layouts(zone_dir: Path, keep: str, other: str, ask=None) -> dict | None:
    """Move the runs of layout `other` into layout `keep`. How `other` is turned against `keep` comes from comparing
    the first run of each (layouts.run_fit). ask(agreement, shape, turn), if given, sees that fit and the turn found
    first; when it returns False nothing is written. Returns the new layouts.json (None when ask said no).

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
    agreement, shape, tf = run_fit(run_b.maps, run_a.maps)            # b's map -> a's map
    to_keep = transform_then(tf, a_orient)                            # b's map -> keep's
    d = transform_then(transform_inverse(b_orient), to_keep)          # other's -> keep's
    if ask and not ask(agreement, shape, d):
        return None
    with layouts_lock(zone_dir):
        known = read_layouts(zone_dir)
        if firsts(known) != compared:
            raise ValueError(f"layouts {keep} and {other} changed meanwhile - try the merge again")
        for n, g in known.items():
            if g["layout"] == other:
                o = transform_then(g["orientation"], d)
                known[n] = {"layout": keep, "orientation": o, "mirrored": is_mirrored(o)}
            if known[n]["layout"] == keep:
                known[n]["manual"] = True
        write_json_atomic(zone_dir / LAYOUTS, known)
    return known


def split_run(zone_dir: Path, run_id: str) -> str:
    """Put a run into a new layout of its own, and return the layout's letter."""
    with layouts_lock(zone_dir):
        known = read_layouts(zone_dir)
        name = next(layout_names({g["layout"] for n, g in known.items() if n != run_id}))
        known[run_id] = {"layout": name, "orientation": "id", "mirrored": False, "manual": True}
        write_json_atomic(zone_dir / LAYOUTS, dict(sorted(known.items())))
    return name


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
        self.pictures: dict[str, object] = {}       # the run's pictures as read, scaled again when the window resizes
        self._photos: list[tk.PhotoImage] = []      # Tk drops a picture nothing in Python refers to
        frame = ttk.Frame(root, padding=10)
        frame.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(0, weight=1)

        self.tree = ttk.Treeview(frame, show="tree", selectmode="extended", height=25)
        self.tree.column("#0", width=280)
        self.tree.grid(row=0, column=0, sticky="ns")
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
            "split": ttk.Button(controls, text="Split run out", command=self.split),
            "delete": ttk.Button(controls, text="Delete run", command=self.delete),
            "refresh": ttk.Button(controls, text="Refresh", command=self.refresh),
        }
        for name, b in self.buttons.items():
            b.pack(side="left", padx=(0, 4))
            Tooltip(b, BUTTON_HELP[name])
        self.status = ttk.Label(controls, text="Select two layouts of a zone to merge them, or a run.")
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
            ok, buf = cv2.imencode(".png", fit(img, w, h))
            photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
            self._photos.append(photo)
            label.configure(image=photo)

    def _say(self, text: str, error: bool = False) -> None:
        self.status.configure(text=text, foreground="red" if error else "")

    def merge(self) -> None:
        layouts = self._selected(2)
        if len(layouts) != 2 or layouts[0][0] != layouts[1][0] or UNSORTED in (layouts[0][1], layouts[1][1]):
            self._say("Select exactly two layouts of one zone to merge.", error=True)
            return
        zone = layouts[0][0]
        keep, other = sorted((layouts[0][1], layouts[1][1]), key=layout_order)

        def ask(agreement: float, shape: float, turn: str) -> bool:
            scores = f"agreement {agreement:.2f}, overlap {shape:.2f}"
            mirrored = " (mirrored)" if is_mirrored(turn) else ""
            turned = "the same way round" if turn == "id" else f"turned {turn}{mirrored}"
            if not messagebox.askyesno("Merge", f"Move the runs of layout {other} into layout {keep} ({zone})?\n\n"
                                       f"Layout {other} fits {keep} {turned} ({scores}).", parent=self.root):
                return False
            return DEFAULT_THRESHOLDS.same_layout(agreement, shape) or messagebox.askyesno(
                "Merge", f"These maps don't look like one layout ({scores}), so the turn may be wrong too - "
                         "merge anyway?", icon="warning", parent=self.root)

        self._say("Comparing the maps...")
        self.root.update_idletasks()
        try:
            done = merge_layouts(self.runs_dir / zone, keep, other, ask)
        except (OSError, ValueError, KeyError) as e:
            self._say(f"Not merged: {e}", error=True)
            return
        if done is None:
            self._say("Not merged.")
            return
        self.refresh()
        self._say(f"Layout {other} of {zone} merged into {keep}.")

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
        self.refresh()
        self.tree.selection_set(f"{zone}|{name}|{run_id}")
        self._say(f"Run {run_id} is layout {name} of {zone} now.")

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
