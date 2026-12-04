"""How well the saved runs cover the zones: per act, each zone's runs and layouts, and how likely the next run shows
a layout nobody has seen yet.

The chance is the Good-Turing estimate: the share of runs whose layout was seen only once. With 10 runs in 6 layouts,
4 of them seen once, the next run is a new layout with a chance of about 4/10. Below MIN_RUNS runs sorted into
layouts it says nothing.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import ZONES_PATH
from .files import read_json, safe_name
from .library import NEW, OLD
from .zones import is_town, zone_key

MIN_RUNS = 3                   # fewer runs than this are too few to tell
OTHER = "Other"                # the group of zones with runs that aren't in zones.json
NOTE = ("Next run new layout: the share of runs whose layout was seen only once (Good-Turing). "
        f"Zones with fewer than {MIN_RUNS} runs sorted into layouts are too few to tell.")


@dataclass(frozen=True)
class ZoneCoverage:
    zone: str
    runs: int
    layouts: int
    new_chance: float | None   # chance the next run is a new layout; None below MIN_RUNS grouped runs

    def describe(self) -> str:
        if self.runs == 0:
            return "needs runs"
        if self.new_chance is None:
            return "too few runs to tell"
        return f"~{self.new_chance:.0%}"


def zone_coverage(name: str, folder: Path) -> ZoneCoverage:
    """A zone's runs are its folders with a map.png (saves cut short end in .new or .old); their layouts come from
    layouts.json. Runs not grouped yet count as runs, but not for the chance."""
    runs = set()
    if folder.is_dir():
        runs = {p.name for p in folder.iterdir() if p.suffix not in (NEW, OLD) and (p / "map.png").exists()}
    try:
        grouped = read_json(folder / "layouts.json", default={})
    except (OSError, ValueError):
        grouped = {}
    letters = Counter(v["layout"] for k, v in grouped.items() if k in runs)
    n = sum(letters.values())
    chance = sum(c == 1 for c in letters.values()) / n if n >= MIN_RUNS else None
    return ZoneCoverage(name, len(runs), len(letters), chance)


def coverage(runs_dir: Path, zones_path: Path = ZONES_PATH) -> dict[str, list[ZoneCoverage]]:
    """Act (as zones.json names it) -> its zones in zones.json's order, then OTHER with the zones that have runs but
    aren't in zones.json. Towns are left out."""
    folders = {zone_key(p.name): p for p in runs_dir.iterdir() if p.is_dir()} if runs_dir.is_dir() else {}
    out = {}
    for act, zones in read_json(zones_path, default={}).items():
        out[act] = [zone_coverage(z["name"], folders.pop(zone_key(z["name"]), runs_dir / safe_name(z["name"])))
                    for z in zones if not is_town(z["name"])]
    other = [c for c in (zone_coverage(p.name, p) for p in folders.values()) if c.runs and not is_town(c.zone)]
    if other:
        out[OTHER] = sorted(other, key=lambda c: c.zone)
    return out


def as_text(acts: dict[str, list[ZoneCoverage]]) -> str:
    """The coverage as a plain table, for a console (when this Python can't show a window)."""
    lines = [f"{'Zone':<30} {'Runs':>5} {'Layouts':>8}  Next run new layout"]
    for act, zones in acts.items():
        lines.append(act)
        lines += [f"  {z.zone:<28} {z.runs:>5} {z.layouts:>8}  {z.describe()}" for z in zones]
    return "\n".join([*lines, "", NOTE])
