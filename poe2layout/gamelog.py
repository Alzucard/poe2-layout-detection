"""The game's own log (Client.txt): where to find it, and the zone changes it records."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .zones import Instance

# Only the game's own messages count, and those come right after the line's date, time and client tag. Chat goes into
# the same log ("[INFO Client 1] #Name: text"), so a chat message with the same text mustn't match.
_LINE_START = r"^\d{4}/\d\d/\d\d \d\d:\d\d:\d\d \d+ [0-9a-f]+ \[\w+ Client \d+\] "
_GENERATING_RE = re.compile(_LINE_START + r'Generating level (\d+) area "([^"]+)" with seed (\d+)')
_SCENE_RE = re.compile(_LINE_START + r"\[SCENE\] Set Source \[(.+)\]\s*$")
# written when the game starts: "[HTTP2] User agent: PoE poe2_production/tags/0.5.5h Windows x64"
_VERSION_RE = re.compile(_LINE_START + r"\[HTTP2\] User agent: PoE \S*/tags/(\S+)")


@dataclass(frozen=True)
class ZoneEvent:
    """You entered `zone`. None means you're back at the login or character select and in no zone. game_version is
    the game's version (like "0.5.5h"), None when the log didn't say."""
    zone: str | None
    instance: Instance | None
    level: int | None
    game_version: str | None = None


def _windows_steam_roots() -> list[Path]:
    """The Steam install folders on Windows: the registry's SteamPath first, then the usual folders."""
    import winreg
    roots = [Path(r"C:\Program Files (x86)\Steam"), Path(r"C:\Program Files\Steam")]
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            roots.insert(0, Path(winreg.QueryValueEx(k, "SteamPath")[0]))
    except OSError:
        pass
    return roots


def _mac_steam_roots(home: Path) -> list[Path]:
    """Where Steam keeps its files on macOS: the mac app support folder, and the Windows Steam of each CrossOver
    bottle, which is how Path of Exile 2 usually runs on a Mac."""
    roots = [home / "Library" / "Application Support" / "Steam", home / ".steam" / "steam"]
    bottles = home / "Library" / "Application Support" / "CrossOver" / "Bottles"
    if bottles.is_dir():
        for bottle in sorted(bottles.iterdir()):
            drive_c = bottle / "drive_c"
            roots += [drive_c / "Program Files (x86)" / "Steam", drive_c / "Program Files" / "Steam"]
    return roots


def _wine_path_to_mac(value: str, root: Path) -> Path | None:
    """A Steam library path from a Windows (Wine/CrossOver) libraryfolders.vdf as a macOS path: Z:\\ is the Mac's
    root (/), C:\\ the bottle's drive_c. None for a drive we can't place (or a path that doesn't parse)."""
    p = value.replace("\\\\", "\\")
    drive, sep, rest = p.partition(":")
    if not sep:                                        # a mac path, e.g. /Users/.../Steam
        return Path(p) if p else None
    rest = rest.lstrip("\\/").replace("\\", "/")
    if drive.lower() == "z":
        return Path("/") / rest
    if drive.lower() == "c":
        parts = root.parts
        for i, part in enumerate(parts):
            if part == "drive_c":
                return Path(*parts[:i + 1]) / rest
    return None


def _library_path(value: str, root: Path) -> Path | None:
    """One library from a Steam libraryfolders.vdf, as a path on this system."""
    if sys.platform == "darwin":
        return _wine_path_to_mac(value, root)
    return Path(value.replace("\\\\", "\\"))


def _mac_standalone_logs(home: Path) -> list[Path]:
    """Client.txt of the standalone macOS client, and of the Windows build run under CrossOver or Wine."""
    return [home / "Library" / "Application Support" / "Path of Exile 2" / "logs" / "Client.txt",
            home / "Documents" / "My Games" / "Path of Exile 2" / "logs" / "Client.txt"]


def _steam_roots() -> list[Path]:
    if sys.platform == "win32":
        return _windows_steam_roots()
    if sys.platform == "darwin":
        return _mac_steam_roots(Path.home())
    return []


def _standalone_logs() -> list[Path]:
    if sys.platform == "win32":
        return [Path(r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt"),
                Path(r"C:\Program Files\Grinding Gear Games\Path of Exile 2\logs\Client.txt")]
    if sys.platform == "darwin":
        return _mac_standalone_logs(Path.home())
    return []


def find_client_log(configured: str = "") -> Path | None:
    """Path of Exile 2's logs/Client.txt: the configured path, or else the standalone and Steam install folders. On
    macOS the Steam library list is read from ~/Library/Application Support/Steam (a library on an external drive
    included); the standalone client and the Wine/CrossOver version are looked for in the usual places too."""
    if configured:
        p = Path(configured)
        return p if p.is_file() else None
    libraries: list[Path] = []
    for root in _steam_roots():
        vdf = root / "steamapps" / "libraryfolders.vdf"
        if vdf.is_file():
            for m in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text(encoding="utf-8", errors="replace")):
                lib = _library_path(m, root)
                if lib is not None:
                    libraries.append(lib)
        libraries.append(root)
    candidates = [lib / "steamapps" / "common" / "Path of Exile 2" / "logs" / "Client.txt" for lib in libraries]
    candidates += _standalone_logs()
    found = [p for p in candidates if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


class GameLog:
    """Follows Client.txt for zone changes. For every zone load the game writes:
        Generating level 35 area "G3_2_1" with seed 3384606516
        [SCENE] Set Source [Infested Barrens]
    poll() returns the new ZoneEvents. The first poll only reports the zone you're in right now."""

    def __init__(self, path: Path, tail_bytes: int = 2_000_000):
        self.path = path
        self._pos = max(0, path.stat().st_size - tail_bytes)
        self._partial = b""                     # an unfinished last line, completed by the next read
        self._generating: tuple[int, str, int] | None = None    # (level, zone code, seed) waiting for its name
        self._game_version: str | None = None
        self._first = True

    def poll(self) -> list[ZoneEvent]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self._pos:                    # the log was cleared or replaced
            self._pos, self._partial = 0, b""
        if size == self._pos:
            self._first = False                 # nothing old to skip, so whatever comes next is new
            return []
        start = self._pos
        with open(self.path, "rb") as f:
            f.seek(start)
            data = f.read(size - start)
        self._pos = size
        if self._first and start > 0:
            data = data.split(b"\n", 1)[-1]     # we started mid-file, so drop the partial first line
        lines = (self._partial + data).split(b"\n")
        self._partial = lines.pop()
        events = [ev for raw in lines if (ev := self._parse(raw.decode("utf-8", errors="replace")))]
        if self._first:
            self._first = False
            return events[-1:]                  # history: all that matters is where you are now
        return events

    def _parse(self, line: str) -> ZoneEvent | None:
        m = _VERSION_RE.search(line)
        if m:
            self._game_version = m.group(1)
            return None
        m = _GENERATING_RE.search(line)
        if m:
            self._generating = (int(m.group(1)), m.group(2), int(m.group(3)))
            return None
        m = _SCENE_RE.search(line)
        if not m:
            return None
        name = m.group(1).strip()
        if name == "(unknown)":                 # the login or character select screen
            self._generating = None
            return ZoneEvent(None, None, None)
        if name == "(null)" or self._generating is None:
            return None                         # e.g. "Set Source [Act 1]" (the world map) has no Generating line
        level, code, seed = self._generating
        self._generating = None
        return ZoneEvent(name, Instance(code, seed), level, self._game_version)
