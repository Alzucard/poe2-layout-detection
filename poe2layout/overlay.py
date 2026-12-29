"""The recording icon (`overlay`): a small dot in a corner of the game's monitor, shown while the game is in front, so
you can see whether the record and pause hotkeys took effect. Red is filming, white bars are paused, and a faint grey
dot is not filming (towns, no zone, recording off). It flashes a ring for a second when that changes.

The window is click-through and left out of screen captures, so it never ends up in the videos. On Windows older
than 10 2004 it can't be left out; it then sits in a corner, outside the map area and the label rows.
"""
from __future__ import annotations

import sys
import time
import tkinter as tk

from .config import Config
from .logs import get_logger
from .winapi import GameWindowCheck, Rect, make_overlay, user32, window_monitor_rect

log = get_logger("overlay")

KEY = "#ff00ff"            # the window's transparent colour
FLASH = 1.0                # seconds the ring shows after a change
MARGIN = 0.01              # of the monitor's height, between the icon and the screen edges


def icon(recorder: dict) -> str:
    """The icon for the recorder's state: "filming", "paused" (by the pause hotkey) or "off"."""
    if recorder.get("filming"):
        return "filming"
    if recorder.get("paused"):
        return "paused"
    return "off"


class Overlay:
    """master: the gui window's root, or None (then the icon has its own and show() keeps it answering)."""

    def __init__(self, cfg: Config, master: tk.Misc | None = None):
        if sys.platform != "win32":
            raise OSError("the recording icon needs Windows (screen captures can't be made to leave it out here)")
        self.corner = cfg.overlay.corner
        self.monitor: Rect | None = None
        self._own = master is None
        self.root = tk.Tk() if self._own else tk.Toplevel(master)
        self.root.overrideredirect(True)
        self.root.configure(bg=KEY)
        self.root.attributes("-topmost", True, "-transparentcolor", KEY)
        self.canvas = tk.Canvas(self.root, bg=KEY, highlightthickness=0)
        self.canvas.pack()
        self.place(window_monitor_rect(user32.GetDesktopWindow()))   # the main monitor until the game is in front
        self.root.update()
        if not make_overlay(self.root.winfo_id()):
            log.warning("the recording icon can't be left out of screen captures on this Windows - it sits in a "
                        "corner the analysis doesn't read")
        self._game = GameWindowCheck()
        self._icon, self._changed = None, -FLASH

    def show(self, recorder: dict) -> None:
        """Draw the icon for the recorder's state (hidden while the game isn't in front)."""
        now, new = time.monotonic(), icon(recorder)
        if new != self._icon:
            self._icon, self._changed = new, now
        visible = self._game.game_in_front()
        if visible:
            self.place(self._game_monitor() or self.monitor)
        self.draw(new if visible else None, now - self._changed < FLASH)
        if self._own:
            self.root.update()

    def _game_monitor(self) -> Rect | None:
        """The monitor of the window in front (the game, when game_in_front() said so)."""
        return window_monitor_rect(user32.GetForegroundWindow())

    def place(self, monitor: Rect) -> None:
        """Put the window in its corner of this monitor (left, top, right, bottom), sized for its height."""
        if monitor == self.monitor:
            return
        self.monitor = monitor
        left, top, right, bottom = monitor
        self.size = max(12, (bottom - top) // 54)        # 20 px on a 1080p screen
        side = 2 * self.size
        margin = round((bottom - top) * MARGIN)
        x = left + margin if self.corner.endswith("left") else right - margin - side
        y = top + margin if self.corner.startswith("top") else bottom - margin - side
        self.root.geometry(f"{side}x{side}+{x}+{y}")
        self.canvas.configure(width=side, height=side)
        self._shown = None                               # drawn again at the new size

    def draw(self, what: str | None, flash: bool = False) -> None:
        """what: an icon(), or None for nothing."""
        if (what, flash) == self._shown:
            return
        self._shown = (what, flash)
        c, s = self.canvas, self.size
        c.delete("all")
        if what is None:
            return
        lo, hi = s // 2, s + s // 2                       # the icon's box, in the middle of the window
        if flash:
            c.create_oval(2, 2, 2 * s - 2, 2 * s - 2, outline="white", width=max(2, s // 8))
        if what == "filming":
            c.create_oval(lo, lo, hi, hi, fill="#e01010", outline="#400000")
        elif what == "paused":
            bar = s // 3
            for left in (lo, hi - bar):
                c.create_rectangle(left, lo, left + bar, hi, fill="white", outline="#202020")
        else:
            c.create_oval(lo + s // 4, lo + s // 4, hi - s // 4, hi - s // 4, fill="#707070", outline="#303030")

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass
