"""Global hotkeys (quit, start/stop recording, and pause). RegisterHotKey works while the game has focus and
doesn't need admin rights."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import itertools
import threading

from .logs import get_logger
from .winapi import kernel32, user32

log = get_logger("hotkey")

MODIFIERS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
MOD_NOREPEAT = 0x4000
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012
VK_F1 = 0x70
_ids = itertools.count(1)   # each hotkey gets its own id, so two can be registered at once


def parse_hotkey(spec: str) -> tuple[int, int]:
    """"ctrl+alt+q" -> (modifier flags, virtual key code). Supports letters, digits and F1-F24."""
    mods, vk = MOD_NOREPEAT, None
    for part in spec.lower().replace(" ", "").split("+"):
        if part in MODIFIERS:
            mods |= MODIFIERS[part]
            continue
        if vk is not None:
            raise ValueError(f"hotkey {spec!r} has more than one key")
        if len(part) == 1 and part.isascii() and part.isalnum():
            vk = ord(part.upper())
        elif part.startswith("f") and part[1:].isdigit() and 1 <= int(part[1:]) <= 24:
            vk = VK_F1 + int(part[1:]) - 1
        else:
            raise ValueError(f"unsupported key {part!r} in hotkey {spec!r}")
    if vk is None:
        raise ValueError(f"hotkey {spec!r} has no key")
    return mods, vk


class Presses(threading.Event):
    """An event that also counts how often it was set, so two quick presses don't pass for one."""

    def __init__(self):
        super().__init__()
        self._count = 0
        self._count_lock = threading.Lock()

    def set(self) -> None:
        with self._count_lock:
            self._count += 1
            super().set()

    def take(self) -> int:
        """How often it was set since the last take(). Clears it."""
        with self._count_lock:
            n, self._count = self._count, 0
            self.clear()
        return n


class Hotkey(threading.Thread):
    """Sets `pressed` when the hotkey is pressed, wherever you are. `name` is its key under "hotkeys" in the
    config, used in the log. `error` says why the hotkey doesn't work (None while it does)."""

    def __init__(self, spec: str, name: str):
        super().__init__(daemon=True, name=f"hotkey-{name}")
        self.spec, self.what = spec, name
        self.pressed = Presses()
        self.error: str | None = None
        self._id = next(_ids)
        self._thread_id: int | None = None

    def run(self) -> None:
        self._thread_id = kernel32.GetCurrentThreadId()
        try:
            mods, vk = parse_hotkey(self.spec)
        except ValueError as e:
            self.error = f"hotkeys.{self.what}: {e}"
            log.warning("%s", self.error)
            return
        if not user32.RegisterHotKey(None, self._id, mods, vk):
            self.error = f"the {self.what} hotkey {self.spec} doesn't work: another program uses it"
            log.warning("%s - pick another one in the settings", self.error)
            return
        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam == self._id:
                self.pressed.set()
        user32.UnregisterHotKey(None, self._id)

    def stop(self) -> None:
        if self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
