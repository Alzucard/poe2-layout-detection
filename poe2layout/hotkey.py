"""Global hotkeys (quit, start/stop recording, and pause). On Windows RegisterHotKey works while the game has focus
and doesn't need admin rights. On macOS a Quartz event tap does the same, with the Accessibility permission (System
Settings > Privacy & Security > Accessibility); without it the hotkeys say so in the status line, like a key another
program took on Windows."""
from __future__ import annotations

import itertools
import sys
import threading

from .logs import get_logger

log = get_logger("hotkey")

MODIFIERS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
MOD_NOREPEAT = 0x4000
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012
VK_F1 = 0x70
_ids = itertools.count(1)   # each hotkey gets its own id, so two can be registered at once

# macOS virtual key codes (ANSI keyboard) for the keys parse_hotkey accepts, and the Quartz flags of the modifiers.
MAC_KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13,
    "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26,
    "8": 28, "0": 29, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
}
MAC_F_KEYS = {1: 122, 2: 120, 3: 99, 4: 118, 5: 96, 6: 97, 7: 98, 8: 100, 9: 101, 10: 109, 11: 103, 12: 111,
              13: 105, 14: 107, 15: 113, 16: 106, 17: 64, 18: 79, 19: 80, 20: 90}
MAC_MODIFIERS = {0x1: 0x80000, 0x2: 0x40000, 0x4: 0x20000, 0x8: 0x100000}     # alt, ctrl, shift, win/cmd
MAC_MOD_MASK = 0x1C0000                                                         # the four modifier flags


def parse_hotkey(spec: str) -> tuple[int, int]:
    """\"ctrl+alt+q\" -> (modifier flags, virtual key code). Supports letters, digits and F1-F24. The codes are the
    Windows ones on every platform; mac_hotkey() turns them into macOS key codes and flags."""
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


def mac_hotkey(spec: str) -> tuple[int, int]:
    """\"ctrl+alt+q\" -> (macOS key code, Quartz modifier flags). Raises ValueError for keys a Mac keyboard lacks."""
    mods, vk = parse_hotkey(spec)
    flags = 0
    for win_bit, mac_bit in MAC_MODIFIERS.items():
        if mods & win_bit:
            flags |= mac_bit
    if VK_F1 <= vk < VK_F1 + 24:
        n = vk - VK_F1 + 1
        if n not in MAC_F_KEYS:
            raise ValueError(f"F{n} is not on a Mac keyboard")
        return MAC_F_KEYS[n], flags
    key = MAC_KEYCODES.get(chr(vk).lower())
    if key is None:
        raise ValueError(f"{chr(vk)!r} is not supported on a Mac keyboard")
    return key, flags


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
        self._runloop = None
        self._stop_requested = False

    def _fail(self, message: str) -> None:
        self.error = message
        log.warning("%s - pick another one in the settings", self.error)

    def run(self) -> None:
        if sys.platform == "win32":
            self._run_windows()
        elif sys.platform == "darwin":
            self._run_macos()
        else:
            self._fail(f"the {self.what} hotkey {self.spec} doesn't work: global hotkeys need Windows or macOS")

    def _run_windows(self) -> None:
        import ctypes
        import ctypes.wintypes as wt

        from .winapi import kernel32, user32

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

    def _run_macos(self) -> None:
        try:
            key, wanted = mac_hotkey(self.spec)
        except ValueError as e:
            if str(e).startswith("hotkey "):              # a bad spec is a settings mistake, like on Windows
                self.error = f"hotkeys.{self.what}: {e}"
                log.warning("%s", self.error)
            else:
                self._fail(f"the {self.what} hotkey {self.spec} doesn't work: {e}")
            return
        try:
            from ApplicationServices import AXIsProcessTrusted
            from Quartz import (
                CFMachPortCreateRunLoopSource,
                CFRunLoopAddSource,
                CFRunLoopGetCurrent,
                CFRunLoopRun,
                CGEventGetFlags,
                CGEventGetIntegerValueField,
                CGEventTapCreate,
                CGEventTapEnable,
                kCFRunLoopCommonModes,
                kCGEventKeyDown,
                kCGEventTapOptionListenOnly,
                kCGHeadInsertEventTap,
                kCGKeyboardEventKeycode,
                kCGSessionEventTap,
            )
        except ImportError as e:
            self._fail(f"the {self.what} hotkey {self.spec} doesn't work: pyobjc is not installed ({e})")
            return
        if not AXIsProcessTrusted():
            self._fail(f"the {self.what} hotkey {self.spec} doesn't work: give this program Accessibility permission "
                       "(System Settings > Privacy & Security > Accessibility)")
            return

        def pressed_callback(_proxy, event_type, event, _refcon):
            if (event_type == kCGEventKeyDown
                    and CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode) == key
                    and CGEventGetFlags(event) & MAC_MOD_MASK == wanted):
                self.pressed.set()
            return event

        tap = CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionListenOnly,
                               1 << kCGEventKeyDown, pressed_callback, None)
        if tap is None:
            self._fail(f"the {self.what} hotkey {self.spec} doesn't work: the keyboard cannot be watched "
                       "(Accessibility permission?)")
            return
        self._runloop = CFRunLoopGetCurrent()
        if self._stop_requested:                           # stop() came before the loop was ready
            self._runloop = None
            return
        source = CFMachPortCreateRunLoopSource(None, tap, 0)
        CFRunLoopAddSource(self._runloop, source, kCFRunLoopCommonModes)
        CGEventTapEnable(tap, True)
        CFRunLoopRun()
        self._runloop = None

    def stop(self) -> None:
        self._stop_requested = True
        if sys.platform == "win32":
            if self._thread_id:
                from .winapi import user32
                user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        elif sys.platform == "darwin" and self._runloop is not None:
            try:
                from Quartz import CFRunLoopStop
                CFRunLoopStop(self._runloop)
            except Exception:                              # nothing to stop any more
                pass
