"""Windows calls: DPI awareness, "is the game in front, on the filmed monitor?", only one running copy at a time,
thread priority, and the recording icon's window (click-through, left out of screen captures)."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

from .logs import get_logger

log = get_logger("winapi")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _declare(fn, restype, *argtypes) -> None:
    """Sets the argument and result types of a Windows function. Without them ctypes passes every number as a 32-bit
    int, which cuts 64-bit handles short."""
    fn.restype = restype
    fn.argtypes = list(argtypes)


_declare(kernel32.CreateMutexW, wintypes.HANDLE, ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
_declare(kernel32.OpenProcess, wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_declare(kernel32.QueryFullProcessImageNameW, wintypes.BOOL, wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
         ctypes.POINTER(wintypes.DWORD))
_declare(kernel32.CloseHandle, wintypes.BOOL, wintypes.HANDLE)
_declare(kernel32.GetCurrentThread, wintypes.HANDLE)
_declare(kernel32.SetThreadPriority, wintypes.BOOL, wintypes.HANDLE, ctypes.c_int)
_declare(kernel32.GetCurrentThreadId, wintypes.DWORD)
_declare(user32.GetForegroundWindow, wintypes.HWND)
_declare(user32.GetDesktopWindow, wintypes.HWND)
_declare(user32.GetWindowThreadProcessId, wintypes.DWORD, wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
_declare(user32.SetProcessDPIAware, wintypes.BOOL)
try:                                                   # Windows 10 1607 and newer
    _declare(user32.GetThreadDpiAwarenessContext, wintypes.HANDLE)
    _declare(user32.GetAwarenessFromDpiAwarenessContext, ctypes.c_int, wintypes.HANDLE)
except AttributeError:
    pass
_declare(user32.RegisterHotKey, wintypes.BOOL, wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
_declare(user32.UnregisterHotKey, wintypes.BOOL, wintypes.HWND, ctypes.c_int)
_declare(user32.GetMessageW, wintypes.BOOL, ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT,
         wintypes.UINT)
_declare(user32.PostThreadMessageW, wintypes.BOOL, wintypes.DWORD, wintypes.UINT, wintypes.WPARAM,
         wintypes.LPARAM)


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD)]


_declare(user32.MonitorFromWindow, wintypes.HANDLE, wintypes.HWND, wintypes.DWORD)
_declare(user32.GetMonitorInfoW, wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(MONITORINFO))
_declare(user32.GetAncestor, wintypes.HWND, wintypes.HWND, wintypes.UINT)
_declare(user32.GetWindowLongPtrW, ctypes.c_ssize_t, wintypes.HWND, ctypes.c_int)
_declare(user32.SetWindowLongPtrW, ctypes.c_ssize_t, wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
_declare(user32.SetWindowDisplayAffinity, wintypes.BOOL, wintypes.HWND, wintypes.DWORD)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
ERROR_ALREADY_EXISTS = 183
THREAD_PRIORITY_BELOW_NORMAL = -1
MONITOR_DEFAULTTONEAREST = 2
PROCESS_PER_MONITOR_DPI_AWARE = 2
GA_ROOT = 2
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_LAYERED, WS_EX_NOACTIVATE = 0x20, 0x80, 0x80000, 0x8000000
WDA_EXCLUDEFROMCAPTURE = 0x11             # Windows 10 2004 and later

Rect = tuple[int, int, int, int]          # left, top, right, bottom (screen pixels)


def set_dpi_aware() -> None:
    """Make screen coordinates real pixels on every monitor, so the filmed rectangle is the whole monitor even when
    the monitors are scaled differently (e.g. 100% and 150%)."""
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE)
    except (AttributeError, OSError):
        try:
            user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass
    awareness = dpi_awareness()
    if awareness is not None and awareness != PROCESS_PER_MONITOR_DPI_AWARE:
        log.warning("Windows didn't let this program see every monitor in real pixels (DPI awareness %d) - with "
                    "monitors scaled differently the video may show only part of the game's monitor", awareness)


def dpi_awareness() -> int | None:
    """0 unaware, 1 aware of the main monitor's scaling, 2 aware of each monitor's (what we need); None before
    Windows 10 1607, which can't tell."""
    try:
        return user32.GetAwarenessFromDpiAwarenessContext(user32.GetThreadDpiAwarenessContext())
    except AttributeError:
        return None


def lower_thread_priority() -> None:
    """Run the calling thread below normal priority, so the game gets the CPU first."""
    try:
        kernel32.SetThreadPriority(kernel32.GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)
    except OSError:
        pass


def _exe_name(pid: int) -> str | None:
    """The file name of a process's program, or None when we can't tell."""
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        buf, n = ctypes.create_unicode_buffer(520), wintypes.DWORD(520)
        if not kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return None
    finally:
        kernel32.CloseHandle(h)
    return Path(buf.value).name


def window_monitor_rect(hwnd) -> Rect | None:
    """The monitor a window is (mostly) on, or None when we can't tell."""
    mon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
    info = MONITORINFO(cbSize=ctypes.sizeof(MONITORINFO))
    if not mon or not user32.GetMonitorInfoW(mon, ctypes.byref(info)):
        return None
    r = info.rcMonitor
    return r.left, r.top, r.right, r.bottom


def mss_rect(monitor: dict) -> Rect:
    """An mss monitor entry ({"left", "top", "width", "height"}) as a Rect."""
    return monitor["left"], monitor["top"], monitor["left"] + monitor["width"], monitor["top"] + monitor["height"]


def make_overlay(hwnd) -> bool:
    """Make a window (or its top-level window) click-through and never active, and leave it out of screen captures.
    False when it can't be left out of captures (Windows older than 10 2004)."""
    top = user32.GetAncestor(hwnd, GA_ROOT) or hwnd
    style = user32.GetWindowLongPtrW(top, GWL_EXSTYLE)
    user32.SetWindowLongPtrW(top, GWL_EXSTYLE,
                             style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
    return bool(user32.SetWindowDisplayAffinity(top, WDA_EXCLUDEFROMCAPTURE))


class GameWindowCheck:
    """Is Path of Exile the foreground window, on the filmed monitor? If we can't tell, the answer is no: we only
    film the screen when it definitely shows the game, never other windows. `reason` says why not. With follow on,
    the filmed monitor is the one the game is on: when the game moves, `monitor` moves with it."""

    def __init__(self, monitor: Rect | None = None, follow: bool = False):
        self.monitor = monitor                            # the filmed monitor; None means don't check
        self.follow = follow
        self.reason = ""
        self._cache: dict[tuple[int, int], bool] = {}     # (window, process id) -> is it the game
        self._failure_logged = False
        self._elsewhere_logged = False
        self._unknown_logged = False

    def game_in_front(self) -> bool:
        try:
            hwnd = user32.GetForegroundWindow()
            if not self._is_game(hwnd):
                self.reason = "game not in front"
                return False
            rect = window_monitor_rect(hwnd) if self.monitor is not None else None
            if self.follow and rect is not None and rect != self.monitor:
                log.info("the game is on the monitor at %s - filming that one", rect)
                self.monitor = rect
            if self.monitor is not None and rect != self.monitor:
                self.reason = "game on another monitor"
                if not self._elsewhere_logged and self.follow:
                    log.warning("cannot tell which monitor the game is on - not filming until it can")
                    self._elsewhere_logged = True
                elif not self._elsewhere_logged:
                    log.warning("the game is on another monitor than the one filmed (%s) - set \"monitor\" in "
                                "config.json to 0 to film the game's monitor; not filming meanwhile", self.monitor)
                    self._elsewhere_logged = True
                return False
            self.reason, self._elsewhere_logged = "", False
            return True
        except Exception as e:      # broad on purpose: any failure has to mean "don't film"
            if not self._failure_logged:
                log.warning("cannot tell which window is in front (%s) - not filming until it can", e)
                self._failure_logged = True
            self.reason = "game not in front"
            return False

    def _is_game(self, hwnd) -> bool:
        if not hwnd:
            return False
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        key = (int(hwnd), pid.value)
        if key not in self._cache:
            exe = _exe_name(pid.value)
            if exe is None:
                if not self._unknown_logged:
                    log.warning("cannot tell which program the window in front belongs to (process %d) - not "
                                "filming while it is in front", pid.value)
                    self._unknown_logged = True
                return False
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[key] = "pathofexile" in exe.lower()
        return self._cache[key]


class AlreadyRunning(RuntimeError):
    pass


class SingleInstance:
    """A named mutex, so a second copy of the capture or analysis (they share the video folder) refuses to start. Use
    it as a context manager."""

    def __init__(self, name: str = "Local\\poe2layout-capture"):
        self.name = name
        self._handle = None

    def __enter__(self) -> SingleInstance:
        h = kernel32.CreateMutexW(None, False, self.name)
        if not h:
            raise OSError(ctypes.get_last_error(), "CreateMutexW failed")
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(h)
            raise AlreadyRunning("the capture or the analysis is already running in another window")
        self._handle = h
        return self

    def __exit__(self, *exc) -> None:
        if self._handle:
            kernel32.CloseHandle(self._handle)
            self._handle = None
