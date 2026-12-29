"""Calls that differ per platform: DPI awareness, "is the game in front, on the filmed monitor?", only one running copy
at a time, thread priority, and the recording icon's window (click-through, left out of screen captures).

Windows uses the Win32 calls (DPI, foreground window and its process, named mutex, window styles). macOS uses AppKit
and Quartz (the frontmost app and its windows, the screens) and a lock file instead of the mutex; DPI awareness is a
no-op there, and the recording icon stays Windows-only (see overlay.py).
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path

from .logs import get_logger

log = get_logger("winapi")

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"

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

# What the game's window may be called, in the frontmost app's name, its program file or its window titles. Path of
# Exile 2 under CrossOver runs as PathOfExileSteam.exe in a window titled "Path of Exile 2". Set the environment
# variable POE2_LAYOUT_GAME_WINDOW to a comma-separated list to add names of another install.
GAME_WINDOW_NAMES = ("path of exile", "pathofexile", "poe2")


def _game_window_names() -> tuple[str, ...]:
    extra = os.environ.get("POE2_LAYOUT_GAME_WINDOW", "")
    return GAME_WINDOW_NAMES + tuple(n.strip().lower() for n in extra.split(",") if n.strip())


def _declare(fn, restype, *argtypes) -> None:
    """Sets the argument and result types of a Windows function. Without them ctypes passes every number as a 32-bit
    int, which cuts 64-bit handles short."""
    fn.restype = restype
    fn.argtypes = list(argtypes)


if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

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
else:
    user32 = kernel32 = None


# ---------------------------------------------------------------- macOS helpers


def _mac_display_rects() -> list[Rect]:
    """Every active display as (left, top, right, bottom), in the top-left screen pixels mss uses too."""
    import Quartz
    _err, ids, _count = Quartz.CGGetActiveDisplayList(16, None, None)
    rects = []
    for did in ids:
        b = Quartz.CGDisplayBounds(did)
        rects.append((int(b.origin.x), int(b.origin.y),
                      int(b.origin.x + b.size.width), int(b.origin.y + b.size.height)))
    return rects


def _monitor_for_bounds(x: float, y: float, w: float, h: float) -> Rect | None:
    """The display a window at these bounds is on: the one holding its center, else the one it overlaps most. None
    when no display does."""
    cx, cy = x + w / 2, y + h / 2
    best, best_area = None, 0.0
    for rect in _mac_display_rects():
        left, top, right, bottom = rect
        if left <= cx < right and top <= cy < bottom:
            return rect
        ix = min(right, x + w) - max(left, x)
        iy = min(bottom, y + h) - max(top, y)
        if ix > 0 and iy > 0 and ix * iy > best_area:
            best, best_area = rect, ix * iy
    return best


_mac_missing_logged = False


def _mac_foreground_window() -> dict | None:
    """The app in front and its biggest on-screen window (pid, names, window titles and bounds), or None when we can't
    tell."""
    global _mac_missing_logged
    try:
        from AppKit import NSWorkspace
    except ImportError as e:
        if not _mac_missing_logged:
            log.warning("cannot tell which app is in front - AppKit is missing (%s)", e)
            _mac_missing_logged = True
        return None
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return None
    pid = int(app.processIdentifier())
    url = app.executableURL()
    info: dict = {"pid": pid, "app": str(app.localizedName() or ""), "bundle": str(app.bundleIdentifier() or ""),
                  "exe": url.lastPathComponent() if url is not None else "", "titles": [], "bounds": None}
    try:
        import Quartz
        opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        windows = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
    except Exception:                                  # no window list: the app's own names still serve
        windows = []
    best_area = 0.0
    for w in windows:
        if int(w.get("kCGWindowOwnerPID", -1)) != pid:
            continue
        title = str(w.get("kCGWindowName") or "")
        if title:
            info["titles"].append(title)
        b = w.get("kCGWindowBounds")
        if b is None:
            continue
        x, y, wd, ht = float(b["X"]), float(b["Y"]), float(b["Width"]), float(b["Height"])
        if wd * ht > best_area:                        # the game window among panels and helpers
            best_area = wd * ht
            info["bounds"] = (x, y, wd, ht)
    return info


def _mac_exe_name(pid: int) -> str | None:
    """The file name of a process's program, or None when we can't tell."""
    if pid <= 0:
        return None
    try:                                               # libproc: works for every process, apps or not
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        libc.proc_pidpath.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(4096)
        if libc.proc_pidpath(pid, buf, len(buf)) > 0:
            return Path(buf.value.decode("utf-8", "replace")).name
    except (OSError, AttributeError):
        pass
    try:
        from AppKit import NSRunningApplication
    except ImportError:
        return None
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if app is None:
        return None
    url = app.executableURL()
    return url.lastPathComponent() if url is not None else None


# ---------------------------------------------------------------- platform calls


def set_dpi_aware() -> None:
    """Make screen coordinates real pixels on every monitor, so the filmed rectangle is the whole monitor even when
    the monitors are scaled differently (e.g. 100% and 150%). macOS reports points and pixels apart already."""
    if not IS_WINDOWS:
        return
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
    Windows 10 1607, which can't tell (and on macOS, which needs no setting)."""
    if not IS_WINDOWS:
        return None
    try:
        return user32.GetAwarenessFromDpiAwarenessContext(user32.GetThreadDpiAwarenessContext())
    except AttributeError:
        return None


def lower_thread_priority() -> None:
    """Run the calling thread below normal priority, so the game gets the CPU first."""
    if IS_WINDOWS:
        try:
            kernel32.SetThreadPriority(kernel32.GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)
        except OSError:
            pass
    elif IS_MACOS:
        try:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_int, ctypes.c_int]
            libc.pthread_set_qos_class_self_np.restype = ctypes.c_int
            libc.pthread_set_qos_class_self_np(0x11, 0)    # QOS_CLASS_UTILITY
        except (OSError, AttributeError):
            pass


def _exe_name(pid: int) -> str | None:
    """The file name of a process's program, or None when we can't tell."""
    if not IS_WINDOWS:
        return _mac_exe_name(pid) if IS_MACOS else None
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


def foreground_window():
    """The window (or, on macOS, the app and its window as a dict) in front; None when we can't tell."""
    if IS_WINDOWS:
        return user32.GetForegroundWindow()
    return _mac_foreground_window() if IS_MACOS else None


def desktop_window():
    """The desktop window (Windows) or a marker for the main screen (macOS)."""
    if IS_WINDOWS:
        return user32.GetDesktopWindow()
    return {"desktop": True}


def window_monitor_rect(hwnd) -> Rect | None:
    """The monitor a window is (mostly) on, or None when we can't tell."""
    if not IS_WINDOWS:
        if not IS_MACOS or not isinstance(hwnd, dict):
            return None
        try:
            if hwnd.get("desktop"):
                import Quartz
                b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
                return (int(b.origin.x), int(b.origin.y),
                        int(b.origin.x + b.size.width), int(b.origin.y + b.size.height))
            bounds = hwnd.get("bounds")
            return _monitor_for_bounds(*bounds) if bounds else None
        except Exception:                              # no pyobjc or no display: we can't tell
            return None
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
    False when it can't be left out of captures (Windows older than 10 2004, and macOS, where the icon isn't shown)."""
    if not IS_WINDOWS:
        return False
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
        self._cache: dict[tuple, bool] = {}               # (window, process id) -> is it the game
        self._failure_logged = False
        self._elsewhere_logged = False
        self._unknown_logged = False

    def game_in_front(self) -> bool:
        try:
            hwnd = foreground_window()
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
        if IS_MACOS and not IS_WINDOWS:
            return self._is_game_macos(hwnd)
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

    def _is_game_macos(self, hwnd) -> bool:
        """The app in front is the game when its name, bundle id, program file or window titles match
        GAME_WINDOW_NAMES (PathOfExileSteam.exe under CrossOver, or Path of Exile 2.app). None (can't tell) is no."""
        if not hwnd:
            return False
        if isinstance(hwnd, dict):
            pid = int(hwnd.get("pid", 0))
            names = [hwnd.get("app", ""), hwnd.get("bundle", ""), hwnd.get("exe", ""), *hwnd.get("titles", ())]
        else:                                              # a bare process id (tests, and callers without a window)
            pid, names = int(hwnd), []
        exe = _exe_name(pid)
        if exe is None and not any(names):
            if not self._unknown_logged:
                log.warning("cannot tell which program the window in front belongs to (process %d) - not "
                            "filming while it is in front", pid)
                self._unknown_logged = True
            return False
        words = " ".join(str(n) for n in (exe or "", *names) if n).lower()
        key = ("mac", pid, words)
        if key not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[key] = any(name in words for name in _game_window_names())
        return self._cache[key]


class AlreadyRunning(RuntimeError):
    pass


def _lock_file(name: str) -> Path:
    """A lock file for this name in the temporary folder (macOS and other Unix; Windows uses a named mutex)."""
    return Path(tempfile.gettempdir()) / f"poe2layout-{name.replace('\\', '-')}.lock"


class SingleInstance:
    """A named mutex (Windows) or lock file (macOS), so a second copy of the capture or analysis (they share the
    video folder) refuses to start. Use it as a context manager."""

    def __init__(self, name: str = "Local\\poe2layout-capture"):
        self.name = name
        self._handle = None
        self._fd: int | None = None

    def __enter__(self) -> SingleInstance:
        if IS_WINDOWS:
            h = kernel32.CreateMutexW(None, False, self.name)
            if not h:
                raise OSError(ctypes.get_last_error(), "CreateMutexW failed")
            if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
                kernel32.CloseHandle(h)
                raise AlreadyRunning("the capture or the analysis is already running in another window")
            self._handle = h
            return self
        import fcntl
        fd = os.open(_lock_file(self.name), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise AlreadyRunning("the capture or the analysis is already running in another window") from None
        self._fd = fd
        return self

    def __exit__(self, *exc) -> None:
        if self._handle:
            kernel32.CloseHandle(self._handle)
            self._handle = None
        if self._fd is not None:
            import fcntl
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None
