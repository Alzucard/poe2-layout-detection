"""Zone detection from game log events, and the status line."""
import os
import sys
import time

import pytest
from test_gamelog import enter

from conftest import wait_for
from poe2layout.app import analysis_text, status_events, status_line
from poe2layout.config import Config, RecorderConfig
from poe2layout.detector import Detector
from poe2layout.gamelog import ZoneEvent
from poe2layout.hotkey import Hotkey, Presses
from poe2layout.winapi import GameWindowCheck, _exe_name, mss_rect, user32, window_monitor_rect
from poe2layout.zones import Instance

A = ZoneEvent("Clearfell", Instance("G1_2", 1), 3)


def test_detector_follows_zone_changes():
    d = Detector(Config())
    d._handle(A)
    assert d.get_state() == {"status": "in zone", "zone": "Clearfell", "instance": Instance("G1_2", 1),
                             "game_version": None}
    d._handle(ZoneEvent(None, None, None))                       # character select
    assert d.get_state()["zone"] is None and d.get_state()["status"] == "waiting"
    d._handle(A)
    assert d.get_state()["zone"] == "Clearfell"
    d._handle(ZoneEvent("Clearfell", Instance("G1_2", 2), 3))   # same zone, new instance
    assert d.get_state()["instance"] == Instance("G1_2", 2)


def test_detector_passes_on_the_game_version():
    d = Detector(Config())
    d._handle(ZoneEvent("Clearfell", Instance("G1_2", 1), 3, "0.5.5h"))
    assert d.get_state()["game_version"] == "0.5.5h"


def test_detector_logs_each_visit_once(caplog):
    d = Detector(Config())
    caplog.set_level("INFO", logger="poe2.detector")
    d._handle(A)
    d._handle(A)                                                 # the same scene loaded again, nothing new
    d._handle(ZoneEvent("Clearfell Encampment", Instance("G1_town", 9), 3))
    d._handle(A)
    entered = [r.getMessage() for r in caplog.records if r.getMessage().startswith("entered")]
    assert len(entered) == 3
    assert "new instance" in entered[0] and "same instance as before" in entered[2]


def test_detector_reports_a_failing_game_log_search(monkeypatch):
    import poe2layout.detector as detector

    def unreadable(configured):
        raise PermissionError("libraryfolders.vdf")

    monkeypatch.setattr(detector, "find_client_log", unreadable)
    d = Detector(Config())
    d.run()                                         # returns instead of ending the thread with a traceback
    assert d.get_state()["status"] == "error" and "libraryfolders.vdf" in d.get_state()["error"]


def test_detector_waits_for_the_first_zone(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")
    d = Detector(Config(client_log=str(p), poll_interval=0.01))
    d.start()
    try:
        wait_for(d, status="waiting")
    finally:
        d.stop()
        d.join(timeout=5)


def test_detector_loop_follows_the_game_log(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_2", 2, "Clearfell", 3), encoding="utf-8")
    d = Detector(Config(client_log=str(p), poll_interval=0.01))
    d.start()
    try:
        wait_for(d, status="in zone", zone="Clearfell", instance=Instance("G1_2", 2))
        with open(p, "a", encoding="utf-8") as f:
            f.write(enter("G1_town", 9, "Clearfell Encampment"))
        wait_for(d, status="in zone", zone="Clearfell Encampment", instance=Instance("G1_town", 9))
    finally:
        d.stop()
        d.join(timeout=5)
    assert not d.is_alive()


def test_detector_without_a_game_log(tmp_path):
    d = Detector(Config(client_log=str(tmp_path / "missing.txt")))
    d.run()                                                      # returns right away
    assert d.get_state()["status"] == "error" and "Client.txt" in d.get_state()["error"]


def test_detector_reports_a_game_log_it_cannot_open(tmp_path, monkeypatch):
    import poe2layout.detector as detector
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")

    def locked(path):
        raise PermissionError("Client.txt is locked")

    monkeypatch.setattr(detector, "GameLog", locked)
    d = Detector(Config(client_log=str(p)))
    d.run()                                                      # returns right away
    assert d.get_state()["status"] == "error" and "locked" in d.get_state()["error"]


def test_detector_keeps_following_after_a_failed_read(tmp_path, monkeypatch):
    import poe2layout.detector as detector
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")

    class FlakyLog:
        reads = 0

        def __init__(self, path):
            pass

        def poll(self):
            FlakyLog.reads += 1
            if FlakyLog.reads == 1:
                raise OSError("the disk went away for a moment")
            return [A]

    monkeypatch.setattr(detector, "GameLog", FlakyLog)
    d = Detector(Config(client_log=str(p), poll_interval=0.01))
    d.start()
    try:
        wait_for(d, error="the disk went away for a moment")
        wait_for(d, status="in zone", zone="Clearfell", error=None)     # after the second's pause, read again
    finally:
        d.stop()
        d.join(timeout=5)


def test_analysis_text():
    assert analysis_text({"status": "idle"}) == "analysis idle"
    assert analysis_text({"status": "analyzing", "zone": "Deshar", "done": 10, "total": 50, "queued": 2}) == \
        "analyzing Deshar 10/50 frames, 2 waiting"
    assert analysis_text({"status": "idle", "failed": 1}) == "analysis idle, 1 failed (see the log)"


def test_status_line():
    idle = {"status": "idle"}
    assert status_line({"status": "waiting"}, {}, idle) == "waiting for a zone | analysis idle"
    assert status_line({"zone": "Clearfell"}, {"filming": True, "frames": 4, "gb": 0.02}, idle) == \
        "Clearfell: filming | 4 frames, 0.0 GB | analysis idle"
    assert status_line({"zone": "Clearfell"}, {"filming": False, "result": "town"}, idle).startswith(
        "Clearfell: paused (town)")
    assert status_line({"status": "error", "error": "no log"}, {}, idle) == "zone detection error: no log"
    assert status_line({"zone": "X"}, {"error": "disk"}, idle) == "recorder error: disk | analysis idle"


def test_status_events_ignore_counters():
    zone = {"status": "in zone", "zone": "Clearfell"}
    filming = {"filming": True, "result": "filming", "frames": 4, "gb": 0.02}
    assert status_events(zone, filming) == status_events(zone, dict(filming, frames=90, gb=0.5))
    assert status_events(zone, filming) != status_events(zone, dict(filming, filming=False, result="town"))
    assert status_events(zone, filming) != status_events(dict(zone, zone="Grelwood"), filming)


def test_exe_name_of_this_process():
    assert _exe_name(os.getpid()).lower().startswith("python")
    assert _exe_name(0) is None


def test_window_monitor_is_one_of_the_monitors():
    import mss

    from poe2layout.winapi import desktop_window
    with mss.MSS() as sct:
        rects = [mss_rect(m) for m in sct.monitors[1:]]
    assert window_monitor_rect(desktop_window()) in rects
    assert mss_rect({"left": -1920, "top": 0, "width": 1920, "height": 1080}) == (-1920, 0, 0, 1080)


def test_game_check_says_why_not(monkeypatch):
    check = GameWindowCheck(monitor=(0, 0, 1, 1))
    monkeypatch.setattr(check, "_is_game", lambda hwnd: True)
    assert not check.game_in_front() and check.reason == "game on another monitor"
    monkeypatch.setattr(check, "_is_game", lambda hwnd: False)
    assert not check.game_in_front() and check.reason == "game not in front"


def test_game_check_follows_the_game_to_its_monitor(monkeypatch, caplog):
    import poe2layout.winapi as winapi
    caplog.set_level("INFO", logger="poe2.winapi")
    game = [(1920, 0, 4480, 1440)]                    # e.g. a 1440p monitor at 150% next to a 1080p one at 100%
    monkeypatch.setattr(winapi, "window_monitor_rect", lambda hwnd: game[0])
    check = GameWindowCheck(monitor=(0, 0, 1920, 1080), follow=True)
    monkeypatch.setattr(check, "_is_game", lambda hwnd: True)
    assert check.game_in_front() and check.monitor == (1920, 0, 4480, 1440)
    game[0] = None                                    # can't tell where the game is: don't film
    assert not check.game_in_front() and check.reason == "game on another monitor"
    game[0] = (0, 0, 1920, 1080)
    assert check.game_in_front() and check.monitor == (0, 0, 1920, 1080)
    assert caplog.text.count("filming that one") == 2 and "cannot tell which monitor" in caplog.text


def test_chosen_monitor_does_not_follow_the_game(monkeypatch, caplog):
    import poe2layout.winapi as winapi
    monkeypatch.setattr(winapi, "window_monitor_rect", lambda hwnd: (1920, 0, 4480, 1440))
    check = GameWindowCheck(monitor=(0, 0, 1920, 1080))
    monkeypatch.setattr(check, "_is_game", lambda hwnd: True)
    assert not check.game_in_front() and check.reason == "game on another monitor"
    assert check.monitor == (0, 0, 1920, 1080) and "to 0 to film the game's monitor" in caplog.text


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPI awareness")
@pytest.mark.parametrize("awareness, warned", [(2, False), (1, True), (0, True), (None, False)])
def test_dpi_awareness_that_is_not_per_monitor_is_a_warning(monkeypatch, caplog, awareness, warned):
    import poe2layout.winapi as winapi
    monkeypatch.setattr(winapi.ctypes, "WinDLL", lambda name: type("Shcore", (), {
        "SetProcessDpiAwareness": staticmethod(lambda value: 0x80070005)})())      # E_ACCESSDENIED: already set
    monkeypatch.setattr(winapi, "dpi_awareness", lambda: awareness)
    winapi.set_dpi_aware()
    assert ("real pixels" in caplog.text) == warned


def test_dpi_awareness_of_this_process():
    if sys.platform != "win32":
        import poe2layout.winapi as winapi
        assert winapi.dpi_awareness() is None              # macOS needs no setting
        return
    import poe2layout.winapi as winapi
    assert winapi.dpi_awareness() in (0, 1, 2)


def test_grabber_films_where_it_is_aimed():
    from poe2layout.capture import Grabber
    g = Grabber(0)                                    # the game's monitor: the main one until aimed
    try:
        assert g.monitor == g._sct.monitors[1]
        g.aim((0, 0, 40, 30))
        assert mss_rect(g.monitor) == (0, 0, 40, 30)
        if sys.platform == "win32":                   # no real screen capture in the tests on macOS
            assert g.grab().shape == (30, 40, 3)
    finally:
        g.close()


@pytest.mark.skipif(sys.platform != "win32", reason="RegisterHotKey is Windows-only")
def test_hotkeys_start_and_stop():
    """The quit and record hotkeys are registered at the same time, each in its own thread."""
    keys = [Hotkey("ctrl+alt+shift+f24", "quit"), Hotkey("ctrl+alt+shift+f23", "record")]
    for hk in keys:
        hk.start()
    for hk in keys:
        for _ in range(50):
            if hk._thread_id:
                break
            time.sleep(0.02)
    time.sleep(0.1)
    assert all(hk.is_alive() for hk in keys)                     # a failed RegisterHotKey ends the thread
    for hk in keys:
        hk.stop()
        hk.join(timeout=2)
    assert not any(hk.is_alive() or hk.pressed.is_set() for hk in keys)


@pytest.mark.skipif(sys.platform != "win32", reason="RegisterHotKey is Windows-only")
def test_hotkey_taken_by_another_program_says_so():
    first, second = Hotkey("ctrl+alt+shift+f22", "quit"), Hotkey("ctrl+alt+shift+f22", "pause")
    first.start()
    for _ in range(50):
        if first._thread_id:
            break
        time.sleep(0.02)
    time.sleep(0.1)
    second.start()
    second.join(timeout=2)                                       # a failed RegisterHotKey ends the thread
    first.stop()
    first.join(timeout=2)
    assert first.error is None
    assert second.error == "the pause hotkey ctrl+alt+shift+f22 doesn't work: another program uses it"


def test_repeated_loop_error_is_logged_once(caplog):
    from poe2layout.threads import StatefulThread
    t = StatefulThread("worker", {})
    t.stop()                                                     # no waiting in _loop_failed
    with caplog.at_level("DEBUG", logger="poe2.worker"):
        for _ in range(3):
            t._loop_failed(OSError("grab failed"))
    assert [r.levelname for r in caplog.records] == ["ERROR", "DEBUG", "DEBUG"]
    assert t.get_state()["error"] == "grab failed"
    t._loop_ok()
    assert t.get_state()["error"] is None
    t._loop_failed(OSError("grab failed"))                       # after recovering it's reported in full again
    assert caplog.records[-1].levelname == "ERROR"


def test_mac_game_window_is_recognised_by_its_names(monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("macOS window heuristic")
    import poe2layout.winapi as winapi
    game = {"pid": 123, "app": "PathOfExileSteam.exe", "bundle": "", "exe": "PathOfExileSteam.exe",
            "titles": ["Path of Exile 2"], "bounds": (0.0, 0.0, 1920.0, 1080.0)}
    monkeypatch.setattr(winapi, "_exe_name", lambda pid: "PathOfExileSteam.exe")
    assert GameWindowCheck()._is_game_macos(game)
    # under CrossOver the frontmost app is CrossOver itself, whose window title names the game
    crossover = {**game, "app": "CrossOver", "exe": "CrossOver"}
    monkeypatch.setattr(winapi, "_exe_name", lambda pid: "CrossOver")
    assert GameWindowCheck()._is_game_macos(crossover)
    other = {"pid": 1, "app": "Safari", "bundle": "com.apple.Safari", "exe": "Safari", "titles": ["News"],
             "bounds": None}
    monkeypatch.setattr(winapi, "_exe_name", lambda pid: "Safari")
    assert not GameWindowCheck()._is_game_macos(other)


def test_mac_unknown_program_is_not_the_game_and_is_logged_once(monkeypatch, caplog):
    if sys.platform != "darwin":
        pytest.skip("macOS window heuristic")
    import poe2layout.winapi as winapi
    monkeypatch.setattr(winapi, "_exe_name", lambda pid: None)
    check = GameWindowCheck()
    blank = {"pid": 9, "app": "", "bundle": "", "exe": "", "titles": [], "bounds": None}
    assert not check._is_game_macos(blank) and not check._is_game_macos(blank)
    assert sum("cannot tell which program" in r.message for r in caplog.records) == 1


def test_game_window_names_can_be_extended(monkeypatch):
    import poe2layout.winapi as winapi
    monkeypatch.setenv("POE2_LAYOUT_GAME_WINDOW", "My Custom Game, Other")
    names = winapi._game_window_names()
    assert "pathofexile" in names and "my custom game" in names and "other" in names


def test_mac_window_bounds_pick_their_display(monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("macOS screens")
    import poe2layout.winapi as winapi
    monkeypatch.setattr(winapi, "_mac_display_rects", lambda: [(0, 0, 1920, 1080), (1920, 0, 3840, 1080)])
    assert winapi.window_monitor_rect({"bounds": (1920, 0, 1920, 1080)}) == (1920, 0, 3840, 1080)
    assert winapi.window_monitor_rect({"bounds": (100, 100, 800, 600)}) == (0, 0, 1920, 1080)
    assert winapi.window_monitor_rect({"bounds": (5000, 0, 800, 600)}) is None


def test_unknown_program_in_front_is_logged_once(monkeypatch, caplog):
    import poe2layout.winapi as winapi
    monkeypatch.setattr(winapi, "_exe_name", lambda pid: None)
    check = GameWindowCheck()
    assert not check._is_game(12345) and not check._is_game(12345)
    assert sum("cannot tell which program" in r.message for r in caplog.records) == 1


def test_failing_window_check_means_do_not_film(monkeypatch):
    import poe2layout.winapi as winapi

    def broken():
        raise OSError("no desktop")

    monkeypatch.setattr(winapi, "foreground_window", broken)
    check = GameWindowCheck()
    assert not check.game_in_front() and check.reason == "game not in front"


def test_only_one_copy_runs_at_a_time():
    from poe2layout.winapi import AlreadyRunning, SingleInstance
    name = rf"Local\poe2layout-test-{os.getpid()}"
    with SingleInstance(name), pytest.raises(AlreadyRunning), SingleInstance(name):
        pass
    with SingleInstance(name):                                     # free again once the first one ended
        pass


def test_windows_calls_declare_their_types():
    # without argtypes, ctypes passes 32-bit ints and cuts 64-bit handles short
    if sys.platform != "win32":
        pytest.skip("ctypes WinDLL calls are Windows-only")
    from ctypes import wintypes

    from poe2layout.winapi import kernel32
    assert kernel32.OpenProcess.restype is wintypes.HANDLE
    assert kernel32.CloseHandle.argtypes == [wintypes.HANDLE]
    assert user32.GetWindowThreadProcessId.argtypes[0] is wintypes.HWND


class StubbornAnalyzer:
    """Its analysis takes a long time, and a second Ctrl+C interrupts join()."""

    def __init__(self):
        self.stopped = False

    def finish(self):
        pass

    def get_state(self):
        return {"status": "analyzing", "queued": 1}

    def is_alive(self):
        return not self.stopped

    def join(self, timeout=None):
        raise KeyboardInterrupt

    def stop(self):
        self.stopped = True


def test_second_ctrl_c_stops_the_analysis():
    from poe2layout.app import finish_analysis
    an = StubbornAnalyzer()
    finish_analysis(an)                                             # returns instead of raising
    assert an.stopped


def test_ctrl_c_while_starting_exits_quietly(monkeypatch, tmp_path):
    import poe2layout.app as app
    from poe2layout.config import config_from_dict
    cfg, _ = config_from_dict({"data_dir": str(tmp_path), "overlay": {"enabled": False}})
    monkeypatch.setattr(app, "load_config", lambda: (cfg, []))
    monkeypatch.setattr(app, "setup_logging", lambda *a: None)          # leave the test run's logging alone
    monkeypatch.setattr(app, "SingleInstance", lambda: __import__("contextlib").nullcontext())
    monkeypatch.setattr(app, "set_dpi_aware", lambda: None)

    def interrupted(cfg, window=None, overlay=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(app, "capture", interrupted)
    assert app.main() == 130


class FakeWindow:
    """Stands in for the gui window and keeps what the app shows. Its first wait() is a click on Quit. With
    close_when_finishing, a wait() once the capture is finishing is the window being closed."""

    def __init__(self, close_when_finishing=False):
        self.close_when_finishing = close_when_finishing
        self.keys, self.step, self.statuses, self.waits = (), None, [], []
        self.finished = self.leave_videos = False

    def connect(self, quit_key, record_key, pause_key, step):
        self.keys, self.step = (quit_key, record_key, pause_key), step

    def show_status(self, text):
        self.statuses.append(text)

    def wait(self, seconds):
        assert not self.leave_videos, "still waiting after the window was closed"
        self.waits.append("finishing" if self.finished else "capturing")
        if not self.finished:
            self.keys[0].pressed.set()
        elif self.close_when_finishing:
            self.leave_videos = True

    def finishing(self):
        self.finished = True


class Idle:
    """Stands in for each part of the capture (zone data, detector, analyzer, recorder, hotkeys): does nothing."""

    def __init__(self, *args, **kwargs):
        self.spec = args[0] if args and isinstance(args[0], str) else ""
        self.pressed = Presses()
        self.error = None

    def get_state(self):
        return {}

    def is_alive(self):
        return False

    def nothing(self, *args, **kwargs):
        pass

    start = stop = join = finish = add = set_zone = nothing


@pytest.fixture
def idle_capture(monkeypatch):
    import poe2layout.app as app
    for name in ("ZoneData", "Detector", "Analyzer", "ZoneRecorder", "Hotkey"):
        monkeypatch.setattr(app, name, Idle)
    return app


def test_capture_with_the_window(idle_capture, tmp_path):
    window = FakeWindow()
    idle_capture.capture(Config(data_dir=str(tmp_path)), window)
    assert [k.spec for k in window.keys] == ["ctrl+alt+q", "ctrl+alt+r", "ctrl+alt+p"]   # the buttons press these
    assert callable(window.step)                    # run by the window while its folder picker holds up wait()
    assert window.statuses == ["waiting for a zone | analysis idle"]
    assert window.finished                          # Quit was clicked: the buttons are off


def test_zone_and_game_version_go_to_the_recorder(idle_capture, monkeypatch, tmp_path):
    calls = []

    class InZone(Idle):
        def get_state(self):
            return {"status": "in zone", "zone": "Clearfell", "instance": Instance("G1_2", 1), "game_version": "0.5.5h"}

    class Recorder(Idle):
        def set_zone(self, *args):
            calls.append(args)

    monkeypatch.setattr(idle_capture, "Detector", InZone)
    monkeypatch.setattr(idle_capture, "ZoneRecorder", Recorder)
    idle_capture.capture(Config(data_dir=str(tmp_path)), FakeWindow())
    assert calls[0] == ("Clearfell", Instance("G1_2", 1), "0.5.5h")


def test_two_presses_in_one_round_of_the_loop_both_count(idle_capture, monkeypatch, tmp_path):
    toggled = []

    class Recorder(Idle):
        def toggle_recording(self):
            toggled.append("record")

        def toggle_pause(self):
            toggled.append("pause")

    class QuickPresses(FakeWindow):
        def wait(self, seconds):
            if not self.waits:                       # both come before the loop looks at the hotkeys again
                for key in self.keys[1], self.keys[1], self.keys[2]:
                    key.pressed.set()
                self.waits.append("capturing")
            else:
                super().wait(seconds)

    monkeypatch.setattr(idle_capture, "ZoneRecorder", Recorder)
    idle_capture.capture(Config(data_dir=str(tmp_path)), QuickPresses())
    assert toggled == ["record", "record", "pause"]


def test_status_line_shows_a_hotkey_that_does_not_work(idle_capture, monkeypatch, tmp_path):
    class TakenPause(Idle):
        def __init__(self, spec, name):
            super().__init__(spec, name)
            if name == "pause":
                self.error = "the pause hotkey ctrl+alt+p doesn't work: another program uses it"

    monkeypatch.setattr(idle_capture, "Hotkey", TakenPause)
    window = FakeWindow()
    idle_capture.capture(Config(data_dir=str(tmp_path)), window)
    assert window.statuses == ["waiting for a zone | analysis idle | "
                               "the pause hotkey ctrl+alt+p doesn't work: another program uses it"]


def test_window_keeps_answering_while_the_last_video_is_closed(idle_capture, monkeypatch, tmp_path):
    class ClosingRecorder(Idle):
        rounds = 3

        def is_alive(self):
            self.rounds -= 1
            return self.rounds >= 0

    monkeypatch.setattr(idle_capture, "ZoneRecorder", ClosingRecorder)
    window = FakeWindow()
    idle_capture.capture(Config(data_dir=str(tmp_path)), window)
    assert window.waits == ["capturing", "finishing", "finishing", "finishing"]


def test_the_last_video_gets_analyzed_however_long_it_takes_to_close(idle_capture, monkeypatch, tmp_path):
    events = []

    class SlowRecorder(Idle):
        rounds = 3

        def is_alive(self):
            self.rounds -= 1
            if self.rounds < 0:
                events.append("video handed over")
            return self.rounds >= 0

    class Analyzer(Idle):
        def finish(self):
            events.append("analysis told to finish")

    clock = iter(range(0, 10 ** 6, 20))                # every look at the clock is 20 s later
    monkeypatch.setattr(idle_capture.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(idle_capture, "ZoneRecorder", SlowRecorder)
    monkeypatch.setattr(idle_capture, "Analyzer", Analyzer)
    idle_capture.capture(Config(data_dir=str(tmp_path)), FakeWindow())
    assert events == ["video handed over", "analysis told to finish"]


def test_closing_the_window_stops_waiting_for_the_last_video(idle_capture, monkeypatch, tmp_path):
    class StuckRecorder(Idle):
        def is_alive(self):
            return True

    monkeypatch.setattr(idle_capture, "ZoneRecorder", StuckRecorder)
    window = FakeWindow(close_when_finishing=True)
    idle_capture.capture(Config(data_dir=str(tmp_path)), window)       # returns
    assert window.waits == ["capturing", "finishing"]


def test_closing_the_window_stops_the_analysis():
    from poe2layout.app import finish_analysis
    an, window = StubbornAnalyzer(), FakeWindow(close_when_finishing=True)
    window.finishing()
    finish_analysis(an, window)
    assert an.stopped and window.leave_videos
    assert window.statuses and all("closing the window leaves the waiting videos" in s for s in window.statuses)


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """run_main(command, gui_on, overlay_on) -> what main() did, in order (the capture, the window and the icon are
    faked)."""
    import poe2layout.app as app
    import poe2layout.gui as gui
    import poe2layout.overlay as overlay
    from poe2layout.config import config_from_dict
    events = []

    class OpenWindow:
        root = None

        def close(self):
            events.append("closed")

    window = OpenWindow()
    monkeypatch.setattr(app, "setup_logging", lambda *a: None)
    monkeypatch.setattr(app, "SingleInstance", lambda: __import__("contextlib").nullcontext())
    monkeypatch.setattr(app, "set_dpi_aware", lambda: events.append("dpi"))
    monkeypatch.setattr(gui, "open_window", lambda c: events.append("opened") or window)
    monkeypatch.setattr(overlay, "Overlay", lambda c, root: events.append("icon") or "icon")
    monkeypatch.setattr(app, "capture", lambda c, w, o: events.append(
        ("capture with the window" if w is window else "capture without a window")
        + (" and the icon" if o == "icon" else "")))
    monkeypatch.setattr(app, "analyze_leftovers", lambda c: events.append("analyze"))
    monkeypatch.setattr(gui, "open_coverage", lambda runs_dir: events.append(f"coverage of {runs_dir.name}"))

    def run(command="capture", gui_on=True, overlay_on=False):
        cfg, _ = config_from_dict({"data_dir": str(tmp_path), "gui": gui_on, "overlay": {"enabled": overlay_on}})
        monkeypatch.setattr(app, "load_config", lambda: (cfg, []))
        assert app.main(command) == 0
        return events

    return run


@pytest.mark.parametrize("command, gui_on, expected", [
    ("capture", True, ["dpi", "opened", "capture with the window", "closed"]),   # dpi first, so the window is sharp
    ("capture", False, ["dpi", "capture without a window"]),
    ("analyze", True, ["analyze"]),
    ("coverage", True, ["dpi", "coverage of runs"]),           # no capture, and no window of `gui`
])
def test_window_is_open_during_the_capture_when_gui_is_on(run_main, command, gui_on, expected):
    assert run_main(command, gui_on) == expected


@pytest.mark.parametrize("tcl", ["missing", "broken"])
def test_without_tcl_tk_the_coverage_is_printed(run_main, monkeypatch, capsys, tcl):
    import tkinter

    import poe2layout.gui as gui

    def broken(runs_dir):
        raise tkinter.TclError("Can't find a usable init.tcl")

    if tcl == "missing":
        monkeypatch.setitem(sys.modules, "tkinter", None)                 # import tkinter fails
    else:
        monkeypatch.setattr(gui, "open_coverage", broken)
    assert "coverage of runs" not in run_main("coverage")
    out = capsys.readouterr().out
    assert "Act1\n  The Riverbank" in out and "needs runs" in out and out.rstrip().endswith("too few to tell.")


def test_without_tkinter_the_capture_runs_without_the_window(run_main, monkeypatch):
    monkeypatch.setitem(sys.modules, "tkinter", None)                     # import tkinter fails
    assert run_main(overlay_on=True) == ["dpi", "capture without a window"]


@pytest.mark.parametrize("gui_on, expected", [
    (True, ["dpi", "opened", "icon", "capture with the window and the icon", "closed"]),
    (False, ["dpi", "icon", "capture without a window and the icon"]),
])
def test_the_recording_icon_shows_with_and_without_the_window(run_main, gui_on, expected):
    assert run_main(gui_on=gui_on, overlay_on=True) == expected


def test_with_a_broken_tcl_the_capture_runs_without_the_window(run_main, monkeypatch):
    import tkinter

    import poe2layout.gui as gui

    def broken(cfg):
        raise tkinter.TclError("Can't find a usable init.tcl")

    monkeypatch.setattr(gui, "open_window", broken)
    assert run_main() == ["dpi", "capture without a window"]


def test_with_a_broken_tcl_the_capture_runs_without_the_icon(run_main, monkeypatch):
    import tkinter

    import poe2layout.overlay as overlay

    def broken(cfg, root):
        raise tkinter.TclError("Can't find a usable init.tcl")

    monkeypatch.setattr(overlay, "Overlay", broken)
    assert run_main(gui_on=False, overlay_on=True) == ["dpi", "capture without a window"]


def test_capture_starts_every_part_and_stops_them(idle_capture, monkeypatch, tmp_path):
    calls = []

    def part(name):
        class Part(Idle):
            def start(self):
                calls.append(f"{name} start")

            def stop(self):
                calls.append(f"{name} stop")
        return Part

    for name in ("Detector", "Analyzer", "ZoneRecorder", "Hotkey"):
        monkeypatch.setattr(idle_capture, name, part(name))
    idle_capture.capture(Config(data_dir=str(tmp_path)), FakeWindow())
    assert sorted(calls) == sorted(["Detector start", "Analyzer start", "ZoneRecorder start", *["Hotkey start"] * 3,
                                    "Detector stop", "ZoneRecorder stop", *["Hotkey stop"] * 3])
    calls.clear()                                  # without manual recording there's no record hotkey
    idle_capture.capture(Config(data_dir=str(tmp_path), recorder=RecorderConfig(manual=False)), FakeWindow())
    assert calls.count("Hotkey start") == calls.count("Hotkey stop") == 2


def test_status_line_changes_show_right_away_and_counters_every_5_s(idle_capture, monkeypatch, tmp_path):
    rounds = [                     # (seconds, zone, frames)
        (0.0, "Clearfell", 1),     # the first line: shown
        (1.0, "Clearfell", 2),     # only a counter changed: not yet
        (5.0, "Clearfell", 3),     # 5 s after the last one: shown
        (6.0, "Grelwood", 3),      # another zone: shown right away
        (7.0, "Grelwood", 4),      # only a counter, 1 s later: not yet
        (13.0, "Grelwood", 5),     # 7 s later: shown
        (20.0, "Grelwood", 5),     # the same line again: not shown, however long it's been
    ]
    now = [0]

    class Detector(Idle):
        def get_state(self):
            return {"status": "in zone", "zone": rounds[now[0]][1]}

    class Recorder(Idle):
        def get_state(self):
            return {"filming": True, "result": "filming", "frames": rounds[now[0]][2]}

    class Window(FakeWindow):
        def wait(self, seconds):
            if not self.finished and now[0] < len(rounds) - 1:
                now[0] += 1                        # the next round of the capture loop
            else:
                super().wait(seconds)              # Quit

    monkeypatch.setattr(idle_capture, "Detector", Detector)
    monkeypatch.setattr(idle_capture, "ZoneRecorder", Recorder)
    monkeypatch.setattr(idle_capture.time, "time", lambda: rounds[now[0]][0])
    window = Window()
    idle_capture.capture(Config(data_dir=str(tmp_path)), window)
    assert window.statuses == ["Clearfell: filming | 1 frames, 0.0 GB | analysis idle",
                               "Clearfell: filming | 3 frames, 0.0 GB | analysis idle",
                               "Grelwood: filming | 3 frames, 0.0 GB | analysis idle",
                               "Grelwood: filming | 5 frames, 0.0 GB | analysis idle"]


def test_capture_shows_the_recorder_state_on_the_icon_and_closes_it_when_stopping(idle_capture, monkeypatch,
                                                                                   tmp_path):
    class Recorder(Idle):
        def get_state(self):
            return {"filming": True}

    class Icon:
        shown, closed_before_finishing = [], None

        def show(self, state):
            self.shown.append(state)

        def close(self):
            self.closed_before_finishing = not window.finished

    monkeypatch.setattr(idle_capture, "ZoneRecorder", Recorder)
    window, icon = FakeWindow(), Icon()
    idle_capture.capture(Config(data_dir=str(tmp_path)), window, icon)
    assert icon.shown == [{"filming": True}]
    assert icon.closed_before_finishing          # nothing is filmed while the last videos are analyzed


def test_ctrl_c_in_the_capture_still_analyzes_the_current_zone(idle_capture, monkeypatch, tmp_path):
    finished = []

    class Analyzer(Idle):
        def finish(self):
            finished.append(True)

    def ctrl_c(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(idle_capture, "Analyzer", Analyzer)
    monkeypatch.setattr(idle_capture.time, "sleep", ctrl_c)
    idle_capture.capture(Config(data_dir=str(tmp_path)))              # returns
    assert finished == [True]


def test_ctrl_c_while_the_last_video_is_closed_leaves_the_videos(idle_capture, monkeypatch, tmp_path):
    calls = []

    class StuckRecorder(Idle):
        def is_alive(self):
            return True

    class Analyzer(Idle):
        def finish(self):
            calls.append("finish")

        def stop(self):
            calls.append("stop")

    class Window(FakeWindow):
        def wait(self, seconds):
            if self.finished:
                raise KeyboardInterrupt            # the second Ctrl+C
            super().wait(seconds)

    monkeypatch.setattr(idle_capture, "ZoneRecorder", StuckRecorder)
    monkeypatch.setattr(idle_capture, "Analyzer", Analyzer)
    idle_capture.capture(Config(data_dir=str(tmp_path)), Window())    # returns
    assert calls == ["stop"]                       # the videos stay for the next start


@pytest.fixture
def quiet_main(monkeypatch, tmp_path):
    """app with main()'s logging setup, single-instance lock and DPI call faked, and a valid config."""
    import poe2layout.app as app
    from poe2layout.config import config_from_dict
    cfg, _ = config_from_dict({"data_dir": str(tmp_path), "overlay": {"enabled": False}})
    monkeypatch.setattr(app, "load_config", lambda: (cfg, []))
    monkeypatch.setattr(app, "setup_logging", lambda *a: None)
    monkeypatch.setattr(app, "SingleInstance", lambda: __import__("contextlib").nullcontext())
    monkeypatch.setattr(app, "set_dpi_aware", lambda: None)
    monkeypatch.setattr(app, "capture", lambda cfg, window=None, overlay=None: None)
    return app, cfg


def test_bad_config_exits_with_2(quiet_main, monkeypatch, capsys):
    from poe2layout.config import ConfigError
    app, _ = quiet_main

    def bad():
        raise ConfigError("monitor must be 1 or higher")

    monkeypatch.setattr(app, "load_config", bad)
    assert app.main() == 2
    assert "config.json: monitor must be 1 or higher" in capsys.readouterr().out


def test_second_copy_exits_with_1(quiet_main, monkeypatch):
    from poe2layout.winapi import AlreadyRunning
    app, _ = quiet_main

    def taken():
        raise AlreadyRunning("poe2layout is already running")

    monkeypatch.setattr(app, "SingleInstance", taken)
    assert app.main() == 1


def test_zones_command_writes_suggestions_next_to_a_capture(quiet_main, monkeypatch, tmp_path):
    from poe2layout.files import read_json
    app, _ = quiet_main

    def taken():
        raise AssertionError("the zones command must not need the single-instance lock")

    monkeypatch.setattr(app, "SingleInstance", taken)
    (tmp_path / "learned_exits.json").write_text('{"no such zone": ["Clearfell"]}', encoding="utf-8")
    assert app.main("zones") == 0
    assert read_json(tmp_path / "zones_suggestions.json")["new_zones"] == \
        [{"name": "No Such Zone", "id": None, "act": None, "connections": ["Clearfell"]}]


def test_config_problems_are_logged(quiet_main, monkeypatch, caplog):
    app, cfg = quiet_main
    monkeypatch.setattr(app, "load_config", lambda: (cfg, ["unknown setting 'bogus' in config.json - ignored"]))
    caplog.set_level("WARNING", logger="poe2.app")
    assert app.main() == 0
    assert "unknown setting 'bogus' in config.json - ignored" in caplog.messages


def test_coverage_command_prints_config_problems(quiet_main, monkeypatch, capsys):
    # it returns before the log is set up, so what load_config moved or updated is printed instead
    app, cfg = quiet_main
    monkeypatch.setattr(app, "load_config", lambda: (cfg, ["moved runs from the project folder into userdata/"]))
    monkeypatch.setattr(app, "show_coverage", lambda cfg: None)
    assert app.main("coverage") == 0
    assert "moved runs from the project folder into userdata/" in capsys.readouterr().out


def test_files_that_cant_be_moved_into_userdata_stop_the_start(quiet_main, monkeypatch, capsys):
    from poe2layout.config import MoveError
    app, _ = quiet_main

    def in_use():
        raise MoveError("couldn't move runs (in use) from the project folder into userdata/")

    monkeypatch.setattr(app, "load_config", in_use)
    monkeypatch.setattr(app, "capture", lambda *a: (_ for _ in ()).throw(AssertionError("started")))
    assert app.main() == 1
    assert "couldn't move runs (in use)" in capsys.readouterr().out


def test_capture_crash_is_logged_and_raised(quiet_main, monkeypatch, caplog):
    app, _ = quiet_main

    def crash(cfg, window=None, overlay=None):
        raise RuntimeError("recorder exploded")

    monkeypatch.setattr(app, "capture", crash)
    caplog.set_level("ERROR", logger="poe2.app")
    with pytest.raises(RuntimeError, match="recorder exploded"):
        app.main()
    assert "capture crashed" in caplog.messages
