"""The window of `gui`: the settings logic, and the window itself (built hidden, driven through its widgets)."""
import json
import os
import stat
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import pytest

from poe2layout import gui
from poe2layout.config import Config, ConfigError
from poe2layout.config import load_config as load_with_example
from poe2layout.gui import FOLDERS, Window, plain_settings, save_config

# a valid value other than the default for every setting in the window: (what gets typed or picked, value expected
# in the loaded config). None means a checkbox that gets clicked. A new setting without an entry fails
# test_every_setting_in_the_window_is_tested.
NEW_VALUES = {
    "monitor": ("2", 2),
    "client_log": ("D:/PoE2/logs/Client.txt", "D:/PoE2/logs/Client.txt"),
    "poll_interval": ("0.8", 0.8),
    "data_dir": ("D:/poe2data", "D:/poe2data"),
    "runs_dir": ("D:/saved runs", "D:/saved runs"),
    "log_level": ("DEBUG", "DEBUG"),
    "debug_snapshots": (None, True),
    "gui": (None, True),
    "hotkeys.quit": ("ctrl+alt+x", "ctrl+alt+x"),
    "hotkeys.record": ("ctrl+shift+F9", "ctrl+shift+F9"),
    "hotkeys.pause": ("alt+7", "alt+7"),
    "recorder.fps": ("1.5", 1.5),
    "recorder.video_dir": ("D:/videos", "D:/videos"),
    "recorder.video_codec": ("FFV1", "FFV1"),
    "recorder.min_free_gb": ("5", 5.0),
    "recorder.manual": (None, False),
    "analysis.ocr_every": ("0.5", 0.5),
    "analysis.keep_instances": ("4", 4),
    "analysis.keep_videos": (None, True),
    "training_frames.enabled": (None, True),
    "training_frames.every": ("2.5", 2.5),
    "training_frames.max_mb": ("100", 100.0),
    "training_frames.jpeg_quality": ("80", 80),
    "overlay.enabled": (None, False),
    "overlay.corner": ("bottom_right", "bottom_right"),
}


def setting(cfg: Config, key: str):
    for part in key.split("."):
        cfg = getattr(cfg, part)
    return cfg


def enter(window: Window, key: str, text: str | None) -> None:
    """Change a setting the way a user does: type into its field, pick from its list or click its checkbox."""
    widget = window.widgets[key]
    if isinstance(widget, ttk.Checkbutton):
        assert text is None
        widget.invoke()
    elif isinstance(widget, ttk.Combobox):
        assert text in widget.cget("values")
        widget.set(text)
    else:
        widget.delete(0, "end")
        widget.insert(0, text)


@pytest.fixture
def open_window(tmp_path, tk_root):
    """open_window(config.json contents) -> the window, built in a hidden window of its own."""
    tops = []

    def make(data: dict | None = None) -> Window:
        path = tmp_path / "config.json"
        if data is not None:
            path.write_text(json.dumps(data), encoding="utf-8")
        top = tk.Toplevel(tk_root)
        top.withdraw()
        tops.append(top)
        return Window(top, load_config(path)[0], path)

    yield make
    for top in tops:
        top.destroy()


def result(window: Window) -> str:
    return str(window.result.cget("text"))


def saved(window: Window) -> Config:
    window.save_button.invoke()
    assert result(window).startswith("Saved"), result(window)
    cfg, problems = load_config(window.path)
    assert problems == []
    return cfg


def load_config(path):
    """config.json as Save wrote it (without the settings a start adds from config.example.json)."""
    return load_with_example(path, example=path.with_name("no-example.json"))


def test_plain_settings_lists_every_simple_value():
    keys = {key: (hint, value) for key, hint, value in plain_settings(Config())}
    assert keys["runs_dir"] == (str, "runs")
    assert keys["recorder.manual"] == (bool, True)
    assert keys["hotkeys.quit"] == (str, "ctrl+alt+q")
    assert "analysis.map_area" not in keys


def test_every_setting_has_a_tooltip_text():
    assert set(gui.HELP) == {key for key, _, _ in plain_settings(Config())}


def test_settings_and_buttons_have_tooltips(open_window):
    window = open_window()
    widgets = [*window.widgets.values(), *window.buttons.values(), *window.browse_buttons.values(),
               window.coverage_button, window.runs_button, window.save_button]
    assert all(w.bind("<Enter>") for w in widgets)


def test_save_keeps_other_keys_and_round_trips(tmp_path):
    p = tmp_path / "config.json"
    area = [[0, 0], [1, 0], [0.5, 1]]
    p.write_text(json.dumps({"analysis": {"map_area": area}}), encoding="utf-8")
    save_config(p, {"runs_dir": "D:/runs", "recorder.fps": 3.0, "recorder.manual": False})
    cfg, problems = load_config(p)
    assert cfg.runs_dir == "D:/runs" and cfg.recorder.fps == 3.0 and cfg.recorder.manual is False
    assert cfg.analysis.map_area == area and problems == []


def test_save_refuses_bad_values_and_leaves_the_file(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigError):
        save_config(p, {"recorder.fps": 0.0})
    assert p.read_text(encoding="utf-8") == "{}"


def test_save_over_broken_json_says_so_and_leaves_the_file(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("{broken", encoding="utf-8")
    with pytest.raises(ConfigError, match="config.json is not valid JSON"):
        save_config(p, {"recorder.fps": 3.0})
    assert p.read_text(encoding="utf-8") == "{broken"


def test_save_cut_short_leaves_the_old_file(tmp_path, monkeypatch):
    """A write that fails halfway (disk full, a crash) must not leave half a config.json behind."""
    p = tmp_path / "config.json"
    p.write_text('{"runs_dir": "D:/runs"}', encoding="utf-8")
    real_write = type(p).write_text

    def half_write(self, text, *args, **kwargs):
        real_write(self, text[:len(text) // 2], *args, **kwargs)
        raise OSError("disk full")

    monkeypatch.setattr(type(p), "write_text", half_write)
    with pytest.raises(OSError):
        save_config(p, {"recorder.fps": 3.0})
    monkeypatch.undo()
    assert p.read_text(encoding="utf-8") == '{"runs_dir": "D:/runs"}'
    assert list(tmp_path.iterdir()) == [p]


def test_every_setting_in_the_window_is_tested(open_window):
    assert set(open_window().widgets) == set(NEW_VALUES)


def test_window_shows_the_values_of_config_json(open_window):
    window = open_window({"runs_dir": "D:/r", "recorder": {"fps": 3, "manual": False}, "log_level": "DEBUG"})
    assert window.rows["runs_dir"][1].get() == "D:/r"
    assert window.rows["recorder.fps"][1].get() == "3.0"
    assert window.rows["recorder.manual"][1].get() is False
    assert window.widgets["log_level"].get() == "DEBUG"


def test_saving_without_changes_keeps_the_defaults(open_window):
    assert saved(open_window()) == Config()


@pytest.mark.parametrize("key", NEW_VALUES)
def test_each_setting_is_saved(open_window, key):
    window = open_window()
    text, expected = NEW_VALUES[key]
    enter(window, key, text)
    cfg = saved(window)
    assert setting(cfg, key) == expected
    for other, _, default in plain_settings(Config()):
        if other != key:
            assert setting(cfg, other) == default, other


def test_all_settings_changed_at_once(open_window):
    window = open_window()
    for key, (text, _) in NEW_VALUES.items():
        enter(window, key, text)
    cfg = saved(window)
    for key, (_, expected) in NEW_VALUES.items():
        assert setting(cfg, key) == expected, key


def test_settings_not_in_the_window_are_kept(open_window):
    area = [[0, 0], [1, 0], [0.5, 1]]
    window = open_window({"analysis": {"map_area": area}})
    enter(window, "monitor", "2")
    assert saved(window).analysis.map_area == area


def file_contents(window: Window) -> dict:
    return json.loads(window.path.read_text(encoding="utf-8"))


def test_only_changed_settings_are_written(open_window):
    # the others keep following the defaults, also when a later version changes one
    window = open_window()
    enter(window, "monitor", "2")
    saved(window)
    assert file_contents(window) == {"monitor": 2}


def test_file_changes_made_while_the_window_is_open_are_kept(open_window):
    window = open_window({})
    window.path.write_text(json.dumps({"poll_interval": 0.8}), encoding="utf-8")   # edited by hand meanwhile
    enter(window, "monitor", "2")
    saved(window)
    assert file_contents(window) == {"poll_interval": 0.8, "monitor": 2}


@pytest.mark.parametrize("key", [*FOLDERS, "client_log"])
def test_pasted_paths_lose_their_quotes_and_spaces(open_window, key):
    window = open_window()
    enter(window, key, ' "D:\\poe2 data" ')               # Explorer's "Copy as path" adds the quotes
    assert setting(saved(window), key) == "D:\\poe2 data"


def test_folder_names_are_written_as_they_are(open_window):
    window = open_window()
    enter(window, "runs_dir", "D:/Läufe")
    saved(window)
    assert "D:/Läufe" in window.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("contents", [{"hotkeys": "ctrl+alt+x"}, []])
def test_file_changed_into_the_wrong_shape_meanwhile_shows_an_error(open_window, contents):
    window = open_window({})
    window.path.write_text(json.dumps(contents), encoding="utf-8")
    enter(window, "hotkeys.quit", "ctrl+alt+x")
    window.save_button.invoke()
    assert result(window).startswith("Not saved")
    assert json.loads(window.path.read_text(encoding="utf-8")) == contents


@pytest.mark.skipif(sys.platform != "win32",
                    reason="Windows read-only files block the replace; on POSIX the rename goes over them")
def test_file_that_cannot_be_written_shows_an_error(open_window):
    window = open_window({})
    os.chmod(window.path, stat.S_IREAD)
    try:
        enter(window, "monitor", "2")
        window.save_button.invoke()
        assert result(window).startswith("Not saved")
    finally:
        os.chmod(window.path, stat.S_IREAD | stat.S_IWRITE)


def test_file_that_cannot_be_written_shows_an_error_when_the_write_fails(open_window, monkeypatch):
    window = open_window({})

    def locked(path, text):
        raise PermissionError("read-only")

    monkeypatch.setattr(gui, "write_text_atomic", locked)
    enter(window, "monitor", "2")
    window.save_button.invoke()
    assert result(window).startswith("Not saved") and "read-only" in result(window)
    assert window.path.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("key, text", [
    ("monitor", "two"), ("monitor", "1.5"), ("monitor", "-1"), ("recorder.fps", ""), ("recorder.fps", "0.1"),
    ("recorder.fps", "inf"), ("recorder.min_free_gb", "nan"),
    ("training_frames.jpeg_quality", "101"), ("hotkeys.quit", "ctrl+"), ("hotkeys.pause", "ctrl+alt+q"),
])
def test_bad_value_shows_an_error_and_saves_nothing(open_window, key, text):
    window = open_window({})
    enter(window, key, text)
    window.save_button.invoke()
    assert result(window).startswith("Not saved") and key in result(window)
    assert window.path.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("key", FOLDERS)
def test_folder_button_fills_in_the_picked_folder(open_window, monkeypatch, key):
    window = open_window()
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **_: "E:/picked")
    window.browse_buttons[key].invoke()
    assert setting(saved(window), key) == "E:/picked"


def picker_open_for(window: Window, seconds: float, picked: str = "E:/picked", until=lambda: False):
    """A folder picker that stays open a while (or until until() is true). Like the real one, it holds up its caller
    and handles the window's events meanwhile."""
    def askdirectory(**_):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            window.root.update()
            time.sleep(0.01)
        return picked
    return askdirectory


def test_capture_goes_on_while_the_folder_picker_is_open(open_window, monkeypatch):
    window = open_window()
    steps = []
    window.connect(FakeHotkey("ctrl+alt+q"), None, FakeHotkey("ctrl+alt+p"), lambda: steps.append(1))
    # (until: with the tests running in parallel, the 0.2 s timer can be late)
    monkeypatch.setattr(gui.filedialog, "askdirectory", picker_open_for(window, 10, until=lambda: len(steps) >= 2))
    window.browse_buttons["runs_dir"].invoke()
    assert len(steps) >= 2                                 # one round of the capture loop every 0.2 s
    count = len(steps)
    window.wait(0.3)
    assert len(steps) == count                             # only while the picker is open: wait()'s caller does it


def test_error_while_the_folder_picker_is_open_ends_the_capture(open_window, monkeypatch):
    window = open_window()

    calls = []

    def broken_step():
        calls.append(1)
        raise RuntimeError("detector gone")

    window.connect(FakeHotkey("ctrl+alt+q"), None, FakeHotkey("ctrl+alt+p"), broken_step)
    monkeypatch.setattr(gui.filedialog, "askdirectory", picker_open_for(window, 10, until=lambda: calls))
    window.browse_buttons["runs_dir"].invoke()             # Tk would only print the error
    with pytest.raises(RuntimeError, match="detector gone"):
        window.wait(0.05)                                  # so the capture loop gets it
    window.wait(0.05)                                      # once


def test_ctrl_c_in_a_window_callback_reaches_the_capture_loop(open_window, monkeypatch):
    window = open_window()

    def interrupted(**_):
        raise KeyboardInterrupt

    monkeypatch.setattr(gui.filedialog, "askdirectory", interrupted)
    window.browse_buttons["runs_dir"].invoke()             # Tk would only print it
    with pytest.raises(KeyboardInterrupt):
        window.wait(0.05)


def test_cancelled_folder_picker_keeps_the_folder(open_window, monkeypatch):
    window = open_window({"runs_dir": "D:/r"})
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **_: "")
    window.browse_buttons["runs_dir"].invoke()
    assert window.rows["runs_dir"][1].get() == "D:/r"


def warning_shown(window: Window) -> bool:
    return bool(window.warning.grid_info())


def test_tos_warning_only_while_not_manual(open_window):
    window = open_window()
    assert not warning_shown(window) and "Terms of Service" in window.warning.cget("text")
    window.widgets["recorder.manual"].invoke()
    assert warning_shown(window)
    window.widgets["recorder.manual"].invoke()
    assert not warning_shown(window)
    assert warning_shown(open_window({"recorder": {"manual": False}}))


class FakeHotkey:
    def __init__(self, spec):
        self.spec, self.pressed = spec, threading.Event()


def test_buttons_do_nothing_until_connected(open_window):
    window = open_window()
    assert all(str(b.cget("state")) == "disabled" for b in window.buttons.values())


@pytest.mark.parametrize("name", ["record", "pause", "quit"])
def test_each_button_presses_its_hotkey(open_window, name):
    window = open_window()
    keys = {"quit": FakeHotkey("ctrl+alt+q"), "record": FakeHotkey("ctrl+alt+r"), "pause": FakeHotkey("ctrl+alt+p")}
    window.connect(keys["quit"], keys["record"], keys["pause"], lambda: None)
    assert window.buttons[name].cget("text") == f"{name.capitalize()} ({keys[name].spec})"
    window.buttons[name].invoke()
    assert [n for n, k in keys.items() if k.pressed.is_set()] == [name]


def test_record_button_off_when_filming_is_automatic(open_window):
    window = open_window()
    window.connect(FakeHotkey("ctrl+alt+q"), None, FakeHotkey("ctrl+alt+p"), lambda: None)
    assert str(window.buttons["record"].cget("state")) == "disabled"
    assert "every zone" in window.buttons["record"].cget("text")


def test_closing_the_window_is_quit(open_window):
    window = open_window()
    quit = FakeHotkey("ctrl+alt+q")
    window.connect(quit, None, FakeHotkey("ctrl+alt+p"), lambda: None)
    window.root.tk.call(window.root.protocol("WM_DELETE_WINDOW"))     # what clicking the window's X runs
    assert quit.pressed.is_set()


def test_after_quit_the_buttons_are_off_and_closing_leaves_the_videos(open_window, monkeypatch):
    window = open_window()
    quit, steps = FakeHotkey("ctrl+alt+q"), []
    window.connect(quit, FakeHotkey("ctrl+alt+r"), FakeHotkey("ctrl+alt+p"), lambda: steps.append(1))
    window.finishing()
    assert all(str(b.cget("state")) == "disabled" for b in window.buttons.values())
    assert not window.leave_videos
    window.root.tk.call(window.root.protocol("WM_DELETE_WINDOW"))
    assert window.leave_videos and not quit.pressed.is_set()
    monkeypatch.setattr(gui.filedialog, "askdirectory", picker_open_for(window, 0.5))
    window.browse_buttons["runs_dir"].invoke()
    assert steps == []                                     # the capture loop is over


def test_status_line_is_shown(open_window):
    window = open_window()
    window.show_status("Clearfell: filming | 10 frames")
    assert window.status.cget("text") == "Clearfell: filming | 10 frames"


def test_long_status_line_does_not_widen_the_window(open_window):
    window = open_window()
    window.root.update_idletasks()
    width = window.root.winfo_reqwidth()
    window.show_status("Clearfell: filming | 1234 frames, 12.3 GB | analyzing The Grelwood 100/1200 frames, "
                       "2 waiting, 1 failed (see the log)")
    window.root.update_idletasks()
    assert window.root.winfo_reqwidth() == width


def test_wait_keeps_the_window_working_and_takes_as_long_as_asked(open_window):
    window = open_window()
    clicks = []
    window.root.after(10, lambda: clicks.append("handled"))   # stands in for a click, handled by the window's events
    t = time.monotonic()
    window.wait(0.2)
    assert clicks == ["handled"] and 0.19 <= time.monotonic() - t < 1
    window.close()
    window.close()                                             # closing twice is fine
    t = time.monotonic()
    window.wait(0.1)                                           # gone: just sleeps
    assert 0.09 <= time.monotonic() - t < 1


def test_coverage_button_shows_the_runs_and_works_before_connect(open_window):
    window = open_window({"runs_dir": "no runs here"})
    assert str(window.coverage_button.cget("state")) != "disabled"
    view = window.show_coverage()
    view.winfo_toplevel().withdraw()
    tree = view.tree
    acts = tree.get_children()
    first = tree.get_children(acts[0])[0]
    assert tree.item(first, "values")[2] == "needs runs"
    assert "Good-Turing" in str(view.note.cget("text"))
    view.winfo_toplevel().destroy()


def test_runs_button_starts_the_run_browser_once_and_works_before_connect(open_window, monkeypatch, tmp_path):
    # a program of its own: its merge compares maps and asks questions, and the capture must go on meanwhile. It gets
    # the capture's folders (config.json may have been saved with others since) and a console of its own (Ctrl+C in
    # the capture's console must not close it)
    import subprocess
    import sys

    import poe2layout.gui as gui
    started = []

    class Process:
        def __init__(self, args, cwd, creationflags):
            self.args, self.cwd, self.flags, self.code = args, cwd, creationflags, None
            started.append(self)

        def poll(self):
            return self.code

    monkeypatch.setattr(gui.subprocess, "Popen", Process)
    window = open_window({"data_dir": str(tmp_path)})
    assert str(window.runs_button.cget("state")) != "disabled"
    window.runs_button.invoke()
    (first,) = started
    assert first.args == [sys.executable, "-m", "poe2layout", "browse",
                          "--runs-dir", str(tmp_path / "runs"), "--trash-dir", str(tmp_path / "trash")]
    assert first.cwd == gui.PROJECT_ROOT and first.flags == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    window.runs_button.invoke()                           # still open: not started twice, and the window says so
    assert started == [first] and "already open" in str(window.result.cget("text"))
    first.code = 0                                        # closed: a new one
    window.runs_button.invoke()
    assert len(started) == 2


def test_runs_button_says_when_the_run_browser_cannot_start(open_window, monkeypatch):
    import poe2layout.gui as gui

    def broken(*a, **k):
        raise FileNotFoundError("python.exe not found")

    monkeypatch.setattr(gui.subprocess, "Popen", broken)
    window = open_window({})
    window.runs_button.invoke()
    text = str(window.result.cget("text"))
    assert text.startswith("Could not start the run browser") and "python.exe not found" in text


def show_off_screen(window: Window) -> None:
    """A hidden window has no size to scroll in, so show it where nobody sees it."""
    window.root.geometry("+-5000+-5000")
    window.root.deiconify()
    window.root.update()


def test_settings_scroll_when_the_screen_is_too_low(open_window, monkeypatch):
    """At 150% scaling the settings are higher than a 1080p screen: Save has to stay on it."""
    monkeypatch.setattr(tk.Misc, "winfo_screenheight", lambda self: 600)
    window = open_window()
    show_off_screen(window)
    assert window.root.winfo_reqheight() < 600
    assert window.settings_scroll.winfo_manager()                      # shown
    top = window.settings_view.yview()[0]
    window.root.event_generate("<MouseWheel>", delta=-120)
    assert window.settings_view.yview()[0] > top


def test_settings_do_not_scroll_when_they_fit(open_window, monkeypatch):
    monkeypatch.setattr(tk.Misc, "winfo_screenheight", lambda self: 5000)
    window = open_window()
    show_off_screen(window)
    assert not window.settings_scroll.winfo_manager()
    assert window.settings_view.winfo_reqheight() >= window.settings.winfo_reqheight()
    window.root.event_generate("<MouseWheel>", delta=-120)
    assert window.settings_view.yview()[0] == 0.0
