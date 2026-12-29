"""The window shown during the capture when `gui` is on: Record, Pause and Quit buttons that do the same as the
hotkeys, the status line, and the settings (one row each; Save checks the values and writes the changed ones to
config.json, which is used from the next start on). Coverage opens the coverage of the saved runs
(see coverage.py), which `python -m poe2layout coverage` shows without a capture. Runs starts the run browser
(see browse.py) as a program of its own.

Settings that aren't a plain value (analysis.map_area) aren't shown, and are kept as they are in config.json.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import time
import tkinter as tk
import typing
from dataclasses import fields, is_dataclass
from pathlib import Path
from tkinter import filedialog, ttk

from .browse import TRASH
from .config import (
    CONFIG_PATH,
    CORNERS,
    LOG_LEVELS,
    PROJECT_ROOT,
    VIDEO_CODECS,
    Config,
    ConfigError,
    config_from_dict,
    read_config_file,
)
from .coverage import NOTE, coverage
from .files import write_text_atomic
from .tooltip import Tooltip

CHOICES = {"log_level": LOG_LEVELS, "recorder.video_codec": tuple(VIDEO_CODECS), "overlay.corner": CORNERS}
# the tooltip of each setting (the README's settings table says the same); a new setting needs one
HELP = {
    "monitor": "Monitor to film: 0 = the one the game is on (it follows the game), 1 = main, 2 = the next, ... "
               "Default 0.",
    "client_log": "Path to Path of Exile 2/logs/Client.txt. Leave it empty to find it automatically.",
    "poll_interval": "Seconds between reads of the game log. Default 0.4.",
    "data_dir": "Where runs, logs, videos, trash and the other files the program writes go. "
                "Empty: userdata in the project folder.",
    "runs_dir": "Where the runs are saved. A relative path is inside data_dir. Default runs.",
    "log_level": "How much the log says. DEBUG logs every frame decision of the map stitching. Default INFO.",
    "debug_snapshots": "Save the frame and its outline to logs/snapshots when the map tracking gets lost. "
                       "Default off.",
    "gui": "Show this window during the capture. Off: the capture runs in the console only.",
    "hotkeys.quit": "Hotkey that stops the capture (letters, digits, F1-F24). Default ctrl+alt+q.",
    "hotkeys.record": "Hotkey that starts and stops filming while recorder.manual is on. Default ctrl+alt+r.",
    "hotkeys.pause": "Hotkey that pauses filming; press it again to go on with the same video. "
                     "Default ctrl+alt+p.",
    "recorder.fps": "Frames filmed per second (at least 0.2). Default 2.",
    "recorder.video_dir": "Where zone videos wait for their analysis. A relative path is inside data_dir. "
                          "Default videos.",
    "recorder.video_codec": "HFYU is fast to write, FFV1 is about 20% smaller but slower. Default HFYU.",
    "recorder.min_free_gb": "Filming pauses when the video disk has less free space than this many GB. Default 20.",
    "recorder.manual": "On: only film between presses of the record hotkey. Off: film every zone you enter, "
                       "which might be against the game's Terms of Service. Default on.",
    "analysis.ocr_every": "Seconds of video between reads of the map labels. Default 1.0.",
    "analysis.keep_instances": "Analyzed instances kept in memory, so coming back to one continues its map. "
                               "Default 2.",
    "analysis.keep_videos": "Move analyzed videos to <video_dir>/kept/ instead of deleting them, e.g. to analyze "
                            "them again later. Default off.",
    "training_frames.enabled": "Keep raw frames of the zone videos for training. Default off.",
    "training_frames.every": "Seconds of video between kept frames. Default 4.0.",
    "training_frames.max_mb": "Stop keeping frames once they take more than this many MB. Default 3000.",
    "training_frames.jpeg_quality": "JPEG quality of the kept frames, 1 to 100. Default 95.",
    "overlay.enabled": "Show the recording icon over the game. Default on.",
    "overlay.corner": "The corner of the game's screen the recording icon is in. Default top_left.",
}
BUTTON_HELP = {
    "record": "Starts filming the zone you are in, like the record hotkey. Pressing it again ends the recording and "
              "hands the video to the analysis. Greyed out when recorder.manual is off: then every zone is filmed.",
    "pause": "Pauses filming; press it again to go on with the same video. Like the pause hotkey.",
    "quit": "Stops the capture, like the quit hotkey. The videos still waiting are analyzed first.",
}
FOLDERS = ("data_dir", "runs_dir", "recorder.video_dir")
PATHS = (*FOLDERS, "client_log")
TOS_WARNING = ("Filming every zone without a key press might be against the Path of Exile 2 Terms of Service.\n"
               "Keep 'recorder.manual' on to film only after pressing the record hotkey.")
SCREEN_SHARE = 0.88    # the window gets at most this much of the screen's height; the rest is title bar and taskbar
STEP_MS = 200          # how often the capture loop goes round while the folder picker holds it up


def plain_settings(obj, prefix: str = "") -> list[tuple[str, type, object]]:
    """(dotted key, type, value) of every bool/int/float/str setting of a Config, in the order they are defined."""
    hints = typing.get_type_hints(type(obj))
    out = []
    for f in fields(obj):
        hint, value = hints[f.name], getattr(obj, f.name)
        if is_dataclass(hint):
            out += plain_settings(value, prefix + f.name + ".")
        elif hint in (bool, int, float, str):
            out.append((prefix + f.name, hint, value))
    return out


def with_values(raw: dict, values: dict[str, object]) -> dict:
    """A copy of config.json's contents with the dotted keys set (the other keys stay as they are)."""
    out = copy.deepcopy(raw)
    for key, value in values.items():
        *parents, name = key.split(".")
        node = out
        for p in parents:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ConfigError(f"{p}: expected an object")
        node[name] = value
    return out


def read_raw(path: Path) -> dict:
    data = read_config_file(path) if path.exists() else {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: expected an object")
    return data


def save_config(path: Path, values: dict[str, object]) -> None:
    """Checks the values like a start would (raises ConfigError), then writes config.json."""
    data = with_values(read_raw(path), values)
    config_from_dict(data)
    write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _parse(text: str, hint: type, key: str):
    if key in PATHS:                       # Explorer's "Copy as path" puts quotes around the path
        return text.strip().strip('"').strip()
    try:
        return hint(text.strip()) if hint in (int, float) else text
    except ValueError:
        raise ConfigError(f"{key}: expected {hint.__name__}, got {text!r}") from None


class Window:
    """The widgets are kept as attributes so the tests can use them."""

    def __init__(self, root: tk.Misc, cfg: Config, path: Path):
        self.root, self.path = root, path
        self.runs_dir = cfg.runs_root
        self.trash_dir = cfg.data_root / TRASH
        self.runs_process: subprocess.Popen | None = None
        self.leave_videos = False          # the window was closed after Quit: the videos still waiting are left
        self._step = None                  # one round of the capture loop (see connect)
        self._step_timer = None
        self._callback_error: BaseException | None = None   # raised in a window callback, for wait() to raise
        tk_root = root.nametowidget(".")
        report = tk_root.report_callback_exception

        def callback_failed(kind, error, tb):
            if issubclass(kind, KeyboardInterrupt):     # Ctrl+C: Tk would only print it
                self._callback_error = error
            else:
                report(kind, error, tb)

        tk_root.report_callback_exception = callback_failed
        frame = ttk.Frame(root, padding=10)
        frame.grid(sticky="nsew")
        frame.columnconfigure(1, weight=1)
        root.columnconfigure(0, weight=1)

        # the controls: disabled until connect() gives them the hotkeys they press
        # width=1: the settings below set the window's width, and a long status line wraps instead of widening it
        self.status = ttk.Label(frame, text="starting", width=1)
        self.status.grid(row=0, column=0, columnspan=3, sticky="ew")
        self.status.bind("<Configure>", lambda e: self.status.configure(wraplength=e.width))
        controls = ttk.Frame(frame)
        controls.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.buttons = {}
        for name in ("record", "pause", "quit"):
            self.buttons[name] = ttk.Button(controls, text=name.capitalize(), state="disabled")
            self.buttons[name].pack(side="left", padx=(0, 4))
            Tooltip(self.buttons[name], BUTTON_HELP[name])
        self.coverage_button = ttk.Button(controls, text="Coverage", command=self.show_coverage)
        self.coverage_button.pack(side="left", padx=(12, 0))
        Tooltip(self.coverage_button, "Shows per act how many runs and layouts each zone has, and the chance "
                                      "that the next run of a zone is a new layout.")
        self.runs_button = ttk.Button(controls, text="Runs", command=self.show_runs)
        self.runs_button.pack(side="left", padx=(4, 0))
        Tooltip(self.runs_button, "Opens the run browser, a program of its own: look at the saved runs and fix "
                                  "their grouping into layouts. The capture goes on meanwhile.")
        ttk.Separator(frame).grid(row=2, column=0, columnspan=3, sticky="ew", pady=10)

        # the settings scroll when they are higher than the screen has room for (e.g. 1080p at 150% scaling)
        self.settings_view = tk.Canvas(frame, highlightthickness=0)
        self.settings_view.grid(row=3, column=0, columnspan=3, sticky="nsew")
        frame.rowconfigure(3, weight=1)
        root.rowconfigure(0, weight=1)
        self.settings_scroll = ttk.Scrollbar(frame, command=self.settings_view.yview)
        self.settings_view.configure(yscrollcommand=self.settings_scroll.set)
        self.settings = ttk.Frame(self.settings_view)
        self.settings.columnconfigure(1, weight=1)
        inner = self.settings_view.create_window(0, 0, window=self.settings, anchor="nw")
        self.settings_view.bind("<Configure>", lambda e: self.settings_view.itemconfigure(inner, width=e.width))
        root.bind("<MouseWheel>", self._scroll_settings)

        self.rows: dict[str, tuple[type, tk.Variable]] = {}
        self.shown: dict[str, object] = {}     # the values as config.json has them: Save writes only the others
        self.widgets: dict[str, ttk.Widget] = {}
        self.browse_buttons: dict[str, ttk.Button] = {}
        self.warning = ttk.Label(self.settings, text=TOS_WARNING, foreground="red")
        r = 0
        for key, hint, value in plain_settings(cfg):
            label = ttk.Label(self.settings, text=key)
            label.grid(row=r, column=0, sticky="w", padx=(0, 10), pady=2)
            if hint is bool:
                var = tk.BooleanVar(value=value)
                widget = ttk.Checkbutton(self.settings, variable=var)
                widget.grid(row=r, column=1, sticky="w")
            else:
                var = tk.StringVar(value=str(value))
                if key in CHOICES:
                    widget = ttk.Combobox(self.settings, textvariable=var, values=CHOICES[key], state="readonly")
                    widget.grid(row=r, column=1, sticky="w")
                else:
                    widget = ttk.Entry(self.settings, textvariable=var, width=50)
                    widget.grid(row=r, column=1, sticky="ew")
                if key in FOLDERS:
                    button = ttk.Button(self.settings, text="...", width=3, command=lambda var=var: self._browse(var))
                    button.grid(row=r, column=2, padx=(4, 0))
                    Tooltip(button, "Pick the folder. The capture goes on meanwhile, but Quit waits until you "
                                    "close the picker.")
                    self.browse_buttons[key] = button
            Tooltip(label, HELP[key])
            Tooltip(widget, HELP[key])
            self.rows[key], self.widgets[key], self.shown[key] = (hint, var), widget, value
            r += 1
            if key == "recorder.manual":
                self.warning.grid(row=r, column=0, columnspan=3, sticky="w", pady=(0, 6))
                var.trace_add("write", self._show_warning)
                self._show_warning()
                r += 1

        # the result of Save is shown here, not in a dialog: a dialog would hold up the capture until it's closed
        self.result = ttk.Label(frame)
        self.result.grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.save_button = ttk.Button(frame, text="Save", command=self.save)
        self.save_button.grid(row=4, column=2, sticky="e", pady=(10, 0))
        Tooltip(self.save_button, "Checks the settings and writes the ones you changed to config.json. "
                                  "They are used from the next start on.")
        self.settings.bind("<Configure>", lambda e: self._fit_settings())   # the warning comes and goes
        self._fit_settings()

    def _fit_settings(self) -> None:
        """Show all settings when the screen is high enough, otherwise as many as fit, with a scrollbar."""
        self.root.update_idletasks()
        width, height = self.settings.winfo_reqwidth(), self.settings.winfo_reqheight()
        others = self.root.winfo_reqheight() - self.settings_view.winfo_reqheight()
        room = max(100, int(self.root.winfo_screenheight() * SCREEN_SHARE) - others)
        self.settings_view.configure(width=width, height=min(height, room), scrollregion=(0, 0, width, height))
        if height > room:
            self.settings_scroll.grid(row=3, column=3, sticky="ns")
        else:
            self.settings_scroll.grid_remove()

    def _scroll_settings(self, event) -> None:
        if self.settings_scroll.winfo_manager():       # only when the scrollbar is shown
            self.settings_view.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def connect(self, quit_key, record_key, pause_key, step) -> None:
        """Let the buttons press the hotkeys (Hotkey objects: their `pressed` gets set, like a key press does).
        record_key is None when filming is automatic. Closing the window is Quit.
        step is one round of the capture loop: the folder picker holds up wait() until it's closed, so meanwhile
        the window runs it from a timer."""
        self._step = step
        for name, key in (("record", record_key), ("pause", pause_key), ("quit", quit_key)):
            if key:
                self.buttons[name].configure(text=f"{name.capitalize()} ({key.spec})", state="normal",
                                             command=key.pressed.set)
        if not record_key:
            self.buttons["record"].configure(text="Record (films every zone)")
        self.root.protocol("WM_DELETE_WINDOW", quit_key.pressed.set)

    def finishing(self) -> None:
        """After Quit the buttons have nothing left to press, and closing the window leaves the videos still waiting
        for the next start (like a second Ctrl+C)."""
        self._step = None
        for button in self.buttons.values():
            button.configure(state="disabled")
        self.root.protocol("WM_DELETE_WINDOW", self._leave_videos)

    def _leave_videos(self):
        self.leave_videos = True

    def show_status(self, text: str) -> None:
        self.status.configure(text=text)

    def _show_warning(self, *_):
        if self.rows["recorder.manual"][1].get():
            self.warning.grid_remove()
        else:
            self.warning.grid()

    def _browse(self, var: tk.Variable):
        # the picker holds up wait() until it's closed, but the window's timers go on meanwhile
        self._step_timer = self.root.after(STEP_MS, self._step_meanwhile)
        try:
            folder = filedialog.askdirectory(parent=self.root)
        finally:
            self.root.after_cancel(self._step_timer)
        if folder:
            var.set(folder)

    def _step_meanwhile(self):
        if not self._step:
            return
        try:
            self._step()
        except BaseException as e:         # Tk would only print it, wait() raises it in the capture loop
            self._callback_error = e
            return
        self._step_timer = self.root.after(STEP_MS, self._step_meanwhile)

    def show_coverage(self) -> CoverageView:
        top = tk.Toplevel(self.root)
        top.title("poe2layout - coverage")
        view = CoverageView(top, self.runs_dir)
        view.pack(fill="both", expand=True)
        return view

    def show_runs(self) -> None:
        """Start the run browser (python -m poe2layout browse) as a program of its own: a merge compares maps for
        seconds and asks questions, and the capture loop, which this window runs, must go on meanwhile (or a new zone
        would be filmed into the last one's video). It gets the capture's folders, and a console of its own, so Ctrl+C
        in the capture's console doesn't close it. While it's open, Runs only says so."""
        if self.runs_process is not None and self.runs_process.poll() is None:
            self.result.configure(text="The run browser is already open.", foreground="")
            return
        args = [sys.executable, "-m", "poe2layout", "browse",
                "--runs-dir", str(self.runs_dir), "--trash-dir", str(self.trash_dir)]
        # CREATE_NO_WINDOW only exists on Windows; elsewhere Popen takes no creationflags
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.runs_process = subprocess.Popen(args, cwd=PROJECT_ROOT, creationflags=flags)
        except OSError as e:
            self.result.configure(text=f"Could not start the run browser: {e}", foreground="red")

    def save(self):
        """Writes only the settings changed here, so the others keep following the defaults (and changes made to
        config.json meanwhile are kept)."""
        try:
            values = {key: var.get() if hint is bool else _parse(var.get(), hint, key)
                      for key, (hint, var) in self.rows.items()}
            changed = {key: value for key, value in values.items() if value != self.shown[key]}
            save_config(self.path, changed)
        except (ConfigError, OSError, ValueError) as e:
            self.result.configure(text=f"Not saved: {e}", foreground="red")
            return
        self.shown.update(changed)
        self.result.configure(text=f"Saved to {self.path.name}, used from the next start on.", foreground="")

    def wait(self, seconds: float) -> None:
        """time.sleep(seconds) that keeps the window answering clicks meanwhile (and just sleeps once it's gone)."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            try:
                self.root.update()
            except tk.TclError:                    # the window is gone
                time.sleep(left)
                return
            if self._callback_error:
                error, self._callback_error = self._callback_error, None
                raise error
            time.sleep(min(left, 0.02))

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass


class CoverageView(ttk.Frame):
    """Per act, each zone's runs, layouts and the chance that its next run is a new layout."""

    def __init__(self, master: tk.Misc, runs_dir: Path):
        super().__init__(master, padding=10)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(self, columns=("runs", "layouts", "new"), height=25)
        for column, text, width in (("#0", "Zone", 220), ("runs", "Runs", 60), ("layouts", "Layouts", 60),
                                    ("new", "Next run new layout", 150)):
            self.tree.heading(column, text=text, anchor="w")
            self.tree.column(column, width=width, stretch=column == "#0")
        for act, zones in coverage(runs_dir).items():
            item = self.tree.insert("", "end", text=act, open=True)
            for z in zones:
                self.tree.insert(item, "end", text=z.zone, values=(z.runs, z.layouts, z.describe()))
        scroll = ttk.Scrollbar(self, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.note = ttk.Label(self, text=f"{NOTE}\nRuns in {runs_dir}", wraplength=480)
        self.note.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))


def open_coverage(runs_dir: Path) -> None:
    """The coverage in a window of its own, until it's closed."""
    root = tk.Tk()
    root.title("poe2layout - coverage")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    CoverageView(root, runs_dir).grid(sticky="nsew")
    root.mainloop()


def open_window(cfg: Config, path: Path = CONFIG_PATH) -> Window:
    root = tk.Tk()
    root.title("poe2layout")
    return Window(root, cfg, path)
