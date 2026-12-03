"""The window shown during the capture when `gui` is on: Record, Pause and Quit buttons that do the same as the
hotkeys, the status line, and the settings (one row each; Save checks the values and writes the changed ones to
config.json, which is used from the next start on).

Settings that aren't a plain value (analysis.map_area) aren't shown, and are kept as they are in config.json.
"""
from __future__ import annotations

import copy
import json
import time
import tkinter as tk
import typing
from dataclasses import fields, is_dataclass
from pathlib import Path
from tkinter import filedialog, ttk

from .config import CONFIG_PATH, LOG_LEVELS, VIDEO_CODECS, Config, ConfigError, config_from_dict, read_config_file
from .files import write_text_atomic

CHOICES = {"log_level": LOG_LEVELS, "recorder.video_codec": tuple(VIDEO_CODECS)}
FOLDERS = ("data_dir", "runs_dir", "recorder.video_dir")
PATHS = (*FOLDERS, "client_log")
TOS_WARNING = ("Filming every zone without a key press might be against the Path of Exile 2 Terms of Service.\n"
               "Keep 'recorder.manual' on to film only after pressing the record hotkey.")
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
        ttk.Separator(frame).grid(row=2, column=0, columnspan=3, sticky="ew", pady=10)

        self.rows: dict[str, tuple[type, tk.Variable]] = {}
        self.shown: dict[str, object] = {}     # the values as config.json has them: Save writes only the others
        self.widgets: dict[str, ttk.Widget] = {}
        self.browse_buttons: dict[str, ttk.Button] = {}
        self.warning = ttk.Label(frame, text=TOS_WARNING, foreground="red")
        r = 3
        for key, hint, value in plain_settings(cfg):
            ttk.Label(frame, text=key).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=2)
            if hint is bool:
                var = tk.BooleanVar(value=value)
                widget = ttk.Checkbutton(frame, variable=var)
                widget.grid(row=r, column=1, sticky="w")
            else:
                var = tk.StringVar(value=str(value))
                if key in CHOICES:
                    widget = ttk.Combobox(frame, textvariable=var, values=CHOICES[key], state="readonly")
                    widget.grid(row=r, column=1, sticky="w")
                else:
                    widget = ttk.Entry(frame, textvariable=var, width=50)
                    widget.grid(row=r, column=1, sticky="ew")
                if key in FOLDERS:
                    button = ttk.Button(frame, text="...", width=3, command=lambda var=var: self._browse(var))
                    button.grid(row=r, column=2, padx=(4, 0))
                    self.browse_buttons[key] = button
            self.rows[key], self.widgets[key], self.shown[key] = (hint, var), widget, value
            r += 1
            if key == "recorder.manual":
                self.warning.grid(row=r, column=0, columnspan=3, sticky="w", pady=(0, 6))
                var.trace_add("write", self._show_warning)
                self._show_warning()
                r += 1

        # the result of Save is shown here, not in a dialog: a dialog would hold up the capture until it's closed
        self.result = ttk.Label(frame)
        self.result.grid(row=r, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.save_button = ttk.Button(frame, text="Save", command=self.save)
        self.save_button.grid(row=r, column=2, sticky="e", pady=(10, 0))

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


def open_window(cfg: Config, path: Path = CONFIG_PATH) -> Window:
    root = tk.Tk()
    root.title("poe2layout")
    return Window(root, cfg, path)
