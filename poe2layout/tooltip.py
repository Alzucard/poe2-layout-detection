"""A short explanation shown next to a widget while the mouse rests on it."""
from __future__ import annotations

import tkinter as tk

DELAY_MS = 500         # how long the mouse rests on the widget before the tooltip shows
WRAP = 360             # pixels: longer lines wrap


class Tooltip:
    def __init__(self, widget: tk.Misc, text: str):
        self.widget, self.text = widget, text
        self.window: tk.Toplevel | None = None
        self._timer = None
        widget.bind("<Enter>", self._wait, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def _wait(self, _event=None):
        self.hide()
        self._timer = self.widget.after(DELAY_MS, self.show)

    def show(self):
        self._timer = None
        try:
            x = self.widget.winfo_rootx() + 10
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            self.window = tk.Toplevel(self.widget)
        except tk.TclError:                    # the widget is gone
            return
        self.window.wm_overrideredirect(True)  # no title bar, and it doesn't take the focus
        self.window.wm_geometry(f"+{x}+{y}")
        tk.Label(self.window, text=self.text, justify="left", wraplength=WRAP, background="#ffffe0",
                 relief="solid", borderwidth=1, padx=4, pady=2).pack()

    def hide(self, _event=None):
        try:
            if self._timer:
                self.widget.after_cancel(self._timer)
            if self.window:
                self.window.destroy()
        except tk.TclError:                    # the widget is gone, and the tooltip with it
            pass
        self._timer = self.window = None
