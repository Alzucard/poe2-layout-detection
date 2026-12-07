"""The tooltip shown when the mouse rests on a widget."""
import tkinter as tk
from tkinter import ttk

import pytest

from poe2layout.tooltip import Tooltip


@pytest.fixture
def button(tk_root):
    top = tk.Toplevel(tk_root)
    top.withdraw()
    yield ttk.Button(top, text="Save")
    top.destroy()


def test_tooltip_shows_after_the_mouse_rests_and_hides_when_it_leaves(button):
    tip = Tooltip(button, "Writes config.json.")
    button.event_generate("<Enter>")
    assert tip.window is None                 # not at once: only after DELAY_MS
    tip.show()
    assert tip.window.winfo_children()[0].cget("text") == "Writes config.json."
    button.event_generate("<Leave>")
    assert tip.window is None


def test_tooltip_hides_on_a_click(button):
    tip = Tooltip(button, "text")
    tip.show()
    button.event_generate("<ButtonPress-1>")
    assert tip.window is None


def test_tooltip_of_a_destroyed_widget_does_nothing(button):
    tip = Tooltip(button, "text")
    button.event_generate("<Enter>")
    button.destroy()
    tip.show()                                # the timer still fires
    assert tip.window is None
    tip.hide()
