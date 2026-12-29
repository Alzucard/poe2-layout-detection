"""The recording icon: which icon each recorder state gets, what gets drawn, and that screen captures leave it out."""
import ctypes
import sys
import time
from ctypes import wintypes

import pytest

from poe2layout.capture import Grabber
from poe2layout.config import Config, OverlayConfig
from poe2layout.overlay import FLASH, Overlay, icon
from poe2layout.winapi import (
    GA_ROOT,
    GWL_EXSTYLE,
    WDA_EXCLUDEFROMCAPTURE,
    WS_EX_LAYERED,
    WS_EX_TRANSPARENT,
    _declare,
    mss_rect,
    user32,
)

if sys.platform == "win32":
    _declare(user32.GetWindowDisplayAffinity, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
RED = [0x10, 0x10, 0xe0]                                             # the red dot (BGR)
WIN_ONLY = "the recording icon is Windows-only"


@pytest.mark.parametrize("state, expected", [
    ({"filming": True, "paused": False, "result": "filming"}, "filming"),
    ({"filming": False, "paused": True, "result": "press ctrl+alt+p to go on"}, "paused"),
    ({"filming": False, "paused": True, "result": "town"}, "paused"),          # paused in town: still paused
    ({"filming": False, "paused": False, "result": "press ctrl+alt+r to film"}, "off"),
    ({"filming": False, "paused": False, "result": "game not in front"}, "off"),
    ({"status": "idle", "filming": False}, "off"),                             # the recorder's first state
    ({}, "off"),
])
def test_icon_for_the_recorder_state(state, expected):
    assert icon(state) == expected


class GameCheck:
    in_front = True

    def game_in_front(self):
        return self.in_front


@pytest.fixture
def overlay(tk_root):
    if sys.platform != "win32":
        pytest.skip(WIN_ONLY)
    ov = Overlay(Config(), tk_root)
    ov._game = GameCheck()
    ov._game_monitor = lambda: mss_rect(Grabber(1).monitor)          # the game on the main monitor
    yield ov
    ov.close()


def shapes(ov: Overlay) -> list[str]:
    return [ov.canvas.type(item) for item in ov.canvas.find_all()]


def test_each_state_draws_its_icon_and_a_ring_after_a_change(overlay):
    overlay.show({"filming": True})
    assert shapes(overlay) == ["oval", "oval"]                       # the ring and the red dot
    overlay._changed -= FLASH
    overlay.show({"filming": True})
    assert shapes(overlay) == ["oval"]
    assert overlay.canvas.itemcget(overlay.canvas.find_all()[0], "fill") == "#e01010"
    overlay.show({"paused": True})
    assert shapes(overlay) == ["oval", "rectangle", "rectangle"]     # a new ring and the pause bars
    overlay.show({})
    overlay._changed -= FLASH
    overlay.show({})
    assert shapes(overlay) == ["oval"]                               # the grey dot
    assert overlay.canvas.itemcget(overlay.canvas.find_all()[0], "fill") == "#707070"


def test_nothing_is_drawn_while_the_game_is_not_in_front(overlay):
    overlay._game.in_front = False
    overlay.show({"filming": True})
    assert shapes(overlay) == []
    overlay._game.in_front = True
    overlay.show({"filming": True})
    assert "oval" in shapes(overlay)


@pytest.mark.skipif(sys.platform != "win32", reason=WIN_ONLY)
@pytest.mark.parametrize("corner, at_left, at_top", [
    ("top_left", True, True), ("top_right", False, True), ("bottom_left", True, False), ("bottom_right", False, False),
])
def test_corner(tk_root, corner, at_left, at_top):
    ov = Overlay(Config(overlay=OverlayConfig(corner=corner)), tk_root)
    try:
        mon = Grabber(1).monitor
        x, y = ov.root.winfo_rootx() - mon["left"], ov.root.winfo_rooty() - mon["top"]
        assert (x < mon["width"] / 2) == at_left and (y < mon["height"] / 2) == at_top
        # inside the edge band that neither the map area nor the label rows reach
        assert min(y, mon["height"] - y - ov.root.winfo_height()) < 0.05 * mon["height"]
    finally:
        ov.close()


def test_icon_follows_the_game_to_another_monitor(overlay):
    overlay.show({"filming": True})
    main = overlay.monitor
    overlay._game_monitor = lambda: (main[2], 0, main[2] + 2560, 1440)    # a 1440p monitor right of the main one
    overlay.show({"filming": True})
    overlay.root.update()
    margin = round(1440 * 0.01)
    assert (overlay.root.winfo_rootx(), overlay.root.winfo_rooty()) == (main[2] + margin, margin)
    assert overlay.size == 1440 // 54 and overlay.root.winfo_width() == 2 * overlay.size
    assert "oval" in shapes(overlay)                                 # drawn again at the new size
    overlay._game_monitor = lambda: main
    overlay.show({"filming": True})
    overlay.root.update()
    assert overlay.root.winfo_rootx() - main[0] < main[2] - main[0]  # back on the main monitor


def hwnd(ov: Overlay):
    return user32.GetAncestor(ov.root.winfo_id(), GA_ROOT)


def test_window_is_click_through_and_left_out_of_captures(overlay):
    top = hwnd(overlay)
    assert user32.GetWindowLongPtrW(top, GWL_EXSTYLE) & (WS_EX_LAYERED | WS_EX_TRANSPARENT) == \
        WS_EX_LAYERED | WS_EX_TRANSPARENT
    affinity = wintypes.DWORD()
    assert user32.GetWindowDisplayAffinity(top, ctypes.byref(affinity))
    assert affinity.value == WDA_EXCLUDEFROMCAPTURE


def grab_middle(ov: Overlay) -> list[int]:
    """The filmed pixel in the middle of the icon (BGR)."""
    ov.root.update()
    time.sleep(0.3)                                                  # let the screen catch up
    grabber = Grabber(1)
    try:
        frame = grabber.grab()
    finally:
        grabber.close()
    x = ov.root.winfo_rootx() - grabber.monitor["left"] + ov.size
    y = ov.root.winfo_rooty() - grabber.monitor["top"] + ov.size
    return frame[y, x].tolist()


def test_the_grabber_does_not_film_the_icon(overlay):
    overlay.show({"filming": True})
    overlay._changed -= FLASH
    overlay.show({"filming": True})
    user32.SetWindowDisplayAffinity(hwnd(overlay), 0)
    assert grab_middle(overlay) == RED                              # without the exclusion it would be filmed
    user32.SetWindowDisplayAffinity(hwnd(overlay), WDA_EXCLUDEFROMCAPTURE)
    assert grab_middle(overlay) != RED
