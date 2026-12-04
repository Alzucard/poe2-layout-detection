r"""Outline detection on real game frames (tests/frames: training frames with the chat area blacked out).

Each <name>.jpg has a <name>_outline.png with the outline we found when the test was written, so any change to
outline.py that alters the result shows up here. If the change is intended, save the new masks (and have a look at
them) by running this file with the environment variable UPDATE_OUTLINE_FRAMES=1. In cmd:
    set UPDATE_OUTLINE_FRAMES=1
    .venv\Scripts\python -m pytest tests/test_outline_frames.py
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from poe2layout.files import imread, imwrite
from poe2layout.outline import (
    DEFAULT_MAP_AREA,
    HUD_REFERENCE_RATIOS,
    VideoColorCast,
    color_gains,
    gains_for,
    hud_ratios,
    is_black,
    map_area_mask,
    neutralize_color_cast,
    outline_mask,
)

FRAMES = Path(__file__).parent / "frames"
NAMES = ["clearfell", "deshar_sand", "jungle_ruins", "excavation"]
UPDATE = os.environ.get("UPDATE_OUTLINE_FRAMES") == "1"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float((a & b).sum() / max(1, (a | b).sum()))


def tinted(img: np.ndarray, kb: float, kg: float) -> np.ndarray:
    """A warm colour cast like a blue-light filter makes: blue and green turned down."""
    return (img.astype(np.float32) * np.array([kb, kg, 1.0], np.float32)).astype(np.uint8)


@pytest.fixture(scope="module", params=NAMES)
def frame(request):
    return request.param, imread(FRAMES / f"{request.param}.jpg")


def test_outline_matches_saved(frame):
    name, img = frame
    expected_path = FRAMES / f"{name}_outline.png"
    m = outline_mask(img)
    if UPDATE:
        imwrite(expected_path, m)
    expected = imread(expected_path)[:, :, 0]
    # a little slack, because JPEG decoding can differ by a few levels between OpenCV builds
    assert iou(m, expected) >= 0.97
    assert (m > 0).sum() > 20000                     # every frame shows plenty of map


def test_nothing_outside_the_map_area(frame):
    _, img = frame
    m = outline_mask(img)
    assert not m[~map_area_mask(*m.shape, DEFAULT_MAP_AREA)].any()


def test_untinted_frames_are_not_corrected(frame):
    _, img = frame
    assert color_gains(img) == (1.0, 1.0)


def test_strong_cast_is_corrected(frame):
    _, img = frame
    gb, gg = color_gains(tinted(img, 0.55, 0.75))
    assert abs(gb - 1 / 0.55) / (1 / 0.55) < 0.1 and abs(gg - 1 / 0.75) / (1 / 0.75) < 0.1


def test_cast_correction_brings_the_colours_back(frame):
    _, img = frame
    assert neutralize_color_cast(img) is img                  # nothing to correct
    fixed = neutralize_color_cast(tinted(img, 0.55, 0.75)).reshape(-1, 3).mean(0)
    want = img.reshape(-1, 3).mean(0)
    assert np.allclose(fixed[:2], want[:2], rtol=0.15) and fixed[2] == want[2]     # blue and green back, red kept


def found_within(a: np.ndarray, b: np.ndarray, px: int = 1) -> float:
    """The share of b's outline pixels that a has within px pixels."""
    near = cv2.dilate((a > 0).astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0
    return float((near & (b > 0)).sum() / max(1, (b > 0).sum()))


@pytest.mark.parametrize("kb, kg", [(0.55, 0.75), (0.7, 0.85), (0.8, 0.9), (0.9, 0.95)])
def test_outline_survives_a_warm_cast(frame, kb, kg):
    # Blue-light filters at several strengths. Before Dec 2026 a mild cast (blue x0.8) kept about 3% of the outline.
    # Now it's 68-79% on clearfell and jungle_ruins (their HUD is 4% bluer than usual) and 96-100% on the others.
    _, img = frame
    m, want = outline_mask(tinted(img, kb, kg)), outline_mask(img)
    assert found_within(m, want) >= 0.65 and found_within(want, m) >= 0.85


@pytest.mark.xfail(strict=True, reason="known weakness: the outline needs the cast estimate within about 2% (4% short "
                   "drops the IoU to 0.3-0.6), but clearfell's whole video has a HUD 3.8% bluer than usual (all 14 of "
                   "its training frames), so neither one frame (IoU 0.62-0.69) nor the video (0.65-0.73) gets there")
@pytest.mark.parametrize("kb, kg", [(0.55, 0.75), (0.8, 0.9)])
def test_outline_survives_a_warm_cast_exactly(kb, kg):
    img = imread(FRAMES / "clearfell.jpg")
    assert iou(outline_mask(tinted(img, kb, kg)), outline_mask(img)) >= 0.8


@pytest.mark.parametrize("kb, kg", [(0.55, 0.75), (0.8, 0.9)])
def test_outline_survives_a_warm_cast_with_the_video_estimate(kb, kg):
    # jungle_ruins on its own is 4% off (IoU 0.54-0.64). Its video's first five training frames have HUD ratios
    # 1.2% and 1.9% above the reference, and with that estimate the outline survives.
    img = imread(FRAMES / "jungle_ruins.jpg")
    ti = tinted(img, kb, kg)
    # this frame's HUD ratios (with the tint, rounding included), moved to where the video's median is
    video = [r * ref * v / r0 for r, r0, ref, v in zip(hud_ratios(ti), hud_ratios(img), HUD_REFERENCE_RATIOS,
                                                         (1.012, 1.019), strict=True)]
    assert iou(outline_mask(ti, gains=gains_for(video)), outline_mask(img)) >= 0.8


def test_one_odd_frame_does_not_move_the_video_estimate():
    # the median over the video: one frame with an unusual HUD (here a mana orb painted brighter blue) changes nothing
    img = tinted(imread(FRAMES / "deshar_sand.jpg"), 0.7, 0.85)
    odd = img.copy()
    h, w = odd.shape[:2]
    odd[int(0.86 * h):, int(0.85 * w):] = (220, 90, 40)
    assert color_gains(odd) != color_gains(img)
    cast = VideoColorCast()
    for _ in range(4):
        cast.gains(img)
    assert cast.gains(odd) == color_gains(img)
    assert VideoColorCast().gains(np.zeros_like(img)) == (1.0, 1.0)        # a black frame: nothing to judge


def test_the_video_estimate_only_keeps_the_latest_frames():
    # a long video doesn't get slower per frame: frames older than CAST_FRAMES drop out of the median
    from poe2layout.outline import CAST_FRAMES
    img = tinted(imread(FRAMES / "deshar_sand.jpg"), 0.7, 0.85)
    odd = img.copy()
    h, w = odd.shape[:2]
    odd[int(0.86 * h):, int(0.85 * w):] = (220, 90, 40)
    cast = VideoColorCast()
    for _ in range(CAST_FRAMES):
        cast.gains(odd)
    for _ in range(CAST_FRAMES - 1):
        cast.gains(img)
    assert cast.gains(img) == color_gains(img)


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
def test_black_screen_and_cast_at_other_screen_sizes(frame, size):
    # black-screen detection and the cast estimate use screen fractions, so they work at any 16:9 size
    _, img = frame
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if size[1] < 1440 else cv2.INTER_CUBIC)
    assert not is_black(img) and is_black(np.zeros_like(img))
    assert color_gains(img) == (1.0, 1.0)
    gb, gg = color_gains(tinted(img, 0.55, 0.75))
    assert abs(gb * 0.55 - 1) < 0.1 and abs(gg * 0.75 - 1) < 0.1


@pytest.mark.parametrize("name, sides", [("panel_left", (True, False)), ("panels_both", (True, True)),
                                         *((n, (False, False)) for n in NAMES)])
def test_side_panels_on_real_frames(name, sides):
    # panel_left shows the market's filters (contents blacked out). panels_both is skills + inventory, with a tooltip
    # hiding part of the inventory's border
    from poe2layout.outline import panel_sides, view_shift
    img = imread(FRAMES / f"{name}.jpg")
    assert panel_sides(img) == sides
    assert view_shift(img) == (442 if sides == (True, False) else 0)


def test_no_outline_read_from_an_open_panel():
    from poe2layout.outline import PANEL_EDGE
    img = imread(FRAMES / "panel_left.jpg")
    img[300:1100, 200:700] = (0, 0, 0)
    for x in range(220, 680, 40):                       # blue lines on the panel (gem sockets, mod text)
        img[300:1100, x:x + 3] = (230, 140, 60)
    edge = round(PANEL_EDGE * img.shape[0])
    assert not outline_mask(img)[:, :edge].any()


def test_no_outline_read_from_an_open_right_panel():
    from poe2layout.outline import PANEL_EDGE
    img = imread(FRAMES / "panels_both.jpg")
    w = img.shape[1]
    img[300:1100, w - 700:w - 200] = (0, 0, 0)
    for x in range(w - 680, w - 220, 40):                   # blue lines on the inventory
        img[300:1100, x:x + 3] = (230, 140, 60)
    edge = round(PANEL_EDGE * img.shape[0])
    assert not outline_mask(img)[:, w - edge:].any()
