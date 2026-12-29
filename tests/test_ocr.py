"""The OCR backends: Windows.Media.Ocr on Windows, the Vision framework on macOS."""
import asyncio
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

WIN = pytest.mark.skipif(sys.platform != "win32", reason="Windows OCR (winrt)")
MAC = pytest.mark.skipif(sys.platform != "darwin", reason="macOS Vision OCR")


class RecordingEngine:
    """Stands in for OcrEngine and remembers the size of the image it was given."""

    def __init__(self):
        self.sizes = []

    def recognize_async(self, bmp):
        self.sizes.append((bmp.pixel_width, bmp.pixel_height))

        async def result():
            return SimpleNamespace(lines=[])
        return result()


@WIN
def test_upscale_stays_within_the_engine_limit():
    pytest.importorskip("winrt.windows.graphics.imaging")
    from poe2layout.ocr import WinOcr
    # a wide screen: upscaling 2x would go past the engine's max_image_dimension, which it refuses
    ocr = WinOcr.__new__(WinOcr)
    ocr._engine, ocr._max_side, ocr._loop = RecordingEngine(), 100, asyncio.new_event_loop()
    try:
        assert ocr.read_boxes(np.zeros((30, 80, 3), np.uint8), upscale=2.0) == []
        assert ocr.read_boxes(np.zeros((30, 40, 3), np.uint8), upscale=2.0) == []
    finally:
        ocr.close()
    assert ocr._engine.sizes == [(100, 38), (80, 60)]       # capped at 100 px; a small image still gets 2x


def screen_with_text() -> np.ndarray:
    img = np.full((120, 600, 3), 20, np.uint8)
    cv2.putText(img, "Checkpoint Waypoint", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (230, 230, 230), 4, cv2.LINE_AA)
    return img


@MAC
def test_mac_ocr_reads_text_with_boxes_in_the_image_coordinates():
    from poe2layout.ocr import WinOcr
    ocr = WinOcr("en-US")
    img = screen_with_text()
    try:
        boxes = ocr.read_boxes(img, upscale=2.0)
        assert ocr.read_boxes(np.zeros((0, 0, 3), np.uint8)) == []
    finally:
        ocr.close()
    (box,) = [b for b in boxes if "Checkpoint" in b.text and "Waypoint" in b.text]
    assert box.x >= -1 and box.x + box.w <= img.shape[1] + 1
    assert box.y >= -1 and box.y + box.h <= img.shape[0] + 1
    assert box.w > 100 and box.h > 15
