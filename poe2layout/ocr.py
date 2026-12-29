"""Text recognition of the Tab map labels. On Windows Windows.Media.Ocr (built into Windows 10/11), on macOS the Vision
framework (VNRecognizeTextRequest). We only use it on recorded videos, never on the live game."""
from __future__ import annotations

import sys
from typing import NamedTuple

import cv2
import numpy as np


class TextBox(NamedTuple):
    text: str
    x: float
    y: float
    w: float
    h: float


class WinOcr:
    """Create it in the thread that uses it, since on Windows it owns an asyncio loop. The name stays WinOcr for the
    callers; on macOS it runs Vision behind the same read_boxes() interface."""

    def __init__(self, language: str = "en-US"):
        self._language = language
        self._max_side = 10000
        self._loop = None
        if sys.platform == "win32":
            self._init_windows(language)
        elif sys.platform == "darwin":
            self._init_macos(language)
        else:
            raise RuntimeError("OCR is not available on this system (only Windows and macOS)")

    def _init_windows(self, language: str) -> None:
        import asyncio

        # winrt is imported here so everything else works (and can be tested) without OCR installed
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine

        engine = None
        try:
            lang = Language(language)
            if OcrEngine.is_language_supported(lang):
                engine = OcrEngine.try_create_from_language(lang)
        except OSError:
            engine = None
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise RuntimeError("Windows OCR is not available. Add English in Settings > Time & language > Language")
        self._engine = engine
        self._max_side = int(OcrEngine.max_image_dimension)
        self._loop = asyncio.new_event_loop()

    def _init_macos(self, language: str) -> None:
        from Vision import VNRecognizeTextRequest

        self._request = VNRecognizeTextRequest        # checked now, so a missing Vision fails at creation
        self._max_side = 10000

    def close(self) -> None:
        if self._loop is not None:
            self._loop.close()

    def read_boxes(self, img: np.ndarray, upscale: float = 2.0) -> list[TextBox]:
        """Lines of text with their boxes, in the coordinates of `img`. Small map labels need upscaling."""
        if img.size == 0:
            return []
        if sys.platform == "darwin":
            return self._read_boxes_macos(img, upscale)
        return self._read_boxes_windows(img, upscale)

    def _read_boxes_windows(self, img: np.ndarray, upscale: float) -> list[TextBox]:
        from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.storage.streams import DataWriter

        # the engine refuses images bigger than max_image_dimension (10000 px), and a 5120 px wide screen at 2x would be
        # 10240
        upscale = min(upscale, self._max_side / max(img.shape[:2]))
        big = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1 else img
        bgra = cv2.cvtColor(big, cv2.COLOR_BGR2BGRA)
        writer = DataWriter()
        writer.write_bytes(bgra.tobytes())
        bmp = SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), BitmapPixelFormat.BGRA8, bgra.shape[1], bgra.shape[0],
            BitmapAlphaMode.PREMULTIPLIED)
        result = self._loop.run_until_complete(self._engine.recognize_async(bmp))
        out = []
        for line in result.lines:
            rects = [w.bounding_rect for w in line.words]
            if not rects or not line.text.strip():
                continue
            x0, y0 = min(r.x for r in rects), min(r.y for r in rects)
            x1, y1 = max(r.x + r.width for r in rects), max(r.y + r.height for r in rects)
            out.append(TextBox(line.text.strip(), x0 / upscale, y0 / upscale,
                               (x1 - x0) / upscale, (y1 - y0) / upscale))
        return out

    def _read_boxes_macos(self, img: np.ndarray, upscale: float) -> list[TextBox]:
        import Quartz
        from Vision import VNImageRequestHandler, VNRequestTextRecognitionLevelAccurate

        upscale = min(upscale, self._max_side / max(img.shape[:2]))
        big = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1 else img
        h, w = big.shape[:2]
        rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
        data = rgb.tobytes()                           # kept alive until the request has run
        provider = Quartz.CGDataProviderCreateWithCFData(Quartz.CFDataCreate(None, data, len(data)))
        cg = Quartz.CGImageCreate(w, h, 8, 24, w * 3, Quartz.CGColorSpaceCreateDeviceRGB(),
                                  Quartz.kCGBitmapByteOrderDefault | Quartz.kCGImageAlphaNone,
                                  provider, None, False, Quartz.kCGRenderingIntentDefault)
        request = self._request.alloc().init()
        request.setRecognitionLevel_(VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)      # map labels are names; don't "correct" them into other words
        try:
            request.setRecognitionLanguages_([self._language])
        except Exception:                              # unknown language: Vision's default ones
            pass
        handler = VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
        ok, err = handler.performRequests_error_([request], None)
        if not ok:
            raise OSError(f"macOS OCR failed: {err}")
        out = []
        for line in request.results() or []:
            candidates = line.topCandidates_(1)
            text = candidates[0].string().strip() if candidates else ""
            if not text:
                continue
            b = line.boundingBox()                     # normalized, origin bottom-left
            x0, y0 = b.origin.x * w, (1.0 - b.origin.y - b.size.height) * h
            out.append(TextBox(text, x0 / upscale, y0 / upscale,
                               b.size.width * w / upscale, b.size.height * h / upscale))
        return out
