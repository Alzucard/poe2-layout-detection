"""Screen capture of one monitor."""
from __future__ import annotations

import mss
import numpy as np

from .logs import get_logger

log = get_logger("capture")


class Grabber:
    """Create it in the thread that uses it (mss handles are per thread)."""

    def __init__(self, monitor: int = 1):
        """monitor 0 starts on the main one, for aim() to point at the game's monitor."""
        self._sct = mss.MSS()
        monitors = self._sct.monitors                 # [0] is all monitors together, [1] is the main one, ...
        if monitor == 0:
            monitor = 1
        elif not 1 <= monitor < len(monitors):
            log.warning("monitor %d does not exist (%d found) - using the main monitor", monitor, len(monitors) - 1)
            monitor = 1
        self.monitor = monitors[monitor]

    def aim(self, rect: tuple[int, int, int, int]) -> None:
        """Film this screen rectangle (left, top, right, bottom, in physical pixels) from now on."""
        left, top, right, bottom = rect
        self.monitor = {"left": left, "top": top, "width": right - left, "height": bottom - top}

    def grab(self) -> np.ndarray:
        """The whole monitor as a BGR image."""
        shot = self._sct.grab(self.monitor)
        return np.ascontiguousarray(np.asarray(shot)[:, :, :3])

    def close(self) -> None:
        self._sct.close()
