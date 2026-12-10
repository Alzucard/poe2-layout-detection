"""Entry points: the capture (films zones while you play and analyzes them in the background), and the standalone
analysis of videos left in the video folder."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from . import __version__
from .analyzer import Analyzer
from .config import ZONES_PATH, Config, ConfigError, MoveError, load_config
from .coverage import as_text, coverage
from .detector import Detector
from .files import write_json_atomic
from .hotkey import Hotkey
from .logs import get_logger, setup_logging, status_logger
from .recorder import ZoneRecorder
from .winapi import AlreadyRunning, SingleInstance, set_dpi_aware
from .zones import ZoneData, suggested_additions

if TYPE_CHECKING:
    from .gui import Window
    from .overlay import Overlay

log = get_logger("app")
STATUS_EVERY = 5.0         # seconds between status lines while only the counters change


def analysis_text(an: dict) -> str:
    waiting = f", {an['queued']} waiting" if an.get("queued") else ""
    failed = f", {an['failed']} failed (see the log)" if an.get("failed") else ""
    if an.get("status") == "analyzing":
        return f"analyzing {an.get('zone')} {an.get('done', 0)}/{an.get('total', 0)} frames{waiting}{failed}"
    return f"analysis idle{waiting}{failed}"


def status_line(detector: dict, recorder: dict, analysis: dict) -> str:
    if detector.get("status") == "error":
        return f"zone detection error: {detector.get('error', '')}"
    if recorder.get("status") == "error" or recorder.get("error"):
        return f"recorder error: {recorder.get('error', '')} | {analysis_text(analysis)}"
    zone = detector.get("zone")
    if not zone:
        return f"waiting for a zone | {analysis_text(analysis)}"
    what = "filming" if recorder.get("filming") else f"paused ({recorder.get('result', 'waiting')})"
    return (f"{zone}: {what} | {recorder.get('frames', 0)} frames, {recorder.get('gb', 0.0):.1f} GB | "
            f"{analysis_text(analysis)}")


def status_events(detector: dict, recorder: dict) -> tuple:
    """The parts of the status line that get printed right away when they change: zone, filming or not (and why), and
    errors. If only the counters change (frames, GB, analysis progress), we print at most every STATUS_EVERY seconds."""
    return (detector.get("status"), detector.get("zone"), detector.get("error"),
            recorder.get("filming"), recorder.get("result"), recorder.get("error"))


def was_pressed(key: Hotkey | None) -> bool:
    """True once for each press of the hotkey."""
    if key is None or not key.pressed.is_set():
        return False
    key.pressed.clear()
    return True


def capture(cfg: Config, window: Window | None = None, overlay: Overlay | None = None) -> None:
    """Film zone visits until Ctrl+C or the quit hotkey. The videos still waiting get analyzed before we exit.
    The window's buttons (when `gui` is on) press the same hotkeys, and the overlay shows the recording icon (it's
    closed when we stop filming). Call set_dpi_aware() first."""
    zones = ZoneData(learned_path=cfg.learned_exits_path)
    detector = Detector(cfg)
    analyzer = Analyzer(cfg, zones)
    recorder = ZoneRecorder(cfg, analyzer.add)
    hotkey = Hotkey(cfg.hotkeys.quit, "quit")
    record = Hotkey(cfg.hotkeys.record, "record") if cfg.recorder.manual else None
    pause = Hotkey(cfg.hotkeys.pause, "pause")
    hotkeys = (hotkey, record, pause)
    for t in (detector, analyzer, recorder, *hotkeys):
        if t:
            t.start()
    log.info("capture running - Ctrl+C or %s stops it (the current zone is analyzed first)", hotkey.spec)
    if record:
        log.info("manual recording: %s starts filming, and pressing it again stops it", record.spec)
    log.info("%s pauses filming, and pressing it again goes on with the same video", pause.spec)
    status = status_logger()
    last_line, last_events, last_t = None, None, 0.0

    def step() -> None:
        """One round of the capture loop: the zone to the recorder, the hotkeys, and the status line."""
        nonlocal last_line, last_events, last_t
        ds = detector.get_state()
        # the game log's instance (zone code + seed) lets a portal trip back continue the same map
        recorder.set_zone(ds.get("zone"), ds.get("instance"), ds.get("game_version"))
        if was_pressed(record):
            recorder.toggle_recording()
        if was_pressed(pause):
            recorder.toggle_pause()
        rs = recorder.get_state()
        if overlay:
            overlay.show(rs)
        broken = tuple(key.error for key in hotkeys if key and key.error)     # e.g. taken by another program
        line = " | ".join((status_line(ds, rs, analyzer.get_state()), *broken))
        events = (*status_events(ds, rs), broken)
        now = time.time()
        if line != last_line and (events != last_events or now - last_t >= STATUS_EVERY):
            status.info(line)
            last_line, last_events, last_t = line, events, now
            if window:
                window.show_status(line)

    if window:
        window.connect(hotkey, record, pause, step)
    wait = window.wait if window else time.sleep
    try:
        while not hotkey.pressed.is_set():
            step()
            wait(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if overlay:
            overlay.close()
        if window:
            window.finishing()
        detector.stop()
        for key in hotkeys:
            if key:
                key.stop()
        recorder.stop()
        try:
            # it closes the current video and hands it to the analysis, however long that takes (Ctrl+C or closing
            # the window leaves it for the next start)
            while recorder.is_alive() and not (window and window.leave_videos):
                wait(0.1)                            # (the window keeps answering meanwhile)
        except KeyboardInterrupt:
            analyzer.stop()
            log.info("stopping right away - the videos stay in the video folder and are analyzed on the next start")
        else:
            finish_analysis(analyzer, window)


def finish_analysis(analyzer: Analyzer, window: Window | None = None) -> None:
    """Analyze the videos still waiting before we exit. A second Ctrl+C, or closing the window, leaves them for the
    next start."""
    analyzer.finish()
    an = analyzer.get_state()
    if an.get("status") == "analyzing" or an.get("queued"):
        log.info("stopping - analyzing the videos still waiting (Ctrl+C again leaves them for the next start)")
    status = status_logger()
    wait = window.wait if window else lambda seconds: analyzer.join(timeout=seconds)
    try:
        last = 0.0
        while analyzer.is_alive() and not (window and window.leave_videos):
            wait(0.5)
            if time.time() - last >= STATUS_EVERY and analyzer.is_alive():
                text = analysis_text(analyzer.get_state())
                status.info(text)
                if window:
                    window.show_status(f"{text} - closing the window leaves the waiting videos for the next start")
                last = time.time()
    except KeyboardInterrupt:
        pass
    if analyzer.is_alive():
        analyzer.stop()
        log.info("analysis interrupted - the videos stay in the video folder and are analyzed on the next start")


def analyze_leftovers(cfg: Config) -> None:
    """Analyze the videos left in the video folder, then exit."""
    zones = ZoneData(learned_path=cfg.learned_exits_path)
    analyzer = Analyzer(cfg, zones)
    if analyzer.get_state()["queued"] == 0:
        log.info("no videos to analyze in %s", cfg.video_dir)
    analyzer.start()
    finish_analysis(analyzer)


def suggest_zones(cfg: Config) -> None:
    """Write what data/zones.json lacks, from your runs and learned gates, to zones_suggestions.json."""
    found = suggested_additions(ZONES_PATH, cfg.learned_exits_path, cfg.runs_root)
    path = cfg.data_root / "zones_suggestions.json"
    write_json_atomic(path, found)
    log.info("%d zones and %d zones' gates missing from %s - written to %s", len(found["new_zones"]),
             len(found["new_connections"]), ZONES_PATH, path)


def open_gui(cfg: Config) -> Window | None:
    """The window of `gui`, or None when this Python can't show one (the capture runs without it then)."""
    try:
        import tkinter  # only loaded here: the capture itself doesn't need it
    except ImportError as e:
        log.warning("no window: this Python has no tkinter (%s) - it comes with the Python installer's Tcl/Tk", e)
        return None
    from .gui import open_window
    try:
        return open_window(cfg)
    except tkinter.TclError as e:
        log.warning("no window: Tcl/Tk doesn't work (%s) - reinstalling Python with Tcl/Tk may help", e)
        return None


def show_coverage(cfg: Config) -> None:
    """The coverage window, or the same table in the console when this Python can't show one."""
    try:
        import tkinter
    except ImportError:
        print(as_text(coverage(cfg.runs_root)))
        return
    from .gui import open_coverage
    set_dpi_aware()
    try:
        open_coverage(cfg.runs_root)
    except tkinter.TclError:
        print(as_text(coverage(cfg.runs_root)))


def open_overlay(cfg: Config, window: Window | None) -> Overlay | None:
    """The recording icon of `overlay`, or None when it can't be shown (the capture runs without it then)."""
    try:
        import tkinter
    except ImportError:
        log.warning("no recording icon: this Python has no tkinter - it comes with the Python installer's Tcl/Tk")
        return None
    from .overlay import Overlay
    try:
        return Overlay(cfg, window.root if window else None)
    except (tkinter.TclError, OSError) as e:
        log.warning("no recording icon: %s", e)
        return None


def main(command: str = "capture") -> int:
    try:
        cfg, problems = load_config()
    except ConfigError as e:
        print(f"config.json: {e}")
        return 2
    except MoveError as e:
        print(e)
        return 1
    if command == "coverage":                    # only reads the runs, so it may run beside a capture
        for problem in problems:                 # no log file for this one
            print(problem)
        show_coverage(cfg)
        return 0
    setup_logging(cfg.log_level, cfg.logs_dir)
    log.info("poe2layout %s", __version__)
    for problem in problems:
        log.warning(problem)
    if command == "zones":                   # only reads the runs, so it may run next to a capture
        suggest_zones(cfg)
        return 0
    window = None
    try:
        with SingleInstance():
            if command == "analyze":
                analyze_leftovers(cfg)
            else:
                set_dpi_aware()                      # before the window, so it's sharp on scaled displays too
                if cfg.gui:
                    window = open_gui(cfg)
                overlay = open_overlay(cfg, window) if cfg.overlay.enabled else None
                capture(cfg, window, overlay)
    except AlreadyRunning as e:
        log.error("not started: %s", e)
        return 1
    except KeyboardInterrupt:                    # Ctrl+C while starting up
        return 130
    except Exception:
        log.exception("capture crashed")
        raise
    finally:
        if window:
            window.close()
        log.info("stopped")
    return 0
