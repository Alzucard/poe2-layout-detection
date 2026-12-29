"""Settings: config.json on top of the defaults defined here (this is the only place defaults live).

Unknown keys and values of the wrong type get reported instead of being silently ignored.
"""
from __future__ import annotations

import json
import math
import shutil
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

from .files import write_text_atomic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
EXAMPLE_PATH = PROJECT_ROOT / "config.example.json"     # the settings an older config.json lacks come from here
ZONES_PATH = PROJECT_ROOT / "data" / "zones.json"       # reference data that ships with the program, read only
USERDATA = "userdata"                                    # everything the program writes, next to config.json
# what versions before userdata/ wrote into the project folder
MOVED_TO_USERDATA = ("runs", "logs", "dataset", "videos", "trash", "learned_exits.json", "zones_suggestions.json",
                     "config.json.old")
VIDEO_CODECS = {"HFYU": ".avi", "FFV1": ".mkv"}         # HuffYUV is fast to write, FFV1 is about 20% smaller
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")
MIN_FPS = 0.2                                            # the recorder also notices zone changes once per frame
# settings from the first version: analysis.<old> is now training_frames.<new>
RENAMED = {"collect_frames": "enabled", "collect_every": "every", "collect_max_mb": "max_mb",
           "collect_quality": "jpeg_quality"}


class ConfigError(ValueError):
    pass


class MoveError(OSError):
    """Something an older version wrote into the project folder couldn't be moved into userdata/."""


@dataclass
class RecorderConfig:
    fps: float = 2.0
    video_dir: str = "videos"          # relative paths are inside data_dir
    video_codec: str = "HFYU"
    min_free_gb: float = 20.0          # filming pauses when there's less free disk space than this
    manual: bool = True                # only film after hotkeys.record was pressed, until it's pressed again


@dataclass
class AnalysisConfig:
    ocr_every: float = 1.0             # seconds of video between label reads
    keep_instances: int = 2            # analyzed instances kept in memory (about 64 MB each) so their map can continue
    keep_videos: bool = False          # move analyzed videos to <video_dir>/kept/ instead of deleting them
    map_area: list[list[float]] | None = None   # screen polygon of the Tab map (fractions); None means the built-in one


@dataclass
class TrainingFramesConfig:
    enabled: bool = False
    every: float = 4.0                 # seconds of video between kept frames
    max_mb: float = 3000.0
    jpeg_quality: int = 95


@dataclass
class HotkeyConfig:
    quit: str = "ctrl+alt+q"
    record: str = "ctrl+alt+r"         # starts and stops filming (unless recorder.manual is off)
    pause: str = "ctrl+alt+p"          # pauses filming and goes on with the same video


@dataclass
class OverlayConfig:
    enabled: bool = True               # a small icon in a corner of the game that shows whether it's filming
    corner: str = "top_left"


@dataclass
class Config:
    monitor: int = 0                   # 0 films the monitor the game is on; 1 is the main monitor, 2 the next...
    client_log: str = ""               # Path of Exile 2/logs/Client.txt; leave empty to find it automatically
    poll_interval: float = 0.4         # seconds between reads of the game log
    data_dir: str = ""                 # where logs/, dataset/ and by default runs/ and videos/ go;
                                       # empty means userdata/ in the project folder
    runs_dir: str = "runs"             # where the runs are saved; relative paths are inside data_dir
    log_level: str = "INFO"            # DEBUG logs every frame decision of the map stitching
    debug_snapshots: bool = False      # save the frame and its outline to logs/snapshots when tracking gets lost
    gui: bool = False                  # a window with Record, Pause and Quit buttons and the settings
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    training_frames: TrainingFramesConfig = field(default_factory=TrainingFramesConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)

    # ---- where things get saved
    @property
    def data_root(self) -> Path:
        p = Path(self.data_dir) if self.data_dir else PROJECT_ROOT / USERDATA
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def runs_root(self) -> Path:
        p = Path(self.runs_dir or "runs")
        return p if p.is_absolute() else self.data_root / p

    @property
    def logs_dir(self) -> Path:
        return self.data_root / "logs"

    @property
    def snapshots_dir(self) -> Path:
        return self.logs_dir / "snapshots"

    @property
    def dataset_dir(self) -> Path:
        return self.data_root / "dataset"

    @property
    def learned_exits_path(self) -> Path:
        return self.data_root / "learned_exits.json"

    @property
    def video_dir(self) -> Path:
        p = Path(self.recorder.video_dir or "videos")
        return p if p.is_absolute() else self.data_root / p

    @property
    def failed_video_dir(self) -> Path:
        return self.video_dir / "failed"

    @property
    def kept_video_dir(self) -> Path:
        return self.video_dir / "kept"

    def validate(self) -> None:
        def need(ok: bool, msg: str) -> None:
            if not ok:
                raise ConfigError(msg)

        need(self.monitor >= 0, "monitor must be 0 (the game's monitor) or higher")
        need(self.poll_interval > 0, "poll_interval must be > 0")
        need(self.log_level.upper() in LOG_LEVELS, f"log_level must be one of {', '.join(LOG_LEVELS)}")
        need(self.recorder.fps >= MIN_FPS, f"recorder.fps must be at least {MIN_FPS}")
        need(self.recorder.video_codec.upper() in VIDEO_CODECS,
             f"recorder.video_codec must be one of {', '.join(VIDEO_CODECS)}")
        need(self.analysis.ocr_every > 0, "analysis.ocr_every must be > 0")
        need(self.analysis.keep_instances >= 0, "analysis.keep_instances must be >= 0")
        need(1 <= self.training_frames.jpeg_quality <= 100, "training_frames.jpeg_quality must be 1..100")
        need(self.overlay.corner in CORNERS, f"overlay.corner must be one of {', '.join(CORNERS)}")
        from .hotkey import parse_hotkey  # imported here, not at the top: hotkey.py loads the global hotkey backends
        keys = {}
        for name in ("quit", "record", "pause"):
            try:
                keys[name] = parse_hotkey(getattr(self.hotkeys, name))
            except ValueError as e:
                raise ConfigError(f"hotkeys.{name}: {e}") from e
        used: dict[tuple[int, int], str] = {}
        for name, key in keys.items():
            if name == "record" and not self.recorder.manual:
                continue                       # not registered then, so it may share a key
            need(key not in used, f"hotkeys.{name} must be a different key than hotkeys.{used.get(key)}")
            used[key] = name
        area = self.analysis.map_area
        if area is not None:
            need(isinstance(area, list) and len(area) >= 3 and all(
                isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in p)
                for p in area), "analysis.map_area must be a list of at least 3 [x, y] screen fractions")


def _coerce(value, hint, key: str):
    """Check one plain value against its field type (ints are fine for floats, infinity and NaN aren't)."""
    if hint is bool:
        ok = isinstance(value, bool)
    elif hint is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        value = float(value) if ok else value
    elif hint is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif hint is str:
        ok = isinstance(value, str)
    else:
        ok = True                       # Config.validate checks the compound types
    if not ok:
        raise ConfigError(f"{key}: expected {getattr(hint, '__name__', hint)}, got {value!r}")
    return value


def _build(cls, data: dict, prefix: str, problems: list[str]):
    if not isinstance(data, dict):
        raise ConfigError(f"{prefix.rstrip('.') or 'config'}: expected an object")
    hints = typing.get_type_hints(cls)
    obj = cls()
    names = {f.name for f in fields(cls)}
    for key, value in data.items():
        full = prefix + key
        if key not in names:
            problems.append(f"unknown setting {full!r} in config.json - ignored")
            continue
        hint = hints[key]
        if is_dataclass(hint):
            setattr(obj, key, _build(hint, value, full + ".", problems))
        else:
            setattr(obj, key, _coerce(value, hint, full))
    return obj


def _renamed(data: dict, renamed: list[str]) -> dict:
    """data with the first version's settings under their new names (each one gets listed in renamed)."""
    analysis = data.get("analysis") if isinstance(data, dict) else None
    frames = (data.get("training_frames") or {}) if isinstance(data, dict) else None
    if not isinstance(analysis, dict) or not RENAMED.keys() & analysis.keys() or not isinstance(frames, dict):
        return data                              # _build reports a training_frames that isn't an object
    analysis, frames = dict(analysis), dict(frames)
    for old, new in RENAMED.items():
        if old in analysis:
            frames.setdefault(new, analysis.pop(old))
            renamed.append(f"'analysis.{old}' is now 'training_frames.{new}'")
    return {**data, "analysis": analysis, "training_frames": frames}


def config_from_dict(data: dict) -> tuple[Config, list[str]]:
    """Returns (config, problems worth a warning). Raises ConfigError for values we can't use."""
    renamed: list[str] = []
    data = _renamed(data, renamed)
    problems = [f"{r} - rename it in config.json" for r in renamed]
    cfg = _build(Config, data, "", problems)
    cfg.recorder.video_codec = cfg.recorder.video_codec.upper()
    cfg.log_level = {"WARN": "WARNING"}.get(cfg.log_level.upper(), cfg.log_level.upper())
    cfg.validate()
    return cfg, problems


def _filled(data: dict, example: dict, prefix: str, added: list[str]) -> dict:
    """data with the settings it lacks taken from example (each one gets listed in added), in the example's order;
    data's own other keys follow."""
    out = {}
    for key, value in example.items():
        if key not in data:
            out[key] = value
            added.append(prefix + key)
        elif isinstance(data[key], dict) and isinstance(value, dict):
            out[key] = _filled(data[key], value, prefix + key + ".", added)
        else:
            out[key] = data[key]
    return {**out, **{key: value for key, value in data.items() if key not in out}}


def _read_example(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_config_file(path: Path):
    """config.json's contents. Raises ConfigError when it isn't valid JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))    # -sig so files saved with a BOM work too
    except ValueError as e:
        raise ConfigError(f"{path.name} is not valid JSON: {e}") from e


def load_config(path: Path = CONFIG_PATH, example: Path = EXAMPLE_PATH) -> tuple[Config, list[str]]:
    """Settings from config.json, or the defaults if there isn't one. A config.json of an older version gets
    updated: the first version's settings renamed, and the settings it lacks added from config.example.json (so a
    new setting like gui shows up). The previous file is kept as userdata/config.json.old.

    First, unless data_dir is set, what an older version wrote next to config.json is moved into userdata/ (see
    move_to_userdata), so the backup above can't get in the way of the older one."""
    if not path.exists():
        return Config(), move_to_userdata(path.parent)
    data = read_config_file(path)
    if not isinstance(data, dict):
        return config_from_dict(data)                               # raises
    moved = [] if data.get("data_dir") else move_to_userdata(path.parent)
    renamed, added = [], []
    upgraded = _filled(_renamed(data, renamed), _read_example(example), "", added)
    cfg, problems = config_from_dict(upgraded)                      # a bad value raises before anything is written
    problems = moved + problems
    if upgraded == data:
        return cfg, problems
    changes = "; ".join(renamed + ([f"added {', '.join(added)} from {example.name}"] if added else []))
    old = path.parent / USERDATA / (path.name + ".old")
    try:
        old.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, old)
        write_text_atomic(path, json.dumps(upgraded, indent=2, ensure_ascii=False) + "\n")
    except OSError as e:
        problems.append(f"{path.name} is from an older version but couldn't be updated ({e}): {changes}")
    else:
        problems.append(f"updated {path.name} from an older version: {changes} - "
                        f"the previous one is {USERDATA}/{old.name}")
    return cfg, problems


def move_to_userdata(project: Path) -> list[str]:
    """Move what an older version wrote into the project folder (runs/, logs/, learned_exits.json...) into
    userdata/. Something userdata/ already has stays where it is. Returns what to tell the user.

    Raises MoveError when a move fails (a file in use): starting anyway would make a new empty runs/ or logs/ in
    userdata/, and the old one could never be moved after that. What did move stays moved."""
    moved, problems, failed = [], [], []
    for name in MOVED_TO_USERDATA:
        src, dst = project / name, project / USERDATA / name
        if not src.exists():
            continue
        if dst.exists():
            problems.append(f"{name} left in the project folder: {USERDATA}/ already has one")
            continue
        try:
            dst.parent.mkdir(exist_ok=True)
            src.rename(dst)
        except OSError as e:
            failed.append(f"{name} ({e})")
        else:
            moved.append(name)
    if failed:
        raise MoveError(f"couldn't move {', '.join(failed)} from the project folder into {USERDATA}/ - close what "
                        f"has them open (a viewer, an Explorer window, another copy of the program) and start again")
    if moved:
        problems.insert(0, f"moved {', '.join(moved)} from the project folder into {USERDATA}/")
    return problems
