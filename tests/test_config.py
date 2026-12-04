import json

import pytest

from poe2layout.config import (
    PROJECT_ROOT,
    Config,
    ConfigError,
    MoveError,
    config_from_dict,
    load_config,
    move_to_userdata,
)


def test_defaults_when_no_file(tmp_path):
    cfg, problems = load_config(tmp_path / "missing.json")
    assert cfg == Config()
    assert problems == []


def test_paths_follow_data_dir(tmp_path):
    cfg, _ = config_from_dict({"data_dir": str(tmp_path)})
    assert cfg.runs_root == tmp_path / "runs"
    assert cfg.logs_dir == tmp_path / "logs"
    assert cfg.dataset_dir == tmp_path / "dataset"
    assert cfg.learned_exits_path == tmp_path / "learned_exits.json"
    assert cfg.video_dir == tmp_path / "videos"
    assert cfg.failed_video_dir == tmp_path / "videos" / "failed"


def test_default_data_root_is_userdata(tmp_path):
    assert Config().data_root == PROJECT_ROOT / "userdata"
    cfg, _ = config_from_dict({"data_dir": "sub"})
    assert cfg.data_root == PROJECT_ROOT / "sub"


def test_absolute_video_dir_kept(tmp_path):
    cfg, _ = config_from_dict({"data_dir": str(tmp_path), "recorder": {"video_dir": str(tmp_path / "v")}})
    assert cfg.video_dir == tmp_path / "v"


def test_runs_dir_relative_to_data_dir_or_absolute(tmp_path):
    cfg, _ = config_from_dict({"data_dir": str(tmp_path), "runs_dir": "saved"})
    assert cfg.runs_root == tmp_path / "saved"
    cfg, _ = config_from_dict({"runs_dir": str(tmp_path / "elsewhere")})
    assert cfg.runs_root == tmp_path / "elsewhere"


@pytest.mark.parametrize("data", [{"recorder": {"fps": float("inf")}}, {"recorder": {"min_free_gb": float("nan")}}])
def test_infinite_and_nan_numbers_are_refused(data):
    with pytest.raises(ConfigError):
        config_from_dict(data)


def test_nested_values_and_int_for_float():
    cfg, problems = config_from_dict({"recorder": {"fps": 3, "video_codec": "ffv1"},
                                      "training_frames": {"enabled": True, "max_mb": 10}})
    assert cfg.recorder.fps == 3.0 and isinstance(cfg.recorder.fps, float)
    assert cfg.recorder.video_codec == "FFV1"
    assert cfg.training_frames.enabled is True
    assert problems == []


def test_unknown_keys_reported():
    _, problems = config_from_dict({"bogus": 1, "analysis": {"collect_frames": True}})
    assert any("'bogus'" in p for p in problems)
    assert any("'analysis.collect_frames'" in p for p in problems)


@pytest.mark.parametrize("data", [
    {"monitor": "1"},
    {"monitor": -1},
    {"debug_snapshots": 1},
    {"recorder": {"fps": 0}},
    {"recorder": {"fps": 0.1}},
    {"recorder": {"fps": True}},
    {"recorder": {"video_codec": "MJPG"}},
    {"recorder": 5},
    {"log_level": "LOUD"},
    {"training_frames": {"jpeg_quality": 0}},
    {"analysis": {"map_area": [[0, 0], [1, 1]]}},
    {"analysis": {"map_area": [[0, 0], [1, 0], [2, 1]]}},
    {"analysis": {"map_area": [[0, 0], [1, 0], [0, 1, 0]]}},
    {"hotkeys": {"quit": "ctrl+alt+"}},
    {"hotkeys": {"quit": "ctrl+esc"}},
    {"hotkeys": {"record": "ctrl+"}},
    {"recorder": {"manual": True}, "hotkeys": {"record": "Ctrl+Alt+Q"}},   # the same key as quit
    {"hotkeys": {"pause": "ctrl+"}},
    {"hotkeys": {"pause": "ctrl+alt+q"}},                                  # the same key as quit
    {"hotkeys": {"pause": "ctrl+alt+r"}},                                  # the same key as record
    {"recorder": {"manual": "yes"}},
])
def test_bad_values_raise(data):
    with pytest.raises(ConfigError):
        config_from_dict(data)


def test_map_area_corners_of_the_screen_are_allowed():
    area = [[0, 0], [1, 0], [0.5, 1]]
    cfg, problems = config_from_dict({"analysis": {"map_area": area}})
    assert cfg.analysis.map_area == area and problems == []


def test_invalid_json(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("{nope", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_example_config_is_valid():
    example = PROJECT_ROOT / "config.example.json"
    cfg, problems = config_from_dict(json.loads(example.read_text(encoding="utf-8")))
    assert problems == []


def test_settings_of_the_first_version_still_work():
    cfg, problems = config_from_dict({"log_level": "warn", "analysis": {
        "collect_frames": True, "collect_every": 2.0, "collect_max_mb": 500, "ocr_every": 1.0}})
    assert cfg.training_frames.enabled and cfg.training_frames.every == 2.0 and cfg.training_frames.max_mb == 500
    assert cfg.log_level == "WARNING"
    assert any("'training_frames.enabled'" in p for p in problems)            # told to rename it
    assert config_from_dict({"log_level": "CRITICAL"})[0].log_level == "CRITICAL"


def test_config_saved_with_a_byte_order_mark(tmp_path):
    # Notepad's "UTF-8 with BOM", and PowerShell 5.1's Set-Content -Encoding UTF8
    p = tmp_path / "config.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"monitor": 2}).encode("utf-8"))
    assert load_config(p)[0].monitor == 2


def test_old_setting_names_with_a_broken_new_section_raise_config_error():
    with pytest.raises(ConfigError):
        config_from_dict({"analysis": {"collect_frames": True}, "training_frames": 5})


def test_record_hotkey_may_share_a_key_when_recording_is_not_manual():
    cfg, _ = config_from_dict({"recorder": {"manual": False}, "hotkeys": {"record": "ctrl+alt+p"}})
    assert cfg.hotkeys.record == cfg.hotkeys.pause


def test_recording_is_started_by_hotkey_by_default():
    cfg, _ = config_from_dict({})
    assert cfg.recorder.manual is True and cfg.hotkeys.record == "ctrl+alt+r"


# config.json of 1.0 (copied from its config.example.json, with two changes): it has no gui and no runs_dir
CONFIG_1_0 = {"monitor": 2, "client_log": "", "poll_interval": 0.4, "data_dir": "", "log_level": "INFO",
              "debug_snapshots": False, "my_note": "kept",
              "hotkeys": {"quit": "ctrl+alt+q", "record": "ctrl+alt+r", "pause": "ctrl+alt+p"},
              "recorder": {"fps": 5, "video_dir": "videos", "video_codec": "HFYU", "min_free_gb": 20, "manual": True},
              "analysis": {"ocr_every": 1.0, "keep_instances": 2},
              "training_frames": {"enabled": False, "every": 4.0, "max_mb": 3000, "jpeg_quality": 95}}
EXAMPLE = PROJECT_ROOT / "config.example.json"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path.read_bytes()


def test_config_of_an_older_version_gets_the_new_settings(tmp_path):
    p = tmp_path / "config.json"
    before = write_json(p, CONFIG_1_0)
    cfg, problems = load_config(p)
    assert cfg.gui and cfg.monitor == 2 and cfg.recorder.fps == 5        # the window shows up after the upgrade
    saved = json.loads(p.read_text(encoding="utf-8"))
    assert saved["gui"] is True and saved["runs_dir"] == "runs"
    assert saved["monitor"] == 2 and saved["recorder"]["fps"] == 5 and saved["my_note"] == "kept"
    assert (tmp_path / "userdata" / "config.json.old").read_bytes() == before
    assert not (tmp_path / "config.json.old").exists()
    assert any("gui" in p and "runs_dir" in p and "config.json.old" in p for p in problems)
    assert any("my_note" in p for p in problems)                         # still reported, not removed
    assert load_config(p)[1] == ["unknown setting 'my_note' in config.json - ignored"]   # only updated once


def test_settings_of_the_first_version_get_renamed_in_the_file(tmp_path):
    p = tmp_path / "config.json"
    write_json(p, {"analysis": {"collect_frames": True, "collect_every": 2.0}})
    cfg, problems = load_config(p)
    assert cfg.training_frames.enabled and cfg.training_frames.every == 2.0
    saved = json.loads(p.read_text(encoding="utf-8"))
    assert saved["training_frames"]["enabled"] is True and saved["training_frames"]["every"] == 2.0
    assert "collect_frames" not in saved["analysis"] and "collect_every" not in saved["analysis"]
    assert not any("rename it" in p for p in problems)


def test_config_with_every_setting_is_left_alone(tmp_path):
    p = tmp_path / "config.json"
    before = write_json(p, {**json.loads(EXAMPLE.read_text(encoding="utf-8")), "gui": False})
    cfg, problems = load_config(p)
    assert not cfg.gui and problems == []                                # turned off stays off
    assert p.read_bytes() == before and not (tmp_path / "userdata").exists()


def test_config_with_a_bad_value_is_not_rewritten(tmp_path):
    p = tmp_path / "config.json"
    before = write_json(p, {"recorder": {"fps": "fast"}})
    with pytest.raises(ConfigError):
        load_config(p)
    assert p.read_bytes() == before and not (tmp_path / "userdata").exists()


def test_config_that_cant_be_updated_still_gets_the_new_settings(tmp_path, monkeypatch):
    import poe2layout.config as config

    def locked(path, text):
        raise PermissionError("locked")

    monkeypatch.setattr(config, "write_text_atomic", locked)
    p = tmp_path / "config.json"
    before = write_json(p, CONFIG_1_0)
    cfg, problems = load_config(p)
    assert cfg.gui and p.read_bytes() == before
    assert any("couldn't be updated" in p and "locked" in p for p in problems)


@pytest.mark.parametrize("data", [
    {"poll_interval": 0},
    {"poll_interval": -1},
    {"analysis": {"ocr_every": 0}},
    {"analysis": {"ocr_every": -1}},
    {"analysis": {"keep_instances": -1}},
    {"training_frames": {"jpeg_quality": 101}},
    {"analysis": {"map_area": [[0, 0], [1, 0], [0.5]]}},
    {"analysis": {"map_area": [[0, 0], [1, 0], [-0.1, 1]]}},
    {"recorder": {"manual": False}, "hotkeys": {"pause": "ctrl+alt+q"}},   # only record may share a key then
])
def test_values_just_outside_the_limits_raise(data):
    with pytest.raises(ConfigError):
        config_from_dict(data)


@pytest.mark.parametrize("data", [
    {"recorder": {"fps": 0.2}},
    {"analysis": {"keep_instances": 0}},
    {"training_frames": {"jpeg_quality": 1}},
    {"training_frames": {"jpeg_quality": 100}},
    {"analysis": {"map_area": [[0, 0], [1, 0], [1, 1], [0, 1]]}},
])
def test_values_at_the_limits_are_allowed(data):
    config_from_dict(data)


def test_snapshots_are_kept_with_the_logs(tmp_path):
    assert config_from_dict({"data_dir": str(tmp_path)})[0].snapshots_dir == tmp_path / "logs" / "snapshots"


def test_config_with_a_section_that_is_not_an_object_is_not_rewritten(tmp_path):
    p = tmp_path / "config.json"
    before = write_json(p, {"recorder": 5})
    with pytest.raises(ConfigError):
        load_config(p)
    assert p.read_bytes() == before and not (tmp_path / "userdata").exists()


@pytest.mark.parametrize("example", ["{broken", "[1, 2]"])
def test_unusable_example_only_renames(tmp_path, example):
    p, example_path = tmp_path / "config.json", tmp_path / "config.example.json"
    write_json(p, {"analysis": {"collect_frames": True}})
    example_path.write_text(example, encoding="utf-8")
    cfg, _ = load_config(p, example_path)
    assert cfg.training_frames.enabled
    assert json.loads(p.read_text(encoding="utf-8")) == {"analysis": {}, "training_frames": {"enabled": True}}


def test_updated_config_stays_readable(tmp_path):
    p = tmp_path / "config.json"
    write_json(p, {"data_dir": "D:/Spiele/Übung"})
    load_config(p)
    text = p.read_text(encoding="utf-8")
    assert '"D:/Spiele/Übung"' in text                        # not \u00dc
    assert text.startswith('{\n  "') and text.endswith("}\n")  # indented, one setting per line


def test_files_of_an_older_version_move_into_userdata(tmp_path):
    for d in ("runs/Clearfell/G1_2_1", "logs", "dataset", "videos", "trash"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "runs/Clearfell/G1_2_1/map.png").write_bytes(b"png")
    for f in ("learned_exits.json", "zones_suggestions.json", "config.json.old", "config.json"):
        (tmp_path / f).write_text("{}", encoding="utf-8")
    problems = move_to_userdata(tmp_path)
    assert (tmp_path / "userdata/runs/Clearfell/G1_2_1/map.png").read_bytes() == b"png"
    assert sorted(p.name for p in (tmp_path / "userdata").iterdir()) == sorted(
        ["runs", "logs", "dataset", "videos", "trash", "learned_exits.json", "zones_suggestions.json",
         "config.json.old"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "userdata"]
    assert len(problems) == 1 and "runs" in problems[0] and "learned_exits.json" in problems[0]
    assert move_to_userdata(tmp_path) == []                              # only once


def test_move_into_userdata_keeps_what_is_already_there(tmp_path):
    (tmp_path / "userdata").mkdir()
    (tmp_path / "userdata" / "config.json.old").write_text("new", encoding="utf-8")
    (tmp_path / "config.json.old").write_text("old", encoding="utf-8")
    problems = move_to_userdata(tmp_path)
    assert (tmp_path / "userdata" / "config.json.old").read_text(encoding="utf-8") == "new"
    assert (tmp_path / "config.json.old").read_text(encoding="utf-8") == "old"
    assert any("config.json.old" in p and "already" in p for p in problems)


def test_move_into_userdata_that_fails_stops_the_start(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    (tmp_path / "logs").mkdir()
    rename = type(tmp_path).rename

    def runs_in_use(self, target):
        if self.name == "runs":
            raise PermissionError("in use")
        return rename(self, target)

    monkeypatch.setattr(type(tmp_path), "rename", runs_in_use)
    with pytest.raises(MoveError, match=r"runs \(in use\)"):
        load_config(tmp_path / "config.json")
    assert (tmp_path / "runs").is_dir() and not (tmp_path / "userdata" / "runs").exists()
    assert (tmp_path / "userdata" / "logs").is_dir()                       # what did move stays moved


def test_load_config_moves_the_older_files_first(tmp_path):
    p = tmp_path / "config.json"
    (tmp_path / "config.json.old").write_text("backup of an earlier update", encoding="utf-8")
    (tmp_path / "learned_exits.json").write_text("{}", encoding="utf-8")
    before = write_json(p, CONFIG_1_0)
    cfg, problems = load_config(p)
    assert cfg.gui                                                         # updated as well
    assert (tmp_path / "userdata" / "learned_exits.json").is_file()
    assert (tmp_path / "userdata" / "config.json.old").read_bytes() == before   # the newest backup
    assert sorted(f.name for f in tmp_path.iterdir()) == ["config.json", "userdata"]
    assert problems[0] == "moved learned_exits.json, config.json.old from the project folder into userdata/"


def test_load_config_leaves_the_project_folder_alone_with_a_data_dir(tmp_path):
    p = tmp_path / "config.json"
    write_json(p, {**json.loads(EXAMPLE.read_text(encoding="utf-8")), "data_dir": str(tmp_path / "elsewhere")})
    (tmp_path / "runs").mkdir()
    load_config(p)
    assert (tmp_path / "runs").is_dir() and not (tmp_path / "userdata").exists()
