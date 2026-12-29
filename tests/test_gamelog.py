import os
import sys
import time
from pathlib import Path

import pytest

from poe2layout.gamelog import GameLog, ZoneEvent, find_client_log
from poe2layout.zones import Instance

PREFIX = "2026/11/17 12:00:00 399237921 2caa22f9 "      # date, time, ms counter, thread id (like in Client.txt)


def lines(*ls: str, tag: str = "[INFO Client 39372]") -> str:
    return "".join(f"{PREFIX}{tag} {s}\n" for s in ls)


def enter(code: str, seed: int, name: str, level: int = 10) -> str:
    return (lines(f'Generating level {level} area "{code}" with seed {seed}', tag="[DEBUG Client 39372]")
            + lines(f"[SCENE] Set Source [{name}]"))


def test_first_poll_reports_only_the_current_zone(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_1", 1, "The Riverbank") + enter("G1_2", 2, "Clearfell", 3), encoding="utf-8")
    log = GameLog(p)
    assert log.poll() == [ZoneEvent("Clearfell", Instance("G1_2", 2), 3)]
    assert log.poll() == []


def test_zone_changes_carry_the_game_version(tmp_path):
    """The game writes its version when it starts, and every zone change after that carries it."""
    p = tmp_path / "Client.txt"
    p.write_text(lines("[HTTP2] User agent: PoE poe2_production/tags/0.5.5h Windows x64")
                 + enter("G1_2", 5, "Clearfell"), encoding="utf-8")
    log = GameLog(p)
    assert log.poll() == [ZoneEvent("Clearfell", Instance("G1_2", 5), 10, "0.5.5h")]
    with open(p, "a", encoding="utf-8") as f:
        f.write(lines("#Someone: [HTTP2] User agent: PoE poe2_production/tags/9.9.9 Windows x64"))   # chat
        f.write(enter("G1_3", 8, "Mud Burrow", 4))
        f.write(lines("[SCENE] Set Source [(unknown)]"))
    assert log.poll() == [ZoneEvent("Mud Burrow", Instance("G1_3", 8), 4, "0.5.5h"), ZoneEvent(None, None, None)]


def test_new_lines_and_special_scenes(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")
    log = GameLog(p)
    assert log.poll() == []
    with open(p, "a", encoding="utf-8") as f:
        f.write(enter("G1_4", 7, "The Grelwood"))
        f.write(lines("[SCENE] Set Source [(null)]", "[SCENE] Set Source [Act 1]"))   # no Generating line
        f.write(lines("[SCENE] Set Source [(unknown)]"))
    evs = log.poll()
    assert evs == [ZoneEvent("The Grelwood", Instance("G1_4", 7), 10), ZoneEvent(None, None, None)]


def test_partial_line_is_finished_by_next_poll(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")
    log = GameLog(p)
    log.poll()
    whole = enter("G1_2", 5, "Clearfell")
    cut = len(whole) - 8
    with open(p, "a", encoding="utf-8") as f:
        f.write(whole[:cut])
    assert log.poll() == []
    with open(p, "a", encoding="utf-8") as f:
        f.write(whole[cut:])
    assert log.poll() == [ZoneEvent("Clearfell", Instance("G1_2", 5), 10)]


def test_started_mid_file_skips_cut_line(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text("x" * 500 + "\n" + enter("G1_2", 5, "Clearfell"), encoding="utf-8")
    log = GameLog(p, tail_bytes=p.stat().st_size - 100)    # starts inside the junk line
    assert log.poll() == [ZoneEvent("Clearfell", Instance("G1_2", 5), 10)]


def test_every_zone_after_the_first_poll_is_reported(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_1", 1, "The Riverbank"), encoding="utf-8")
    log = GameLog(p)
    log.poll()
    with open(p, "a", encoding="utf-8") as f:
        f.write(enter("G1_2", 2, "Clearfell") + enter("G1_3", 3, "Mud Burrow"))
    assert [e.zone for e in log.poll()] == ["Clearfell", "Mud Burrow"]


def test_login_screen_forgets_the_level_being_generated(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")
    log = GameLog(p)
    log.poll()
    with open(p, "a", encoding="utf-8") as f:
        f.write(lines("[SCENE] Set Source [Act 1]"))                 # no Generating line seen yet
        f.write(lines('Generating level 5 area "G1_2" with seed 9', tag="[DEBUG Client 39372]"))
        f.write(lines("[SCENE] Set Source [(unknown)]", "[SCENE] Set Source [Act 1]"))
    assert log.poll() == [ZoneEvent(None, None, None)]


def test_log_cleared(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_2", 5, "Clearfell") * 3, encoding="utf-8")
    log = GameLog(p)
    log.poll()
    p.write_text(enter("G1_4", 6, "The Grelwood"), encoding="utf-8")
    assert log.poll() == [ZoneEvent("The Grelwood", Instance("G1_4", 6), 10)]


def test_find_client_log_configured(tmp_path):
    p = tmp_path / "Client.txt"
    assert find_client_log(str(p)) is None
    p.write_text("", encoding="utf-8")
    assert find_client_log(str(p)) == p


def test_chat_cannot_fake_a_zone_change(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_2", 5, "Clearfell"), encoding="utf-8")
    log = GameLog(p)
    log.poll()
    with open(p, "a", encoding="utf-8") as f:
        for who in ("#Troll: ", "@From Troll: ", "$Troll: ", "%Troll: ", "#Troll: [INFO Client 1] "):
            f.write(lines(f'{who}Generating level 1 area "G9_9" with seed 5', f"{who}[SCENE] Set Source [Fake]"))
        f.write(enter("G1_4", 6, "The Grelwood"))
    assert log.poll() == [ZoneEvent("The Grelwood", Instance("G1_4", 6), 10)]


def test_windows_line_endings(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_bytes(enter("G1_2", 5, "Clearfell").replace("\n", "\r\n").encode())
    assert GameLog(p).poll() == [ZoneEvent("Clearfell", Instance("G1_2", 5), 10)]


def test_text_after_the_seed_is_allowed(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(lines('Generating level 3 area "G1_2" with seed 5 (cached)', tag="[DEBUG Client 39372]")
                 + lines("[SCENE] Set Source [Clearfell]"), encoding="utf-8")
    assert GameLog(p).poll() == [ZoneEvent("Clearfell", Instance("G1_2", 5), 3)]


def test_only_the_end_of_a_long_log_is_read(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_1", 1, "The Riverbank") * 2 + "x" * 500 + "\n", encoding="utf-8")
    assert GameLog(p, tail_bytes=200).poll() == []             # the zones are further back than the end we read


def test_game_log_that_disappears_gives_no_events(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text(enter("G1_2", 5, "Clearfell"), encoding="utf-8")
    log = GameLog(p)
    p.unlink()                                                 # e.g. the game was uninstalled meanwhile
    assert log.poll() == []


def test_null_scene_keeps_the_level_being_generated(tmp_path):
    p = tmp_path / "Client.txt"
    p.write_text("", encoding="utf-8")
    log = GameLog(p)
    log.poll()
    with open(p, "a", encoding="utf-8") as f:
        f.write(lines('Generating level 4 area "G1_3" with seed 8', tag="[DEBUG Client 39372]"))
        f.write(lines("[SCENE] Set Source [(null)]", "[SCENE] Set Source [Mud Burrow]"))
    assert log.poll() == [ZoneEvent("Mud Burrow", Instance("G1_3", 8), 4)]


def steam_with_libraries(tmp_path, monkeypatch, *libraries: Path) -> Path:
    """A Steam folder that the search looks at, whose library list names the given library folders."""
    import poe2layout.gamelog as gamelog
    steam = tmp_path / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    # Steam writes the paths with doubled backslashes: "path"		"D:\\SteamLibrary"
    paths = "".join(f'	"{i}"\n	{{\n		"path"		"{str(lib).replace("\\", "\\\\")}"\n	}}\n'
                    for i, lib in enumerate(libraries))
    (steam / "steamapps" / "libraryfolders.vdf").write_text(f'"libraryfolders"\n{{\n{paths}}}\n', encoding="utf-8")
    monkeypatch.setattr(gamelog, "_steam_roots", lambda: [steam])
    monkeypatch.setattr(gamelog, "_standalone_logs", lambda: [])
    return steam


def client_log_in(library: Path, mtime: float) -> Path:
    p = library / "steamapps" / "common" / "Path of Exile 2" / "logs" / "Client.txt"
    p.parent.mkdir(parents=True)
    p.write_text("", encoding="utf-8")
    os.utime(p, (mtime, mtime))
    return p


FUTURE = time.time() + 10 ** 6                    # newer than a real Client.txt on this machine, so ours win


def test_client_log_is_found_in_a_steam_library(tmp_path, monkeypatch):
    library = tmp_path / "Games" / "SteamLibrary"
    steam_with_libraries(tmp_path, monkeypatch, library)
    expected = client_log_in(library, FUTURE)
    assert find_client_log() == expected


def test_newest_client_log_wins(tmp_path, monkeypatch):
    old_library, new_library = tmp_path / "Old", tmp_path / "New"
    steam = steam_with_libraries(tmp_path, monkeypatch, old_library, new_library)
    client_log_in(steam, FUTURE)                   # Steam's own folder is a library too
    client_log_in(old_library, FUTURE + 1)
    newest = client_log_in(new_library, FUTURE + 2)
    assert find_client_log() == newest


def test_without_steam_the_usual_folders_are_tried(monkeypatch):
    import poe2layout.gamelog as gamelog

    monkeypatch.setattr(gamelog, "_steam_roots", lambda: [])
    monkeypatch.setattr(gamelog, "_standalone_logs", lambda: [])
    assert find_client_log() is None                          # no error when there's nothing to find


def test_standalone_client_log_is_found(tmp_path, monkeypatch):
    import poe2layout.gamelog as gamelog

    log = tmp_path / "Path of Exile 2" / "logs" / "Client.txt"
    log.parent.mkdir(parents=True)
    log.write_text("", encoding="utf-8")
    monkeypatch.setattr(gamelog, "_steam_roots", lambda: [])
    monkeypatch.setattr(gamelog, "_standalone_logs", lambda: [log])
    assert find_client_log() == log


def test_mac_steam_and_standalone_folders():
    if sys.platform != "darwin":
        pytest.skip("macOS search paths")
    import poe2layout.gamelog as gamelog

    home = Path("/Users/someone")
    assert gamelog._mac_steam_roots(home)[0] == home / "Library" / "Application Support" / "Steam"
    assert gamelog._mac_standalone_logs(home) == [
        home / "Library" / "Application Support" / "Path of Exile 2" / "logs" / "Client.txt",
        home / "Documents" / "My Games" / "Path of Exile 2" / "logs" / "Client.txt",
    ]


def test_client_log_is_found_through_the_mac_steam_folder(tmp_path, monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("macOS Steam folder")
    import poe2layout.gamelog as gamelog

    home = tmp_path / "home"
    steam = home / "Library" / "Application Support" / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    library = tmp_path / "SteamLibrary"
    vdf = f'"libraryfolders"\n{{\n\t"0"\n\t{{\n\t\t"path"\t\t"{library}"\n\t}}\n}}\n'
    (steam / "steamapps" / "libraryfolders.vdf").write_text(vdf, encoding="utf-8")
    expected = client_log_in(library, FUTURE)
    monkeypatch.setattr(gamelog.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(gamelog, "_standalone_logs", lambda: [])
    assert find_client_log() == expected


def test_crossover_bottle_steam_folders_and_wine_paths(tmp_path):
    if sys.platform != "darwin":
        pytest.skip("CrossOver is macOS")
    import poe2layout.gamelog as gamelog

    home = tmp_path / "home"
    steam = home / "Library" / "Application Support" / "CrossOver" / "Bottles" / "Steam" / "drive_c" / \
        "Program Files (x86)" / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    assert steam in gamelog._mac_steam_roots(home)
    assert gamelog._library_path(r"C:\Program Files (x86)\Steam", steam) == steam
    assert gamelog._library_path(r"Z:\\Volumes\\SomeDrive\\SteamLibrary", steam) == \
        Path("/Volumes/SomeDrive/SteamLibrary")
    assert gamelog._library_path(r"D:\\SteamLibrary", steam) is None
    assert gamelog._library_path("/Users/someone/SteamLibrary", steam) == Path("/Users/someone/SteamLibrary")


def test_client_log_is_found_through_a_crossover_bottle(tmp_path, monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("CrossOver is macOS")
    import poe2layout.gamelog as gamelog

    home = tmp_path / "home"
    steam = home / "Library" / "Application Support" / "CrossOver" / "Bottles" / "Steam" / "drive_c" / \
        "Program Files (x86)" / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    library = tmp_path / "SteamLibrary"
    wine_library = "Z:\\\\" + str(library).lstrip("/").replace("/", "\\\\")
    vdf = ('"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"C:\\\\Program Files (x86)\\\\Steam"\n\t}\n'
           f'\t"1"\n\t{{\n\t\t"path"\t\t"{wine_library}"\n\t}}\n}}\n')
    (steam / "steamapps" / "libraryfolders.vdf").write_text(vdf, encoding="utf-8")
    expected = client_log_in(library, FUTURE)
    monkeypatch.setattr(gamelog.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(gamelog, "_standalone_logs", lambda: [])
    assert find_client_log() == expected


def test_steam_root_is_read_from_the_windows_registry(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows registry")
    import winreg

    import poe2layout.gamelog as gamelog
    steam = tmp_path / "Steam"

    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(winreg, "OpenKey", lambda *a: Key())
    monkeypatch.setattr(winreg, "QueryValueEx", lambda key, name: (str(steam), 1))
    assert gamelog._windows_steam_roots()[0] == steam
