import sys

import pytest

from poe2layout.hotkey import MOD_NOREPEAT, VK_F1, Presses, parse_hotkey

MAC = pytest.mark.skipif(sys.platform != "darwin", reason="macOS hotkeys")


def test_presses_are_counted_until_they_are_taken():
    p = Presses()
    assert p.take() == 0 and not p.is_set()
    p.set()
    p.set()
    assert p.is_set() and p.take() == 2
    assert p.take() == 0 and not p.is_set()


def test_parse():
    assert parse_hotkey("ctrl+alt+q") == (MOD_NOREPEAT | 0x2 | 0x1, ord("Q"))
    assert parse_hotkey("Shift + F12") == (MOD_NOREPEAT | 0x4, VK_F1 + 11)
    assert parse_hotkey("win+5") == (MOD_NOREPEAT | 0x8, ord("5"))
    assert parse_hotkey("f1") == (MOD_NOREPEAT, VK_F1)
    assert parse_hotkey("f24") == (MOD_NOREPEAT, VK_F1 + 23)


@pytest.mark.parametrize("spec", ["ctrl+alt", "ctrl+f25", "ctrl+ä", "ctrl+esc", "", "q+f25", "q+f0", "q+esc",
                                  "ctrl+a+b", "f1+f2"])
def test_parse_bad(spec):
    with pytest.raises(ValueError):
        parse_hotkey(spec)


@MAC
def test_mac_keys_and_flags():
    from poe2layout.hotkey import MAC_F_KEYS, MAC_KEYCODES, mac_hotkey
    assert mac_hotkey("ctrl+alt+q") == (MAC_KEYCODES["q"], 0x40000 | 0x80000)       # ctrl, alt
    assert mac_hotkey("Shift + F12") == (MAC_F_KEYS[12], 0x20000)                   # shift
    assert mac_hotkey("win+5") == (MAC_KEYCODES["5"], 0x100000)                     # command


@MAC
@pytest.mark.parametrize("spec", ["f21", "f24"])
def test_mac_keys_without_a_key_say_so(spec):
    from poe2layout.hotkey import mac_hotkey
    with pytest.raises(ValueError, match="Mac"):
        mac_hotkey(spec)


@MAC
def test_mac_hotkey_thread_reports_an_unsupported_key():
    from poe2layout.hotkey import Hotkey
    hk = Hotkey("f24", "record")
    hk.run()                                       # a key a Mac lacks ends the thread with an error, like on Windows
    assert hk.error and "F24" in hk.error and "Mac" in hk.error
