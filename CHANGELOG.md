# Changelog

What changed in each release. Versions follow [SemVer](https://semver.org): `1.0.1` fixes bugs, `1.1.0` adds
features, `2.0.0` breaks old `config.json` settings or saved runs. New changes go under "Unreleased" until the
next release (see "Releases" in the README).

## Unreleased

- A `config.json` of an older version gets updated at the start: the settings it lacks are added from
  `config.example.json` (so the window of `gui` shows up after updating from 1.0), and settings of the first
  version get their new name. The previous file is kept as `config.json.old`.

## 1.1.0 - 2026-12-02

- `python -m poe2layout --version` shows the version, and the log names it at every start.
- `"gui": true` shows a window during the capture: Record, Pause and Quit buttons that do the same as the
  hotkeys, the status line, and all settings to edit. It warns that filming every zone without a key press
  (`recorder.manual: false`) might be against the Terms of Service. Save writes only the settings you changed.
  Closing the window while the last videos are analyzed leaves them for the next start.
- `runs_dir` sets where the runs are saved (default `runs` inside `data_dir`, as before).
- Number settings no longer accept infinity or NaN.
- When looking for the game log fails (for example Steam's library list can't be read), the status shows the
  error instead of waiting for a zone forever.
- The last video gets analyzed however long the recorder takes to close it.

## 1.0.0 - 2026-11-25

First release.

- Films zones while you play and saves each zone instance as a run: the stitched Tab map, the route you walked
  and the map labels (read with OCR from the video, after the zone is finished).
- Groups the runs of a zone into layouts, and handles zones with several floors.
- Recording starts and stops with ctrl+alt+r (`recorder.manual: false` films every zone instead); ctrl+alt+p
  pauses without ending the video, ctrl+alt+q quits.
- `analyze.bat` analyzes the videos left in the video folder.
- MIT license.
