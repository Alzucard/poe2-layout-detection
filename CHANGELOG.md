# Changelog

What changed in each release. Versions follow [SemVer](https://semver.org): `1.0.1` fixes bugs, `1.1.0` adds
features, `2.0.0` breaks old `config.json` settings or saved runs. New changes go under "Unreleased" until the
next release (see "Releases" in the README).

## Unreleased

- The program runs on macOS too (Python 3.14, Apple silicon and Intel): the screen is filmed with mss, the map labels
  are read from the recorded videos with Apple's Vision framework (never from the live game, as on Windows), the game
  in front is recognised from the frontmost app and its window (Path of Exile 2 under CrossOver, or the mac client),
  and the game log is found in Steam's macOS libraries, the Steam libraries of CrossOver bottles, and the usual mac
  client folders. The global hotkeys use a keyboard event tap and need the Accessibility permission; the recording
  icon (`overlay`) and the screen-capture exclusion stay Windows-only (skipped on macOS with a warning in the log). On
  macOS run `python -m poe2layout`; the `.bat` files stay Windows-only.
- Zones that never turn or never mirror their maps are compared only in the orientations they can show:
  Clearfell, The Manor Ramparts, Ogham Manor, The Halani Gates, The Drowned City, The Molten Vault, Apex of Filth,
  Temple of Kopec, Utzaal and The Excavation stay upright, and Jungle Ruins turns but doesn't mirror. A mirror image
  of another layout can no longer join it there, and those zones are compared faster. Runs saved earlier keep their
  layouts. To regroup a zone, use **Regroup zone** in the run browser.
- `data/zones.json` follows the game's 1.0 zone data (from exiledata.dev): all of Acts 4, 5 and 6 are in it, plus
  Root Hollow, Trial of the Sekhemas, The Temple of Chaos and Library of Kamasa, and gates the game lists that were
  missing. The Dreadnought and Dreadnought Vanguard are now The Dreadnought's Wake and Dreadnought, as in 1.0. The
  towns of Acts 5 and 6 and The Ziggurat Refuge count as towns.
- Each run's `meta.json` has the game's version (`game_version`, like `0.5.5h`), read from the game log, and the
  run browser shows it.
- A hotkey that doesn't work, because another program uses it or the setting can't be read, now shows in the status
  line and the `gui` window, not only in the log.
- Runs filmed at different screen sizes (like 1080p and 1440p) are grouped together: their maps are scaled to one
  size before they're compared. Before, they were never compared. Runs saved earlier keep their layouts until you
  regroup the zone (**Regroup zone** in the run browser).
- Saved maps no longer have scraps around them (speckle, dashes and smears outside the outer wall). Only the biggest
  part of the map, parts next to your route and what these enclose are kept. Runs saved earlier are compared without
  their scraps too, but their pictures stay as they are.
- Labels no longer turn up in wrong spots, often outside the map. Names in big letters (name plates at the gates,
  checkpoints and waypoints themselves, and the banner when you enter a place) were read as map labels. Runs saved
  earlier keep theirs.
- Grouping expects more overlap from runs whose walls agree only partly (0.82 instead of 0.7), because maps without
  scraps overlap better. Different layouts of Freythorn stay apart, and runs of The Grelwood that scraps kept apart
  can join.
- The run browser shows both maps on top of each other before it merges two layouts: blue and orange for walls only
  one of them has, white for walls both have.
- **Move run** in the run browser moves a single run into another layout of its zone.
- **Regroup zone** in the run browser sorts a zone's runs again by the rules of this version. It shows what would
  change before anything is written, keeps the letters of layouts that stay the same, and leaves runs placed by hand
  alone. Before, you had to delete `layouts.json`, which forgot those too.
- After a merge, a move or a split in the run browser, all runs of the layouts you changed count as placed by hand.
  Before, a split only marked the run you took out, so the runs it was told apart from could join it again.
- Pressing the record hotkey twice quickly, to film the zone you went into, always ends the first recording and
  starts a new one. Before, both presses could come between two filmed frames, and the first recording went on.
- After a video couldn't be written, stopping and starting the recording tries again. Before, that zone stayed
  "video cannot be written" until the next start.
- Merging two layouts in the run browser only tries the turns the zone can show, like the automatic grouping.
- A new run that fits several layouts, one of them merged or split by hand, joins the one it fits best. Before, it
  joined the one with the earliest letter, so it could end up in a layout you had split another run out of.
- `data/zones.json`: The Ardura Caravan has no gate to Sandswept Marsh (talking to Asala teleports you to its
  Waypoint).
- An unusable entry in a `layouts.json` changed by hand no longer stops the run browser and the coverage: its run
  counts as not sorted yet.
- A hotkey with two keys, like `ctrl+a+b`, stops the program with a message. Before, only the last key counted.
- The run browser's list has a scrollbar, and a run you split out is shown in its new layout.
- The settings in the `gui` window scroll when they are higher than the screen (1080p at 150% scaling), so Save
  stays on it.

## 1.2.0 - 2026-12-09

- Turned and mirrored copies of a layout are recognised better. The Tab map's world axes show at 38.66 degrees,
  not 39.5. Runs saved earlier keep their layouts until you regroup the zone (delete its `layouts.json`). On the
  saved runs tested, this splits Jungle Ruins into the layouts it really has and merges Deshar from 11 layouts
  into 8.
- The `gui` window and the run browser explain their settings and buttons: rest the mouse on one to see what it
  does.
- With `recorder.manual` on, the analysis only starts when you stop the recording. Going into another zone no
  longer ends the video and starts a new one: the video waits as on a town trip, and the status line says to
  press the record hotkey to end it.
- `run.bat coverage` and the **Coverage** button of the `gui` window show per act how many runs and layouts each
  zone has, which zones have no runs yet, and the chance that the next run of a zone shows a new layout.
- A `config.json` of an older version gets updated at the start: the settings it lacks are added from
  `config.example.json` (so the window of `gui` shows up after updating from 1.0), and settings of the first
  version get their new name. The previous file is kept as `userdata/config.json.old`.
- Everything the program writes now goes into `userdata/` in the project folder instead of loose files and
  folders next to the program: `runs/`, `logs/`, `dataset/`, `videos/`, `trash/`, `learned_exits.json`,
  `zones_suggestions.json` and `config.json.old`. They are moved there at the first start; something
  `userdata/` already has stays, and the log says so. When a file is in use, the program says which and doesn't
  start. A `data_dir` of your own is left alone.
- `meta.json` of a new run names the program version that made it (`analyzer`), so runs of an older analysis can
  be found and redone.
- `"analysis": {"keep_videos": true}` moves analyzed videos to `<video_dir>/kept/` instead of deleting them. A
  video that can't be moved there stays where it is.
- `python -m poe2layout zones` writes what `data/zones.json` lacks to `zones_suggestions.json`: zones you have runs
  or learned gates of, with their zone code and act, and learned gates of zones it already has. A
  `meta.json` it can't read is skipped with a warning.
- `"monitor": 0`, the new default, films the monitor the game is on, and follows the game when it moves to
  another one (a monitor of another size starts a new video). `1`, `2`, ... still pick a monitor. A `config.json`
  from before keeps its `"monitor": 1`; set it to `0` to follow the game.
- When Windows doesn't let the program see every monitor in real pixels (needed to film a whole monitor when the
  monitors are scaled differently, e.g. 100% and 150%), the log says so.
- `browse.bat` (`python -m poe2layout browse`) or the **Runs** button of the `gui` window starts a run browser:
  the saved runs by zone and layout with their pictures and facts. Merge two layouts (it shows how well they fit
  first), split a run out into a new layout, or move a run to `trash` in `data_dir`. Runs changed there get
  `"manual": true` in `layouts.json`, and the automatic grouping keeps them where you put them. The browser and
  a running capture can change `layouts.json` at the same time without undoing each other's changes, and the
  browser is a program of its own, so the capture never waits for it.
- A small icon in a corner of the game's monitor shows whether it's filming: a red dot while filming, white bars while
  paused, a small grey dot otherwise. It's left out of the videos and clicks go through it. `overlay.enabled`
  turns it off, `overlay.corner` moves it.
- A warm tint from a blue-light filter (f.lux, Night Light) is corrected much better: the HUD colours it is measured
  against were off by 4-5%, a mild tint is corrected now too, and the tint is estimated from the video's last minute instead of
  from each frame on its own.
- A recorder error (a video that couldn't be written) no longer stays in the status line after you leave that
  zone.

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
