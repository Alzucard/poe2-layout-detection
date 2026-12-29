# PoE2 Layout Capture

[![release](https://img.shields.io/github/v/release/Alzucard/poe2-layout-detection)](https://github.com/Alzucard/poe2-layout-detection/releases)
[![downloads](https://img.shields.io/github/downloads/Alzucard/poe2-layout-detection/total)](https://github.com/Alzucard/poe2-layout-detection/releases)
[![game](https://img.shields.io/badge/game-Path%20of%20Exile%202-8b0000)](https://pathofexile2.com)
[![python](https://img.shields.io/badge/python-3.14-blue)](https://www.python.org/downloads/)
![platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-blue)
[![tests](https://github.com/Alzucard/poe2-layout-detection/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Alzucard/poe2-layout-detection/actions/workflows/tests.yml)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![license](https://img.shields.io/github/license/Alzucard/poe2-layout-detection)](LICENSE)
[![issues](https://img.shields.io/github/issues/Alzucard/poe2-layout-detection)](https://github.com/Alzucard/poe2-layout-detection/issues)

Records Path of Exile 2 zones while you play: the **layout** of the zone (from the Tab map), the **route you
walked** and the **labels** shown on the map (Checkpoint, Waypoint, gates, bosses, ...). Each zone instance is
saved as one run, and runs of the same zone are grouped into layouts.

It only records the screen and reads the game's own log file (`Client.txt`). It never touches game memory, and
it never runs OCR on the live game: text is only read from the recorded videos, after the zone is finished.

## Start

```
run.bat            capture while you play
analyze.bat        only analyze the videos left in the video folder
run.bat coverage   show which zones need runs (see "Coverage" below)
browse.bat         look through the saved runs and fix how they are grouped into layouts
```

On macOS there are no `.bat` files; use the package directly (Python 3.14):

```
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m poe2layout            # capture; also analyze, zones, coverage and browse, like on Windows
```

### macOS

- The terminal (and Python) that starts the capture needs the **Screen Recording** permission (System Settings >
  Privacy & Security > Screen Recording). As on Windows, the screen is only filmed while the game is the frontmost
  app: Path of Exile 2 under CrossOver (it runs as `PathOfExileSteam.exe`, window "Path of Exile 2") or the mac client.
  If your install shows another name, set the environment variable `POE2_LAYOUT_GAME_WINDOW` to a comma-separated list
  of names to match against the app's name, its program file and its window titles (case doesn't matter).
- The global hotkeys need the **Accessibility** permission (System Settings > Privacy & Security > Accessibility).
  Without it the capture still runs and the status line says why the hotkeys don't work, like a key another program
  took on Windows.
- The recording icon (`overlay`) is Windows-only and skipped on macOS (the log warns once); the rest works as on
  Windows.
- The map labels are read with the macOS Vision framework, from the recorded videos only (as on Windows, never from
  the live game).
- `Client.txt` is found automatically in the Steam libraries listed in
  `~/Library/Application Support/Steam/steamapps/libraryfolders.vdf` (a library on another drive included), in the
  Windows Steam of each CrossOver bottle (Path of Exile 2 under CrossOver keeps its Steam there; `Z:\` in its library
  list is the Mac's `/`), and in `~/Library/Application Support/Path of Exile 2/logs/Client.txt` and
  `~/Documents/My Games/Path of Exile 2/logs/Client.txt`; or set `client_log` in `config.json`.
- Tcl/Tk is needed for the `gui` window, the run browser and the coverage window (`brew install python-tk@3.14` with
  Homebrew's Python); without it the capture runs without the window.

The first start on Windows creates `.venv` (Python 3.14) and installs `requirements.txt`; when `requirements.txt`
changes, the next start installs it again. Play in **Windowed Fullscreen** and keep the **Tab map** open while you
explore, without changing the Tab map's zoom: runs filmed at another zoom never match the layouts of
earlier runs. Turn off blue-light filters (f.lux, Windows Night Light) while filming: their warm tint can hide most
of the blue map outline. A line in the console shows the zone, how much has been filmed and how far the
analysis is.

Nothing is filmed until you press **ctrl+alt+r** (`hotkeys.record`), and pressing it again ends the recording
and hands the video to the analysis. One recording films one zone instance: when you go into another zone, its
video waits (like a town trip) and goes on if you come back, and that zone isn't filmed. To film it, press
ctrl+alt+r twice there: the first ends the recording, the second starts a new one. To film every zone you enter
automatically instead, set `"recorder": {"manual": false}`.

**ctrl+alt+p** (`hotkeys.pause`) pauses filming without ending the video, and pressing it again goes on with the
same video. The analysis treats the pause like a town trip and finds your position again afterwards.

A small icon in the top left corner of the game shows whether it's filming: a red dot while filming, white bars
while paused, and a small grey dot otherwise (recording off, in town, no zone). It flashes a ring for a second
when that changes, and it's only there while the game is in front. Clicks go through it, and it's left out of the
videos (on Windows older than 10 2004 it can't be; it then sits outside the part of the screen the analysis reads).
Set `overlay.corner` to move it, or `"overlay": {"enabled": false}` to turn it off. It needs Tcl/Tk like the window
below. It is Windows-only: on macOS it is skipped with a warning in the log and the capture runs without it.

Stop with **Ctrl+C** in the console or **ctrl+alt+q** (works while the game has focus). The zone you are in and
any videos still waiting are analyzed before the program exits; press Ctrl+C again to skip that. Videos that were
not analyzed stay in the video folder and are analyzed on the next start. Only one capture can run at a time.

With `"gui": true` in `config.json`, a window is open during the capture: **Record**, **Pause** and **Quit**
buttons that do the same as the hotkeys (closing the window is Quit too), the status line, and all settings.
Rest the mouse on a setting or a button to see what it does (in the run browser too).
Save writes the settings you changed to `config.json`; they are used from the next start on. Closing the window
while the last videos are analyzed leaves them for the next start, like a second Ctrl+C. While a folder picker
(**...**) is open the capture goes on, but Quit only takes effect once you close the picker. The window needs Tcl/Tk,
which the Python installer includes unless you untick it; without it, the capture runs without the window.

`browse.bat` (`python -m poe2layout browse`, or the **Runs** button of the `gui` window) starts the run browser: the
zones, their layouts and their runs. A selected run shows its labels, path, map and floors pictures and what
`meta.json` says about it. When the grouping is wrong you can fix it there:

- **Merge 2 layouts**: select two layouts of one zone (Ctrl+click) and move the runs of the later one into the
  earlier one. How they are turned against each other comes from comparing the first run of each. Before anything
  is written you see both maps on top of each other (blue: the layout's run, orange: the other one, white: walls
  both have), how well they fit and which turn was found. A red line warns you when the maps don't look like one
  layout (then the turn may be wrong too).
- **Move run**: select a run and another layout of its zone (Ctrl+click) and move just that run there. You see both
  maps first, like for a merge.
- **Split run out**: the selected run gets a new layout of its own.
- **Regroup zone**: sorts all runs of the selected zone again by the rules of this version, for example after an
  update changed them. Comparing the maps can take minutes; you see how far it is, and then what would change before
  anything is written. Layouts keep their letters where they stay the same, and runs placed by hand aren't touched.
- **Delete run**: moves the run's folder to `trash/<Zone>/` in `data_dir` (not in `runs/`, so it never gets
  shared with the runs), after asking. Empty that folder yourself.

The browser is a program of its own, so it works whether a capture is running or not, and the capture never waits
for it (the **Runs** button starts it the same way, and doesn't start a second one while it's open). After a merge, a move or a
split, all runs of the layouts you changed count as placed by hand and keep their place: the automatic grouping never
joins a layout holding such a run to another one, and a run saved again with a bigger map stays where you put it. A
new run that fits several layouts, one of them with such a run, joins the one it fits best.

## Settings

Copy `config.example.json` to `config.json` and change what you need. `config.json` is your own file and is not
in git. Unknown keys are reported in the log, wrong values stop the program with a message.

At every start, settings that `config.json` lacks are added to it from `config.example.json` (so new settings
show up after an update, like `gui`), and settings of older versions get their new name. The previous file is kept
as `userdata/config.json.old`. To turn something off, set it (`"gui": false`) instead of deleting it: a deleted setting
comes back on the next start.

| Key | Default | Meaning |
|-----|---------|---------|
| `monitor` | `0` | monitor to film: `0` = the one the game is on (it follows the game to another monitor), `1` = main, `2` = the next, ... |
| `client_log` | found automatically | path to `Path of Exile 2/logs/Client.txt` |
| `poll_interval` | `0.4` | seconds between reads of the game log |
| `data_dir` | `userdata` in the project folder | where `runs/`, `logs/`, `dataset/`, `videos/`, `trash/`, `learned_exits.json` and `zones_suggestions.json` go (`runs_dir` and `recorder.video_dir` can point elsewhere) |
| `runs_dir` | `runs` | where the runs are saved (relative paths are inside `data_dir`) |
| `log_level` | `INFO` | `DEBUG` logs every frame decision of the map stitching |
| `debug_snapshots` | `false` | save frame + outline to `logs/snapshots` when tracking gets lost |
| `gui` | `false` | show a window with buttons, the status line and the settings during the capture (see above) |
| `hotkeys.quit` | `ctrl+alt+q` | hotkey that stops the capture (letters, digits, F1-F24) |
| `hotkeys.record` | `ctrl+alt+r` | hotkey that starts and stops filming (unless `recorder.manual` is `false`) |
| `hotkeys.pause` | `ctrl+alt+p` | hotkey that pauses filming and goes on with the same video |
| `recorder.fps` | `2` | frames filmed per second |
| `recorder.video_dir` | `videos` | zone videos waiting for analysis (relative paths are inside `data_dir`) |
| `recorder.video_codec` | `HFYU` | `HFYU` (fast to write) or `FFV1` (about 20% smaller, slower) |
| `recorder.min_free_gb` | `20` | filming pauses when the video disk has less free space than this |
| `recorder.manual` | `true` | only film between presses of `hotkeys.record`; `false` films every zone you enter, which might be against the game's Terms of Service |
| `analysis.ocr_every` | `1.0` | seconds of video between label reads |
| `analysis.keep_instances` | `2` | analyzed instances kept in memory, so coming back to one continues its map |
| `analysis.keep_videos` | `false` | move analyzed videos (with their visit file) to `<video_dir>/kept/` instead of deleting them, e.g. to analyze them again later; move one back to the video folder to do that |
| `analysis.map_area` | built in | screen polygon the Tab map is read from (screen fractions) |
| `training_frames.enabled` | `false` | keep raw frames of the zone videos for training (see below) |
| `training_frames.every` | `4.0` | seconds of video between kept frames |
| `training_frames.max_mb` | `3000` | stop keeping frames above this |
| `training_frames.jpeg_quality` | `95` | |
| `overlay.enabled` | `true` | show the recording icon over the game (Windows only; skipped on macOS) |
| `overlay.corner` | `top_left` | where the icon is: `top_left`, `top_right`, `bottom_left` or `bottom_right` |

The log is written to `userdata/logs/capture.log` (5 MB, the last 5 kept). The status line is only shown in the console.

## What happens

1. **Zone detection** (`detector.py`, `gamelog.py`): zone changes come from `Client.txt`: the zone name, the
   game's zone code and the seed. Zone code + seed identify the **instance**, so going back through a portal
   continues the same map: a trip to town only pauses the zone's video, and the zone counts as finished once
   you enter a different one.
2. **Filming** (`recorder.py`): twice a second the screen is written to a lossless video of this zone visit,
   only while the game is in front, on the monitor it is on (or the one `monitor` in `config.json` picks); towns
   and hideouts are not filmed. Next to it a `.jsonl` file (the visit file) holds the zone, the instance, the zone
   you came from and each frame's time.
   Lossless because ordinary video compression wipes out much of the thin blue map outline. That costs disk
   space while the zone is played (roughly 5 MB per frame at 1440p, so 10 minutes are about 6 GB).
3. **Analysis** (`analyzer.py`): when you end the video, the finished video is analyzed in the background,
   one video after another:
   - **Layout**: the blue outline of the Tab map in every frame (`outline.py`) is stitched into one map of the
     zone (`stitcher.py`).
   - **Route**: the position on that map in every frame: the middle of the screen, or of the part still
     visible when a side panel (inventory, skills, market) is open - the game moves the view sideways then.
     The open panel itself is not read as map.
   - **Labels** (`labels.py`): about once a second (video time) the map labels are read with the system OCR (Windows
     OCR, or Vision on macOS) and matched against the zone's names: Checkpoint, Waypoint, its gates and points of
     interest from `data/zones.json`, the gate of the zone you came from, and gates learned while you play (see below).
     Only small text counts: the same names in big letters (name plates at the gates and checkpoints themselves,
     the banner when you enter a place) aren't part of the Tab map.
     A label counts once it has been read at the same spot several times. Text that stays at one spot on the
     screen while you walk, in the quest tracker for example, gets left out. 
4. **Saving** (`library.py`): the run is saved, sorted into a layout (`layouts.py`), and the video is deleted (or moved to
   `<video_dir>/kept/` with `analysis.keep_videos`).
   A video whose analysis fails, or of which less than half the frames in its visit file can be read (a
   crash while filming), is moved to `<video_dir>/failed/` so it isn't retried on every start.

### Zones not in `data/zones.json`

New zones work without any setup: the zone name is taken from the game log, and the map, route and layouts
don't depend on zone data. Only the labels need names to look for. When the gate named after the zone you came
from is read at the entrance (so you really walked through it, not a waypoint or portal), both zones are noted
as each other's gate in `learned_exits.json`, and their gate labels are read from then on. Points of interest
(bosses, quest spots) of unknown zones are not recognised until they are added to `data/zones.json`.

`python -m poe2layout zones` lists what to add: zones that have runs or learned gates but no entry in
`data/zones.json` (with the zone code and act from a saved run, where there is one), and learned gates of zones it
already has. It writes them to `zones_suggestions.json` in the data folder, to copy into `data/zones.json` by hand.

## Output

Runs saved so far are shared in [poe2-layout-runs](https://github.com/Alzucard/poe2-layout-runs) (MIT-0).

Everything the program writes goes into `userdata/` in the project folder (or `data_dir`); only `config.json`
stays at the top. What an older version left in the project folder is moved there at the next start.

```
runs/<Zone>/<instance id>/        e.g. runs/Clearfell/G1_2_1628456714
    map.png          the stitched layout (white = walls/outline), without scraps outside the outer wall
    meta.json        see below
    path.png         the route drawn on the map, for looking at; gaps where it isn't known (teleports, frames
                     the map couldn't be placed for a few seconds)
    labels.png       the labels on the map, one colour per name, green ring = entrance
    map_floor2.png   zones with several floors (Temple of Kopec): the other floors, in the order reached,
    path_floor2.png  each with its own route and labels picture
    labels_floor2.png
    floors.png       ... and all floors stacked, the first at the bottom
runs/<Zone>/layouts.json   instance id -> layout letter, orientation, mirrored (and manual)
trash/<Zone>/              runs deleted in the run browser (in data_dir, next to runs/)
```

A run of Clearfell, as saved:

| `map.png` | `path.png` | `labels.png` |
|---|---|---|
| ![map.png of a Clearfell run](docs/images/clearfell_map.webp) | ![path.png of the same run](docs/images/clearfell_path.webp) | ![labels.png of the same run](docs/images/clearfell_labels.webp) |

The route goes from blue (where the map began) to red (where you left), and the green dot is the entrance.
The labels show the zone's gates (Clearfell Encampment, The Grelwood), its points of interest and the
Checkpoints.

Run folders are named by the **instance id** (zone code + seed), which never changes. Which layout a run belongs
to is kept only in `layouts.json`, because layouts can merge when a later run shows that two of them are one:

```
"G1_3_1608916677": {"layout": "A", "orientation": "flip_h", "mirrored": true}
```

`"manual": true` marks a run whose layout you changed in the run browser (merge, move or split). To sort a zone's
runs again, use **Regroup zone** there. Deleting `layouts.json` does it too, the next time a run of the zone is
analysed, but also forgets what you sorted by hand.

`meta.json` (`"version": 2`):

| Key | Meaning |
|-----|---------|
| `zone`, `instance`, `zone_code`, `seed` | which zone and instance |
| `analyzer` | the program version that made the run, so runs of an older analysis can be found and redone (missing in runs saved before 1.2.0) |
| `came_from` | the zone you were in before |
| `game_version` | the game's version when you played the run (like `0.5.5h`), from the game log; null when the log didn't say (missing in runs saved before 1.3.0) |
| `scale`, `frames` | map pixels per screen pixel, frames placed on the map |
| `screen` | `[width, height]` of the filmed screen; to compare runs filmed at different sizes, each map is scaled to the size it has on a 1440 px high screen (the Tab map grows with the screen's height; a wider screen only shows more of it). Missing in runs saved before it was recorded: those count as 1440 px high |
| `first_point` | where the map began (a few seconds after you came in) |
| `entrance` | where you came in (the gate or Waypoint label near the first point) |
| `labels` | every label read: `text`, `x`, `y`, `hits` (times read), `looks` (reads that had its spot on screen) |
| `path` | the route, thinned to at most ~300 points |
| `path_t` | tick of each `path` point: one per filmed frame, more across a gap in the video; a bigger step than usual means time without a position (missing in runs saved before it was kept) |
| `other_floors` | floors 2, 3, ...: `map` (file name), `frames`, `labels`, `path`, `path_t` in pixels of that floor's map |

Coordinates are pixels of `map.png`.

### Coverage

`run.bat coverage` (or the **Coverage** button of the `gui` window) lists per act how many runs and layouts each
zone has. It only reads the runs, so it works while a capture runs. Without Tcl/Tk it prints the same table in the
console. Zones without runs say "needs runs"; towns are left out, and zones with runs that aren't in
`data/zones.json` are listed under "Other".

"Next run new layout" is the share of runs whose layout was seen only once (the Good-Turing estimate): with 10
runs in 6 layouts, 4 of them seen once, the next run is a new layout with a chance of about 40%. Near 0% the zone
probably has all its layouts. With fewer than 3 runs sorted into layouts it says "too few runs to tell".

### Zones with several floors

Some zones (Temple of Kopec) have floors that the game log doesn't mention: the stairs only fade the screen to
black, then the Tab map shows the next floor. A black screen ends the current map piece; when the map after it
never fits the earlier one, it is another floor, and every floor with at least 30 frames is saved. A teleport
on the same floor (checkpoint) also fades to black, but its map is put back together with the rest. Only the
first floor (`map.png`, where you came in) is used for grouping runs into layouts.

A run of Temple of Kopec with two floors:

| | `map` | `path` | `labels` |
|---|---|---|---|
| Floor 1 | ![map.png of a Temple of Kopec run](docs/images/kopec_map.png) | ![path.png](docs/images/kopec_path.png) | ![labels.png](docs/images/kopec_labels.png) |
| Floor 2 | ![map_floor2.png](docs/images/kopec_map_floor2.png) | ![path_floor2.png](docs/images/kopec_path_floor2.png) | ![labels_floor2.png](docs/images/kopec_labels_floor2.png) |

On floor 2 the green dot is where you arrived from the stairs. `floors.png` shows both floors stacked:

<img src="docs/images/kopec_floors.webp" alt="floors.png of the same run" width="400">

Runs are grouped into layouts by comparing their maps, also mirrored and rotated (the game shows some layouts
flipped). Two runs count as the same layout only when their outlines agree and their overall shapes overlap
too: zones built from shared pieces (a town, reused rooms) otherwise match on one common part. `orientation`
says how a run's map is turned against the first run of its layout:

| Orientation | Meaning | Mirrored |
|-------------|---------|----------|
| `id` | same way round | no |
| `flip_h` | mirrored left-right | yes |
| `flip_v` | mirrored top-bottom | yes |
| `rot180` | turned 180° | no |
| `rot90` / `rot270` | turned a quarter (in the game world) | no |
| `diag` / `anti_diag` | mirrored along a diagonal (in the game world) | yes |

The Tab map squashes the ground vertically, so quarter turns and diagonal mirrors are not plain image
rotations.

Some zones never turn or mirror their maps. `"orientations"` in a zone's entry in `data/zones.json` says so, and
only those turns are tried when its runs are compared: `"upright"` (never turned: Clearfell, Temple of Kopec, ...)
or `"turns"` (turned, never mirrored: Jungle Ruins). Zones without it are tried in all 8 orientations. The values
come from the game's zone data (as published by RePoE). That way a mirror image of another layout can't pass as
the same layout.

## Training data (optional)

With `training_frames.enabled`, the analysis keeps a raw frame of the zone video in
`dataset/<Zone>/<instance id>/` every `training_frames.every` seconds, up to `training_frames.max_mb`, with
`frames.jsonl` describing each frame (map position, stitching result).

## Words used in the code

| Word | Meaning |
|------|---------|
| zone | an area of the game, by name ("Clearfell") |
| zone code | the game's code for it ("G1_2") |
| instance | one generated copy of a zone: zone code + seed, id `G1_2_1628456714` |
| visit | one stay in an instance, filmed as one video (a trip to town pauses it) |
| run | the saved result of an instance: `runs/<zone>/<instance id>/` |
| label | a name shown on the Tab map (Waypoint, a gate, a boss) |
| gate | a passage to another zone; its label is that zone's name |
| piece | part of a map the stitcher could not yet connect to the rest |
| layout | runs whose maps are the same zone layout (letters A, B, ...) |

## Development

On Windows:

```
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```

On macOS:

```
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

The code is the `poe2layout` package (`python -m poe2layout [capture|analyze|zones|coverage|browse]`); the tests in
`tests/` use synthetic maps and a few real frames (`tests/frames/`), and need neither the game nor a screen to film.
The Windows and macOS tests use their platform's OCR and window calls; the parts only Windows has (the recording icon,
Win32 calls) are skipped elsewhere with a reason. They run in up to 8 processes at once (pytest-xdist; more don't make
it faster, as the stitching tests compete for memory then); `-n 0` runs them one after another, which is quicker for a
single test file. GitHub Actions runs the tests and ruff on Windows and macOS on every push to `main` and `dev` and on
every pull request (`.github/workflows/tests.yml`), and Dependabot opens a pull request to `dev` once a month when the
pinned packages or actions have new versions. How to contribute: [CONTRIBUTING.md](.github/CONTRIBUTING.md).

### Releases

Versions follow [SemVer](https://semver.org) (`MAJOR.MINOR.PATCH`), and [CHANGELOG.md](CHANGELOG.md) lists what
changed in each one. Work happens on `dev`; `main` only gets released versions. To release:

1. On `dev`: set the new version in `poe2layout/__init__.py` and `pyproject.toml`, rename "Unreleased" in the
   changelog to the version and date, and commit.
2. Fast-forward `main` to `dev` and push both.
3. Tag it and publish the release with the changelog text:
   `git tag -a v1.1.0 -m "Release 1.1.0"`, `git push origin v1.1.0`, `gh release create v1.1.0 --notes "..."`.

A published tag is never moved or reused: anything that changes after a release goes into the next version.

## License

MIT, see [LICENSE](LICENSE). You can use, change and share the code freely, as long as you keep the
copyright notice and credit.
