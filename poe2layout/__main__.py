"""python -m poe2layout            film zones while you play (game in Windowed Fullscreen)
python -m poe2layout analyze    analyze the videos left in the video folder, then exit
python -m poe2layout zones      write what data/zones.json lacks (from your runs) to zones_suggestions.json
python -m poe2layout coverage   show how many runs and layouts each zone has
python -m poe2layout browse     look through the saved runs and fix their grouping into layouts"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .app import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m poe2layout", description="PoE2 layout capture")
    parser.add_argument("--version", action="version", version=f"poe2layout {__version__}")
    parser.add_argument("command", nargs="?", choices=("capture", "analyze", "zones", "coverage", "browse"),
                        default="capture")
    # browse only: the capture's folders, when its Runs button starts the browser
    parser.add_argument("--runs-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--trash-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    command = args.command
    if command == "browse":                  # a program of its own: no log file, and it may run beside the capture
        from .browse import main as browse
        sys.exit(browse(args.runs_dir, args.trash_dir))
    sys.exit(main(command))
