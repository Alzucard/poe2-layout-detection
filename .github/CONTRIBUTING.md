# Contributing

Thanks for helping. Bug reports and ideas go into the
[issues](https://github.com/Alzucard/poe2-layout-detection/issues); the templates there ask for what's needed.

## Changing the code

1. Set it up and run the tests as described under "Development" in the [README](../README.md#development)
   (Windows or macOS and Python 3.14).
2. Work on a branch made from `dev`, and open the pull request against `dev`. `main` only gets released versions.
3. For a bug, first write a test that fails because of it, then fix it. New behaviour gets a test too.
4. `python -m pytest` and `python -m ruff check .` must pass; GitHub Actions runs both on every pull request.
5. If users notice the change, add a line under "Unreleased" in [CHANGELOG.md](../CHANGELOG.md).

Keep a pull request to one change, and match the style of the code around it.

## The game's Terms of Service

The program reads the game's log file and records the screen; it never touches the game's memory or files, and
it never reads text from the live game (OCR only runs on the recorded videos, afterwards). Changes have to keep
it that way.
