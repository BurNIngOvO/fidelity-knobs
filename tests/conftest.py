"""Shared pytest configuration (code audit 2026-09-24, D-09 / MG-16).

The scripts under src/ no longer rewrap sys.stdout at import time, so the console encoding is
whatever the terminal provides. Several scripts print non-ASCII characters (arrows, plus-minus,
Greek letters); under ``--capture=no`` on a non-UTF-8 Windows console those prints would raise
UnicodeEncodeError inside the tests. ``reconfigure`` keeps the stream objects, so pytest's own
capture is unaffected in the default mode.
"""
import sys


def pytest_sessionstart(session):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
