#!/usr/bin/env python
"""
No KJNodes-derived editor code is left in the pack.

The Points Editor began as a fork of KJNodes (GPL-3.0) while this pack is MIT.
It was rewritten (docs/points-editor-spec.md) and the forked files deleted.
This keeps it that way: the forked folder must not come back, and no shipped
file may carry the fork's headers.

    python tests/verify_no_fork_code.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

# Phrases the forked files opened with.
FORK_MARKERS = (
    "Self-contained fork of KJNodes",
    "Self-contained subset of KJNodes",
    "forked copy of KJNodes",
    "Fork of KJNodes' Points Editor",
)


def main():
    failures = []
    if os.path.isdir(os.path.join(PACK, "web", "bat_points_editor")):
        failures.append("web/bat_points_editor/ (the forked editor) is back")
    for root, dirs, files in os.walk(PACK):
        dirs[:] = [d for d in dirs if d not in (".git", "tests", "docs", "__pycache__", "node_modules")]
        for f in files:
            if not f.endswith((".py", ".js")):
                continue
            path = os.path.join(root, f)
            text = open(path, encoding="utf-8", errors="replace").read()
            for m in FORK_MARKERS:
                if m in text:
                    failures.append(f"{os.path.relpath(path, PACK)}: '{m}'")
    for f in failures:
        print(f"  FAIL  {f}")
    if failures:
        sys.exit(1)
    print("  ok    no forked editor folder, no fork headers in shipped code")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
