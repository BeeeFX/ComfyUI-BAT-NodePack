#!/usr/bin/env python
"""
Every web/**/*.js file must compile as an ES module.

The other verify scripts strip `import` lines with a regex before handing a
file to quickjs, so a malformed import is simply cut out and never seen. That
is how an import wedged inside another import's `{ ... }` (8d812e0) shipped:
Chrome rejected both segmenter modules ("Unexpected reserved word"), their
extensions never registered, and the nodes showed raw widgets with no editor.

Here each file is compiled as a real module (quickjs `Context.module`). A
SyntaxError fails the check. The relative imports can't be resolved in quickjs
(no ComfyUI to load them from), which raises a ReferenceError AFTER parsing,
and that is fine.

    python tests/verify_web_modules_parse.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)


def main():
    try:
        import quickjs
    except ImportError:
        print("SKIP verify_web_modules_parse: quickjs is not installed (pip install quickjs)")
        sys.exit(0)

    files = []
    for root, _dirs, names in os.walk(os.path.join(PACK, "web")):
        files += [os.path.join(root, n) for n in names if n.endswith(".js")]
    bad = []
    for path in sorted(files):
        src = open(path, encoding="utf-8").read()
        try:
            quickjs.Context().module(src)
        except Exception as e:                    # noqa: BLE001 - classify below
            msg = str(e)
            if msg.startswith("SyntaxError"):
                bad.append(f"{os.path.relpath(path, PACK)}: {msg.splitlines()[0]} "
                           f"({msg.splitlines()[-1].strip()})")
            # ReferenceError "could not load module": parsed fine, imports unresolved.
    rel = len(files)
    if bad:
        print(f"FAIL  {len(bad)} of {rel} web modules don't parse:")
        for b in bad:
            print("   ", b)
        sys.exit(1)
    print(f"ok    all {rel} web/**/*.js files compile as ES modules")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
