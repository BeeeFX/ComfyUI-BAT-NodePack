#!/usr/bin/env python
"""
🦇 Frame Picker's virtual contact sheet (web/bat_frame_picker.js), under
quickjs: the layout maths that decides which cells exist, and the frame
labels. The point of the virtual grid is that a 20k-frame sequence builds
only the rows in view, so that is pinned here.

    python tests/verify_frame_picker_grid.py
"""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def main():
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    from _harness import auto_stub_js, strip_modules
    src = open(os.path.join(PACK, "web", "bat_frame_picker.js"), encoding="utf-8").read()
    ctx = quickjs.Context()
    # The whole module evaluates (a syntax check), with its imports stubbed
    # and registerExtension a no-op.
    ctx.eval(auto_stub_js(src) + "var app = { registerExtension() {} }; var api = { apiURL: (u) => u };")
    ctx.eval(strip_modules(src))

    def win(**kw):
        args = {"width": 420, "cellMin": 96, "frames": 20000, "scrollTop": 0, "viewH": 280}
        args.update(kw)
        import json
        return json.loads(ctx.eval(f"JSON.stringify(gridWindow({json.dumps(args)}))"))

    print("\nlayout")
    w = win()
    # 420 - 2*8 padding = 404 px: four 96 px cells + three 6 px gaps fit.
    check("420px at 96px cells: 4 columns filling the width",
          w["cols"] == 4 and abs(4 * w["cellW"] + 3 * 6 + 16 - 420) < 1e-6, str(w))
    check("cells are 4:3", abs(w["cellH"] - w["cellW"] * 0.75) < 1e-9)
    check("the sheet is as tall as every row", abs(w["total"] - (16 + w["rows"] * w["rowH"] - 6)) < 1e-6
          and w["rows"] == 5000)

    print("\nonly the rows in view are built")
    # In view: ceil(280 / rowH) rows, +2 when the view straddles row edges,
    # plus 2 buffer rows either side.
    cap = w["cols"] * (math.ceil(280 / w["rowH"]) + 2 + 4)
    built = w["last"] - w["first"] + 1
    check("20,000 frames at the top: a few rows of cells, not 20,000", 0 < built <= cap, f"{built} > {cap}")
    mid = win(scrollTop=w["rowH"] * 3750)
    check("scrolled to row 3750: the cells around frame 15000",
          mid["first"] <= 15000 <= mid["last"] and mid["last"] - mid["first"] + 1 <= cap, str(mid))
    end = win(scrollTop=w["total"] - 280)
    check("at the bottom: ends on the last frame", end["last"] == 19999, str(end))
    check("a 5-frame clip builds all 5", (lambda x: (x["first"], x["last"]))(win(frames=5)) == (0, 4))
    check("no frames: nothing to build, no height", (lambda x: (x["last"], x["total"]))(win(frames=0)) == (-1, 0))
    check("a hidden (0-wide) grid still lays out one column", win(width=0)["cols"] == 1)
    check("bigger cells, fewer columns", win(cellMin=200)["cols"] == 1 and win(cellMin=48)["cols"] == 7)

    print("\nframe labels")
    check("a sequence from 1001: cell 0 says 1001",
          ctx.eval("frameLabel({first: 1001, numbers: null}, 0)") == 1001)
    check("a sequence with holes uses the file numbers",
          ctx.eval("frameLabel({first: 1001, numbers: [1001, 1002, 1005]}, 2)") == 1005)
    check("a video: the index", ctx.eval("frameLabel({first: 0, numbers: null}, 7)") == 7)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
