#!/usr/bin/env python
"""
🦇 Points Editor: the new canvas's state handling and geometry (quickjs).

web/bat_point_canvas.js replaces the editor forked from KJNodes. Its pure
helpers are what keep saved workflows and the node in step:

1. readState reads every saved shape: today's points_store, saves that only
   filled coordinates / neg_coordinates, an empty `[{}]` box, junk text.
2. writeState writes the formats the Python node reads, and the node's
   outputs from those widgets are what the editor showed (round trip through
   the real BatPointsEditor).
3. Box hit-testing, dragging (clamped to the plate), point picking and the
   display mapping.

    python tests/verify_points_editor_js.py
"""

import importlib
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def js_context():
    import quickjs
    from _harness import strip_modules
    src = open(os.path.join(PACK, "web", "bat_point_canvas.js"), encoding="utf-8").read()
    ctx = quickjs.Context()
    ctx.eval("function attachZoomControl(){} function markBatWidget(){}")
    ctx.eval(strip_modules(src))
    return ctx


def jcall(ctx, expr):
    return json.loads(ctx.eval(f"JSON.stringify({expr})"))


def main():
    try:
        import quickjs  # noqa: F401
    except ImportError:
        print("SKIP verify_points_editor_js: quickjs is not installed")
        return
    ctx = js_context()

    print("1. reading saved workflows")
    today = {"points_store": json.dumps({"positive": [{"x": 10, "y": 20}], "negative": [{"x": 5, "y": 6}]}),
             "coordinates": json.dumps([{"x": 10, "y": 20}]),
             "neg_coordinates": json.dumps([{"x": 5, "y": 6}]),
             "bbox_store": json.dumps([{"startX": 40, "startY": 30, "endX": 10, "endY": 8}]),
             "bboxes": json.dumps([{"startX": 40, "startY": 30, "endX": 10, "endY": 8}])}
    st = jcall(ctx, f"readState({json.dumps(today)})")
    check("today's save: points, negatives and the box", st == {
        "pos": [{"x": 10, "y": 20}], "neg": [{"x": 5, "y": 6}],
        "box": {"x1": 40, "y1": 30, "x2": 10, "y2": 8}}, st)
    older = {"points_store": "", "coordinates": json.dumps([{"x": 1.5, "y": 2}]),
             "neg_coordinates": "", "bbox_store": "", "bboxes": "[{}]"}
    st = jcall(ctx, f"readState({json.dumps(older)})")
    check("a save with only coordinates (no points_store) still loads its points",
          st == {"pos": [{"x": 1.5, "y": 2}], "neg": [], "box": None}, st)
    junk = {"points_store": "{not json", "coordinates": "nope", "neg_coordinates": None,
            "bbox_store": "[{\"startX\": 3}]", "bboxes": "[]"}
    st = jcall(ctx, f"readState({json.dumps(junk)})")
    check("junk or incomplete values read as empty, without throwing",
          st == {"pos": [], "neg": [], "box": None}, st)

    print("\n2. writing, and the node reading what the editor wrote")
    state = {"pos": [{"x": 12.345, "y": 20}], "neg": [{"x": 50, "y": 40}],
             "box": {"x1": 10, "y1": 8, "x2": 40, "y2": 30}}
    out = jcall(ctx, f"writeState({json.dumps(state)})")
    check("all five state widgets written", sorted(out) == sorted(
        ["points_store", "coordinates", "neg_coordinates", "bbox_store", "bboxes"]), sorted(out))
    back = jcall(ctx, f"readState({json.dumps(out)})")
    check("write then read gives the same state (to 0.01 px)",
          back["box"] == state["box"] and back["neg"] == state["neg"]
          and abs(back["pos"][0]["x"] - 12.35) < 1e-9, back)
    empty = jcall(ctx, "writeState({pos: [], neg: [], box: null})")
    check("no box is written as [{}], as saves always held",
          empty["bboxes"] == "[{}]" and empty["bbox_store"] == "[{}]", empty)

    pkg = types.ModuleType("batpkg")
    pkg.__path__ = [PACK]
    sys.modules["batpkg"] = pkg
    Node = importlib.import_module("batpkg.bat_points_editor").BatPointsEditor
    pos, neg, bbox, mask, crop = Node().pointdata(
        out["points_store"], out["bbox_store"], 64, 48, out["coordinates"],
        out["neg_coordinates"], False, out["bboxes"], "xyxy")
    check("the node's outputs are what the editor showed",
          json.loads(pos) == [{"x": 12, "y": 20}] and json.loads(neg) == [{"x": 50, "y": 40}]
          and [list(b) for b in bbox] == [[10, 8, 40, 30]] and float(mask.sum()) == 30 * 22,
          (pos, neg, bbox, float(mask.sum())))
    # The rewrite also fixes an API prompt's empty bboxes (it used to raise).
    pos, _n, bbox, _m, _c = Node().pointdata("", "", 64, 48, json.dumps([{"x": 1, "y": 1}]),
                                             "", False, "", "xyxy")
    check("bboxes = \"\" reads as no box (an API prompt used to crash the node)", bbox == [], bbox)

    print("\n3. geometry")
    box = {"x1": 10, "y1": 10, "x2": 50, "y2": 40}
    hits = {k: jcall(ctx, f"boxHit({json.dumps(box)}, {x}, {y}, 3)") for k, (x, y) in {
        "nw": (10, 10), "se": (50, 40), "n": (30, 10), "e": (50, 25), "move": (30, 25), "none": (80, 80)}.items()}
    check("box hit: corners, edges, inside, outside",
          hits == {"nw": "nw", "se": "se", "n": "n", "e": "e", "move": "move", "none": None}, hits)
    check("a box drawn backwards hits the same", jcall(
        ctx, "boxHit({x1: 50, y1: 40, x2: 10, y2: 10}, 10, 10, 3)") == "nw")
    moved = jcall(ctx, f"dragBox({json.dumps(box)}, 'move', 1000, -1000, 64, 48)")
    check("moving the box keeps it whole and on the plate",
          moved == {"x1": 24, "y1": 0, "x2": 64, "y2": 30}, moved)
    grown = jcall(ctx, f"dragBox({json.dumps(box)}, 'se', 100, 100, 64, 48)")
    check("resizing a corner stops at the plate's edge",
          grown == {"x1": 10, "y1": 10, "x2": 64, "y2": 48}, grown)
    flipped = jcall(ctx, f"dragBox({json.dumps(box)}, 'w', 60, 0, 64, 48)")
    check("dragging an edge past the other one flips cleanly",
          flipped == {"x1": 50, "y1": 10, "x2": 64, "y2": 40}, flipped)
    pts = [{"x": 0, "y": 0}, {"x": 10, "y": 10}, {"x": 11, "y": 10}]
    check("point picking takes the nearest within reach, -1 when none",
          jcall(ctx, f"pointAt({json.dumps(pts)}, 10.8, 10, 2)") == 2
          and jcall(ctx, f"pointAt({json.dumps(pts)}, 30, 30, 2)") == -1)
    xf = jcall(ctx, "fitTransform(400, 300, 1920, 1080)")
    check("a 1920x1080 plate fits a 400x300 canvas, centred",
          abs(xf["scale"] - 400 / 1920) < 1e-12 and abs(xf["ox"]) < 1e-9
          and abs(xf["oy"] - (300 - 1080 * 400 / 1920) / 2) < 1e-9, xf)
    zx = jcall(ctx, "fitTransform(400, 300, 1920, 1080, 2, 10, -5)")
    check("zoom and pan are display only, on top of the fit",
          abs(zx["scale"] - 2 * 400 / 1920) < 1e-12, zx)

    print("\n4. pictures saved by the old editor (properties.imgData)")
    import quickjs
    from _harness import strip_modules
    src = open(os.path.join(PACK, "web", "bat_points_editor.js"), encoding="utf-8").read()
    fn = src[src.index("export function legacyPicture"):]
    fn = fn[:fn.index("\n}\n") + 3]
    c2 = quickjs.Context()
    c2.eval(strip_modules(fn))
    api = "function(p){ return '/api' + p; }"
    got = jcall(c2, f"legacyPicture({{base64: 'QUJD', type: 'image/jpeg', origWidth: 1920, origHeight: 1080}}, {api})")
    check("an embedded picture is read, with the plate's size",
          got == {"src": "data:image/jpeg;base64,QUJD", "w": 1920, "h": 1080}, got)
    got = jcall(c2, f"legacyPicture({{filename: 'a b.png'}}, {api})")
    check("a temp-file picture is read through /view",
          got == {"src": "/api/view?filename=a%20b.png&type=temp", "w": 0, "h": 0}, got)
    check("nothing, or junk, reads as no picture",
          jcall(c2, f"[legacyPicture(undefined, {api}), legacyPicture('x', {api}), legacyPicture({{}}, {api})]")
          == [None, None, None])

    if _failures:
        print(f"\nFAILED {len(_failures)}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
