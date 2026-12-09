#!/usr/bin/env python
"""
Rotated crops: the editor shows what renders, and Uncrop leaves no seam.

1. **Editor == render.** With `constrain_to_canvas` on, the backend slides a
   rotated rect so its rotated bounding box stays on the plate
   (bat_crop.constrain_rotated_rect). The editors skipped rotated rects, so a
   box dragged off the plate stayed there on the canvas while the output showed
   the slid-in framing, with no outside_fill anywhere (Baptiste, 8 Dec). The
   editors now clamp with web/bat_crop_geom.js; its constrainRotatedXY must give
   the backend's exact top-left, and an Animated Crop keyed off the plate must
   render at that rect.
2. **outside_fill on rotated rects.** With constrain off, the part of a
   rotated rect that lies off the plate is filled (black 0, gray 0.5), and the
   rest is the plate.
3. **No seam after Uncrop.** The rotated paste sampled the crop with zero
   padding, so its colour was already scaled by the edge coverage, then
   blended by that coverage again: base·(1−t) + P·t·t. That darkened the plate
   by up to 25% along the rect's outline (the thin dotted line). A Crop →
   Uncrop round trip of an untouched crop must now leave the plate as it was
   along the border.

    python tests/verify_crop_wysiwyg.py
"""

import importlib
import json
import math
import os
import random
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

_failures = []


def check(label, cond, detail=""):
    if cond:
        print(f"  ok    {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        _failures.append(label)


def load_pack_modules():
    """Import the nodes without the pack __init__ (which needs a live server)."""
    pkg = types.ModuleType("batpkg")
    pkg.__path__ = [PACK]
    sys.modules["batpkg"] = pkg
    return tuple(importlib.import_module(f"batpkg.{m}") for m in (
        "bat_crop", "bat_animated_crop", "bat_uncrop"))


def plate(n, H, W, kind):
    """A (n,H,W,3) plate: a flat 0.8, or a smooth gradient in [0.2, 0.8]."""
    if kind == "flat":
        return torch.full((n, H, W, 3), 0.8)
    ys = torch.linspace(0, 1, H).view(1, H, 1, 1)
    xs = torch.linspace(0, 1, W).view(1, 1, W, 1)
    ch = torch.tensor([0.2, 0.5, 0.8]).view(1, 1, 1, 3)
    return (0.2 + 0.3 * xs + 0.3 * ys * ch).expand(n, H, W, 3).contiguous()


def anim_state(x, y, w, h, angle):
    return json.dumps({"keyframes": {"0": {"x": x, "y": y, "w": w, "h": h, "angle": angle}}})


def border_band(H, W, frame, width=2.0):
    """(H,W) bool: pixels within `width` px of the rotated rect's outline."""
    x, y, w, h, a = frame["x"], frame["y"], frame["w"], frame["h"], frame["angle"]
    cx, cy = x + (w - 1) / 2.0, y + (h - 1) / 2.0
    t = math.radians(a)
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64),
                            torch.arange(W, dtype=torch.float64), indexing="ij")
    u = math.cos(t) * (xs - cx) + math.sin(t) * (ys - cy)
    v = -math.sin(t) * (xs - cx) + math.cos(t) * (ys - cy)
    du = (u.abs() - (w - 1) / 2.0).abs()
    dv = (v.abs() - (h - 1) / 2.0).abs()
    near_u = (du <= width) & (v.abs() <= (h - 1) / 2.0 + width)
    near_v = (dv <= width) & (u.abs() <= (w - 1) / 2.0 + width)
    return near_u | near_v


def test_editor_matches_render(bc, bac):
    print("\n1. editor clamp == render clamp (rotated, constrain on)")
    try:
        import quickjs
    except ImportError:
        print("  skip  JS parity (pip install quickjs)")
        return
    from _harness import strip_modules
    path = os.path.join(PACK, "web", "bat_crop_geom.js")
    check("web/bat_crop_geom.js exists", os.path.exists(path))
    if not os.path.exists(path):
        return
    ctx = quickjs.Context()
    ctx.eval(strip_modules(open(path, encoding="utf-8").read()))

    rng = random.Random(8)
    cases = []
    for _ in range(3000):
        W, H = rng.choice([(320, 180), (1920, 1080), (97, 54), (64, 256)])
        w = rng.randint(1, int(W * 1.3))
        h = rng.randint(1, int(H * 1.3))
        # Integers and .5s (Python rounds halves to even, Math.round doesn't).
        x = rng.randint(-W, 2 * W) + rng.choice([0, 0.5, 0.25])
        y = rng.randint(-H, 2 * H) + rng.choice([0, 0.5, 0.75])
        angle = rng.choice([rng.uniform(-180, 180), -23.3, 45.0, 90.0, 0.5])
        cases.append((x, y, w, h, angle, W, H))
    js = json.loads(ctx.eval(
        "JSON.stringify(" + json.dumps(cases)
        + ".map(c => constrainRotatedXY(...c)))"))
    bad = []
    for c, j in zip(cases, js):
        x, y, w, h, angle, W, H = c
        py = bc.constrain_rotated_rect(int(round(x)), int(round(y)), w, h, angle, W, H)
        if (j["x"], j["y"]) != py:
            bad.append((c, j, py))
    check("constrainRotatedXY == constrain_rotated_rect (3000 cases)", not bad, bad[:3])

    # Baptiste's case: a -23° box keyed mostly off the left of the plate. The
    # editor now draws it where the render puts it.
    H, W = 180, 320
    key = {"x": -150, "y": 20, "w": 120, "h": 112, "angle": -23.3}
    img = plate(1, H, W, "gradient")
    out = bac.BatAnimatedCrop().crop(
        img, anim_state(**key), 8, False, "free", True, "black")["result"]
    rendered = out[1]["frames"][0]
    drawn = json.loads(ctx.eval(
        f"JSON.stringify(constrainRotatedXY({key['x']}, {key['y']}, {key['w']}, "
        f"{key['h']}, {key['angle']}, {W}, {H}))"))
    check("Animated Crop renders the rect the editor draws",
          (rendered["x"], rendered["y"]) == (drawn["x"], drawn["y"]),
          (rendered, drawn))
    check("...which is on the plate (no fill in the output)",
          float(out[0].min()) > 0.1, float(out[0].min()))

    # Straight boxes: the editor slides an overhanging box as the render does.
    # It used to shrink it (x -> W-1, w -> 1): a template box on a smaller
    # plate became a 1-px sliver after the first run.
    rng2 = random.Random(9)
    axis_bad = []
    small = plate(1, 90, 160, "gradient")
    for _ in range(300):
        W, H = 160, 90
        w = 8 * rng2.randint(1, 26)
        h = 8 * rng2.randint(1, 14)
        x = rng2.randint(-200, 300)
        y = rng2.randint(-120, 200)
        js = json.loads(ctx.eval(f"JSON.stringify(constrainAxisRect({x}, {y}, {w}, {h}, {W}, {H}))"))
        res = bc.BatCrop().crop(small, x, y, w, h, 0.0, 8, False, "free", True, "black")
        info = (res["result"] if isinstance(res, dict) else res)[1]
        py = {"x": info["x"], "y": info["y"], "w": info["w"], "h": info["h"]}
        if py != js:
            axis_bad.append(((x, y, w, h), js, py))
    check("constrainAxisRect == the render's straight-box clamp (300 cases)", not axis_bad, axis_bad[:3])
    tpl = json.loads(ctx.eval("JSON.stringify(constrainAxisRect(1400, 40, 512, 256, 1280, 720))"))
    check("template box 1400+512 on a 1280 plate slides to x 768, keeps 512 wide",
          (tpl["x"], tpl["w"]) == (768, 512), tpl)

    # The editors use it for rotated rects (they skipped them before).
    a_src = open(os.path.join(PACK, "web", "bat_animated_crop.js"), encoding="utf-8").read()
    c_src = open(os.path.join(PACK, "web", "bat_crop.js"), encoding="utf-8").read()
    check("Animated Crop editor clamps rotated rects on write and on draw",
          "r = constrainRect(r);" in a_src
          and "return constrainRect(interpolateRect(" in a_src)
    check("Crop editor no longer skips rotated rects in clampRectToImage",
          "constrainRotatedXY(get(\"crop_x\")" in c_src
          and "constrainAxisRect(get(\"crop_x\")" in c_src
          and "rotated: leave alone" not in a_src)


def test_outside_fill(bc, bac):
    print("\n2. outside_fill on a rotated rect off the plate (constrain off)")
    H, W = 180, 320
    img = plate(1, H, W, "gradient")          # >= 0.2 everywhere
    key = {"x": -150, "y": 20, "w": 120, "h": 112, "angle": -23.3}
    for fill, val in (("black", 0.0), ("gray", 0.5)):
        out = bac.BatAnimatedCrop().crop(
            img, anim_state(**key), 8, False, "free", False, fill)["result"]
        crop = out[0][0]
        frame = out[1]["frames"][0]
        check(f"[{fill}] rect not moved", (frame["x"], frame["y"]) == (-150.0, 20.0), frame)
        # Output pixels that sample far off the plate (left of x = -1).
        h, w = crop.shape[:2]
        t = math.radians(frame["angle"])
        ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float64),
                                torch.arange(w, dtype=torch.float64), indexing="ij")
        u, v = xs - (w - 1) / 2.0, ys - (h - 1) / 2.0
        sx = frame["x"] + (w - 1) / 2.0 + math.cos(t) * u - math.sin(t) * v
        off = sx < -1.0
        on = (sx > 1.0) & (sx < W - 2)
        check(f"[{fill}] most of the rect is off the plate", off.float().mean() > 0.5,
              float(off.float().mean()))
        err = float((crop[off] - val).abs().max())
        check(f"[{fill}] off-plate part is {val}", err < 1e-6, err)
        if on.any():
            check(f"[{fill}] on-plate part is the plate", float(crop[on].min()) > 0.19,
                  float(crop[on].min()))

    # Static Crop, same rect.
    out = bc.BatCrop().crop(img, -150, 20, 120, 112, -23.3, 8, False, "free",
                            False, "black")
    res = out["result"] if isinstance(out, dict) else out
    check("Crop (static): off-plate part is black", float(res[0].min()) == 0.0,
          float(res[0].min()))


def roundtrip_static(bc, bu, img, x, y, w, h, angle, feather=0):
    out = bc.BatCrop().crop(img, x, y, w, h, angle, 8, False, "free", True, "black")
    res = out["result"] if isinstance(out, dict) else out
    crop, info = res[0], res[1]
    back = bu.BatUncrop().uncrop(crop, info, "stretch", "bilinear", feather)[0]
    frame = {"x": info["x"], "y": info["y"], "w": info["w"], "h": info["h"],
             "angle": info["angle"]}
    return back, frame


def roundtrip_anim(bac, bu, img, key, feather=0):
    res = bac.BatAnimatedCrop().crop(
        img, anim_state(**key), 8, False, "free", True, "black")["result"]
    back = bu.BatUncrop().uncrop(res[0], res[1], "stretch", "bilinear", feather)[0]
    return back, res[1]["frames"][0]


def test_uncrop_seam(bc, bac, bu):
    print("\n3. Crop → Uncrop of an untouched rotated crop: no seam on the outline")
    H, W = 180, 320
    for kind, tol in (("flat", 1e-5), ("gradient", 0.01)):
        img = plate(2, H, W, kind)
        for name, (back, frame) in (
            ("Crop", roundtrip_static(bc, bu, img, 100, 40, 120, 96, -23.3)),
            ("Animated Crop", roundtrip_anim(
                bac, bu, img, {"x": 100.0, "y": 40.0, "w": 120, "h": 96, "angle": -23.3})),
        ):
            band = border_band(H, W, frame)
            dev = (back - img).abs().amax(dim=-1)          # (n,H,W)
            edge = float(dev[:, band].max())
            check(f"[{kind}] {name}: max deviation on the outline < {tol}",
                  edge < tol, f"{edge:.4f}")
            # A dark line means the outline is LOWER than the plate.
            dark = float((img - back)[:, band].max())
            check(f"[{kind}] {name}: outline not darkened", dark < tol, f"{dark:.4f}")

    # With a feather the edge is meant to blend, but towards the crop's own
    # colour, never towards black: on a flat plate the result stays flat.
    img = plate(1, H, W, "flat")
    back, _ = roundtrip_static(bc, bu, img, 100, 40, 120, 96, 30.0, feather=6)
    err = float((back - img).abs().max())
    check("feathered rotated paste of a flat crop stays flat", err < 1e-5, f"{err:.4f}")

    # A processed crop still replaces the plate inside the rect, and the plate
    # is untouched well outside it.
    img = plate(1, H, W, "flat")
    res = bac.BatAnimatedCrop().crop(
        img, anim_state(100.0, 40.0, 120, 96, -23.3), 8, False, "free", True,
        "black")["result"]
    back, m = bu.BatUncrop().uncrop(torch.full_like(res[0], 0.3), res[1],
                                    "stretch", "bilinear", 0)
    frame = res[1]["frames"][0]
    cx, cy = frame["x"] + (frame["w"] - 1) / 2.0, frame["y"] + (frame["h"] - 1) / 2.0
    check("processed crop lands inside the rect", abs(float(back[0, round(cy), round(cx), 0]) - 0.3) < 1e-6)
    check("plate untouched far outside the rect",
          bool((back[0, 2, 2] == img[0, 2, 2]).all())
          and bool((back[0, H - 3, W - 3] == img[0, H - 3, W - 3]).all()))
    check("mask output unchanged in shape and range",
          tuple(m.shape) == (1, H, W) and float(m.min()) >= 0 and float(m.max()) <= 1)


def main():
    with torch.inference_mode():
        bc, bac, bu = load_pack_modules()
        test_editor_matches_render(bc, bac)
        test_outside_fill(bc, bac)
        test_uncrop_seam(bc, bac, bu)
    if _failures:
        print(f"\nFAILED {len(_failures)}: {_failures}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
