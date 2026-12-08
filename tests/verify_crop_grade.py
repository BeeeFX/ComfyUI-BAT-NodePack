#!/usr/bin/env python
"""
Regression checks for the crop / uncrop / grade fixes of 2026-09-23.

Each block pins one bug that shipped, measured the way it was found:

1. **Rotated crops sat half a pixel off.** The sampling grid centred the rect
   at x + w/2 (edge space) while align_corners=True puts pixel INDEX k at k,
   so a rotated Crop→Uncrop round trip landed 0.5–0.7px away from where it
   started. Measured on a ramp, where a shift reads straight off the values.
2. **Animated Crop rounded the rotated per-frame x/y**, but Uncrop pasted at
   the float — the paste jittered ±0.5px frame to frame on a slow move.
3. **Animated Crop resampled a constant rect on every frame** when the first
   key wasn't a multiple of snap_to (the editor's own 960×540 seed on 1080p).
4. **Uncrop clamped the whole composite to [0,1]** — an EXR lost every
   highlight, even outside the rect.
5. **Uncrop feathered edges lying on the frame border**, fading the
   processed crop back to the plate at the image edge.
6. **clamp_black was decorative**: negatives were zeroed before the gamma.
7. **Grade maths**: the fused in-place form must match the old step-by-step
   one, and a mask batch that is neither 1 nor N must not crash.
8. **Preview stride** capped nothing under 480 frames (n // 240).

Round 2 (2026-09-23):

9.  **Grade vs Nuke**: `lift_mode` "nuke" is Foundry's formula, "legacy" the
    old one; the JS preview's coefficients match the Python, and a workflow
    saved before the widget existed is recognised on load — including the
    trailing "" BAT DOM widgets serialise, which sits exactly where lift_mode
    now does.
10. **Animated Grade easing**: the Python render and the JS preview resolve
    the same values mid-segment, and the run-grouping still matches a
    frame-by-frame reference.
11. **Uncrop lanczos** keeps HDR, and stays within ~2/255 of core's on SDR.
12. **Preview sidecar**: Crop / Grade / Animated Grade return a token.

Plus source-level pins for the JS halves that can't run headless here.

    python tests/verify_crop_grade.py
"""

import importlib
import json
import math
import os
import re
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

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
    global load_ui
    load_ui = importlib.import_module("batpkg.bat_ui_ref").load_ui
    return tuple(importlib.import_module(f"batpkg.{m}") for m in (
        "bat_crop", "bat_uncrop", "bat_animated_crop",
        "bat_grade", "bat_animated_grade"))


# Resolves a stashed `ui` (bat_ui_ref.py) back to the dict it stands for.
load_ui = None


def ramp(H, W, n=1):
    """R = x/W, G = y/H: any sub-pixel shift reads straight off the values."""
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                            torch.arange(W, dtype=torch.float32), indexing="ij")
    img = torch.stack([xs / W, ys / H, torch.zeros_like(xs)], -1).unsqueeze(0)
    return img.repeat(n, 1, 1, 1)


def mean_shift(back, plate, mask, W, H):
    inside = mask > 0.999
    dx = ((back[..., 0] - plate[..., 0])[inside] * W).mean().item()
    dy = ((back[..., 1] - plate[..., 1])[inside] * H).mean().item()
    return dx, dy


# ─── 1. rotated round trip ───────────────────────────────────────────────────

def test_rotated_round_trip(bc, bu):
    print("\nrotated Crop→Uncrop lands where it started")
    H, W = 128, 160
    img = ramp(H, W)
    crop, unc = bc.BatCrop(), bu.BatUncrop()
    for ang in (5.0, 30.0, 90.0):
        o, info, _, _ = crop.crop(img, 40, 30, 64, 48, ang, 1, False, "free",
                                  False, "black")["result"]
        back, m = unc.uncrop(o, info, "stretch", "bilinear", 0)
        dx, dy = mean_shift(back[0], img[0], m[0], W, H)
        check(f"{ang:g}° round-trip shift < 0.01px", abs(dx) < 0.01 and abs(dy) < 0.01,
              f"({dx:+.3f}, {dy:+.3f})")
    # Just past the 1e-3 rotation threshold the rotated path must agree with
    # the exact axis-aligned slice (it used to be a +0.5px bilinear blend).
    rot = bc._rotated_crop(img, 10, 8, 32, 24, 0.0011)
    exact = img[:, 8:32, 10:42, :]
    check("near-0° rotated crop == exact slice",
          (rot - exact).abs().max().item() < 1e-3,
          f"max|d|={(rot - exact).abs().max().item():.4f}")
    rm = bc._rotated_rect_mask(H, W, 10 + 31 / 2, 8 + 23 / 2, 32, 24, 0.0, 1,
                               "cpu", torch.float32)
    check("axis rect_mask covers exactly w*h pixels", int(rm.sum()) == 32 * 24,
          f"{int(rm.sum())}")


# ─── 2 + 3. animated crop ────────────────────────────────────────────────────

def test_animated_crop(bu, bac):
    print("\nanimated crop")
    H, W = 96, 128
    img = ramp(H, W, 3)
    state = {"keyframes": {
        "0": {"x": 30, "y": 20, "w": 48, "h": 32, "angle": 10.0},
        "2": {"x": 31, "y": 20, "w": 48, "h": 32, "angle": 10.0}}}
    o, info, _, _ = bac.BatAnimatedCrop().crop(
        img, json.dumps(state), 8, False, "free", False, "black")["result"]
    back, m = bu.BatUncrop().uncrop(o, info, "stretch", "bilinear", 0)
    worst = max(max(map(abs, mean_shift(back[f], img[0], m[f], W, H)))
                for f in range(3))
    check("rotated, fractional x: per-frame round-trip shift < 0.01px",
          worst < 0.01, f"worst {worst:.3f}px")

    # A constant rect whose size isn't a multiple of snap_to: every frame must
    # be an exact slice (no resample), at the unchanged snapped output size.
    torch.manual_seed(0)
    noise = torch.rand(4, 60, 80, 3)
    st = {"keyframes": {"0": {"x": 10, "y": 5, "w": 40, "h": 30, "angle": 0.0}}}
    o, info, _, _ = bac.BatAnimatedCrop().crop(
        noise, json.dumps(st), 8, False, "free", True, "black")["result"]
    check("output size is still snap(first key) = 40x24", tuple(o.shape[1:3]) == (24, 40),
          str(tuple(o.shape)))
    f0 = info["frames"][0]
    ix, iy = int(round(f0["x"])), int(round(f0["y"]))
    exact = noise[:, iy:iy + 24, ix:ix + 40, :]
    check("constant rect is sliced, not resampled", torch.equal(o, exact),
          f"max|d|={(o - exact).abs().max().item():.4f}")
    check("snapped rect keeps the drawn centre",
          abs((f0["y"] + f0["h"] / 2) - (5 + 30 / 2)) < 1e-6, str(f0))

    # Preview stride: ceil, so nothing over 240 thumbnails goes out.
    tiny = torch.rand(479, 4, 4, 3)
    ui = load_ui(bac.BatAnimatedCrop().crop(tiny, "{}", 1, False, "free", True,
                                            "black")["ui"])
    check("479 frames → ≤240 preview thumbnails", len(ui["frames"]) <= 240,
          f"{len(ui['frames'])} (stride {ui['stride'][0]})")


# ─── 4 + 5. uncrop HDR and feather ───────────────────────────────────────────

def test_uncrop(bc, bu):
    print("\nuncrop")
    plate = torch.rand(1, 64, 96, 3) * 0.5
    plate[0, 0, 0] = 4.0                    # a highlight OUTSIDE the rect
    crop, unc = bc.BatCrop(), bu.BatUncrop()
    for ang in (0.0, 10.0):
        o, info, _, _ = crop.crop(plate, 40, 30, 16, 16, ang, 8, False, "free",
                                  True, "black")["result"]
        back, _ = unc.uncrop(o * 3.0, info, "stretch", "bilinear", 0)
        check(f"{ang:g}°: HDR plate pixel outside rect survives",
              abs(back[0, 0, 0, 0].item() - 4.0) < 1e-6, str(back[0, 0, 0].tolist()))
        check(f"{ang:g}°: HDR paste (>1) survives inside rect",
              back.max().item() > 1.0 + 1e-3, f"max {back.max().item():.3f}")
    hot = torch.full((1, 16, 16, 3), 5.0)
    rot = bc._rotated_crop(hot, 0, 0, 8, 8, 20.0, "edge")
    check("rotated crop keeps values > 1", rot.max().item() > 4.99)

    zero = torch.zeros(1, 64, 96, 3)
    o, info, _, _ = crop.crop(zero, 0, 0, 48, 64, 0.0, 8, False, "free",
                              True, "black")["result"]
    back, m = unc.uncrop(torch.ones_like(o), info, "stretch", "bilinear", 16)
    check("no feather on an edge lying on the frame border",
          back[0, 32, 0, 0].item() == 1.0 and back[0, 0, 20, 0].item() == 1.0,
          f"col0={back[0, 32, 0, 0].item():.3f} row0={back[0, 0, 20, 0].item():.3f}")
    check("interior edge is still feathered", 0.0 < m[0, 32, 47].item() < 1.0,
          f"{m[0, 32, 47].item():.3f}")


# ─── 6 + 7. grade ────────────────────────────────────────────────────────────

def _old_grade(img, bp, wp, lift, gain, mult, off, gamma, cw, cb, mask=None):
    """The pre-fix step-by-step maths, for the non-negative regime where the
    fix must not change a thing."""
    base = (img - bp) / max(wp - bp, 1e-6)
    out = (base * (gain - lift) + lift) * mult + off
    out = out.clamp(min=0).pow(1.0 / max(gamma, 1e-6))
    if cw:
        out = out.clamp(max=1)
    if cb:
        out = out.clamp(min=0)
    if mask is not None:
        m = mask.unsqueeze(-1)
        out = out * m + img * (1 - m)
    return out


def test_grade(bg, bag):
    print("\ngrade")
    torch.manual_seed(1)
    img = torch.rand(3, 16, 16, 3)
    mask = torch.rand(3, 16, 16)
    # Every pre-gamma value is >= 0 for these, the regime where the fused
    # form must match the old maths exactly (negatives are block 6).
    for params in ((-0.05, 0.9, 0.02, 1.1, 1.2, 0.03, 1.4, False, False),
                   (0.05, 0.9, 0.02, 1.1, 1.2, 0.03, 1.4, False, True),
                   (0.0, 1.0, 0.0, 1.5, 1.0, 0.0, 0.7, True, True),
                   (-0.1, 1.3, 0.1, 0.8, 0.9, 0.0, 2.2, True, False)):
        new = bg._apply_grade(img, mask, *params, lift_mode="legacy")
        old = _old_grade(img, *params, mask=mask)
        d = (new - old).abs().max().item()
        check(f"fused grade == step-by-step {params[:7]}", d < 1e-6, f"max|d|={d:.2e}")

    same = bg._apply_grade(img, None, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, False, False)
    check("identity params return the input unchanged", torch.equal(same, img))

    neg = torch.zeros(1, 1, 1, 3)
    off = bg._apply_grade(neg, None, 0, 1, 0, 1, 1, -0.2, 2.2, False, False)
    on = bg._apply_grade(neg, None, 0, 1, 0, 1, 1, -0.2, 2.2, False, True)
    check("clamp_black OFF keeps negatives through gamma",
          abs(off.flatten()[0].item() + 0.2) < 1e-6, str(off.flatten().tolist()))
    check("clamp_black ON zeroes them", on.min().item() == 0.0, str(on.flatten().tolist()))

    try:
        out = bg.BatGrade().grade(torch.rand(10, 8, 8, 3), 0, 1, 0, 1.2, 1, 0, 1,
                                  False, False, 0, mask=torch.rand(5, 8, 8))
        check("mask batch 5 vs image batch 10 doesn't crash",
              tuple(out["result"][0].shape) == (10, 8, 8, 3))
    except Exception as e:  # noqa: BLE001 — the crash IS the regression
        check("mask batch 5 vs image batch 10 doesn't crash", False, repr(e))

    ui = load_ui(bag.BatAnimatedGrade().grade(torch.rand(300, 4, 4, 3), "{}")["ui"])
    check("300 frames → ≤240 preview thumbnails", len(ui["frames"]) <= 240,
          f"{len(ui['frames'])}")


# ─── JS source pins ──────────────────────────────────────────────────────────

def test_js_sources():
    print("\njs sources")
    def src(name):
        return open(os.path.join(PACK, "web", name), encoding="utf-8").read()
    for name in ("bat_animated_crop.js", "bat_animated_grade.js"):
        s = src(name)
        m = re.search(r'root\.addEventListener\("keydown".*?\n    \}\);', s, re.S)
        tail = m.group(0) if m else ""
        check(f"{name}: handled keys stopPropagation (Delete used to delete the node)",
              "e.stopPropagation()" in tail)
    for name in ("bat_grade.js", "bat_animated_grade.js"):
        check(f"{name}: preview no longer zeroes negatives before gamma",
              "< 0 ? 0 : Math.pow" not in src(name))
    for name in ("bat_crop.js", "bat_animated_crop.js"):
        s = src(name)
        check(f"{name}: info bar floors like _snap",
              "Math.round(cw / snap) * snap" not in s
              and "Math.round(r.w / snap) * snap" not in s
              and "Math.floor(" in s)


# ─── round 2 ─────────────────────────────────────────────────────────────────

def _js_function(src, name):
    """The text of `function name(...) { ... }` at any indent, brace-matched."""
    m = re.search(r"(?:export )?function " + name + r"\(", src)
    if not m:
        return None
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[m.start():j + 1].replace("export function", "function")
    return None


def _js_context():
    import quickjs
    sys.path.insert(0, HERE)
    from _harness import strip_modules
    ctx = quickjs.Context()
    ctx.eval(strip_modules(open(os.path.join(PACK, "web", "bat_easing.js"),
                                encoding="utf-8").read()))
    grade_js = open(os.path.join(PACK, "web", "bat_grade.js"), encoding="utf-8").read()
    ctx.eval(re.search(r"const CH_KEYS = .*?;\n(?:export )?const CH_IDENTITY = \{.*?\};", grade_js, re.S)
             .group(0).replace("export const", "const"))
    for fn in ("gradeCoefficients", "savedBeforeLiftMode", "restoreLegacyLiftMode",
               "parseChannelGrade", "channelCoefficients", "serialiseChannelGrade"):
        ctx.eval(_js_function(grade_js, fn))
    anim_js = open(os.path.join(PACK, "web", "bat_animated_grade.js"), encoding="utf-8").read()
    # DEFAULT_GRADE, the flattened channel defaults, NUMERIC and channelGradeOf.
    ctx.eval(re.search(r"const DEFAULT_GRADE = \{.*?\n// Resolved params.*?\n\}\n", anim_js, re.S).group(0))
    ctx.eval("var state = { doc: { keyframes: {} } };")
    ctx.eval(_js_function(anim_js, "resolveGradeAtFrame"))
    return ctx


def test_lift_mode(bg, bag):
    print("\ngrade vs nuke (lift_mode)")
    x = torch.tensor([0.0, 0.5, 1.0]).view(1, 1, 3, 1).expand(1, 1, 3, 3).contiguous()
    nuke = bg._apply_grade(x, None, 0, 1, 0.1, 1, 2, 0, 1, False, False)[0, 0, :, 0].tolist()
    legacy = bg._apply_grade(x, None, 0, 1, 0.1, 1, 2, 0, 1, False, False,
                             lift_mode="legacy")[0, 0, :, 0].tolist()
    check("nuke: lift 0.1 x multiply 2 maps (0, .5, 1) -> (0.1, 1.0, 1.9)",
          max(abs(a - b) for a, b in zip(nuke, (0.1, 1.0, 1.9))) < 1e-6, str(nuke))
    check("legacy keeps the old (0.2, 1.1, 2.0)",
          max(abs(a - b) for a, b in zip(legacy, (0.2, 1.1, 2.0))) < 1e-6, str(legacy))
    opts = bg.BatGrade.INPUT_TYPES()["optional"]
    # Positional restore: lift_mode, then channel_grade, last. A workflow
    # saved before either keeps its slots; one saved with lift_mode but before
    # channel_grade gets "" (= no channel trims) there.
    check("Grade: lift_mode then channel_grade are the LAST optional inputs, lift_mode default nuke, advanced",
          list(opts)[-2:] == ["lift_mode", "channel_grade"] and opts["lift_mode"][1].get("default") == "nuke"
          and opts["lift_mode"][1].get("advanced") is True and opts["channel_grade"][1].get("default") == "")
    aopts = bag.BatAnimatedGrade.INPUT_TYPES()["optional"]
    check("Animated Grade: same widget, appended last", list(aopts)[-1] == "lift_mode")
    check("Animated Grade IS_CHANGED accepts lift_mode (a TypeError = re-run forever)",
          isinstance(bag.BatAnimatedGrade.IS_CHANGED(None, "{}", None, lift_mode="legacy"), str))
    two = torch.rand(2, 4, 4, 3)
    st = json.dumps({"keyframes": {"0": {"lift": 0.1, "multiply": 2.0}}})
    got = bag.BatAnimatedGrade().grade(two, st, lift_mode="legacy")["result"][0]
    ref = bg._apply_grade(two, None, 0, 1, 0.1, 1, 2, 0, 1, False, False, lift_mode="legacy")
    check("Animated Grade honours lift_mode", torch.allclose(got, ref, atol=1e-6))

    try:
        ctx = _js_context()
    except ImportError:
        print("  skip  JS checks (pip install quickjs)")
        return
    worst = 0.0
    for mode in ("nuke", "legacy"):
        for p in ((0, 1, 0.1, 1, 2, 0), (0.05, 0.9, 0.02, 1.1, 1.2, 0.03),
                  (-0.1, 1.3, -0.2, 2.5, 0.5, -0.1)):
            js = json.loads(ctx.eval(f"JSON.stringify(gradeCoefficients({', '.join(map(str, p))}, '{mode}'))"))
            bp, wp, lift, gain, mult, off = p
            v = torch.tensor([[[[0.0, 0.37, 1.0]]]])
            py = bg._apply_grade(v, None, bp, wp, lift, gain, mult, off, 1.0, False, False,
                                 lift_mode=mode)[0, 0, 0].tolist()
            for x_, y_ in zip((0.0, 0.37, 1.0), py):
                worst = max(worst, abs(x_ * js["a"] + js["b"] - y_))
    check("JS gradeCoefficients == Python _apply_grade (both modes)", worst < 1e-5, f"{worst:.2e}")

    # Per-channel trims + saturation: the JS per-pixel maths (coefficients from
    # channelCoefficients, then gamma per channel, then saturation) against the
    # Python render, on a ramp of colours, both lift modes.
    cg = {"r": {"lift": 0.03, "gain": 1.15, "gamma": 0.85, "offset": -0.02},
          "b": {"gain": 0.8, "gamma": 1.3}, "saturation": 1.4}
    pix = torch.tensor([[[[0.1, 0.5, 0.9], [0.7, 0.2, 0.4], [0.0, 1.0, 0.3], [0.95, 0.95, 0.05]]]])
    worst = 0.0
    for mode in ("nuke", "legacy"):
        bp, wp, lift, gain, mult, off, gam = 0.02, 0.95, 0.01, 1.1, 1.05, 0.02, 1.2
        py = bg._apply_grade(pix, None, bp, wp, lift, gain, mult, off, gam, False, False,
                             lift_mode=mode, channel_grade=json.dumps(cg))[0, 0].tolist()
        cc = json.loads(ctx.eval(f"JSON.stringify(channelCoefficients({bp}, {wp}, {lift}, {gain}, {mult}, {off}, {gam}, "
                                 f"'{mode}', parseChannelGrade({json.dumps(json.dumps(cg))})))"))
        for (r0, g0, b0), want in zip(pix[0, 0].tolist(), py):
            c = [x * cc["A"][i] + cc["B"][i] for i, x in enumerate((r0, g0, b0))]
            c = [v ** cc["invG"][i] if v > 0 else v for i, v in enumerate(c)]
            l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            c = [l + (v - l) * cc["sat"] for v in c]
            worst = max(worst, max(abs(a - b) for a, b in zip(c, want)))
    check("per-channel trims + saturation: JS == Python (both modes)", worst < 1e-5, f"{worst:.2e}")
    ident = bg._apply_grade(pix, None, 0.02, 0.95, 0.01, 1.1, 1.05, 0.02, 1.2, False, False)
    check("no channel_grade (or '') is bit-identical to the master-only grade",
          torch.equal(ident, bg._apply_grade(pix, None, 0.02, 0.95, 0.01, 1.1, 1.05, 0.02, 1.2, False, False,
                                             channel_grade="")))
    check("JS serialises an untouched panel as '' (old look kept on save)",
          ctx.eval("serialiseChannelGrade(parseChannelGrade(''))") == "")
    check("JS round-trips only the changed values",
          json.loads(ctx.eval(f"serialiseChannelGrade(parseChannelGrade({json.dumps(json.dumps(cg))}))")) == cg)

    # Legacy inference on load. Realistic saved arrays: Grade serialises its
    # ten values, then (new) lift_mode, then the DOM widget's trailing "".
    grade_widgets = ["blackpoint", "whitepoint", "lift", "gain", "multiply", "offset",
                     "gamma", "clamp_white", "clamp_black", "preview_frame",
                     "lift_mode", "bat_grade_preview"]
    ten = [0.0, 1.0, 0.1, 1.0, 2.0, 0.0, 1.0, False, False, 0]

    def infer(widgets, vals, named=None, dom_serialize=None):
        node = {"widgets": [{"name": n, "value": "nuke" if n == "lift_mode" else 0,
                             **({"serialize": dom_serialize}
                                if n.startswith("bat_") and dom_serialize is not None else {})}
                            for n in widgets]}
        info = {"widgets_values": vals}
        if named is not None:
            info["widgets_values_named"] = named
        r = ctx.eval(f"(function(){{ var n = {json.dumps(node)}; var hit = "
                     f"restoreLegacyLiftMode(n, {json.dumps(info)}); return JSON.stringify("
                     f"[hit, n.widgets.find(function(w){{return w.name==='lift_mode'}}).value]); }})()")
        return json.loads(r)

    named_old = dict(zip(grade_widgets[:10], ten)); named_old["bat_grade_preview"] = ""
    named_new = dict(named_old); named_new["lift_mode"] = "nuke"
    cases = [
        ("old save, current frontend (named, no lift_mode)", infer(grade_widgets, ten + [""], named_old), [True, "legacy"]),
        ("old save, older frontend (trailing \"\")", infer(grade_widgets, ten + [""]), [True, "legacy"]),
        ("old save without the trailing \"\"", infer(grade_widgets, list(ten)), [True, "legacy"]),
        ("new save, named", infer(grade_widgets, ten + ["nuke", ""], named_new), [False, "nuke"]),
        ("new save, positional only", infer(grade_widgets, ten + ["nuke", ""]), [False, "nuke"]),
        ("new save holding \"legacy\" is not re-inferred (positional restore keeps it)", infer(grade_widgets, ten + ["legacy", ""]), [False, "nuke"]),
        ("DOM widget with serialize:false, new save", infer(grade_widgets, ten + ["nuke"], dom_serialize=False), [False, "nuke"]),
        ("DOM widget with serialize:false, old save", infer(grade_widgets, list(ten), dom_serialize=False), [True, "legacy"]),
        ("Animated Grade old save", infer(["state", "lift_mode", "bat_animgrade_editor"], ['{"keyframes":{}}', ""]), [True, "legacy"]),
        ("Animated Grade new save", infer(["state", "lift_mode", "bat_animgrade_editor"], ['{"keyframes":{}}', "nuke", ""]), [False, "nuke"]),
        ("no widgets_values at all (fresh node)", infer(grade_widgets, None), [False, "nuke"]),
    ]
    for label, got, want in cases:
        check(f"load: {label}", got == want, f"got {got}")
    return ctx


def test_easing(bg, bag, ctx):
    print("\nanimated grade easing")
    kfs = {"0": {"gain": 1.0, "lift": 0.0, "ease": "ease_in"},
           "10": {"gain": 2.0, "lift": 0.2, "ease": "hold"},
           "20": {"gain": 0.5, "lift": -0.1, "ease": "ease_in_out"},
           "30": {"gain": 1.5, "lift": 0.05}}
    r5 = bag._resolve_grade_at_frame(kfs, 5)
    check("ease_in at mid-segment: t = 0.25", abs(r5["gain"] - 1.25) < 1e-9, str(r5["gain"]))
    check("hold keeps the earlier key to the next one",
          bag._resolve_grade_at_frame(kfs, 19)["gain"] == 2.0)
    check("a key with no ease is linear (saved workflows unchanged)",
          abs(bag._resolve_grade_at_frame({"0": {"gain": 1.0}, "10": {"gain": 2.0}}, 5)["gain"] - 1.5) < 1e-9)
    if ctx is not None:
        ctx.eval(f"state.doc.keyframes = {json.dumps(kfs)};")
        worst = 0.0
        for f in range(-2, 34):
            py = bag._resolve_grade_at_frame(kfs, f)
            js = json.loads(ctx.eval(f"JSON.stringify(resolveGradeAtFrame({f}))"))
            for k in ("blackpoint", "whitepoint", "lift", "gain", "multiply", "offset", "gamma"):
                worst = max(worst, abs(py[k] - js[k]))
        check("JS preview resolves the same values as the render, every frame",
              worst < 1e-9, f"{worst:.2e}")
    # The run grouping must still equal a frame-by-frame reference.
    torch.manual_seed(3)
    img = torch.rand(32, 4, 4, 3)
    out = bag.BatAnimatedGrade().grade(img, json.dumps({"keyframes": kfs}))["result"][0]
    ref = torch.cat([bg._apply_grade(img[f:f + 1], None, **bag._grade_kwargs(
        bag._resolve_grade_at_frame(kfs, f))) for f in range(32)])
    check("eased run-grouping == frame-by-frame reference",
          (out - ref).abs().max().item() < 1e-6, f"{(out - ref).abs().max().item():.2e}")


def test_animated_channels(bg, bag, ctx):
    print("\nanimated grade per-channel")
    # Keys saved before the channel trims existed: no channel keys at all.
    old = {"0": {"gain": 1.2, "lift": 0.02}, "8": {"gain": 0.9, "gamma": 1.3}}
    with torch.inference_mode():            # what ComfyUI 0.45 hands a node
        torch.manual_seed(5)
        img = torch.rand(12, 4, 4, 3)
    out = bag.BatAnimatedGrade().grade(img, json.dumps({"keyframes": old}))["result"][0]
    ref = torch.cat([bg._apply_grade(img[f:f + 1], None, **{
        k: v for k, v in bag._resolve_grade_at_frame(old, f).items()
        if k in bag._MASTER or k.startswith("clamp_")}) for f in range(12)])
    # Not torch.equal: frames sharing params are graded as ONE batch, whose
    # pow rounds a last bit differently from these one-frame calls (it did
    # before the channel trims too; checked bit-identical against main).
    check("old keys (no channel values): the master-only grade",
          (out - ref).abs().max().item() < 1e-6, f"{(out - ref).abs().max().item():.2e}")
    check("old keys resolve every channel value to identity",
          all(bag._resolve_grade_at_frame(old, 4)[k] == v for k, v in bag._CHANNEL_PARAMS.items()))

    kfs = {"0": {"r_gain": 1.0, "saturation": 1.0, "ease": "ease_in_out"},
           "10": {"r_gain": 2.0, "b_gamma": 0.5, "g_lift": 0.05, "saturation": 0.4, "gain": 1.1}}
    r5 = bag._resolve_grade_at_frame(kfs, 5)
    check("r_gain eases between keys like a master param", abs(r5["r_gain"] - 1.5) < 1e-9, str(r5["r_gain"]))
    check("a channel value missing on one key interpolates from identity",
          abs(bag._resolve_grade_at_frame(kfs, 5)["b_gamma"] - 0.75) < 1e-9)
    out = bag.BatAnimatedGrade().grade(img, json.dumps({"keyframes": kfs}))["result"][0]
    worst = 0.0
    for f in range(12):
        p = bag._resolve_grade_at_frame(kfs, f)
        cg = {c: {k: p[f"{c}_{k}"] for k in bg.CHANNEL_KEYS} for c in "rgb"}
        cg["saturation"] = p["saturation"]
        one = bg._apply_grade(img[f:f + 1], None, p["blackpoint"], p["whitepoint"], p["lift"], p["gain"],
                              p["multiply"], p["offset"], p["gamma"], False, False, channel_grade=json.dumps(cg))
        worst = max(worst, (out[f:f + 1] - one).abs().max().item())
    check("render == Bat_Grade's channel_grade at each frame's values", worst < 1e-6, f"{worst:.2e}")
    check("frame 0 (identity trims) is graded by the master-only path",
          "channel_grade" not in bag._grade_kwargs(bag._resolve_grade_at_frame(kfs, 0)))
    if ctx is None:
        return
    ctx.eval(f"state.doc.keyframes = {json.dumps(kfs)};")
    worst = 0.0
    for f in range(-1, 13):
        py = bag._resolve_grade_at_frame(kfs, f)
        js = json.loads(ctx.eval(f"JSON.stringify(resolveGradeAtFrame({f}))"))
        worst = max(worst, max(abs(py[k] - js[k]) for k in bag._PARAMS))
    check("JS resolves every channel value like the render, every frame", worst < 1e-9, f"{worst:.2e}")
    # The preview's pixel maths at frame 7, as paintCanvas runs it.
    f = 7
    p = bag._resolve_grade_at_frame(kfs, f)
    cc = json.loads(ctx.eval(f"(function(){{ var p = resolveGradeAtFrame({f}); return JSON.stringify("
                             "channelCoefficients(+p.blackpoint, +p.whitepoint, +p.lift, +p.gain, +p.multiply, "
                             "+p.offset, +p.gamma, 'nuke', channelGradeOf(p))); })()"))
    worst = 0.0
    for (r0, g0, b0), want in zip(img[f].reshape(-1, 3).tolist(), out[f].reshape(-1, 3).tolist()):
        c = [x * cc["A"][i] + cc["B"][i] for i, x in enumerate((r0, g0, b0))]
        c = [v ** cc["invG"][i] if v > 0 else v for i, v in enumerate(c)]
        l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        c = [l + (v - l) * cc["sat"] for v in c]
        worst = max(worst, max(abs(a - b) for a, b in zip(c, want)))
    check("JS preview pixels == render (channel trims + saturation, mid-ease)", worst < 1e-5, f"{worst:.2e}")


def test_gamma_slider(ctx):
    print("\nanimated grade master gamma slider")
    if ctx is None:
        print("  skip  (pip install quickjs)")
        return
    anim_js = open(os.path.join(PACK, "web", "bat_animated_grade.js"), encoding="utf-8").read()
    d = re.search(r'\{ name: "gamma", min: -1.*?\},\n', anim_js, re.S).group(0).rstrip(",\n")
    ctx.eval(f"var GD = {d};")
    ends = json.loads(ctx.eval("JSON.stringify([GD.toSlider(0.01), GD.toSlider(1), GD.toSlider(4)])"))
    check("1.0 sits in the middle, 0.01 and 4 at the ends", ends == [-1, 0, 1], str(ends))
    worst = 0.0
    for g in (0.01, 0.05, 0.25, 0.5, 0.8, 1.0, 1.3, 2.2, 4.0):
        back = ctx.eval(f"GD.fromSlider(GD.toSlider({g}))")
        worst = max(worst, abs(back - g))
    check("stored gamma survives slider -> value (3 decimals)", worst < 1e-3, f"{worst:.2e}")


def test_lanczos(bu):
    print("\nuncrop lanczos")
    torch.manual_seed(4)
    base = torch.rand(1, 3, 12, 16)
    smooth = torch.nn.functional.interpolate(base, size=(90, 120), mode="bicubic",
                                             align_corners=False).clamp(0, 1)
    smooth = smooth.permute(0, 2, 3, 1).contiguous()
    up = bu._resize_nhwc(smooth * 4.0, 135, 180, "lanczos")
    check("lanczos keeps HDR (was clipped to 1 via 8-bit PIL)", up.max().item() > 3.9,
          f"max {up.max().item():.3f}")
    if bu._HAS_COMMON_UPSCALE:
        worst = 0.0
        for h, w in ((135, 180), (60, 80), (97, 131)):
            new = bu._resize_nhwc(smooth, h, w, "lanczos")
            old = bu._common_upscale(smooth.permute(0, 3, 1, 2), w, h, "lanczos",
                                     "disabled").permute(0, 2, 3, 1)
            worst = max(worst, (new - old).abs().max().item())
        check("SDR result within 3/255 of core's lanczos", worst < 3 / 255, f"{worst:.4f}")
    else:
        print("  skip  core lanczos comparison (PYTHONPATH=<comfyui> to run it)")


def test_sidecar(bc, bg):
    print("\npreview sidecar")
    img = torch.rand(2, 16, 16, 3)
    ui = bc.BatCrop().crop(img, 0, 0, 8, 8, 0.0, 8, False, "free", True, "black")["ui"]
    check("Crop returns a token, not the JPEG", "preview" not in ui and "bat_ui" in ui, str(list(ui)))
    check("Crop's token resolves", "preview" in (load_ui(ui) or {}))
    ui = bg.BatGrade().grade(img, 0, 1, 0, 1.2, 1, 0, 1, False, False, 0)["ui"]
    check("Grade returns a token", "input_image" not in ui and "bat_ui" in ui, str(list(ui)))
    check("Grade's token resolves", "input_image" in (load_ui(ui) or {}))


def test_round2_js_sources():
    print("\nround 2 js sources")
    crop = open(os.path.join(PACK, "web", "bat_crop.js"), encoding="utf-8").read()
    check("Crop editor root is focusable", "root.tabIndex = 0" in crop)
    check("Crop focuses its root on pointerdown", "root.focus(" in crop)
    check("Crop scopes its wheel capture to the focused root", "scope: root" in crop)
    anim = open(os.path.join(PACK, "web", "bat_animated_grade.js"), encoding="utf-8").read()
    check("Animated Grade no longer writes clip metadata into `state`",
          "state.doc.imgW = " not in anim and "state.doc.frameCount = " not in anim)


def test_inspect_bar_keys():
    """Grade / Animated Grade's Inspect + view-exposure strip is per node.

    The key was built in onNodeCreated from node.id, which is not final there
    (-1 on 1.58), so every Grade read and wrote one shared entry. Runs
    buildInspectBar under quickjs with a minimal DOM and a timer queue.
    """
    print("\ninspect bar state is per node")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    import re
    src = open(os.path.join(PACK, "web", "bat_hdr_preview.js"), encoding="utf-8").read()
    src = re.sub(r"^import [\s\S]*?;\s*$", "", src, flags=re.M)
    src = re.sub(r"^export ", "", src, flags=re.M)
    ctx = quickjs.Context()
    ctx.eval("""
        var store = {}, timers = [];
        var localStorage = { getItem(k) { return k in store ? store[k] : null; },
                             setItem(k, v) { store[k] = String(v); } };
        function setTimeout(f) { timers.push(f); return timers.length; }
        function el() { return { style: {}, append() {}, appendChild() {}, title: "",
                                 addEventListener(t, f) { (this.on = this.on || {})[t] = f; } }; }
        var document = { createElement: el };
    """)
    ctx.eval(src)
    ctx.eval("""
        var a = { id: -1 }, b = { id: -1 }, changes = 0;
        store["view_7"] = JSON.stringify({ inspect: false, exposure: 3 });
        var barA = buildInspectBar({ node: a, storageKey: () => "view_" + a.id,
                                     hasHdr: () => true, onChange: () => changes++ });
        var barB = buildInspectBar({ node: b, storageKey: () => "view_" + b.id,
                                     hasHdr: () => true, onChange: () => changes++ });
        a.id = 7; b.id = 8;                        // configure() settles the ids
        while (timers.length) timers.shift()();
    """)
    check("each bar loads its own node's saved exposure once the id is final",
          ctx.eval("barA.exposure") == 3 and ctx.eval("barB.exposure") == 0,
          f"{ctx.eval('barA.exposure')} / {ctx.eval('barB.exposure')}")
    check("nothing was written under the unsettled id",
          not ctx.eval("'view_-1' in store"))
    check("a fixed string key still works (loaded at build)",
          ctx.eval("""(function () {
              store["fixed"] = JSON.stringify({ exposure: -2 });
              return buildInspectBar({ node: {}, storageKey: "fixed", hasHdr: () => true }).exposure;
          })()""") == -2)
    gsrc = open(os.path.join(PACK, "web", "bat_grade.js"), encoding="utf-8").read()
    asrc = open(os.path.join(PACK, "web", "bat_animated_grade.js"), encoding="utf-8").read()
    check("Grade and Animated Grade pass a per-node key function",
          'storageKey: () => batNodeCacheKey(app, "bat_grade_view", node)' in gsrc
          and 'storageKey: () => batNodeCacheKey(app, "bat_anim_grade_view", node)' in asrc)


def main():
    bc, bu, bac, bg, bag = load_pack_modules()
    test_rotated_round_trip(bc, bu)
    test_animated_crop(bu, bac)
    test_uncrop(bc, bu)
    test_grade(bg, bag)
    test_js_sources()
    ctx = test_lift_mode(bg, bag)
    test_easing(bg, bag, ctx)
    test_animated_channels(bg, bag, ctx)
    test_gamma_slider(ctx)
    test_lanczos(bu)
    test_sidecar(bc, bg)
    test_round2_js_sources()
    test_inspect_bar_keys()
    if _failures:
        print(f"\n{len(_failures)} check(s) failed")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
