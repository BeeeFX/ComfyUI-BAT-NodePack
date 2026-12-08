#!/usr/bin/env python
"""
Equivalence checks for Bat_Rescale.

Three claims are load-bearing enough to be worth a test rather than an
argument:

1. **A region render is the render.** Asking the preview endpoint for
   destination pixels [dx0,dx1) x [dy0,dy1) must return exactly what cropping
   that rect out of a full-frame resize would. Get the kernel's context margin
   wrong and the result is right in the middle of a region and wrong in a band
   around its edge — a seam that only appears once the artist pans, on the very
   tool they are using to judge sharpness.

2. **This module's resampler is the pack's resampler.** `_map_matrix` is a
   phase-explicit generalisation of `bat_advanced_blend._resample_matrix`; for a
   whole frame the two must agree to float noise, or the pack has two lanczos
   implementations that will drift.

3. **The size readout is the size rendered.** `web/bat_rescale.js` mirrors
   `plan_size()` so the node can show the output resolution before you run it.
   The JS is evaluated here through quickjs (there is no node binary on the
   render machines) and driven against the Python over every mode, including
   the rounding edges where Python's banker's rounding and JS's Math.round
   disagree if either side uses its language's default.

    pip install quickjs
    python tests/verify_rescale.py
"""

import json
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The pack imports as a package elsewhere; here the modules are loaded directly
# so the test can run without ComfyUI on the path.
import importlib.util


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

# bat_rescale imports `_kernel` / `_num` from bat_advanced_blend as
# `from .bat_advanced_blend import ...`, which needs a package context. Fake the
# minimum: load the blend module under the package name the import expects.
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import auto_stub_js

pkg = types.ModuleType("batpack")
pkg.__path__ = [PACK]
sys.modules["batpack"] = pkg
blend = _load("batpack.bat_advanced_blend",
              os.path.join(PACK, "bat_advanced_blend.py"))
rescale = _load("batpack.bat_rescale", os.path.join(PACK, "bat_rescale.py"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# 1. Region renders are bit-identical to a crop of the full render
# ---------------------------------------------------------------------------

def _plate(h, w, seed=0):
    """A plate with real high-frequency content.

    Grain plus hard edges plus a zone plate: the three things a resample can get
    wrong in different ways (aliasing, ringing, phase).
    """
    g = torch.Generator().manual_seed(seed)
    y = torch.linspace(-1, 1, h).view(h, 1)
    x = torch.linspace(-1, 1, w).view(1, w)
    r2 = x * x + y * y
    zone = 0.5 + 0.5 * torch.cos(r2 * 220.0)
    edges = ((x * 7).floor() % 2 == 0).float() * ((y * 5).floor() % 2 == 0).float()
    grain = torch.rand((h, w), generator=g) * 0.25
    img = (zone * 0.6 + edges * 0.25 + grain).clamp(0, 1.4)
    return img.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 3)


def test_region_exact():
    src = _plate(360, 480, seed=3)
    fh, fw = src.shape[1], src.shape[2]
    for filt in rescale.FILTERS:
        for out_h, out_w in ((180, 240), (137, 211), (540, 720)):
            full = rescale.resample_region(src, out_h, out_w, filt)
            sx, sy = out_w / fw, out_h / fh
            worst = 0.0
            for (dx0, dy0, dw, dh) in ((0, 0, 31, 23),
                                       (out_w - 40, out_h - 30, 40, 30),
                                       (out_w // 3, out_h // 4,
                                        max(1, out_w // 5), max(1, out_h // 6))):
                dx1, dy1 = dx0 + dw, dy0 + dh
                sl_x0, sl_x1 = rescale._pad_interval(dx0 / sx, dx1 / sx, dw, filt, 0, fw)
                sl_y0, sl_y1 = rescale._pad_interval(dy0 / sy, dy1 / sy, dh, filt, 0, fh)
                slab = src[:, sl_y0:sl_y1, sl_x0:sl_x1]
                got = rescale.resample_region(
                    slab, dh, dw, filt,
                    src_x=dx0 / sx, src_y=dy0 / sy,
                    src_w=dw / sx, src_h=dh / sy,
                    off_x=sl_x0, off_y=sl_y0)
                want = full[:, dy0:dy1, dx0:dx1]
                worst = max(worst, float((got - want).abs().max()))
            # 1e-4 absolute, the same bound verify_advanced_blend uses. The
            # observed worst case is ~2.5e-5 on a lanczos enlargement, which is
            # float32 matmul noise between two different matrix shapes; the
            # box and nearest kernels come out exactly zero, as they must.
            check(f"region == full-frame crop  [{filt} {fw}x{fh}->{out_w}x{out_h}]",
                  worst < 1e-4, f"max |Δ| = {worst:.2e}")


# ---------------------------------------------------------------------------
# 2. Whole-frame agreement with the pack's existing resampler
# ---------------------------------------------------------------------------

def test_blend_parity():
    """...with one documented exception.

    `area` while ENLARGING is the one case the two kernels disagree, and the
    disagreement is Advanced Blend's: its box is closed on both sides
    (`|x| < 0.5`), so an output centre landing exactly on an input pixel
    boundary zeroes both taps and falls through to a nearest fallback whose
    rounding is not shift-invariant. Every third sample of a 2:3 resize lands
    there. This module's box is half-open, which removes the case. The
    divergence is asserted rather than skipped, so if that node is ever fixed
    this test says so instead of quietly passing.
    """
    src = _plate(256, 320, seed=7)
    for filt in rescale.FILTERS:
        for out_h, out_w in ((128, 160), (200, 480), (256, 320), (512, 640)):
            a = rescale.resample_region(src, out_h, out_w, filt)
            b = blend._resize(src, out_h, out_w, filt)
            d = float((a - b).abs().max())
            boundary_case = (filt == "area" and out_w == 480)
            name = f"agrees with bat_advanced_blend._resize  [{filt} ->{out_w}x{out_h}]"
            if boundary_case:
                check(name + "  (expected to differ: closed-box hole)",
                      d > 1e-3, f"max |Δ| = {d:.2e}")
            else:
                check(name, d < 1e-5, f"max |Δ| = {d:.2e}")


# ---------------------------------------------------------------------------
# 3. plan_size() parity with the JS mirror
# ---------------------------------------------------------------------------

CASES = []
for (h, w) in ((1080, 1920), (2160, 3840), (1000, 1000), (721, 1281), (13, 4096)):
    for mode in rescale.MODES:
        for scale in (0.25, 0.5, 0.6667, 1.0, 1.5, 2.0):
            for target in (512, 1024, 1920):
                for mp in (0.25, 1.0, 4.0):
                    for mult in (1, 8, 64):
                        CASES.append((h, w, mode, scale, target, mp, mult))
# Rounding edges: a factor that lands exactly on .5 on one or both axes. This is
# the case Python's banker's rounding and JS's Math.round disagree on, and the
# reason both sides spell the rounding out as floor(x + 0.5).
CASES += [(1921, 1921, "factor", 0.5, 1024, 1.0, 1),
          (1921, 1080, "factor", 0.5, 1024, 1.0, 1),
          (3, 3, "factor", 0.5, 1024, 1.0, 1),
          (1080, 1920, "width", 1.0, 961, 1.0, 1),
          (1080, 1920, "long_edge", 1.0, 961, 1.0, 8)]


STUBS = """
    globalThis.__registered = null;
    var app = { registerExtension: function (e) { globalThis.__registered = e; },
                graph: { extra: {} }, extensionManager: {}, ui: {} };
    function addBatDOMWidget() { return { computeLayoutSize: function () {} }; }
    function clampNodeSize() {}
    function batTrack() {
        return { interval: function (x) { return x; }, timeout: function (x) { return x; },
                 observer: function (o) { return o; }, listener: function () {},
                 rafLoop: function () {}, dispose: function () {}, dead: false };
    }
    function isNodeAlive() { return true; }
    function batNodeCacheKey(a, p, n) { return p + "_" + (n && n.id); }
    var localStorage = { getItem: function () { return null; },
                         setItem: function () {}, removeItem: function () {} };
    var window = { devicePixelRatio: 1, addEventListener: function () {} };
    var ResizeObserver = function () { this.observe = function () {};
                                       this.disconnect = function () {}; };
    var Image = function () {};
    var document = { createElement: function () {
        return { style: { setProperty: function () {}, cssText: "" },
                 appendChild: function () {}, append: function () {},
                 addEventListener: function () {}, classList: { add: function () {} },
                 getContext: function () { return null; },
                 focus: function () {}, setAttribute: function () {} };
    } };
    var requestAnimationFrame = function () { return 0; };
    var fetch = function () { return Promise.reject(new Error("no server in the test")); };
    var createImageBitmap = function () { return Promise.reject(new Error("no bitmaps")); };
"""


def _js_context():
    """Evaluate the extension in quickjs with ComfyUI stubbed out.

    The file is evaluated whole rather than sliced: everything this test drives
    is self-contained, and evaluating all of it means a syntax error or a stale
    identifier anywhere in the viewer fails here rather than showing up as a
    blank node in a browser. Copying the functions out instead would drift
    exactly the way this test exists to prevent.
    """
    import quickjs

    path = os.path.join(PACK, "web", "bat_rescale.js")
    src = open(path, encoding="utf-8").read()
    # Drop the ES imports — the stubs above stand in for what they provide.
    src = re.sub(r"^import .*?;\s*$", "", src, flags=re.M | re.S)
    # quickjs has no module loader, so drop the export keyword wherever it
    # appears (functions and consts alike) and let everything land as globals.
    src = re.sub(r"^export ", "", src, flags=re.M)

    ctx = quickjs.Context()
    ctx.eval(STUBS)

    # Anything the viewer imports that STUBS does not already provide gets a
    # no-op. Without this the test breaks every time the editor picks up another
    # shared helper — which is a failure about the test, not about the code, and
    # the sort that gets a real suite switched off. The helpers whose BEHAVIOUR
    # matters are stubbed explicitly above; these are the ones that only have to
    # exist. (`batPreviewWillReplay` returning a falsy no-op is also the right
    # answer here: it models a fresh page load with nothing to replay.)
    raw = open(path, encoding="utf-8").read()
    braces = "".join(re.findall(r"^import\s*{[^}]*}", raw, flags=re.M | re.S))
    # Every identifier inside the braces — a comma-consuming pattern silently
    # skipped every other name, which is how `clampNodeSize` and
    # `batReplayLastExecution` were both missed at once.
    imported = {n for n in re.findall(r"[A-Za-z_$][\w$]*", braces)
                if n not in ("import", "from", "as")}
    for name in sorted(imported):
        if not ctx.eval(f"typeof {name} !== 'undefined'"):
            ctx.eval(f"function {name}() {{}}")

    ctx.eval(src)
    return ctx


def test_plan_size_parity():
    try:
        import quickjs           # noqa: F401
    except ImportError:
        print("SKIP  plan_size JS parity — pip install quickjs to run it")
        return

    ctx = _js_context()
    ctx.eval("""
        globalThis.__plan = function (h, w, mode, scale, target, mp, mult, rh, rw) {
            const r = planSize(h, w, {
                mode: mode, scale: scale, target: target, megapixels: mp,
                multiple_of: mult, ref_h: rh || null, ref_w: rw || null,
            });
            return r.h + "x" + r.w;
        };
    """)
    plan = ctx.get("__plan")

    bad = []
    for (h, w, mode, scale, target, mp, mult) in CASES:
        ref_h, ref_w = 720, 1280
        ph, pw = rescale.plan_size(h, w, mode, scale, target, mp, mult,
                                   ref_h, ref_w)
        js = plan(h, w, mode, float(scale), int(target), float(mp), int(mult),
                  ref_h, ref_w)
        if js != f"{ph}x{pw}":
            bad.append(f"{mode} {w}x{h} s={scale} t={target} mp={mp} m={mult}: "
                       f"py {ph}x{pw} != js {js}")
    check(f"planSize JS mirrors plan_size  [{len(CASES)} cases]", not bad)
    for line in bad[:8]:
        print("      ", line)


# ---------------------------------------------------------------------------
# 4. The wipe divider's grab zone is where the divider is drawn
# ---------------------------------------------------------------------------

def test_divider_hit_test():
    """A pointer landing on the divider must hit it at ANY graph zoom.

    This is a regression test, not a hypothetical: the first version converted
    pointer events with devicePixelRatio alone, which is exactly right at graph
    zoom 1.0 and progressively offset either side of it — litegraph scales the
    node with a CSS transform that `clientWidth` knows nothing about. The
    symptom was a handle you had to aim next to rather than at, by an amount
    that depended on the graph zoom, and at far-out zooms could not hit at all.

    So each case computes where the divider APPEARS on screen, dispatches a
    click there, and asserts two things: the fixed conversion hits, and the old
    devicePixelRatio-only conversion would have missed. The second half is what
    stops this test passing vacuously if the offset is ever reintroduced.
    """
    try:
        import quickjs           # noqa: F401
    except ImportError:
        print("SKIP  divider hit-test — pip install quickjs to run it")
        return

    ctx = _js_context()
    ctx.eval("""
        globalThis.__hit = function (layoutW, layoutH, rectW, dpr, wipe, wantMiss) {
            // The canvas box, in device pixels, exactly as computeView() builds it.
            const view = { drawX: 0, drawY: 0,
                           outW: Math.round(layoutW * dpr),
                           outH: Math.round(layoutH * dpr) };
            const { toDevice } = pointerToDevice(rectW, layoutW, dpr);
            const geom = wipeGeom(view, wipe, toDevice);

            // Where that divider lands on screen: device px -> displayed px.
            const shownX = geom.x / toDevice;
            const shownY = (view.drawY + view.outH / 2) / toDevice;

            // The conversion the viewer uses.
            const good = isOnDivider(geom, view, shownX * toDevice, shownY * toDevice);
            // The conversion it used to use: devicePixelRatio only. Its error
            // grows with distance from the origin, so near the left edge it can
            // still land inside the tolerance by luck — the test accounts for
            // that rather than asserting it always missed.
            const naive = isOnDivider(geom, view, shownX * dpr, shownY * dpr);
            const offset = Math.abs(shownX * toDevice - shownX * dpr);
            return [good ? "hit" : "MISS", naive ? "hit" : "miss",
                    offset.toFixed(1), geom.tol.toFixed(1)].join("/");
        };
    """)
    hit = ctx.get("__hit")

    # (layout px, displayed px, dpr) — a graph zoom of 0.5 halves the displayed
    # width against the layout width, 2.0 doubles it.
    cases = [
        ("graph 100%, dpr 1",   400, 300, 400, 1.0),
        ("graph 100%, dpr 2",   400, 300, 400, 2.0),
        ("graph 50%,  dpr 1",   400, 300, 200, 1.0),
        ("graph 50%,  dpr 2",   400, 300, 200, 2.0),
        ("graph 150%, dpr 1",   400, 300, 600, 1.0),
        ("graph 25%,  dpr 1",   800, 450, 200, 1.0),
    ]
    for (name, lw, lh, rw, dpr) in cases:
        for wipe in (0.03, 0.5, 0.97):
            got = hit(lw, lh, rw, dpr, wipe, True)
            good, naive, offset, tol = got.split("/")
            # The old conversion is only WRONG where its error exceeds the grab
            # tolerance; within it, hitting was never the bug. So: the fixed
            # conversion must always hit, and the old one must miss exactly
            # where it was off by more than the tolerance.
            drifted = float(offset) > float(tol)
            ok = good == "hit" and (naive == "miss" if drifted else naive == "hit")
            check(f"divider grab zone follows the divider  [{name}, wipe {wipe}]",
                  ok, f"fixed={good} legacy={naive} "
                      f"legacy offset {offset}px vs tolerance {tol}px")


# ---------------------------------------------------------------------------
# 4b. match_reference reaches the preview; the preview parks no matrices
# ---------------------------------------------------------------------------

def test_preview_reference_and_memo():
    """Two regressions in the preview service.

    match_reference used to preview as a 1:1 no-op: the browser cannot measure
    an IMAGE, nothing shipped the reference's size, so the viewer and the
    server both planned a passthrough while the node itself resized. And every
    preview render memoised its matrices under keys that carry the pan offset,
    which never repeat — on a GPU that was VRAM held for nothing.
    """
    src = _plate(120, 160, seed=5)
    ref = torch.zeros(1, 45, 80, 3)
    res = rescale.BatRescale().run(src, "match_reference", 1.0, 1024, 1.0,
                                   "lanczos", 1, False, reference=ref)
    # The ui is stashed to a sidecar now; load_ui gives back the full dict.
    from batpack.bat_ui_ref import load_ui
    ui = load_ui(res["ui"])
    check("run() ships the reference size in ui",
          ui.get("ref_w") == [80] and ui.get("ref_h") == [45],
          f"ref_w={ui.get('ref_w')} ref_h={ui.get('ref_h')}")

    entry = {"frame": src, "batch": None,
             "meta": {"frame": 0, "ref_w": 80, "ref_h": 45}}
    p = rescale.params_from_request({"mode": "match_reference"})
    cache = rescale._map_matrix.__defaults__[-1]
    cache.clear()
    before = len(cache)
    _u8, info = rescale.render_pair(entry, p, [0, 0, 160, 120], 160, 120, 0)
    check("render_pair falls back to the cached reference size",
          info["res"] == [80, 45], f"res={info['res']}")
    check("preview renders do not grow the matrix memo",
          len(cache) == before, f"{before} -> {len(cache)} entries")


def test_preview_halves_match_at_scale_1():
    """At scale 1 the two halves hold the same pixels, so they must look the
    same: one display filter for both, whatever the zoom and magnify setting.
    (The unscaled half used to get lanczos while the rescaled half got
    nearest, so scale 1 looked pixelated on the rescaled side.)"""
    src = _plate(120, 160, seed=9)
    entry = {"frame": src, "batch": None, "meta": {"frame": 0}}
    p = rescale.params_from_request({"mode": "scale", "scale": 1.0})
    for magnify in ("nearest", "smooth"):
        for label, roi, out in (("zoomed in", [40, 30, 32, 24], (256, 192)),
                                ("fit", [0, 0, 160, 120], (80, 60))):
            u8, info = rescale.render_pair(entry, p, roi, out[0], out[1], 0, magnify=magnify)
            top, bottom = u8[:out[1]], u8[out[1]:]
            # Lanczos enlargement from two slab offsets can round one 8-bit
            # level apart; nearest and area are exact.
            tol = 1 if (magnify == "smooth" and label == "zoomed in") else 0
            check(f"scale 1, {magnify}, {label}: both halves identical",
                  int(abs(top.astype(int) - bottom.astype(int)).max()) <= tol and info["psnr"] is None,
                  f"max diff {int(abs(top.astype(int) - bottom.astype(int)).max())}, psnr {info['psnr']}")


# ---------------------------------------------------------------------------
# 4c. The ringing control and the mask output
# ---------------------------------------------------------------------------

def test_ringing_and_mask():
    """`ringing` must leave "off" untouched (saved workflows render as before),
    and the two clamps must do what they say — including in a region render,
    which has to stay the crop of the full frame it always was."""
    edge = torch.zeros(1, 16, 64, 3)
    edge[:, :, 32:] = 50.0                         # a scene-linear hard edge
    for filt in ("lanczos", "bicubic"):
        for ow in (37, 128):
            off = rescale.resample_region(edge, 16, ow, filt)
            neg = rescale.resample_region(edge, 16, ow, filt, ringing="negative")
            loc = rescale.resample_region(edge, 16, ow, filt, ringing="local")
            check(f"ringing off is the plain resample  [{filt} ->{ow}]",
                  torch.equal(off, rescale.resample_region(edge, 16, ow, filt, ringing="off"))
                  and float(off.min()) < -1.0)
            check(f"ringing negative clamps only below 0  [{filt} ->{ow}]",
                  float(neg.min()) >= 0.0 and torch.equal(neg, off.clamp(min=0.0)))
            check(f"ringing local stays inside the source range  [{filt} ->{ow}]",
                  float(loc.min()) >= 0.0 and float(loc.max()) <= 50.0,
                  f"[{float(loc.min()):.3f}, {float(loc.max()):.3f}]")

    # Region exactness under the local clamp, same harness as test 1.
    src = _plate(360, 480, seed=4) * 8.0
    fh, fw = src.shape[1], src.shape[2]
    for out_h, out_w in ((137, 211), (540, 720)):
        full = rescale.resample_region(src, out_h, out_w, "lanczos", ringing="local")
        sx, sy = out_w / fw, out_h / fh
        worst = 0.0
        for (dx0, dy0, dw, dh) in ((0, 0, 31, 23), (out_w - 40, out_h - 30, 40, 30),
                                   (out_w // 3, out_h // 4, out_w // 5, out_h // 6)):
            sl_x0, sl_x1 = rescale._pad_interval(dx0 / sx, (dx0 + dw) / sx, dw, "lanczos", 0, fw)
            sl_y0, sl_y1 = rescale._pad_interval(dy0 / sy, (dy0 + dh) / sy, dh, "lanczos", 0, fh)
            got = rescale.resample_region(
                src[:, sl_y0:sl_y1, sl_x0:sl_x1], dh, dw, "lanczos",
                src_x=dx0 / sx, src_y=dy0 / sy, src_w=dw / sx, src_h=dh / sy,
                off_x=sl_x0, off_y=sl_y0, ringing="local")
            worst = max(worst, float((got - full[:, dy0:dy0 + dh, dx0:dx0 + dw]).abs().max()))
        check(f"region == full-frame crop with ringing=local  [->{out_w}x{out_h}]",
              worst < 1e-3, f"max |Δ| = {worst:.2e}")

    node = rescale.BatRescale()
    check("mask is the last output", rescale.BatRescale.RETURN_TYPES[-1] == "MASK"
          and rescale.BatRescale.RETURN_TYPES[:4] == ("IMAGE", "INT", "INT", "FLOAT"))
    img = _plate(120, 160, seed=6)
    r = node.run(img, "factor", 0.5, 1024, 1.0, "lanczos", 1, False)["result"]
    check("no mask connected -> one empty frame at the output size",
          tuple(r[4].shape) == (1, 60, 80) and float(r[4].abs().max()) == 0.0,
          str(tuple(r[4].shape)))
    m = torch.zeros(2, 120, 160)
    m[:, 30:90, 40:120] = 1.0
    for s_, want in ((0.5, (2, 60, 80)), (2.0, (2, 240, 320))):
        r = node.run(img, "factor", s_, 1024, 1.0, "lanczos", 1, False, mask=m)["result"]
        mo = r[4]
        check(f"mask follows the image  [x{s_}]",
              tuple(mo.shape) == want and tuple(r[0].shape[1:3]) == want[1:]
              and 0.0 <= float(mo.min()) and float(mo.max()) <= 1.0
              and abs(float(mo.mean()) - float(m.mean())) < 0.02,
              f"{tuple(mo.shape)} mean {float(mo.mean()):.3f} vs {float(m.mean()):.3f}")
    # A mask at a different size than the image still lands on the image's
    # output size — it is the output image it has to register with.
    r = node.run(img, "width", 1.0, 100, 1.0, "lanczos", 1, False,
                 mask=torch.ones(1, 30, 40))["result"]
    check("an odd-sized mask lands on the output size",
          tuple(r[4].shape) == (1, 75, 100), str(tuple(r[4].shape)))


# ---------------------------------------------------------------------------
# 5. The extension parses, registers, and keeps its hands off other nodes
# ---------------------------------------------------------------------------

def test_wheel_capture_mark():
    """Nodes 2.0 hands every wheel to the graph unless the target is inside a
    focused `[data-capture-wheel="true"]` element. The viewer focuses `root`
    on pointerdown, so `root` must carry the mark, or the wheel zooms the graph
    instead of the picture (it did until 2026-12-03). Source check: building
    the viewer needs a DOM."""
    src = open(os.path.join(PACK, "web", "bat_rescale.js"), encoding="utf-8").read()
    check("the viewer root is marked data-capture-wheel",
          'root.setAttribute("data-capture-wheel", "true")' in src)
    check("... and it is the element a click focuses", "root.focus(" in src)


def test_extension_loads():
    try:
        import quickjs           # noqa: F401
    except ImportError:
        print("SKIP  extension load — pip install quickjs to run it")
        return

    ctx = _js_context()
    ok = ctx.eval("!!globalThis.__registered && "
                  "typeof globalThis.__registered.beforeRegisterNodeDef === 'function'")
    check("extension evaluates and registers", bool(ok))

    ctx.eval("""
        globalThis.__ran = false;
        globalThis.__touched = false;
        (async function () {
            const ext = globalThis.__registered;
            const other = { prototype: {} };
            await ext.beforeRegisterNodeDef(other, { name: "SomeOtherNode" }, app);
            globalThis.__touched = !!other.prototype.onNodeCreated;
            const mine = { prototype: {} };
            await ext.beforeRegisterNodeDef(mine, { name: "Bat_Rescale" }, app);
            globalThis.__ran = typeof mine.prototype.onNodeCreated === "function"
                            && typeof mine.prototype.onExecuted === "function";
        })();
    """)
    # beforeRegisterNodeDef is async, so the promise above is still a pending
    # job at this point — quickjs does not pump its own microtask queue.
    for _ in range(64):
        try:
            if not ctx.execute_pending_job():
                break
        except AttributeError:
            break

    check("hooks onNodeCreated / onExecuted for Bat_Rescale",
          bool(ctx.eval("globalThis.__ran")))
    check("leaves other node types alone",
          not bool(ctx.eval("globalThis.__touched")))


# ---------------------------------------------------------------------------
# 6. Workflows saved before `ringing` existed still load, and still queue
# ---------------------------------------------------------------------------

def test_legacy_ringing_restore():
    """The viewer's DOM widget is serialised positionally after the Python
    widgets (it sets only options.serialize), so every save made before
    `ringing` ends [..., preview_frame, <viewer value>] and positional restore
    hands that value to `ringing` — "Value not in list" on the next queue.

    Drives the real prototype onConfigure the extension installs, after a
    restore step that mirrors the frontend's (LGraphNode.configure: every
    widget without `serialize === false` takes the next positional value, or
    its named value when named restore is on)."""
    try:
        import quickjs           # noqa: F401
    except ImportError:
        print("SKIP  legacy ringing restore — pip install quickjs to run it")
        return

    ctx = _js_context()
    ctx.eval("""
        globalThis.__proto = null;
        (async function () {
            const nt = { prototype: {} };
            await globalThis.__registered.beforeRegisterNodeDef(nt, { name: "Bat_Rescale" }, app);
            globalThis.__proto = nt.prototype;
        })();
    """)
    for _ in range(64):
        try:
            if not ctx.execute_pending_job():
                break
        except AttributeError:
            break
    ctx.eval("""
        globalThis.__load = function (payload) {
            const j = JSON.parse(payload);
            const W = (name, value, extra) => Object.assign({ name, value, options: {} }, extra || {});
            const node = Object.create(globalThis.__proto);
            node.widgets = [
                W("mode", "factor"), W("scale", 1.0), W("target", 1024),
                W("megapixels", 1.0), W("filter", "lanczos"), W("multiple_of", 1),
                W("clamp_output", false), W("preview_frame", 0),
                W("ringing", "off", { options: { values: ["off", "negative", "local"] } }),
                // The viewer: options.serialize only, like addBatDOMWidget.
                W("bat_rescale_viewer", "", { options: { serialize: false } }),
            ];
            // Only saved slots survive configure — an old save has no mask.
            node.inputs = j.inputs; node.outputs = j.outputs;
            const info = { widgets_values: j.values, inputs: j.inputs, outputs: j.outputs };
            if (j.named) info.widgets_values_named = j.named;
            let i = 0;
            for (const w of node.widgets) {
                if (w.serialize === false) continue;
                if (j.named && j.namedRestore) {
                    if (Object.prototype.hasOwnProperty.call(j.named, w.name)) w.value = j.named[w.name];
                } else if (i < j.values.length) {
                    w.value = j.values[i];
                }
                i++;
            }
            node.onConfigure(info);
            const get = (n) => node.widgets.find((w) => w.name === n).value;
            return JSON.stringify([get("ringing"), get("preview_frame"), get("filter")]);
        };
    """)
    load = ctx.get("__load")

    OLD = ["factor", 0.5, 1024, 1.0, "bicubic", 8, False, 3]
    old_in = [{"name": "image", "type": "IMAGE"}, {"name": "reference", "type": "IMAGE"}]
    old_out = [{"name": n, "type": t} for n, t in
               (("image", "IMAGE"), ("width", "INT"), ("height", "INT"), ("scale", "FLOAT"))]
    new_in = old_in + [{"name": "mask", "type": "MASK"}]
    new_out = old_out + [{"name": "mask", "type": "MASK"}]
    named_old = dict(zip(["mode", "scale", "target", "megapixels", "filter",
                          "multiple_of", "clamp_output", "preview_frame",
                          "bat_rescale_viewer"], OLD + [""]))
    cases = [
        ("old save, trailing viewer ''",   OLD + [""],   None, False, old_in, old_out, "off"),
        ("old save, trailing viewer null", OLD + [None], None, False, old_in, old_out, "off"),
        ("old save, no trailing slot",     OLD,          None, False, old_in, old_out, "off"),
        ("old save with named values (positional restore)",
         OLD + [""], named_old, False, old_in, old_out, "off"),
        ("old save with named values (named restore)",
         OLD + [""], named_old, True, old_in, old_out, "off"),
        ("new save holding 'local'",       OLD + ["local", ""], None, False, new_in, new_out, "local"),
        ("new save, named 'negative'",     OLD + ["negative", ""],
         dict(named_old, ringing="negative"), True, new_in, new_out, "negative"),
    ]
    for (name, values, named, named_restore, ins, outs, want) in cases:
        got = json.loads(load(json.dumps({
            "values": values, "named": named, "namedRestore": named_restore,
            "inputs": ins, "outputs": outs})))
        check(f"legacy restore: {name}",
              got == [want, 3, "bicubic"], f"ringing={got[0]!r} preview_frame={got[1]} filter={got[2]}")

    # The editor never addresses a slot by index, so the mask input/output an
    # old save lacks cannot shift anything it reads.
    src = open(os.path.join(PACK, "web", "bat_rescale.js"), encoding="utf-8").read()
    check("viewer never indexes node.inputs / node.outputs",
          not re.search(r"\.(inputs|outputs)\s*\[", src))


def test_processing():
    print("\nprocessing: device, Cancel, progress, RGBA")
    torch.manual_seed(7)
    with torch.inference_mode():                     # what ComfyUI 0.45 hands a node
        rgb = torch.rand(6, 24, 32, 3)
        rgba = torch.cat([rgb, torch.ones(6, 24, 32, 1)], dim=-1)

    plain = rescale.resize_batch(rgb, 12, 16, "lanczos")
    opaque = rescale.resize_batch(rgba, 12, 16, "lanczos")
    check("an opaque RGBA frame: same colour as the RGB resize, alpha stays 1",
          torch.allclose(opaque[..., :3], plain, atol=1e-5)
          and torch.allclose(opaque[..., 3], torch.ones_like(opaque[..., 3]), atol=1e-5))

    # Opaque red on the left, a transparent pixel whose stored colour is green
    # on the right: straight resampling drags the green into the red edge.
    edge = torch.zeros(1, 8, 16, 4)
    edge[..., :8, 0] = 1.0
    edge[..., :8, 3] = 1.0
    edge[..., 8:, 1] = 1.0
    out = rescale.resize_batch(edge, 8, 6, "lanczos")
    straight = rescale.resample_region(edge, 8, 6, "lanczos")
    covered = out[..., 3] > 0.05
    check("premultiplied: no green fringe where the result has coverage",
          float(out[..., 1][covered].abs().max()) < 1e-5,
          f"max green {float(out[..., 1][covered].abs().max()):.4f}")
    check("...which straight resampling did have",
          float(straight[..., 1][straight[..., 3] > 0.05].max()) > 0.05)
    check("alpha stays inside [0,1] (lanczos rings it otherwise)",
          float(out[..., 3].min()) >= 0.0 and float(out[..., 3].max()) <= 1.0
          and (float(straight[..., 3].min()) < 0.0 or float(straight[..., 3].max()) > 1.0))
    clear = rescale.resize_batch(torch.zeros(1, 8, 8, 4).index_fill_(3, torch.tensor([1]), 1.0), 4, 4, "lanczos")
    check("a fully transparent frame comes out colour 0, alpha 0",
          float(clear.abs().max()) == 0.0)

    calls = {"n": 0}
    real_check = rescale._interrupt.check

    def cancel_on_third():
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("interrupted")
    rescale._interrupt.check = cancel_on_third
    try:
        rescale.resize_batch(rgb, 12, 16, "lanczos", chunk=2, progress=True)
        cancelled = False
    except RuntimeError:
        cancelled = True
    finally:
        rescale._interrupt.check = real_check
    check("Cancel is honoured between chunks", cancelled and calls["n"] == 3)

    seen = []
    real_progress = rescale._interrupt.progress
    rescale._interrupt.progress = lambda n: types.SimpleNamespace(update=seen.append)
    try:
        rescale.resize_batch(rgb, 12, 16, "lanczos", chunk=4, progress=True)
    finally:
        rescale._interrupt.progress = real_progress
    check("the progress bar advances by each chunk, to the whole batch", seen == [4, 2], str(seen))

    real_chunk = rescale._resize_chunk
    state = {"oom": True, "devs": []}

    def oom_once(src, oh, ow, filt, ringing, dev):
        state["devs"].append(str(dev))
        if state["oom"]:
            state["oom"] = False
            raise torch.cuda.OutOfMemoryError("fake")
        return real_chunk(src, oh, ow, filt, ringing, dev)
    rescale._resize_chunk = oom_once
    try:
        got = rescale.resize_batch(rgb, 12, 16, "lanczos", chunk=4)
    finally:
        rescale._resize_chunk = real_chunk
    check("out of GPU memory: the chunk is redone on the CPU, result unchanged",
          torch.allclose(got, plain, atol=1e-6) and state["devs"][-1] == "cpu", str(state["devs"]))

    node = rescale.BatRescale()
    res = node.run(rgb, "factor", 0.5, 1024, 1.0, "lanczos", 1, False)["result"]
    check("the node: an inference-mode batch resizes, on the input's device",
          tuple(res[0].shape) == (6, 12, 16, 3) and res[0].device == rgb.device)


def test_sizing():
    print("\nsizing: box fit / fill / pad, never_upscale, pixel_aspect")
    P = rescale.plan_size
    check("defaults are the old plan exactly",
          P(1080, 1920, "factor", 0.5, 1024, 1.0, 1) == P(1080, 1920, "factor", 0.5, 1024, 1.0, 1,
                                                          never_upscale=False, pixel_aspect=1.0))
    check("box fit: 3840x1600 into 1920x1080 is 1920x800",
          P(1600, 3840, "box", 1, 1, 1, 1, box_w=1920, box_h=1080, box_fit="fit") == (800, 1920))
    check("box fill: covers the box (2592x1080 before the crop)",
          P(1600, 3840, "box", 1, 1, 1, 1, box_w=1920, box_h=1080, box_fit="fill") == (1080, 2592))
    check("never_upscale holds factor 2 at the source size",
          P(540, 960, "factor", 2.0, 1, 1, 1, never_upscale=True) == (540, 960))
    check("...and lets a downscale through",
          P(540, 960, "factor", 0.5, 1, 1, 1, never_upscale=True) == (270, 480))
    check("pixel_aspect 2 desqueezes: 1000x1000 anamorphic -> 2000x1000",
          P(1000, 1000, "factor", 1.0, 1, 1, 1, pixel_aspect=2.0) == (1000, 2000))
    check("...and modes size the desqueezed frame (width 1920)",
          P(1000, 1000, "width", 1, 1920, 1, 1, pixel_aspect=2.0) == (960, 1920))
    check("canvas: fill and pad land on the box, fit doesn't",
          (rescale.box_canvas(1080, 2592, "box", 1920, 1080, "fill"),
           rescale.box_canvas(800, 1920, "box", 1920, 1080, "pad"),
           rescale.box_canvas(800, 1920, "box", 1920, 1080, "fit")) == ((1080, 1920), (1080, 1920), (800, 1920)))

    node = rescale.BatRescale()
    with torch.inference_mode():
        img = torch.rand(2, 40, 96, 3)
        msk = torch.ones(2, 40, 96)
    r = node.run(img, "box", 1, 1, 1, "bilinear", 1, False, box_width=48, box_height=36,
                 box_fit="pad", mask=msk)["result"]
    check("pad: output is the box, width/height say so",
          (tuple(r[0].shape), r[1], r[2]) == ((2, 36, 48, 3), 48, 36), f"{tuple(r[0].shape)} {r[1]}x{r[2]}")
    check("...the image sits centred on black, the mask is 0 on the border",
          float(r[0][:, :8].abs().max()) == 0.0 and float(r[0][:, -8:].abs().max()) == 0.0
          and float(r[4][:, :8].max()) == 0.0 and float(r[4][:, 18].min()) > 0.99)
    r = node.run(img, "box", 1, 1, 1, "bilinear", 1, False, box_width=48, box_height=36, box_fit="fill")["result"]
    check("fill: exactly the box, no black anywhere",
          tuple(r[0].shape) == (2, 36, 48, 3) and float(r[0].min()) > 0.0)

    try:
        import quickjs           # noqa: F401
    except ImportError:
        print("SKIP  sizing JS checks — pip install quickjs")
        return
    ctx = _js_context()
    ctx.eval("""
        setBatWidgetHidden = function (n, w, h) { w.hidden = h; };
        globalThis.__plan2 = function (h, w, p) { const r = planSize(h, w, p); return r.h + "x" + r.w; };
    """)
    import itertools
    bad = []
    for (h, w), mode, fit, nu, pa in itertools.product(
            [(1080, 1920), (1600, 3840), (37, 61)], ["factor", "width", "long_edge", "megapixels", "box"],
            ["fit", "fill", "pad"], [False, True], [1.0, 2.0, 1.33]):
        args = dict(mode=mode, scale=1.7, target=1500, megapixels=2.5, multiple_of=8,
                    never_upscale=nu, pixel_aspect=pa, box_width=1280, box_height=720, box_fit=fit)
        py = P(h, w, mode, 1.7, 1500, 2.5, 8, never_upscale=nu, pixel_aspect=pa,
               box_w=1280, box_h=720, box_fit=fit)
        js = ctx.eval(f"__plan2({h}, {w}, {json.dumps(args)})")
        if js != f"{py[0]}x{py[1]}":
            bad.append(f"{args} {w}x{h}: py {py} js {js}")
    check("planSize JS mirrors plan_size with box / never_upscale / pixel_aspect", not bad, "; ".join(bad[:3]))

    def shown(mode):
        names = ["mode", "scale", "target", "megapixels", "box_width", "box_height", "box_fit", "filter"]
        ctx.eval("globalThis.__n = {widgets: %s};" % json.dumps(
            [{"name": n, "value": mode if n == "mode" else 0} for n in names]))
        ctx.eval("syncModeWidgets(__n)")
        return [w["name"] for w in json.loads(ctx.eval("JSON.stringify(__n.widgets)")) if not w.get("hidden")]
    check("factor shows scale only", shown("factor") == ["mode", "scale", "filter"])
    check("width shows target", shown("width") == ["mode", "target", "filter"])
    check("box shows the box widgets", shown("box") == ["mode", "box_width", "box_height", "box_fit", "filter"])
    check("match_reference shows none of them", shown("match_reference") == ["mode", "filter"])

    ctx.eval("""globalThis.__r = {widgets: [
        {name: "never_upscale", value: ""}, {name: "pixel_aspect", value: 1.5},
        {name: "box_width", value: 1280}, {name: "box_height", value: 720}, {name: "box_fit", value: "nope"}]};""")
    ctx.eval("repairLegacySizing(__r, {widgets_values: []})")
    got = {w["name"]: w["value"] for w in json.loads(ctx.eval("JSON.stringify(__r.widgets)"))}
    check("repair: a stray viewer value and an unknown fit go back to the defaults, good values stay",
          got == {"never_upscale": False, "pixel_aspect": 1.5, "box_width": 1280, "box_height": 720, "box_fit": "fit"}, str(got))
    ctx.eval("repairLegacySizing(__r, {widgets_values_named: {mode: 'factor'}})")
    got = {w["name"]: w["value"] for w in json.loads(ctx.eval("JSON.stringify(__r.widgets)"))}
    check("repair: a named save from before them gets the defaults",
          got["pixel_aspect"] == 1.0 and got["box_width"] == 1920)


def test_views():
    print("\nviewer: difference and exposure (render_pair)")
    src = _plate(120, 160, seed=11)
    # In [0,1] for the diff check, so the 8-bit halves it compares against
    # aren't clipped (the plate itself reaches 1.4).
    entry = {"frame": src.clamp(0, 1), "batch": None, "meta": {"frame": 0}}
    roi, out = [0, 0, 160, 120], (80, 60)
    base = {"mode": "factor", "scale": 0.5}
    u8, info = rescale.render_pair(entry, rescale.params_from_request(base), roi, *out, 0)
    d8, dinfo = rescale.render_pair(entry, rescale.params_from_request(dict(base, view="diff")), roi, *out, 0)
    top, bottom = u8[:out[1]].astype(int), u8[out[1]:].astype(int)
    check("diff: the original half is unchanged", (d8[:out[1]].astype(int) == top).all())
    want = (abs(bottom - top) * 8).clip(0, 255)
    # Compared where neither 8-bit half is clipped: where lanczos overshoots
    # past 0 or 1 the float diff is the truer number, which is the point of
    # taking it in float. Elsewhere 8-bit rounding x8 bounds the gap.
    unclipped = (bottom > 0) & (bottom < 255) & (top > 0) & (top < 255)
    gap = abs(d8[out[1]:].astype(int) - want)
    check("diff: the rescaled half is |rescaled - original| x8 (from the float values)",
          int(gap[unclipped].max()) <= 9, f"max {int(gap[unclipped].max())}")
    check("...and the readout numbers don't change", dinfo["rms"] == info["rms"] and dinfo["psnr"] == info["psnr"])
    e8, _ = rescale.render_pair(entry, rescale.params_from_request(dict(base, exposure=-1.0)), roi, *out, 0)
    check("exposure -1 EV halves both sides (superwhites come into view)",
          int(abs(e8[:out[1]].astype(int) - (top / 2.0).round().astype(int)).max()) <= 1
          or float((e8[:out[1]] < 255).mean()) > float((u8[:out[1]] < 255).mean()))
    hot = {"frame": src * 4.0, "batch": None, "meta": {"frame": 0}}
    h8, _ = rescale.render_pair(hot, rescale.params_from_request(dict(base, exposure=-2.0)), roi, *out, 0)
    c8, _ = rescale.render_pair(hot, rescale.params_from_request(base), roi, *out, 0)
    check("a 4x superwhite plate at -2 EV shows its detail (clipped flat at 0 EV)",
          int(h8.std()) > int(c8.std()) and float((c8 == 255).mean()) > 0.5)
    p = rescale.params_from_request({"view": "bogus", "exposure": 99})
    check("bad values are bounded: view normal, exposure <= 10", p["view"] == "normal" and p["exposure"] == 10.0)


if __name__ == "__main__":
    test_processing()
    test_views()
    test_sizing()
    test_region_exact()
    test_blend_parity()
    test_plan_size_parity()
    test_divider_hit_test()
    test_preview_reference_and_memo()
    test_preview_halves_match_at_scale_1()
    test_ringing_and_mask()
    test_legacy_ringing_restore()
    test_wheel_capture_mark()
    test_extension_loads()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all checks passed")
