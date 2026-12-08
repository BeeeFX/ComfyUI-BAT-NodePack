#!/usr/bin/env python
"""
Checks for the December RAM / Cancel sweep (CPU, no server):

1. Long frame loops poll Cancel once per frame and report progress
   (Despill, Animated Uncrop, Roto, Animated Grade).
2. Uncrop blends only inside the paste rect, in place, and the result equals
   the full-plate formula (plate * (1 - m) + paste_canvas * m).
3. The editors' thumbnail strip (bat_strip) is reused for the same input
   batch and rebuilt for a new one or after an in-place change.
4. Outputs nothing reads are stubs, and only then: Crop / Animated Crop
   rect_mask, Batch Format's grey control_video. The node id comes from the
   executing context, so none of these declares UNIQUE_ID (cache key).

    python tests/verify_ram_cancel.py
"""

import importlib
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


try:
    import torch
except ImportError:
    print("skip  (no torch)")
    sys.exit(0)


def load(name):
    if "ramtest" not in sys.modules:
        pkg = types.ModuleType("ramtest")
        pkg.__path__ = [PACK]
        sys.modules["ramtest"] = pkg
    return importlib.import_module(f"ramtest.{name}")


class Counter:
    def __init__(self):
        self.checks = 0
        self.steps = 0

    def check(self):
        self.checks += 1

    def progress(self, total):
        me = self

        class Bar:
            def update(self, k=1):
                me.steps += k
        return Bar()


def with_counter(mod):
    c = Counter()
    mod._interrupt = c
    return c


def main():
    torch.manual_seed(0)
    n, H, W = 6, 40, 64
    plate = torch.rand(n, H, W, 3)
    alpha = torch.rand(n, H, W)

    print("\nCancel and progress, once per frame")
    ds = load("bat_despill")
    c = with_counter(ds)
    ds.BatDespill().run(plate, alpha, "srgb", "green", 0.8, "black")
    check("Despill polls Cancel per frame", c.checks == n, c.checks)
    check("Despill reports progress per frame", c.steps == n, c.steps)

    ag = load("bat_animated_grade")
    c = with_counter(ag)
    st = json.dumps({"keyframes": {"0": {"lift": 0.0}, str(n - 1): {"lift": 0.3}}})
    ag.BatAnimatedGrade().grade(plate, st)
    check("Animated Grade polls per run and reports every frame", c.checks == n and c.steps == n, (c.checks, c.steps))

    ro = load("bat_roto")
    c = with_counter(ro)
    # Points are [x, y, in-handle x, y, out-handle x, y] (bat_roto.js).
    pts = [[x, y, x, y, x, y] for x, y in ((5, 5), (30, 5), (30, 30), (5, 30))]
    shape = {"closed": True, "keyframes": {"0": pts}}
    ro.BatRoto().render(plate, json.dumps({"shapes": [shape]}))
    check("Roto polls Cancel per frame", c.checks == n, c.checks)

    cr, ac, un = load("bat_crop"), load("bat_animated_crop"), load("bat_uncrop")
    c = with_counter(un)
    kf = {"keyframes": {"0": {"x": 4, "y": 4, "w": 24, "h": 16, "angle": 0.0},
                        str(n - 1): {"x": 30, "y": 20, "w": 24, "h": 16, "angle": 0.0}}}
    r = ac.BatAnimatedCrop().crop(plate, json.dumps(kf), 8, False, "1:1", False, "black")
    un.BatUncrop().uncrop(r["result"][0], r["result"][1], "stretch", "bilinear", 4)
    check("Animated Uncrop polls Cancel per frame", c.checks == n, c.checks)

    print("\nUncrop blends the rect in place")
    r = cr.BatCrop().crop(plate, -6, 10, 32, 24, 0.0, 8, False, "1:1", False, "black")
    proc = r["result"][0] * 0.5 + 0.2
    out, m = un.BatUncrop().uncrop(proc, r["result"][1], "stretch", "bilinear", 5)
    x0, y0 = 0, 10
    canvas = torch.zeros_like(plate)
    canvas[:, 10:34, 0:26, :] = proc[:, :, 6:32, :]
    ref = plate * (1.0 - m.unsqueeze(-1)) + canvas * m.unsqueeze(-1)
    check("equals the full-plate formula, off-canvas rect", torch.equal(out, ref),
          (out - ref).abs().max().item())
    check("outside the rect the plate is untouched", torch.equal(out[:, :, 40:], plate[:, :, 40:]))
    check("the input plate itself is not modified", not torch.equal(plate, out))

    print("\nthumbnail strip reuse")
    sm = load("bat_strip")
    sm._cache.clear()           # the nodes above already stripped `plate`
    calls = []
    orig = sm._build
    sm._build = lambda t: calls.append(1) or orig(t)
    try:
        a = sm.preview_strip(plate)
        b = sm.preview_strip(plate)
        check("same batch: built once", len(calls) == 1 and a == b, len(calls))
        sm.preview_strip(plate.clone())
        check("another batch: built again", len(calls) == 2)
        plate.add_(0.0)                          # in-place op bumps _version
        sm.preview_strip(plate)
        check("an in-place change: built again", len(calls) == 3)
        # ComfyUI runs every node under torch.inference_mode() (0.45 and
        # later), so the batch an editor strips is an inference tensor, which
        # has no version counter: reading _version raised, and Roto / Animated
        # Crop / Animated Grade crashed on every run.
        with torch.inference_mode():
            inf = torch.rand(6, 8, 8, 3)
            try:
                c1 = sm.preview_strip(inf)
                c2 = sm.preview_strip(inf)
                ok, err = True, ""
            except RuntimeError as e:
                ok, err = False, str(e)
        check("an inference tensor builds its strip (no RuntimeError)", ok, err)
        check("...and the same inference tensor hits the cache", ok and c1 == c2 and len(calls) == 4, len(calls))
        c3 = sm.preview_strip(inf)                # outside inference_mode too
        check("...also when read outside inference_mode", c3 == c1 and len(calls) == 4, len(calls))
    finally:
        sm._build = orig
    big = torch.rand(500, 8, 8, 3)
    f, stride = sm.preview_strip(big)
    check("long clips are capped at 240 thumbnails", len(f) <= 240 and stride == 3, (len(f), stride))

    print("\noutputs nothing reads")
    try:
        from comfy_execution.utils import CurrentNodeContext
    except ImportError:
        print("  skip  (no ComfyUI on the path)")
        CurrentNodeContext = None
    if CurrentNodeContext is not None:
        hooks = load("bat_prompt_hooks")
        unwired = {"5": {"class_type": "Bat_Crop", "inputs": {}},
                   "9": {"class_type": "X", "inputs": {"image": ["5", 0]}}}
        wired = {"5": {"class_type": "Bat_Crop", "inputs": {}},
                 "9": {"class_type": "X", "inputs": {"m": ["5", 3]}}}
        with CurrentNodeContext("p", "5", None):
            check("output_wanted: unwired slot", hooks.output_wanted(unwired, 3) is False)
            check("output_wanted: wired slot", hooks.output_wanted(wired, 3) is True)
            r = cr.BatCrop().crop(plate, 4, 4, 24, 16, 0.0, 8, False, "1:1", True, "black", None, unwired)
            check("Crop: unwired rect_mask is a stub", tuple(r["result"][3].shape) == (1, 1, 1))
            r = cr.BatCrop().crop(plate, 4, 4, 24, 16, 0.0, 8, False, "1:1", True, "black", None, wired)
            check("Crop: wired rect_mask is full size", tuple(r["result"][3].shape) == (n, H, W))
        check("output_wanted with no context can't tell: True", hooks.output_wanted(unwired, 3) is True)
        check("output_wanted with no prompt: True", hooks.output_wanted(None, 3) is True)
        for cls in (cr.BatCrop, ac.BatAnimatedCrop, load("bat_batch_format").BatBatchFormat):
            hidden = cls.INPUT_TYPES().get("hidden", {})
            check(f"{cls.__name__} declares PROMPT but not UNIQUE_ID",
                  "PROMPT" in hidden.values() and "UNIQUE_ID" not in hidden.values(), hidden)
        groups = hooks._PRUNED_GROUPS
        check("prompt hook keys the cache for the new pruned outputs",
              groups.get("Bat_Crop") == ((3,),) and groups.get("Bat_BatchFormat") == ((2,),), groups)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
