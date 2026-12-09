#!/usr/bin/env python
"""
The high-precision preview tile: bat_hdr_preview.py encodes, the JS decodes.

Every live HDR canvas (HDR Tonal Composite, Advanced Blend, Layered Images,
Exposure Bracket / Merge, Grade, Animated Grade) gets its pixels through
`hdr_tile` -> `decodeHdrTile`. The tile used to be spaced linearly between the
frame's min and max, so one firefly at 200 left the shadows a few codes and
the canvases showed banded / black shadows the render did not have.

* Python encode -> the real `decodeHdrTile` (quickjs, browser APIs stubbed
  around an already-inflated buffer) keeps 0.001-0.01 linear within 1e-3
  relative next to a 200 firefly; values above 1 and below 0 come back.
* An 8-bit plate still lands on 256 distinct codes (Grade's Inspect test).
* A format-1 (linear) tile, as a cached payload from an older run would
  hold, still decodes; an unknown format throws so callers use their JPEG.

    python tests/verify_hdr_preview_tile.py
"""

import base64
import importlib.util
import json
import os
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
JS = os.path.join(PACK, "web", "bat_hdr_preview.js")

_spec = importlib.util.spec_from_file_location(
    "bat_hdr_preview", os.path.join(PACK, "bat_hdr_preview.py"))
hp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hp)

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


# The decoder's browser APIs, reduced to handing back a buffer Python already
# inflated: zlib + base64 are lossless transport and not what is under test.
STUBS = """
var __raw = null, __out = null, __err = null;
function atob(s) { return ""; }
function Blob() {}
Blob.prototype.stream = function () { return { pipeThrough: function () { return {}; } }; };
function DecompressionStream() {}
function Response() {}
Response.prototype.arrayBuffer = function () {
    return Promise.resolve(Uint16Array.from(__raw).buffer);
};
"""


def make_ctx():
    import quickjs
    ctx = quickjs.Context()
    src = open(JS, encoding="utf-8").read()
    src = src.replace("export async function", "async function").replace(
        "export function", "function")
    ctx.eval(STUBS)
    ctx.eval(src)
    return ctx


def js_decode(ctx, tile, raw_u16):
    ctx.set("__raw_json", json.dumps([int(x) for x in raw_u16]))
    ctx.eval("__raw = JSON.parse(__raw_json); __out = null; __err = null;")
    ctx.eval(f"decodeHdrTile({json.dumps(tile)})"
             ".then(function (r) { __out = JSON.stringify(Array.from(r.data)); },"
             "      function (e) { __err = String(e); });")
    while ctx.execute_pending_job():
        pass
    err = ctx.eval("__err")
    if err:
        return None, err
    return np.array(json.loads(ctx.eval("__out")), dtype=np.float64), None


def raw_codes(tile):
    blob = zlib.decompress(base64.b64decode(tile["data"]))
    return np.frombuffer(blob, dtype="<u2")


def main():
    ctx = make_ctx()

    print("\nshadows next to a firefly")
    h, w = 32, 48
    shadows = np.geomspace(0.001, 0.01, h * w * 3).reshape(h, w, 3)
    plate = shadows.copy()
    plate[0, 0] = 200.0                 # the firefly
    plate[0, 1] = (-0.05, 0.5, 3.0)     # below 0, mid, above white
    plate = plate.astype(np.float32)
    tile = hp.hdr_tile(torch.from_numpy(plate), max_dim=64, sample="area")
    got, err = js_decode(ctx, tile, raw_codes(tile))
    check("decodes", err is None, err or "")
    if got is not None:
        got = got.reshape(h, w, 3)
        ref = plate.astype(np.float64)
        mask = np.ones((h, w), bool)
        mask[0, :2] = False
        rel = np.abs(got[mask] - ref[mask]) / ref[mask]
        check("0.001-0.01 linear within 1e-3 relative of a 200 firefly",
              float(rel.max()) < 1e-3, f"max rel err {float(rel.max()):.3e}")
        print(f"  ..    shadow max rel err {float(rel.max()):.3e}")
        for (y, x, c), want in (((0, 0, 0), 200.0), ((0, 1, 0), -0.05),
                                ((0, 1, 1), 0.5), ((0, 1, 2), 3.0)):
            v = got[y, x, c]
            check(f"{want} survives (within 1e-3 relative)",
                  abs(v - want) <= 1e-3 * abs(want), f"got {v}")

    print("\nan 8-bit plate keeps its 256 levels")
    ramp = (np.arange(256, dtype=np.float32) / 255.0)
    p8 = np.repeat(np.repeat(ramp[None, :, None], 4, axis=0), 3, axis=2)
    t8 = hp.hdr_tile(torch.from_numpy(p8), max_dim=256)
    codes = raw_codes(t8)
    check("256 distinct codes", len(np.unique(codes)) == 256, str(len(np.unique(codes))))
    d8, err = js_decode(ctx, t8, codes)
    if d8 is not None:
        e8 = float(np.abs(d8 - p8.reshape(-1)).max())
        # A log code near white is ~1.3e-4 relative: 1/30 of an 8-bit step.
        check("8-bit levels decode within 2.5e-4", e8 < 2.5e-4, f"{e8:.3e}")

    print("\nolder and newer tile formats")
    # Format 1, built the way bat_hdr_preview.py did before format 2.
    lo, hi = -0.5, 4.0
    vals = np.linspace(lo, hi, 300)
    q = np.clip((vals - lo) / (hi - lo) * 65535.0 + 0.5, 0, 65535).astype("<u2")
    old = {"data": "", "w": 100, "h": 1, "lo": lo, "hi": hi}
    d1, err = js_decode(ctx, old, q)
    check("a format-1 (linear) tile still decodes",
          d1 is not None and float(np.abs(d1 - vals).max()) < (hi - lo) / 65535 + 1e-6,
          err or (f"{float(np.abs(d1 - vals).max()):.3e}" if d1 is not None else ""))
    _, err = js_decode(ctx, dict(tile, v=99), raw_codes(tile))
    check("an unknown format throws (callers fall back to the JPEG)", err is not None)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
