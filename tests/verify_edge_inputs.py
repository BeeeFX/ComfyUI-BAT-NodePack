#!/usr/bin/env python
"""
Edge inputs that used to crash or mislead (BAT review, December 2026), CPU only:

1. Framehold on an empty batch passes it through instead of failing.
2. List Length / Index / Batch treat a LATENT as a batch of its samples.
3. Convert Any takes numpy numbers and one-element tensors; numpy 0 is False.
4. Points Editor accepts a box with no points, still refuses an empty canvas,
   and clamps an HDR plate before making its preview.
5. Cryptomatte / EXR Layer keep their reported layer names on the node
   (properties), so another tab's node with the same id can't show them.

    python tests/verify_edge_inputs.py      # part 5 needs: pip install quickjs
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
    import numpy as np
    import torch
except ImportError:
    print("skip  (no torch)")
    sys.exit(0)


def load(name):
    if "edgepkg" not in sys.modules:
        pkg = types.ModuleType("edgepkg")
        pkg.__path__ = [PACK]
        sys.modules["edgepkg"] = pkg
    return importlib.import_module(f"edgepkg.{name}")


def test_framehold():
    print("\nFramehold")
    # Its module registers routes at import: give it a server with no-op ones.
    if "server" not in sys.modules or not hasattr(sys.modules["server"], "PromptServer"):
        class _Routes:
            def __getattr__(self, _verb):
                return lambda *a, **k: (lambda f: f)
        srv = types.ModuleType("server")
        srv.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=_Routes()))
        srv.web = types.SimpleNamespace(json_response=lambda *a, **k: None)
        sys.modules["server"] = srv
    try:
        fh = load("bat_framehold")
    except Exception as e:           # needs a PromptServer for its routes
        print(f"  skip  ({type(e).__name__}: {e})")
        return
    empty = torch.zeros(0, 8, 8, 3)
    try:
        out = fh.BatFramehold().run(empty, "0")
        res = out["result"] if isinstance(out, dict) else out
        check("an empty batch passes through", res[0].shape[0] == 0 and res[1] == 0)
    except Exception as e:
        check("an empty batch passes through", False, f"{type(e).__name__}: {e}")

    clip = torch.arange(10, dtype=torch.float32)[:, None, None, None].expand(10, 4, 4, 3).clone()
    first = lambda r: [int(v) for v in r[0][:, 0, 0, 0].tolist()]
    r = fh.BatFramehold().run(clip, "5", hold_length=-1)["result"]
    check("hold_length -1: frame 5 frozen for the clip's length", first(r) == [5] * 10 and r[1] == 10, first(r))
    r = fh.BatFramehold().run(clip, "2-4", hold_length=6)["result"]
    check("hold_length 6: the last picked frame fills", first(r) == [2, 3, 4, 4, 4, 4], first(r))
    r = fh.BatFramehold().run(clip, "2-4")["result"]
    check("hold_length left at 0: the selection, as before", first(r) == [2, 3, 4], first(r))


def test_lists():
    print("\nList nodes on a LATENT")
    lg = load("bat_logic")
    lat = {"samples": torch.rand(4, 4, 8, 8), "noise_mask": torch.rand(4, 1, 64, 64),
           "batch_index": [10, 11, 12, 13]}
    check("List Length counts the samples", lg.BatListLength().length(lat) == (4,))
    one = lg.BatListIndex().pick(lat, 2)[0]
    check("List Index keeps a LATENT", isinstance(one, dict) and tuple(one["samples"].shape) == (1, 4, 8, 8))
    check("...with that sample's mask and index",
          torch.equal(one["noise_mask"], lat["noise_mask"][2:3]) and one["batch_index"] == [12])
    check("negative index from the end", torch.equal(lg.BatListIndex().pick(lat, -1)[0]["samples"],
                                                      lat["samples"][3:4]))
    try:
        lg.BatListIndex().pick(lat, 4)
        check("out of range is refused", False)
    except IndexError:
        check("out of range is refused", True)
    j = lg.BatListBatch().join(lat, {"samples": torch.rand(2, 4, 8, 8)})[0]
    check("List Batch joins two LATENTs", isinstance(j, dict) and j["samples"].shape[0] == 6)
    try:
        lg.BatListBatch().join(lat, {"samples": torch.rand(2, 4, 16, 16)})
        check("mismatched latents are refused with a message", False)
    except ValueError as e:
        check("mismatched latents are refused with a message", "latents" in str(e))


def test_convert():
    print("\nConvert Any on numpy / tensor numbers")
    cv = load("bat_convert")
    c = cv.BatConvertAny()
    check("np.float32 -> float", c.convert(np.float32(2.5), "float") == (2.5,))
    check("np.int64 -> int", c.convert(np.int64(7), "int") == (7,))
    check("0-dim tensor -> float", c.convert(torch.tensor(3.25), "float") == (3.25,))
    check("one-element tensor -> int", c.convert(torch.tensor([4]), "int") == (4,))
    check("np.float32(0) -> False", c.convert(np.float32(0), "boolean") == (False,))
    try:
        c.convert(torch.rand(3), "float")
        check("a 3-element tensor is still refused", False)
    except TypeError:
        check("a 3-element tensor is still refused", True)


def test_points_editor():
    print("\nPoints Editor")
    try:
        pe = load("bat_points_editor")
    except Exception as e:
        print(f"  skip  ({type(e).__name__}: {e})")
        return
    node = pe.BatPointsEditor()
    box = json.dumps([{"startX": 4, "startY": 4, "endX": 20, "endY": 16}])
    try:
        out = node.pointdata("", "", 32, 24, "[]", "", False, box)
        check("a box with no points is a valid prompt", out[2] == [(4, 4, 20, 16)])
    except ValueError as e:
        check("a box with no points is a valid prompt", False, str(e))
    try:
        node.pointdata("", "", 32, 24, "[]", "", False, "[]")
        check("an empty canvas is still refused", False)
    except ValueError:
        check("an empty canvas is still refused", True)
    hdr = torch.full((1, 24, 32, 3), 4.0)
    hdr[..., 0] = -0.5
    res = node.pointdata("", "", 32, 24, '[{"x": 5, "y": 5}]', "", False, "[]", bg_image=hdr)
    ui = res.get("ui", {}) if isinstance(res, dict) else {}
    check("an HDR plate gives a preview, not an error", isinstance(res, dict) and bool(ui))


def test_layer_names_js():
    print("\nCryptomatte / EXR Layer: names kept on the node")
    try:
        import quickjs
    except ImportError:
        print("  skip  (pip install quickjs)")
        return
    sys.path.insert(0, HERE)
    from _harness import auto_stub_js, strip_modules
    src = open(os.path.join(PACK, "web", "bat_exr_layers.js"), encoding="utf-8").read()
    ctx = quickjs.Context()
    ctx.eval(auto_stub_js(src))
    ctx.eval("""
        var __ext = null, __listeners = {};
        var document = {addEventListener: function(){}};
        var console = {log: function(){}, warn: function(){}, error: function(){}};
        var api = {addEventListener: function(n, f){ __listeners[n] = f; }};
        function mk(id, type){ return {id: id, type: type, comfyClass: type, properties: {},
                                       setDirtyCanvas: function(){}}; }
        var inner = mk(5, "Bat_CryptomatteMatte");
        var top = mk(7, "Bat_ExrLayer");
        var sub = {getNodeById: function(i){ return i === 5 ? inner : null; }};
        var root = {getNodeById: function(i){ return i === 7 ? top : null; },
                    subgraphs: new Map([["s", sub]])};
        var app = {rootGraph: root, graph: root, registerExtension: function(o){ __ext = o; }};
    """)
    ctx.eval(strip_modules(src))
    ctx.eval("__ext.setup && __ext.setup();")
    ctx.eval("""
        __listeners["bat-layers"]({detail: {node: "7", layers: ["beauty", "depth"]}});
        __listeners["bat-layers"]({detail: {node: "12:5", layers: ["CryptoObject"]}});
    """)
    check("a root node keeps its names in properties",
          json.loads(ctx.eval("JSON.stringify(top.properties.bat_layer_names)")) == ["beauty", "depth"])
    check("a node inside a subgraph is found from its execution path",
          json.loads(ctx.eval("JSON.stringify(inner.properties.bat_layer_names)")) == ["CryptoObject"])


def main():
    test_framehold()
    test_lists()
    test_convert()
    test_points_editor()
    test_layer_names_js()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
