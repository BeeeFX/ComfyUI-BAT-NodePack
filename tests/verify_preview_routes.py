#!/usr/bin/env python
"""
The editors' full-resolution preview routes do their image encoding off the
event loop.

    $ python tests/verify_preview_routes.py

Advanced Blend, Layered Images, Rescale and Lines each serve a PNG of a region
the artist is looking at, on every pan / zoom / slider tweak. The render
already ran in the executor; the PNG encode after it ran on the aiohttp event
loop. At a 4K fullscreen region that is 0.2-1.8 s of zlib per request, and
while it runs ComfyUI sends nothing else: no progress, no websocket messages,
no other request.

Each route is driven with a stubbed cache entry and render (the render itself
is covered by each node's own test); what is checked is which thread called
Image.fromarray, and that the response is still a PNG / JPEG.
"""

import asyncio
import os
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PACK))
sys.path.insert(0, COMFY)


class _Routes:
    def _deco(self, *a, **k):
        def wrap(fn):
            return fn
        return wrap
    get = post = put = delete = patch = _deco


_server = types.ModuleType("server")
_server.PromptServer = types.SimpleNamespace(
    instance=types.SimpleNamespace(routes=_Routes(),
                                   send_sync=lambda *a, **k: None))
sys.modules.setdefault("server", _server)

import importlib.util                                 # noqa: E402

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
from PIL import Image                                 # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "batpack", os.path.join(PACK, "__init__.py"),
    submodule_search_locations=[PACK])
batpack = importlib.util.module_from_spec(_spec)
sys.modules["batpack"] = batpack
_spec.loader.exec_module(batpack)

FAILURES = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{('  ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


class _Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


_encoded_on = []
_orig_fromarray = Image.fromarray


def _spy(*a, **k):
    _encoded_on.append(threading.current_thread() is threading.main_thread())
    return _orig_fromarray(*a, **k)


U8 = (np.random.default_rng(0).random((16, 24, 3)) * 255).astype(np.uint8)


def drive(label, mod, handler, body, patches, want_type):
    saved = {k: getattr(mod, k) for k in patches}
    for k, v in patches.items():
        setattr(mod, k, v)
    _encoded_on.clear()
    Image.fromarray = _spy
    try:
        resp = asyncio.run(handler(_Req(body)))
    except Exception as exc:
        check(f"{label}: route answers", False, repr(exc))
        return
    finally:
        Image.fromarray = _orig_fromarray
        for k, v in saved.items():
            setattr(mod, k, v)
    check(f"{label}: route answers 200 with {want_type}",
          getattr(resp, "status", None) == 200 and resp.content_type == want_type,
          f"{getattr(resp, 'status', None)} {getattr(resp, 'content_type', None)}")
    check(f"{label}: the image is encoded off the event loop",
          bool(_encoded_on) and not any(_encoded_on), str(_encoded_on))


def main():
    print("\npreview routes encode in the executor")
    if not hasattr(sys.modules.get("batpack.bat_advanced_blend"), "_bat_advanced_blend_render"):
        print("SKIP  preview routes not registered (no aiohttp?)")
        return 0

    ab = sys.modules["batpack.bat_advanced_blend"]
    drive("Advanced Blend", ab, ab._bat_advanced_blend_render,
          {"node_id": "1", "roi": [0, 0, 24, 16], "out_w": 24, "out_h": 16},
          {"_cache_get": lambda k: {"a": torch.zeros(1, 16, 24, 3)},
           "_run_matches": lambda e, b: True,
           "render_region": lambda *a, **k: U8}, "image/png")

    li = sys.modules["batpack.bat_layered_images"]
    drive("Layered Images", li, li._bat_layered_render,
          {"node_id": "1", "roi": [0, 0, 24, 16], "out_w": 24, "out_h": 16},
          {"_cache_get": lambda k: {"layers": [[torch.zeros(1, 16, 24, 3)]]},
           "_run_matches": lambda e, b: True,
           "render_region": lambda *a, **k: U8}, "image/png")

    rs = sys.modules["batpack.bat_rescale"]
    drive("Rescale", rs, rs._bat_rescale_render,
          {"token": "t", "roi": [0, 0, 24, 16], "out_w": 24, "out_h": 16},
          {"_cache_get": lambda k: {"frame": torch.zeros(1, 16, 24, 3)},
           "render_pair": lambda *a, **k: (U8, {"ok": True})}, "image/png")

    ln = sys.modules["batpack.bat_lines"]
    entry = {"meta": {"frame": 0}}
    drive("Lines", ln, ln._bat_lines_render, {"token": "t"},
          {"_cache_get": lambda k: entry,
           "render_preview": lambda *a, **k: (U8[..., 0], {"ok": True})}, "image/png")
    drive("Lines (source)", ln, ln._bat_lines_render, {"token": "t", "want": "source"},
          {"_cache_get": lambda k: entry,
           "source_preview": lambda *a, **k: (U8, True)}, "image/jpeg")

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
