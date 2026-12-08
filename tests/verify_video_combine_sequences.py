#!/usr/bin/env python
"""
🦇 Video Combine writing frame sequences the way a VFX pipeline names them.

* A `####` run in filename_prefix names the frames ("sh010/comp.####" ->
  sh010/comp.1001.exr ...), no counter, no numbered subfolder.
* `start_frame` (a socket: wire 🦇 Loader's first_frame) sets the first number;
  unconnected it is 1001 for a #### prefix and 1 otherwise, as before.
* EXR frames carry framesPerSecond, which 🦇 Loader's fps 0 reads back.
* A #### folder may hold other renders: PNG metadata and a failed render's
  cleanup touch only this render's frames.

    python tests/verify_video_combine_sequences.py

Needs OpenImageIO (EXR) and ComfyUI's folder_paths on the path.
"""

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PACK))
sys.path.insert(0, COMFY)


# ── ComfyUI's `server` module, enough for the route decorators ───────────────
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
_server.web = types.SimpleNamespace(Response=object, json_response=object,
                                    FileResponse=object)
sys.modules.setdefault("server", _server)

try:
    import OpenImageIO as oiio
except ImportError:
    print("SKIP verify_video_combine_sequences: OpenImageIO is not installed")
    sys.exit(0)

import importlib.util                                 # noqa: E402

import folder_paths                                   # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "batpack", os.path.join(PACK, "__init__.py"),
    submodule_search_locations=[PACK])
batpack = importlib.util.module_from_spec(_spec)
sys.modules["batpack"] = batpack
_spec.loader.exec_module(batpack)
vc = sys.modules["batpack.bat_video_combine"]
import torch                                          # noqa: E402

_failures = []


def check(label, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}" + ("" if cond else f"  {detail}"))
    if not cond:
        _failures.append(label)


def fps_of(path):
    inp = oiio.ImageInput.open(path)
    try:
        return inp.spec().getattribute("FramesPerSecond")
    finally:
        inp.close()


def main():
    out = tempfile.mkdtemp(prefix="bat_vc_seq_")
    folder_paths.set_output_directory(out)
    node = vc.BatVideoCombine()
    with torch.inference_mode():
        images = torch.rand(3, 8, 12, 3)
    try:
        print("\ninputs")
        opt = vc.BatVideoCombine.INPUT_TYPES()["optional"]
        check("start_frame is a socket only (no widget to shift widgets_values)",
              opt["start_frame"][0] == "INT" and opt["start_frame"][1].get("forceInput") is True)
        check("the static widgets are unchanged",
              list(vc.BatVideoCombine.INPUT_TYPES()["required"]) ==
              ["images", "frame_rate", "filename_prefix", "format", "save_output"])

        print("\n#### prefix, EXR")
        r = node.combine(images, 24.0, "sh010/comp.####", "image/exr-sequence", True)
        names = sorted(os.listdir(os.path.join(out, "sh010")))
        check("frames named from the prefix, from 1001, no subfolder",
              names == ["comp.1001.exr", "comp.1002.exr", "comp.1003.exr"], str(names))
        check("framesPerSecond in the header: 24/1",
              tuple(fps_of(os.path.join(out, "sh010", "comp.1001.exr"))) == (24, 1))
        ui = r["ui"]["gifs"][0]
        check("the preview addresses the pattern in sh010",
              (ui["filename"], ui["subfolder"], ui["is_sequence"]) == ("comp.%04d.exr", "sh010", True), str(ui))
        check("...and carries the first frame's number for the player", ui.get("first_frame") == 1001, str(ui))
        node.combine(images, 23.976, "sh010/ntsc.####", "image/exr-sequence", True)
        check("23.976 is written as 24000/1001",
              tuple(fps_of(os.path.join(out, "sh010", "ntsc.1001.exr"))) == (24000, 1001))
        loader = sys.modules["batpack.bat_loader"].BatLoader()
        res = loader.load(os.path.join(out, "sh010", "ntsc.####.exr"))["result"]
        check("🦇 Loader reads it back: 23.976 fps, first_frame 1001",
              (round(res[8], 3), res[9]) == (23.976, 1001), str(res[8:10]))
        node.combine(images, 24.0, "sh010/comp.####", "image/exr-sequence", True, start_frame=1050)
        check("start_frame 1050 numbers from 1050",
              all(os.path.isfile(os.path.join(out, "sh010", f"comp.{n}.exr")) for n in (1050, 1051, 1052)))
        node.combine(images, 24.0, "typed.####.exr", "image/exr-sequence", True)
        check("a prefix that already ends .exr: no double extension, in output/ itself",
              os.path.isfile(os.path.join(out, "typed.1001.exr")))
        node.combine(images, 24.0, "pad/shot_#####_v2", "image/exr-sequence", True)
        check("padding and text after the run are kept",
              os.path.isfile(os.path.join(out, "pad", "shot_01001_v2.exr")))
        try:
            node.combine(images, 24.0, "../escape/comp.####", "image/exr-sequence", True)
            escaped = os.path.exists(os.path.join(os.path.dirname(out), "escape"))
        except Exception:
            escaped = False
        check("a #### prefix can't write outside output/", not escaped)

        print("\n#### prefix, PNG (ffmpeg)")
        os.makedirs(os.path.join(out, "plates"))
        other = os.path.join(out, "plates", "unrelated.png")
        shutil.copy(os.path.join(PACK, "docs", "assets", sorted(
            f for f in os.listdir(os.path.join(PACK, "docs", "assets")) if f.endswith(".png"))[0]), other)
        before = open(other, "rb").read()
        node.combine(images, 24.0, "plates/p_####", "image/png-sequence", True, start_frame=1001,
                     prompt={"1": {"class_type": "X", "inputs": {}}})
        pngs = sorted(f for f in os.listdir(os.path.join(out, "plates")) if f.startswith("p_"))
        check("ffmpeg writes p_1001..p_1003 (-start_number)", pngs == ["p_1001.png", "p_1002.png", "p_1003.png"], str(pngs))
        check("an unrelated PNG in the folder is left alone (no metadata spliced in)",
              open(other, "rb").read() == before)
        check("...while the rendered frames carry the prompt",
              b"prompt" in open(os.path.join(out, "plates", "p_1002.png"), "rb").read())

        print("\nwithout ####: as before")
        node.combine(images, 24.0, "BatVideo", "image/png-sequence", True)
        dirs = sorted(d for d in os.listdir(out) if d.startswith("BatVideo_"))
        check("numbered subfolder, frames from 00001", bool(dirs) and sorted(os.listdir(os.path.join(out, dirs[0])))[0] == "00001.png")
        node.combine(images, 24.0, "BatVideo", "image/exr-sequence", True, start_frame=1001)
        dirs = sorted(d for d in os.listdir(out) if d.startswith("BatVideo_"))
        check("...and a wired start_frame numbers them from it", sorted(os.listdir(os.path.join(out, dirs[-1])))[0] == "01001.exr")

        print("\nplayer readout (web/bat_video_combine.js)")
        try:
            import quickjs
        except ImportError:
            print("  skip  (pip install quickjs)")
        else:
            import re
            js = open(os.path.join(PACK, "web", "bat_video_combine.js"), encoding="utf-8").read()
            ctx = quickjs.Context()
            for fn in ("printfToHashes", "frameCounterText"):
                body = re.search(r"export function %s\(.*?\n\}\n" % fn, js, re.S).group(0)
                ctx.eval(body.replace("export function", "function"))
            check("caption: comp.%04d.exr reads comp.####.exr",
                  ctx.eval("printfToHashes('comp.%04d.exr')") == "comp.####.exr"
                  and ctx.eval("printfToHashes('%05d.png')") == "#####.png")
            check("a sequence from 1001 reads 'frame 1003 (1001–1006)' on its 3rd frame",
                  ctx.eval("frameCounterText(2, 6, 1001)") == "frame 1003 (1001\u20131006)")
            check("no first number (a movie, an old preview): 'frame 3 / 6' as before",
                  ctx.eval("frameCounterText(2, 6, null)") == "frame 3 / 6")

        print("\na failed render cleans up only its own frames")
        keep = [os.path.join(out, "sh010", f"comp.{n}.exr") for n in (1001, 1002, 1003)]
        vc._remove_partial_output(os.path.join(out, "sh010", "comp.%04d.exr"), range(1050, 1053))
        check("frames 1050-1052 removed, the 1001 render kept",
              all(os.path.isfile(k) for k in keep)
              and not os.path.exists(os.path.join(out, "sh010", "comp.1050.exr")))
    finally:
        shutil.rmtree(out, ignore_errors=True)

    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
