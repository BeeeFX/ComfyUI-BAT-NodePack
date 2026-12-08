#!/usr/bin/env python
"""
Prove 🦇 Video Combine's codec widgets reach combine().

    $ python tests/verify_video_combine_inputs.py

The codec widgets (crf, preset, profile, bit_depth, alpha, compression, …) are
added by web/bat_video_combine.js per format, so INPUT_TYPES never declared
them. ComfyUI's executor keeps a non-link prompt input only when the class
declares it (execution.get_input_data → comfy_execution.graph.get_input_info),
so until 2026-12-03 every render silently used the JSON defaults: ProRes 4444
came out HQ 4:2:2, a 10-bit h264 came out 8-bit.

`_executor_keeps` below mirrors get_input_info's category lookup line for line
(importing execution itself needs comfy.model_management, which a CPU-only CI
box cannot import). The rest checks that the fix changed nothing else: the
node's face (/object_info) and the set of inputs validation walks.
"""

import json
import os
import sys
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
_server.web = types.SimpleNamespace(Response=object, json_response=object,
                                    FileResponse=object)
sys.modules.setdefault("server", _server)

import importlib.util                                 # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "batpack", os.path.join(PACK, "__init__.py"),
    submodule_search_locations=[PACK])
batpack = importlib.util.module_from_spec(_spec)
sys.modules["batpack"] = batpack
_spec.loader.exec_module(batpack)
vc = sys.modules["batpack.bat_video_combine"]

FAILURES = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{('  ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


def _executor_keeps(valid_inputs, name):
    """comfy_execution.graph.get_input_info's category lookup: a constant
    prompt input reaches the node only if this finds a category."""
    if "required" in valid_inputs and name in valid_inputs["required"]:
        return valid_inputs["required"][name]
    if "optional" in valid_inputs and name in valid_inputs["optional"]:
        return valid_inputs["optional"][name]
    if "hidden" in valid_inputs and name in valid_inputs["hidden"]:
        return valid_inputs["hidden"][name]
    return None


def main():
    it = vc.BatVideoCombine.INPUT_TYPES()
    formats = vc._load_formats()

    print("\ncodec widgets reach combine()")
    for label, fmt in formats.items():
        for name in (fmt.get("widgets") or {}):
            info = _executor_keeps(it, name)
            check(f"{label}: {name} is kept", info is not None and len(info) >= 1)
    for name in ("loop_count", "pingpong"):
        check(f"retired {name} is still accepted by name", _executor_keeps(it, name) is not None)
    check("an unknown key is still dropped", _executor_keeps(it, "no_such_widget") is None)
    check("audio keeps its real type", _executor_keeps(it, "audio") == ("AUDIO",))

    print("\nwhat the kept values do")
    prores = formats.get("video/prores-mov")
    if prores is not None:
        vals = vc._resolve_widget_values(prores, {"profile": "4444"})
        check("ProRes profile 4444 is honoured", vals.get("profile") == "4444", repr(vals))
        check("... and derives a 4:4:4 pix_fmt", "444" in str(vals.get("pix_fmt")), repr(vals))

    print("\nvalues as API / Farm prompts send them")
    ffv1 = formats.get("video/ffv1-mkv")
    h264 = formats.get("video/h264-mp4")
    if ffv1 is not None and h264 is not None:
        check("a number for a string combo is accepted (slices 24 -> '24')",
              vc._resolve_widget_values(ffv1, {"slices": 24}).get("slices") == "24")
        v = vc._resolve_widget_values(h264, {"bit_depth": 10})
        check("... and drives its derived value (bit_depth 10 -> 10-bit pix_fmt)",
              v.get("bit_depth") == "10" and "10" in str(v.get("pix_fmt")), repr(v))
        check("a value that is really not on offer still falls back",
              vc._resolve_widget_values(ffv1, {"slices": 7}).get("slices") == "16")

    print("\nout-of-range numbers are clamped, and logged")
    if h264 is not None:
        import logging
        seen = []
        hd = logging.Handler()
        hd.emit = lambda r: seen.append(r.getMessage())
        vc.logger.addHandler(hd)
        try:
            hi = vc._resolve_widget_values(h264, {"crf": 99}).get("crf")
            lo = vc._resolve_widget_values(h264, {"crf": -5}).get("crf")
            st = vc._resolve_widget_values(h264, {"crf": "20"}).get("crf")
            ok = vc._resolve_widget_values(h264, {"crf": 23}).get("crf")
        finally:
            vc.logger.removeHandler(hd)
        check("crf 99 on h264 becomes 51 (libx264 refuses more)", hi == 51, repr(hi))
        check("crf -5 becomes 0", lo == 0, repr(lo))
        check("... both are logged", sum("outside" in m for m in seen) == 2, repr(seen))
        check("a numeric string is read as a number", st == 20 and isinstance(st, int), repr(st))
        check("an in-range value is untouched", ok == 23)

    print("\nfallback: the codec values are also read from the node's prompt entry")
    import torch
    check("UNIQUE_ID is a hidden input", it.get("hidden", {}).get("unique_id") == "UNIQUE_ID")
    seen_overrides = []

    class _Stop(Exception):
        pass

    def _capture(fmt, overrides):
        seen_overrides.append(dict(overrides))
        raise _Stop()

    real = vc._resolve_widget_values
    vc._resolve_widget_values = _capture
    img = torch.zeros(1, 8, 8, 3)
    prompt = {"5": {"class_type": "Bat_VideoCombine", "inputs": {
        "images": ["2", 0], "frame_rate": 24.0, "format": "video/prores-mov",
        "profile": "4444", "pix_fmt": "yuva444p10le", "loop_count": 3}}}
    try:
        for label, kw in (("nothing passed as an argument", {}),
                          ("an argument wins over the prompt entry", {"profile": "lt"})):
            seen_overrides.clear()
            try:
                vc.BatVideoCombine().combine(img, 24.0, "x", "video/prores-mov", False,
                                             prompt=prompt, unique_id="5", **kw)
            except _Stop:
                pass
            got = seen_overrides[0] if seen_overrides else {}
            want = kw.get("profile", "4444")
            check(f"{label}: profile {want}", got.get("profile") == want, repr(got))
            check(f"... links, static and retired inputs are not taken from it",
                  not ({"images", "frame_rate", "format", "loop_count"} & set(got)), repr(got))
    finally:
        vc._resolve_widget_values = real

    print("\nnothing else changed")
    face = json.loads(json.dumps(it))
    # `start_frame` (8 Dec 2026) is the one deliberate addition: a socket
    # (forceInput), appended last, so no widget slot moves. No codec name may
    # appear here.
    check("/object_info lists only `audio` and the `start_frame` socket as optional",
          list(face["optional"].keys()) == ["audio", "start_frame"], repr(face["optional"]))
    check("...and start_frame is a socket, not a widget",
          face["optional"]["start_frame"][1].get("forceInput") is True)
    check("validation walks the same keys",
          set(it["required"]) | set(it["optional"]) ==
          {"images", "frame_rate", "filename_prefix", "format", "save_output", "audio", "start_frame"})
    check("input_order is unchanged", list(it["optional"].keys()) == ["audio", "start_frame"])

    print("\ntemp files are unique per encode")
    import tempfile
    import torch
    with tempfile.TemporaryDirectory(prefix="bat_vc_audio_") as tmp:
        audio = {"waveform": torch.zeros(1, 2, 64), "sample_rate": 48000}
        paths = {vc._audio_to_pcm_path(audio, tmp) for _ in range(5)}
        check("five back-to-back audio wavs get five names", len(paths) == 5, repr(paths))

    print("\nEXR DWA level")
    try:
        import OpenImageIO as oiio
    except ImportError:
        oiio = None
        print("  skip  (no OpenImageIO)")
    exr = formats.get("image/exr-sequence")
    if oiio is not None and exr is not None:
        import logging
        seen = []
        h = logging.Handler()
        h.emit = lambda r: seen.append(r.getMessage())
        vc.logger.addHandler(h)
        levels = {}
        try:
            with tempfile.TemporaryDirectory(prefix="bat_vc_dwa_") as tmp:
                for want in (0, 1, 60):
                    vals = vc._resolve_widget_values(
                        exr, {"compression": "dwaa", "dwa_level": want, "bit_depth": "16f"})
                    out = os.path.join(tmp, f"l{want}", "f.%04d.exr")
                    os.makedirs(os.path.dirname(out))
                    vc._write_sequence_oiio(torch.rand(1, 32, 48, 3), exr, vals, out, None)
                    first = os.path.join(os.path.dirname(out), sorted(os.listdir(os.path.dirname(out)))[0])
                    inp = oiio.ImageInput.open(first)
                    levels[want] = inp.spec().getattribute("openexr:dwaCompressionLevel")
                    inp.close()
        finally:
            vc.logger.removeHandler(h)
        check("dwa_level 0 is written as 1 (OpenEXR reads 0 as its default 45)",
              levels.get(0) == 1.0, repr(levels))
        # Said by the range clamp (min 1) or, for a direct caller, the writer.
        check("... and says so", any("DWA level 0" in m or "dwa_level=0" in m for m in seen),
              repr(seen))
        check("other levels are written as asked", levels.get(1) == 1.0 and levels.get(60) == 60.0,
              repr(levels))
        check("the widget no longer offers 0", exr["widgets"]["dwa_level"].get("min") == 1)

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
