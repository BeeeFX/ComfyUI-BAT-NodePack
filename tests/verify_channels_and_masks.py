#!/usr/bin/env python
"""
Feed the crop / grade / roto nodes the IMAGE and MASK shapes other packs emit.

    $ python tests/verify_channels_and_masks.py

ComfyUI's IMAGE is nominally (B,H,W,3) and MASK (B,H,W), but plenty of nodes
hand over something else: core's Join Image with Alpha and most background
removers give (B,H,W,4), a few give (B,H,W,1), and some masks arrive as a bare
(H,W). Every case below used to fail the node outright:

* RGBA / 1-channel IMAGE: the editor's preview JPEG. Pillow 13 (the ComfyUI
  0.45 env) refuses `Image.fromarray(arr, "RGB")` for a 4- or 1-channel array,
  where older Pillow quietly scrambled the thumbnail — so this broke with the
  0.45 upgrade even though the crop / grade maths handle any channel count.
* Uncrop of an RGBA plate with an RGB (or grey) processed crop: a 3-vs-4
  channel mismatch in the paste. Now the shared channels are composited and
  the plate keeps its alpha.
* (H,W) or (B,H,W,1) MASK: read as (B,H,W), H became the batch size and the
  resize further down failed ("size shape must match input shape").

Runs on CPU, no server.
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

import torch                                          # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "batpack", os.path.join(PACK, "__init__.py"),
    submodule_search_locations=[PACK])
batpack = importlib.util.module_from_spec(_spec)
sys.modules["batpack"] = batpack
_spec.loader.exec_module(batpack)
M = {name: importlib.import_module(f"batpack.{name}") for name in (
    "bat_crop", "bat_animated_crop", "bat_ref_aligner", "bat_grade",
    "bat_animated_grade", "bat_roto", "bat_uncrop", "bat_points_editor",
    "bat_masks", "bat_rescale", "bat_advanced_blend", "bat_layered_images",
    "bat_wan_batch_format", "bat_vace_batch", "bat_despill")}

FAILURES = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{('  ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


def runs(name, fn):
    """Run fn(); a raised exception is a failed check, the result is returned."""
    try:
        out = fn()
    except Exception as exc:                          # the thing under test
        check(name, False, f"{type(exc).__name__}: {exc}")
        return None
    check(name, True)
    return out


def img(c, n=2, h=40, w=56):
    torch.manual_seed(c)
    return torch.rand(n, h, w, c)


def crop(image, mask=None):
    return M["bat_crop"].BatCrop().crop(
        image, 8, 8, 24, 16, 0.0, 8, False, "free", True, "black", mask=mask)


def anim_crop(image, mask=None):
    st = json.dumps({"keyframes": {"0": {"x": 8, "y": 8, "w": 24, "h": 16, "angle": 0.0}}})
    return M["bat_animated_crop"].BatAnimatedCrop().crop(
        image, st, 8, False, "free", True, "black", mask=mask)


def ref_align(image, mask=None):
    return M["bat_ref_aligner"].RefAligner().align(
        image, image, 0, 0, 1.0, 0.0, "edge_pixel", "128,128,128", True, mask=mask)


def grade(image, mask=None):
    return M["bat_grade"].BatGrade().grade(
        image, 0.0, 1.0, 0.1, 1.2, 1.0, 0.0, 1.0, False, False, 0, mask=mask)


def anim_grade(image, mask=None):
    st = json.dumps({"keyframes": {"0": {"gain": 1.5}}})
    return M["bat_animated_grade"].BatAnimatedGrade().grade(image, st, mask=mask)


def roto(image):
    return M["bat_roto"].BatRoto().render(image, '{"shapes":[]}')


NODES = (("Crop", crop), ("Animated Crop", anim_crop), ("Ref Aligner", ref_align),
         ("Grade", grade), ("Animated Grade", anim_grade))


def four_d_masks():
    """(N,H,W,1) and (N,1,H,W) masks, the shapes other packs emit. Before the
    shared as_mask_batch, Rescale read (1,H,W,1) as H one-row frames and five
    other nodes crashed or produced the wrong shape."""
    print("\n4-D MASK inputs ((N,H,W,1) and (N,1,H,W))")
    n, h, w = 2, 40, 56
    base = torch.rand(n, h, w)
    shapes = {"(N,H,W)": base, "(N,H,W,1)": base[..., None], "(N,1,H,W)": base[:, None],
              "(H,W)": base[0], "(1,H,W,1)": base[:1, ..., None]}
    for label, m in shapes.items():
        got = M["bat_masks"].as_mask_batch(m)
        want = base[:1] if label in ("(H,W)", "(1,H,W,1)") else base
        check(f"as_mask_batch {label} -> (M,H,W)", got is not None and torch.equal(got, want),
              str(tuple(got.shape)) if got is not None else "None")
    for label, m in shapes.items():
        if label == "(N,H,W)":
            continue
        frames = 1 if label in ("(H,W)", "(1,H,W,1)") else n
        out = runs(f"Rescale mask {label}", lambda m=m: M["bat_rescale"]._resize_mask(m, 20, 28, "cpu"))
        if out is not None:
            check("... keeps its frame count and size", tuple(out.shape) == (frames, 20, 28), str(tuple(out.shape)))
        out = runs(f"Advanced Blend mask {label}",
                   lambda m=m: M["bat_advanced_blend"].BatAdvancedBlend._prep_mask(m, n, "cpu", torch.float32))
        if out is not None:
            check("... aligned to (n,H,W)", tuple(out.shape) == (n, h, w), str(tuple(out.shape)))
        out = runs(f"Layered Images mask {label}",
                   lambda m=m: M["bat_layered_images"]._mask_frames(m, 0, n, "cpu", torch.float32))
        if out is not None:
            check("... frames 0..n as (n,H,W)", tuple(out.shape) == (n, h, w), str(tuple(out.shape)))
        out = runs(f"Batch Format mask {label}", lambda m=m: M["bat_wan_batch_format"]._normalize_mask(m))
        if out is not None:
            check("... (M,H,W)", tuple(out.shape[1:]) == (h, w), str(tuple(out.shape)))
        out = runs(f"VACE mask {label}", lambda m=m: M["bat_vace_batch"]._resize_mask(m, 20, 28))
        if out is not None:
            check("... resized to (M,20,28)", tuple(out.shape) == (frames, 20, 28), str(tuple(out.shape)))
        check(f"VACE size of {label}", M["bat_vace_batch"]._hw(m, True) == (h, w),
              str(M["bat_vace_batch"]._hw(m, True)))
        fg = torch.rand(frames, h, w, 3)
        ds = M["bat_despill"].BatDespill()
        out = runs(f"Despill alpha {label}",
                   lambda m=m, fg=fg: ds.run(fg, m, "sRGB", "green", 0.5, "black"))
        if out is not None:
            res = out["result"] if isinstance(out, dict) else out
            check("... foreground keeps its shape", tuple(res[0].shape) == tuple(fg.shape), str(tuple(res[0].shape)))


def main():
    with torch.inference_mode():
        four_d_masks()
    print("\nRGBA and 1-channel IMAGEs (Pillow 13 preview)")
    for c in (4, 1):
        for label, fn in NODES:
            runs(f"{label}: {c}-channel IMAGE", lambda fn=fn: fn(img(c)))
        runs(f"Roto: {c}-channel IMAGE", lambda: roto(img(c)))
    out = runs("Grade keeps the channel count", lambda: grade(img(4))["result"][0])
    if out is not None:
        check("... (4 in, 4 out)", out.shape[-1] == 4, str(tuple(out.shape)))

    print("\nRGBA through Grade / Animated Grade: alpha is never graded")
    rgba = img(4)
    g = M["bat_grade"].BatGrade()
    out = runs("Grade master path on RGBA (lift 0.1, gain 1.2)", lambda: grade(rgba)["result"][0])
    if out is not None:
        check("... alpha untouched", torch.equal(out[..., 3], rgba[..., 3].float()))
    cg = json.dumps({"r": {"gain": 1.3}, "saturation": 0.5})
    out = runs("Grade per-channel path on RGBA", lambda: g.grade(
        rgba, 0.0, 1.0, 0.1, 1.2, 1.0, 0.0, 1.0, False, False, 0, channel_grade=cg)["result"][0])
    if out is not None:
        check("... keeps 4 channels", out.shape[-1] == 4, str(tuple(out.shape)))
        check("... alpha untouched", out.shape[-1] == 4 and torch.equal(out[..., 3], rgba[..., 3].float()))
    clip = img(4, n=6)
    st = json.dumps({"keyframes": {"0": {"gain": 1.5}, "3": {"gain": 1.5, "saturation": 0.4}}})
    out = runs("Animated Grade on RGBA, per-channel keys on part of the range",
               lambda: M["bat_animated_grade"].BatAnimatedGrade().grade(clip, st)["result"][0])
    if out is not None:
        check("... keeps 4 channels and alpha", out.shape[-1] == 4 and torch.equal(out[..., 3], clip[..., 3].float()),
              str(tuple(out.shape)))

    print("\nUncrop: processed channels differ from the plate")
    unc = M["bat_uncrop"].BatUncrop()
    plate = img(4)
    for label, cropper, angle in (("Crop", crop, None), ("Animated Crop", anim_crop, None),
                                  ("rotated Crop", None, 20.0)):
        if cropper is None:
            res = M["bat_crop"].BatCrop().crop(plate, 8, 8, 24, 16, angle, 8, False,
                                                "free", True, "black")["result"]
        else:
            res = cropper(plate)["result"]
        cropped, info = res[0], res[1]
        for pc in (3, 1):
            proc = (1.0 - cropped[..., :pc]).contiguous()
            out = runs(f"Uncrop after {label}: {pc}-channel processed onto RGBA plate",
                       lambda proc=proc, info=info: unc.uncrop(proc, info, "stretch", "bilinear", 0))
            if out is None:
                continue
            back, m = out
            check("... keeps 4 channels", back.shape[-1] == 4, str(tuple(back.shape)))
            check("... the plate's alpha is untouched", torch.equal(back[..., 3], plate[..., 3]))
            inside = m > 0.999
            if pc == 3 and angle is None:
                check("... RGB inside the rect is the processed image",
                      torch.allclose(back[..., :3][inside],
                                     (1.0 - plate[..., :3])[inside], atol=1e-5))
    rgb_plate = img(3)
    cropped, info = crop(rgb_plate)["result"][:2]
    out = runs("Uncrop: RGBA processed onto an RGB plate",
               lambda: unc.uncrop(torch.cat([cropped, torch.ones_like(cropped[..., :1])], -1),
                                  info, "stretch", "bilinear", 0))
    if out is not None:
        check("... comes out RGB", out[0].shape[-1] == 3)
    same = unc.uncrop(cropped, info, "stretch", "bilinear", 0)[0]
    check("matching channels: Uncrop round-trips exactly", torch.equal(same, rgb_plate))

    print("\nPoints Editor: cropped_image is the bbox in both bbox formats")
    pe = M["bat_points_editor"].BatPointsEditor()
    plate = img(3, n=1, h=64, w=80)
    box = json.dumps([{"startX": 10, "startY": 20, "endX": 50, "endY": 44}])
    for fmt in ("xyxy", "xywh"):
        out = runs(f"Points Editor {fmt}", lambda fmt=fmt: pe.pointdata(
            "", "", 80, 64, '[{"x": 30, "y": 30}]', "[]", False, box, fmt, plate)["result"])
        if out is not None:
            check(f"... {fmt}: cropped_image is plate[20:44, 10:50]",
                  torch.equal(out[4], plate[:, 20:44, 10:50, :]), str(tuple(out[4].shape)))

    print("\nGrade: the preview's mask frame is the one the render uses")
    image = img(3, n=3)
    masks = torch.stack([torch.full((40, 56), float(v)) for v in (0.0, 0.25, 0.5, 0.75, 1.0)])
    ui = M["bat_grade"].BatGrade().grade(image, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
                                         False, False, 4, mask=masks)["ui"]
    import base64
    import io as _io
    from PIL import Image as _Image
    payload = sys.modules["batpack.bat_ui_ref"].load_ui(ui)
    m = _Image.open(_io.BytesIO(base64.b64decode(payload["input_mask"][0])))
    val = m.getpixel((0, 0))
    check("preview_frame 4 on a 3-frame clip previews mask frame 2 (as rendered)",
          abs(val - 128) <= 1, f"got grey {val}")

    print("\nRef Aligner: a bad bg_color says so")
    import logging
    seen = []
    h = logging.Handler()
    h.emit = lambda r: seen.append(r.getMessage())
    logging.getLogger("BAT").addHandler(h)
    try:
        got = M["bat_ref_aligner"]._parse_rgb("255,0")
    finally:
        logging.getLogger("BAT").removeHandler(h)
    check("falls back to mid grey", got == (0.5, 0.5, 0.5))
    check("... and logs why", any("bg_color" in m for m in seen), repr(seen))
    check("a good value is still read", M["bat_ref_aligner"]._parse_rgb("255,0,51") == (1.0, 0.0, 0.2))

    print("\nMASK shapes other than (B,H,W)")
    torch.manual_seed(7)
    base = (torch.rand(2, 40, 56) > 0.5).float()
    shapes = {"(H,W)": base[0], "(B,H,W,1)": base.unsqueeze(-1), "(B,1,H,W)": base.unsqueeze(1)}
    for label, fn in NODES:
        want = fn(img(3), mask=base)["result"]
        for sname, m in shapes.items():
            got = runs(f"{label}: {sname} mask", lambda fn=fn, m=m: fn(img(3), mask=m)["result"])
            if got is not None and sname != "(H,W)":
                check(f"... {sname} gives the same output as (B,H,W)",
                      all(torch.equal(a, b) for a, b in zip(got, want)
                          if isinstance(a, torch.Tensor)))

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
