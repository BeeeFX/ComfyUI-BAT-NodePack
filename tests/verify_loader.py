#!/usr/bin/env python
"""
Prove 🦇 Loader reads what is on disk, for every kind of thing it accepts.

    $ ../../../env/bin/python tests/verify_loader.py

Everything here is built from scratch into a temp directory and compared against
an independent read of the same bytes — OpenImageIO for the EXRs, Pillow for the
stills — rather than against a stored expectation. A loader that quietly returns
the wrong pixels is the worst failure this pack can have, because every node
downstream inherits it and nothing looks broken.

What is covered
---------------
* Each branch end to end: a still, a ``####`` sequence, a folder, a movie, a
  single EXR and an EXR sequence.
* **Pixel equality**, not "roughly right": RGB and the 1-alpha mask are compared
  exactly against Pillow / OIIO for the paths that involve no resampling.
* **Frame ORDER**, which is the bug a batcher invites: EXR frames are decoded on
  a thread pool and land out of order, so the test writes a different value into
  each frame and checks the batch carries them ascending.
* **Layer aliasing** — the `cryptomatte` output must SHARE its tensors with
  `layers` rather than being a second copy of them. That is the difference
  between ~390 MB and ~780 MB per 2K frame on a comp EXR, and it is invisible
  unless something asserts it.
* **Overscan**: a sequence whose data window moves frame to frame, which is the
  case `auto` exists for. Verified in all three modes, including that `keep`
  still refuses it with a message naming the frame.
* **The skip / every-nth / cap window**, against the frame numbers in the
  filenames, so an off-by-one shows up as the wrong frame rather than the wrong
  count.
* **IS_CHANGED**: that it moves when a frame is rewritten on an identical mtime
  (the NFS case), when a frame is added, and not otherwise.

Needs OpenImageIO for the EXR half; without it those tests skip rather than fail.
"""

import json
import os
import shutil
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

import torch                                          # noqa: E402
from PIL import Image                                 # noqa: E402

import importlib.util                                 # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "batpack", os.path.join(PACK, "__init__.py"),
    submodule_search_locations=[PACK])
batpack = importlib.util.module_from_spec(_spec)
sys.modules["batpack"] = batpack
_spec.loader.exec_module(batpack)

BatLoader = batpack.NODE_CLASS_MAPPINGS["Bat_Loader"]
BatExrLayer = batpack.NODE_CLASS_MAPPINGS["Bat_ExrLayer"]
bat_loader = sys.modules["batpack.bat_loader"]

try:
    import OpenImageIO as oiio
    HAVE_OIIO = True
except ImportError:
    HAVE_OIIO = False

FAILURES = []
W, H = 40, 24


def check(name, got, want):
    if got != want:
        FAILURES.append(f"{name}: expected {want!r}, got {got!r}")
        print(f"  FAIL {name}: expected {want!r}, got {got!r}")
    else:
        print(f"  ok   {name}")


def note(name, value):
    print(f"  ..   {name}: {value}")


# ── material ────────────────────────────────────────────────────────────────

def make_png(path, seed):
    """A frame whose every channel is a known function of `seed`."""
    # int32 throughout, cast once at the end: numpy 2 refuses to fold a
    # Python int into a uint8 expression, and these deliberately wrap.
    xs = np.arange(W, dtype=np.int32)[None, :]
    ys = np.arange(H, dtype=np.int32)[:, None]
    rgba = np.zeros((H, W, 4), dtype=np.int32)
    rgba[:, :, 0] = (xs * 3 + seed) % 256          # R carries the frame number
    rgba[:, :, 1] = (ys * 5) % 256
    rgba[:, :, 2] = 128
    rgba[:, :, 3] = (xs * 6) % 256                 # a real alpha ramp
    rgba = rgba.astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(path)


def make_exr(path, seed, pad=0):
    """RGBA beauty plus named layers; `pad` grows the DATA window past the format."""
    names = ["R", "G", "B", "A",
             "diffuse.R", "diffuse.G", "diffuse.B",
             "N.X", "N.Y", "N.Z", "depth.Z"]
    spec = oiio.ImageSpec(W + 2 * pad, H + 2 * pad, len(names), "float")
    spec.channelnames = names
    if pad:
        spec.x, spec.y = -pad, -pad
        spec.full_x, spec.full_y = 0, 0
        spec.full_width, spec.full_height = W, H
    data = np.zeros((H + 2 * pad, W + 2 * pad, len(names)), dtype=np.float32)
    data[:, :, 0] = seed / 100.0                   # R identifies the frame
    data[:, :, 1] = np.linspace(0, 1, W + 2 * pad)[None, :]
    data[:, :, 2] = 0.25
    data[:, :, 3] = 0.5
    data[:, :, 4:7] = 0.5
    data[:, :, 7] = 0.1
    data[:, :, 8] = 0.2
    data[:, :, 9] = 1.0
    data[:, :, 10] = 10.0 + seed
    out = oiio.ImageOutput.create(path)
    out.open(path, spec)
    out.write_image(data)
    out.close()


def build(root):
    """Everything the tests read, and the frame numbers each thing carries."""
    os.makedirs(f"{root}/seq")
    os.makedirs(f"{root}/folder")
    for i, f in enumerate(range(1001, 1009)):
        make_png(f"{root}/seq/plate_{f}.png", i)
        make_png(f"{root}/folder/img_{f}.png", i)
    if HAVE_OIIO:
        os.makedirs(f"{root}/exr")
        os.makedirs(f"{root}/over")
        for i, f in enumerate(range(1001, 1007)):
            make_exr(f"{root}/exr/render_{f}.exr", i)
        # A bounding box that MOVES: 4, 6, 8, 10 px of overscan.
        for i, f in enumerate(range(1001, 1005)):
            make_exr(f"{root}/over/over_{f}.exr", i, pad=4 + i * 2)


def load(node, path, **kw):
    return node.load(path, **kw)["result"]


# ── tests ───────────────────────────────────────────────────────────────────

def test_still(root, node):
    print("\na single still")
    p = f"{root}/seq/plate_1001.png"
    images, mask, audio, layers, lnames, crypto, meta, rp, fps, _first = load(node, p)
    ref = np.asarray(Image.open(p).convert("RGBA"), dtype=np.uint8)
    check("one frame", tuple(images.shape), (1, H, W, 3))
    check("RGB matches Pillow exactly", bool(torch.equal(
        images[0], torch.from_numpy(ref[:, :, :3].astype(np.float32) / 255.0))), True)
    check("mask is 1-alpha exactly", bool(torch.equal(
        mask[0], torch.from_numpy(1.0 - ref[:, :, 3].astype(np.float32) / 255.0))), True)
    check("no audio for a still", audio, None)
    check("no layers for a PNG", (len(layers), len(crypto)), (0, 0))
    check("resolved_path is the file", rp, p)
    check("frame rate is the sequence default", fps, bat_loader.SEQUENCE_FPS)


def test_png_sequence(root, node):
    print("\na #### sequence of stills")
    images, mask, *_ = load(node, f"{root}/seq/plate_####.png")
    check("all eight frames", tuple(images.shape), (8, H, W, 3))
    # R was written as (x*3 + frame_index), so frame N's first pixel is N/255.
    firsts = [round(float(images[i, 0, 0, 0]) * 255) for i in range(8)]
    check("frames are in ascending order", firsts, list(range(8)))

    print("\n  ...with skip / every-nth / cap")
    images, *_ = load(node, f"{root}/seq/plate_####.png", skip_first_frames=2)
    check("skip 2 drops the first two", [round(float(images[i, 0, 0, 0]) * 255)
                                         for i in range(images.shape[0])], [2, 3, 4, 5, 6, 7])
    images, *_ = load(node, f"{root}/seq/plate_####.png", select_every_nth=3)
    check("every 3rd", [round(float(images[i, 0, 0, 0]) * 255)
                        for i in range(images.shape[0])], [0, 3, 6])
    images, *_ = load(node, f"{root}/seq/plate_####.png", frame_load_cap=3)
    check("cap 3", [round(float(images[i, 0, 0, 0]) * 255)
                    for i in range(images.shape[0])], [0, 1, 2])
    images, *_ = load(node, f"{root}/seq/plate_####.png", skip_first_frames=1,
                      select_every_nth=2, frame_load_cap=3)
    check("skip 1, every 2nd, cap 3", [round(float(images[i, 0, 0, 0]) * 255)
                                       for i in range(images.shape[0])], [1, 3, 5])

    print("\n  ...and a pattern that matches nothing")
    try:
        load(node, f"{root}/seq/plate_###.png")     # three hashes, four digits
        check("wrong padding raises", "no error", "FileNotFoundError")
    except FileNotFoundError as exc:
        check("wrong padding raises FileNotFoundError", True, True)
        note("message", str(exc)[:70])


def test_folder(root, node):
    print("\na folder of stills")
    images, *_ = load(node, f"{root}/folder")
    check("every image in the folder", tuple(images.shape), (8, H, W, 3))
    check("sorted by name", [round(float(images[i, 0, 0, 0]) * 255)
                             for i in range(8)], list(range(8)))


def test_exr(root, node):
    print("\na single multi-layer EXR")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    p = f"{root}/exr/render_1001.exr"
    images, mask, audio, layers, lnames, crypto, meta, rp, fps, _first = load(node, p)
    check("one frame", tuple(images.shape), (1, H, W, 3))
    check("layers found", sorted(layers.keys()), ["N", "depth", "diffuse"])
    # Declared STRING, so it must BE a string — a list here renders as
    # "['N', 'depth']" in every consumer.
    check("layer names is a newline-separated string", isinstance(lnames, str), True)
    # No `crypto:` entries here: this file has no layer bat_exr recognises as a
    # cryptomatte, and that list is built from the crypto-only dict.
    check("...listing the layers", sorted(lnames.split("\n")),
          ["N", "depth", "diffuse"])
    buf = oiio.ImageBuf(p)
    ref = buf.get_pixels(oiio.FLOAT)
    check("R channel matches OIIO exactly",
          bool(torch.equal(images[0, :, :, 0], torch.from_numpy(ref[:, :, 0]))), True)
    check("metadata parses as JSON", isinstance(json.loads(meta), dict), True)

    layer_node = BatExrLayer()
    img, msk = layer_node.get_layer(layers, "diffuse")
    check("🦇 EXR Layer pulls diffuse", (tuple(img.shape), round(float(img[0, 0, 0, 0]), 3)),
          ((1, H, W, 3), 0.5))
    img, msk = layer_node.get_layer(layers, "depth")
    check("a single-channel layer comes back as image AND mask",
          (tuple(img.shape), tuple(msk.shape), round(float(msk[0, 0, 0]), 1)),
          ((1, H, W, 3), (1, H, W), 10.0))
    try:
        layer_node.get_layer(layers, "nope")
        check("unknown layer raises", "no error", "KeyError")
    except KeyError:
        check("unknown layer raises KeyError", True, True)

    # MASK is 1 - alpha on every branch. The EXR branch used to hand the alpha
    # over as-is (and all ones for an RGB-only file), so an opaque EXR plate
    # masked the whole frame while the same plate as a PNG masked nothing.
    print("\n  ...and its mask follows ComfyUI's 1-alpha convention")
    ramp = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :].repeat(H, 0)
    for name, chans in (("ramp", ["R", "G", "B", "A"]), ("rgb", ["R", "G", "B"])):
        spec = oiio.ImageSpec(W, H, len(chans), "float")
        spec.channelnames = chans
        data = np.full((H, W, len(chans)), 0.5, dtype=np.float32)
        if "A" in chans:
            data[:, :, 3] = ramp
        out = oiio.ImageOutput.create(f"{root}/exr_{name}.exr")
        out.open(f"{root}/exr_{name}.exr", spec)
        out.write_image(data)
        out.close()
    _, mask, *_ = load(node, f"{root}/exr_ramp.exr")
    check("EXR mask is 1-alpha", bool(torch.allclose(
        mask[0], torch.from_numpy(1.0 - ramp), atol=1e-6)), True)
    _, mask, *_ = load(node, f"{root}/exr_rgb.exr")
    check("an EXR without alpha gives an empty mask",
          (tuple(mask.shape), float(mask.abs().max())), ((1, H, W), 0.0))


def write_multipart(path, parts):
    """[(part name, channel names)] as one multi-part EXR. Channel c of part i
    holds 10*i + c everywhere, so every value says where it came from."""
    specs = []
    for name, chans in parts:
        spec = oiio.ImageSpec(W, H, len(chans), "float")
        spec.channelnames = chans
        spec.attribute("name", name)
        specs.append(spec)
    out = oiio.ImageOutput.create(path)
    out.open(path, specs)
    for i, spec in enumerate(specs):
        if i:
            out.open(path, spec, "AppendSubimage")
        data = np.zeros((H, W, spec.nchannels), dtype=np.float32)
        for c in range(spec.nchannels):
            data[:, :, c] = 10 * i + c
        out.write_image(data)
    out.close()


def test_exr_multipart(root, node):
    print("\na multi-part EXR (Nuke's one layer per part)")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    p = f"{root}/multipart.exr"
    write_multipart(p, [("rgba", ["R", "G", "B", "A"]),
                        ("motion", ["motion.u", "motion.v"]),
                        ("lights", ["diffuse.R", "diffuse.G", "diffuse.B",
                                    "spec.R", "spec.G", "spec.B"]),
                        ("extra", ["R", "G", "B", "A"])])
    images, mask, audio, layers, lnames, crypto, meta, rp, fps, _first = load(node, p)
    check("part 0 is still the plate", [float(images[0, 0, 0, c]) for c in range(3)],
          [0.0, 1.0, 2.0])

    def chans(name, n):
        t = layers.get(name)
        if t is None:
            return None
        return [float(t[0, 0, 0, c]) if t.dim() == 4 else float(t[0, 0, 0])
                for c in range(n if t.dim() == 4 else 1)]
    check("a 2-channel part (motion u/v) is a layer, u and v by name",
          chans("motion", 2), [10.0, 11.0])
    check("a part holding two layers: diffuse by name", chans("diffuse", 3),
          [20.0, 21.0, 22.0])
    check("...and spec by name, not diffuse's alpha", chans("spec", 3),
          [23.0, 24.0, 25.0])
    check("a part with bare R,G,B,A is still a layer named after the part",
          (chans("extra", 3), chans("extra_alpha", 1)), ([30.0, 31.0, 32.0], [33.0]))

    os.makedirs(f"{root}/mpseq")
    for f in (1001, 1002):
        write_multipart(f"{root}/mpseq/mp_{f}.exr",
                        [("rgba", ["R", "G", "B", "A"]),
                         ("motion", ["motion.u", "motion.v"])])
    seq_layers = load(node, f"{root}/mpseq/mp_####.exr")[3]
    check("...and batched across a sequence",
          tuple(seq_layers["motion"].shape) if "motion" in seq_layers else None,
          (2, H, W, 3))


def test_exr_manifest_metadata(root, node):
    print("\nan EXR sequence with a big cryptomatte manifest")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    # ~150 KB of manifest, identical on every frame, as a real render's is.
    manifest = {f"prop_{i:05d}": f"{0x40000000 + i * 977:08x}" for i in range(6000)}
    manifest["car"] = "3f800000"                  # id 1.0
    mjson = json.dumps(manifest)
    os.makedirs(f"{root}/crypto")
    names = ["R", "G", "B", "A", "CryptoObject00.R", "CryptoObject00.G",
             "CryptoObject00.B", "CryptoObject00.A"]
    for f in (1001, 1002, 1003):
        spec = oiio.ImageSpec(W, H, len(names), "float")
        spec.channelnames = names
        spec.attribute("cryptomatte/abc1234/name", "CryptoObject")
        spec.attribute("cryptomatte/abc1234/manifest", mjson)
        data = np.zeros((H, W, len(names)), dtype=np.float32)
        data[:, :, 0] = f / 10000.0
        data[2:8, 2:8, 4] = 1.0                   # the car's id ...
        data[2:8, 2:8, 5] = 1.0                   # ... fully covering it
        out = oiio.ImageOutput.create(f"{root}/crypto/c_{f}.exr")
        out.open(f"{root}/crypto/c_{f}.exr", spec)
        out.write_image(data)
        out.close()
    res = load(node, f"{root}/crypto/c_####.exr")
    crypto, meta = res[5], res[6]
    note("metadata size", f"{len(meta)} bytes for 3 frames, manifest {len(mjson)} bytes")
    check("the manifest is in the metadata once, not once per frame",
          len(meta) < 1.5 * len(mjson), True)
    check("...and the output is still valid JSON", isinstance(json.loads(meta), (dict, list)), True)
    matte = batpack.NODE_CLASS_MAPPINGS["Bat_CryptomatteMatte"]()
    _, mk = matte.get_matte(crypto, "CryptoObject00", names="car", metadata=meta)
    check("🦇 Cryptomatte Matte still resolves names from it",
          (tuple(mk.shape), float(mk[2, 4, 4]), float(mk[2, 0, 0])), ((3, H, W), 1.0, 0.0))


def test_exr_sequence(root, node):
    print("\nan EXR sequence")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    images, mask, audio, layers, lnames, crypto, meta, rp, fps, _first = load(
        node, f"{root}/exr/render_####.exr")
    check("all six frames", tuple(images.shape), (6, H, W, 3))
    # R was written as seed/100, and the frames decode on a thread pool — this
    # is the assertion that catches a batcher that fills slots out of order.
    check("frames are in ascending order",
          [round(float(images[i, 0, 0, 0]) * 100) for i in range(6)], list(range(6)))
    check("layers are batched too", tuple(layers["diffuse"].shape), (6, H, W, 3))
    check("depth carries its per-frame value",
          [round(float(layers["depth"][i, 0, 0])) for i in range(6)],
          [10, 11, 12, 13, 14, 15])
    folded = json.loads(meta)
    check("metadata has an entry per frame", len(folded.get("per_frame", [])), 6)
    frame_header = sys.modules["batpack.bat_exr"].frame_header
    check("...each frame's header rebuilds with its own file path",
          [os.path.basename(frame_header(folded, i)["file_path"]) for i in range(6)],
          [f"render_{f}.exr" for f in range(1001, 1007)])
    check("the batched mask is 1-alpha too (A was 0.5)",
          (tuple(mask.shape), round(float(mask.mean()), 4)), ((6, H, W), 0.5))

    print("\n  ...and the cryptomatte output aliases the layers")
    shared = sum(1 for k in layers if k in crypto and layers[k] is crypto[k])
    check("every layer tensor is SHARED, not copied", (shared, len(layers)),
          (len(layers), len(layers)))


def test_exr_folder(root, node):
    print("\na folder of EXRs")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    try:
        images, mask, audio, layers, lnames, crypto, meta, rp, fps, _first = load(node, f"{root}/exr")
    except Exception as exc:
        check("a folder of EXRs loads (it used to go to Pillow and fail)", repr(exc), "no error")
        return
    seq = load(node, f"{root}/exr/render_####.exr")
    check("every EXR in the folder", tuple(images.shape), (6, H, W, 3))
    check("same pixels as the #### sequence", bool(torch.equal(images, seq[0])), True)
    check("its layers come through too", tuple(layers["diffuse"].shape), (6, H, W, 3))
    images2, *_ = load(node, f"{root}/exr", skip_first_frames=2, select_every_nth=2)
    check("skip / every-nth apply in name order",
          [round(float(images2[i, 0, 0, 0]) * 100) for i in range(images2.shape[0])], [2, 4])


def test_overscan(root, node):
    print("\noverscan — a bounding box that moves frame to frame")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    pattern = f"{root}/over/over_####.exr"
    images, *_ = load(node, pattern, overscan="auto")
    check("auto conforms to the format", tuple(images.shape), (4, H, W, 3))
    images, *_ = load(node, pattern, overscan="crop")
    check("crop conforms to the format", tuple(images.shape), (4, H, W, 3))
    try:
        load(node, pattern, overscan="keep")
        check("keep refuses a moving bbox", "no error", "Exception")
    except Exception as exc:
        check("keep refuses a moving bbox", True, True)
        # Which frame it names is NOT fixed — the decode runs on a thread pool
        # and the batch is sized by whichever frame lands first. What has to
        # hold is that the message names a real frame and the reference it was
        # measured against, so the artist can see which two disagree.
        msg = str(exc)
        named = [n for n in ("1001", "1002", "1003", "1004") if n in msg]
        check("...names the offending frame and its reference", len(named) >= 2, True)
        check("...and says the frames differ in size",
              "aren't all the same size" in msg, True)

    print("\n  ...a constant bounding box is left alone by auto")
    steady = f"{root}/steady"
    os.makedirs(steady, exist_ok=True)
    for f in range(1001, 1004):
        make_exr(f"{steady}/s_{f}.exr", f - 1001, pad=5)
    images, *_ = load(node, f"{steady}/s_####.exr", overscan="auto")
    check("auto keeps the overscan when every frame agrees",
          tuple(images.shape), (3, H + 10, W + 10, 3))
    images, *_ = load(node, f"{steady}/s_####.exr", overscan="crop")
    check("crop strips it on request", tuple(images.shape), (3, H, W, 3))


def test_is_changed(root, node):
    print("\nIS_CHANGED")
    pattern = f"{root}/seq/plate_####.png"
    before = BatLoader.IS_CHANGED(pattern)
    check("stable across two calls", BatLoader.IS_CHANGED(pattern), before)

    # A rewrite pinned to the SAME mtime — the NFS case mtime alone misses.
    victim = f"{root}/seq/plate_1001.png"
    st = os.stat(victim)
    make_png(victim, 99)
    shutil.copystat(f"{root}/seq/plate_1002.png", victim)
    os.utime(victim, ns=(st.st_atime_ns, st.st_mtime_ns))
    after = BatLoader.IS_CHANGED(pattern)
    check("sees a same-mtime rewrite (size moved)", after != before, True)

    make_png(f"{root}/seq/plate_1009.png", 8)
    check("sees a frame appear", BatLoader.IS_CHANGED(pattern) != after, True)

    check("a missing path is path-specific",
          BatLoader.IS_CHANGED("/nope/a_####.exr") != BatLoader.IS_CHANGED("/nope/b_####.exr"),
          True)
    check("an empty path is 'none'", BatLoader.IS_CHANGED(""), "none")
    check("a quoted path reads the same as a bare one",
          BatLoader.IS_CHANGED(f'"{root}/folder"'), BatLoader.IS_CHANGED(f"{root}/folder"))

    print("\n  ...a folder tracks its CONTENTS, not its own mtime")
    folder = f"{root}/folder"
    before = BatLoader.IS_CHANGED(folder)
    make_png(f"{folder}/img_1001.png", 77)
    check("a rewritten file inside changes the fingerprint",
          BatLoader.IS_CHANGED(folder) != before, True)


def test_edges(root, node):
    print("\nedge cases")

    def expect(label, fn, exc):
        try:
            fn()
            FAILURES.append(f"{label}: expected {exc}, got no error")
            print(f"  FAIL {label}: expected {exc}, got no error")
        except Exception as e:
            ok = type(e).__name__ == exc
            print(f"  {'ok  ' if ok else 'FAIL'} {label} -> {type(e).__name__}")
            if not ok:
                FAILURES.append(f"{label}: expected {exc}, got {type(e).__name__}")

    expect("empty path", lambda: load(node, ""), "ValueError")
    expect("missing file", lambda: load(node, "/nope/none.png"), "FileNotFoundError")
    expect("skip past the end",
           lambda: load(node, f"{root}/seq/plate_####.png", skip_first_frames=999),
           "ValueError")

    images, *_ = load(node, f'  "{root}/seq/plate_1001.png"  ')
    check("a quoted, padded path still loads", tuple(images.shape), (1, H, W, 3))
    # INPUT_TYPES says min=1, but an API submit or a converted input can deliver 0.
    images, *_ = load(node, f"{root}/seq/plate_####.png", select_every_nth=0)
    check("select_every_nth=0 is held at 1", tuple(images.shape)[0], 8)
    images, *_ = load(node, f"{root}/seq/plate_####.png", overscan="nonsense")
    check("an unknown overscan mode falls back to auto", tuple(images.shape)[0], 8)


def test_deep_stills(root, node):
    print("\nstills deeper than 8 bits")
    ramp = np.linspace(0, 65535, W).astype(np.uint16)[None, :].repeat(H, 0)
    Image.fromarray(ramp).save(f"{root}/grey16.png")     # mode I;16
    images, mask, *_ = load(node, f"{root}/grey16.png")
    # convert("RGBA") clips I;16 at 255, which came back almost all white.
    check("a 16-bit greyscale PNG keeps its ramp",
          bool(torch.allclose(images[0, :, :, 0],
                              torch.from_numpy(ramp.astype(np.float32) / 65535.0))), True)
    check("...and is opaque", float(mask.abs().max()), 0.0)
    try:
        import cv2
    except ImportError:
        print("  .... 16-bit RGB skipped (no OpenCV)")
        return
    rgb = np.stack([ramp, ramp // 2, ramp // 4], -1)
    cv2.imwrite(f"{root}/rgb16.tif", rgb[:, :, ::-1])    # cv2 writes BGR
    images, *_ = load(node, f"{root}/rgb16.tif")
    check("a 16-bit RGB TIFF keeps 16-bit precision",
          bool(torch.allclose(images[0], torch.from_numpy(rgb.astype(np.float32) / 65535.0))),
          True)


def test_hash_paths(root, node):
    print("\n`#` and glob characters in folder names")
    for sub in ("Take #2", "shots[v2]"):
        os.makedirs(f"{root}/{sub}")
        for i, f in enumerate(range(1001, 1004)):
            make_png(f"{root}/{sub}/plate_{f}.png", i)
    images, *_ = load(node, f"{root}/Take #2/plate_1001.png")
    check("a `#` in a folder name is not frame padding", tuple(images.shape)[0], 1)
    images, *_ = load(node, f"{root}/Take #2/plate_####.png")
    check("...and a pattern inside that folder still works", tuple(images.shape)[0], 3)
    images, *_ = load(node, f"{root}/shots[v2]/plate_####.png")
    check("a `[v2]` folder is matched literally", tuple(images.shape)[0], 3)


def test_frame_picker(root):
    print("\n🦇 Frame Picker: route gate and stale-frame cache")
    fp = sys.modules["batpack.bat_frame_picker"]
    with open(f"{root}/secret.txt", "w") as fh:
        fh.write("not an image")
    check("thumbnail route refuses a non-media file",
          fp._frame_jpeg(f"{root}/secret.txt", 0, 64), None)
    body = fp._frame_jpeg(f"{root}/seq/plate_####.png", 2, 64)
    check("...and serves a sequence frame", bool(body) and body[:2] == b"\xff\xd8", True)
    check("info refuses a non-media file",
          fp._info(f"{root}/secret.txt")["ok"], False)

    picker = fp.BatFramePicker()
    pattern = f"{root}/pick/p_####.png"
    os.makedirs(f"{root}/pick")
    for i, f in enumerate(range(1001, 1004)):
        make_png(f"{root}/pick/p_{f}.png", i)
    before_key = fp.BatFramePicker.IS_CHANGED(pattern, 1, False)
    first = picker.load(pattern, 1)[0]
    # Rewrite ONLY the picked frame (not the first file, which is all the old
    # IS_CHANGED looked at), with different pixels and a new size on disk.
    make_png(f"{root}/pick/p_1002.png", 50)
    with open(f"{root}/pick/p_1002.png", "ab") as fh:
        fh.write(b"\0" * 16)
    check("IS_CHANGED sees the picked frame rewritten",
          fp.BatFramePicker.IS_CHANGED(pattern, 1, False) != before_key, True)
    second = picker.load(pattern, 1)[0]
    check("...and load() returns the new pixels, not the cached ones",
          bool(torch.equal(first, second)), False)


def test_frame_picker_scale(root):
    print("\n🦇 Frame Picker: frame numbers and thumbnail cache")
    fp = sys.modules["batpack.bat_frame_picker"]
    info = fp._info(f"{root}/pick/p_####.png")             # 1001..1003
    check("info: a contiguous sequence sends its first number, no list",
          (info["frames"], info["first"], info["numbers"], info["missing"]), (3, 1001, None, 0))
    os.makedirs(f"{root}/gaps")
    for i, f in enumerate((1001, 1002, 1005)):
        make_png(f"{root}/gaps/g_{f}.png", i)
    info = fp._info(f"{root}/gaps/g_####.png")
    check("info: a sequence with holes lists its numbers and counts the missing",
          (info["frames"], info["first"], info["numbers"], info["missing"]), (3, 1001, [1001, 1002, 1005], 2))
    check("frame numbers come from the pattern's # run, not other digits",
          fp.sequence_numbers(f"{root}/Take #2/plate_####.png"), [1001, 1002, 1003])

    calls = []
    real = fp.load_one_frame
    fp.load_one_frame = lambda *a, **k: (calls.append(a), real(*a, **k))[1]
    try:
        fp._THUMB_CACHE.clear()
        fp._thumb_total = 0
        a = fp._frame_jpeg(f"{root}/gaps/g_####.png", 2, 64)
        b = fp._frame_jpeg(f"{root}/gaps/g_####.png", 2, 64)
        check("a second request for the same thumbnail is not decoded again",
              (len(calls), a == b), (1, True))
        fp._frame_jpeg(f"{root}/gaps/g_####.png", 2, 128)
        check("...a different size is its own entry", len(calls), 2)
        make_png(f"{root}/gaps/g_1005.png", 40)
        with open(f"{root}/gaps/g_1005.png", "ab") as fh:
            fh.write(b"\0" * 16)
        c = fp._frame_jpeg(f"{root}/gaps/g_####.png", 2, 64)
        check("...and a re-rendered frame is decoded afresh", (len(calls), c != a), (3, True))
        budget = fp._THUMB_CACHE_BYTES
        fp._THUMB_CACHE_BYTES = len(c) + 1
        fp._frame_jpeg(f"{root}/gaps/g_####.png", 0, 64)
        check("the cache stays inside its byte budget",
              sum(len(v) for v in fp._THUMB_CACHE.values()) <= len(c) + 1 and fp._thumb_total
              == sum(len(v) for v in fp._THUMB_CACHE.values()), True)
        fp._THUMB_CACHE_BYTES = budget
    finally:
        fp.load_one_frame = real


def test_missing_frames(root, node):
    print("\nmissing frames, first_frame, fps")
    opts = BatLoader.INPUT_TYPES()["optional"]
    check("new widgets appended after overscan, defaults = the old behaviour",
          (list(opts)[-3:], opts["missing_frames"][1]["default"], opts["fps"][1]["default"]),
          (["overscan", "missing_frames", "fps"], "warn", 0.0))
    check("first_frame is a new LAST output (wired slots keep their index)",
          (len(BatLoader.RETURN_NAMES), BatLoader.RETURN_NAMES[-1], BatLoader.RETURN_TYPES[-1]),
          (10, "first_frame", "INT"))

    os.makedirs(f"{root}/holes")
    for f in (1001, 1002, 1005):
        make_png(f"{root}/holes/h_{f}.png", f - 1000)       # R(0,0) = seed/255
    pat = f"{root}/holes/h_####.png"
    r0 = lambda t: round(float(t[0, 0, 0]) * 255)           # noqa: E731 - which file a frame came from

    res = load(node, pat)
    check("warn (default): the 3 frames that exist, as before",
          (tuple(res[0].shape)[0], [r0(res[0][i]) for i in range(3)]), (3, [1, 2, 5]))
    check("...first_frame is the sequence's own number", res[9], 1001)
    res = load(node, pat, missing_frames="hold")
    check("hold: 5 frames, the holes filled with the frame before",
          (tuple(res[0].shape)[0], [r0(res[0][i]) for i in range(5)]), (5, [1, 2, 2, 2, 5]))
    res = load(node, pat, missing_frames="hold", skip_first_frames=2)
    check("hold + skip 2: starts at 1003 (held 1002), first_frame 1003",
          (r0(res[0][0]), res[9]), (2, 1003))
    try:
        load(node, pat, missing_frames="error")
        msg = ""
    except ValueError as e:
        msg = str(e)
    check("error: stops and names the missing range", "1003-1004" in msg and "2 frame" in msg, True)
    check("an unknown mode falls back to warn",
          tuple(load(node, pat, missing_frames="bogus")[0].shape)[0], 3)

    check("a still: frame_rate 24, first_frame 0",
          tuple(load(node, f"{root}/seq/plate_1001.png")[8:10]), (bat_loader.SEQUENCE_FPS, 0))
    check("fps overrides a sequence's rate", load(node, pat, fps=25.0)[8], 25.0)
    check("skip on a folder: first_frame is the index",
          load(node, f"{root}/seq", skip_first_frames=3)[9], 3)

    scan = bat_loader._scan_path(pat)
    check("node face scan: range and holes",
          (scan["first"], scan["last"], scan["missing"]), (1001, 1005, 2))
    check("...a complete sequence has none missing",
          bat_loader._scan_path(f"{root}/seq/plate_####.png")["missing"], 0)

    if HAVE_OIIO:
        os.makedirs(f"{root}/fps_exr")
        for f in (1001, 1002):
            p = f"{root}/fps_exr/r_{f}.exr"
            spec = oiio.ImageSpec(W, H, 3, "half")
            spec.attribute("FramesPerSecond", oiio.TypeDesc("rational"), (24000, 1001))
            out = oiio.ImageOutput.create(p)
            out.open(p, spec)
            out.write_image(np.zeros((H, W, 3), dtype=np.float32))
            out.close()
        res = load(node, f"{root}/fps_exr/r_####.exr")
        check("EXR sequence: frame_rate from the header's framesPerSecond (24000/1001)",
              round(res[8], 3), 23.976)
        check("...and `fps` still wins over the header",
              load(node, f"{root}/fps_exr/r_####.exr", fps=30.0)[8], 30.0)
        check("an EXR with no framesPerSecond keeps the default",
              load(node, f"{root}/exr/render_####.exr")[8], bat_loader.SEQUENCE_FPS)
        import shutil as _sh
        _sh.copy(f"{root}/fps_exr/r_1002.exr", f"{root}/fps_exr/r_1004.exr")
        res = load(node, f"{root}/fps_exr/r_####.exr", missing_frames="hold")
        check("EXR path: hold fills 1003, so 1001-1004 is 4 frames",
              (tuple(res[0].shape)[0], res[9], len(json.loads(res[6])["per_frame"])), (4, 1001, 4))
    else:
        print("  ..   no OpenImageIO: the EXR header fps checks skip")


def test_unreadable_exr_frame(root, node):
    """A frame that is there but won't decode (truncated, still being written)
    used to be skipped silently: a 5-frame load returned 4 and every later
    frame shifted by one. Now warn / error stop with the frame named, and hold
    fills it with the frame before."""
    print("\nan EXR sequence with a frame that won't decode")
    if not HAVE_OIIO:
        print("  .... skipped (no OpenImageIO)")
        return
    os.makedirs(f"{root}/bad")
    for i, f in enumerate(range(1001, 1006)):
        make_exr(f"{root}/bad/shot_{f}.exr", i)
    with open(f"{root}/bad/shot_1003.exr", "r+b") as fh:     # truncate mid-file
        fh.truncate(200)
    pat = f"{root}/bad/shot_####.exr"
    for mode in ("warn", "error"):
        try:
            res = load(node, pat, missing_frames=mode)
            check(f"{mode}: stops instead of loading {tuple(res[0].shape)[0]} frames", False, True)
        except Exception as exc:
            msg = str(exc)
            check(f"{mode}: stops, naming frame 1003", "1003" in msg and "decoded" in msg, True)
    images = load(node, pat, missing_frames="hold")[0]
    check("hold: all five frames", tuple(images.shape)[0], 5)
    # R carries seed/100: frame 1003 (seed 2) is held from 1002 (seed 1).
    check("hold: 1003 is held from 1002, later frames don't shift",
          [round(float(images[i, 0, 0, 0]) * 100) for i in range(5)], [0, 1, 1, 3, 4])


def _write_exr(path, data, names):
    spec = oiio.ImageSpec(data.shape[1], data.shape[0], len(names), "float")
    spec.channelnames = names
    out = oiio.ImageOutput.create(path)
    out.open(path, spec)
    out.write_image(np.ascontiguousarray(data, dtype=np.float32))
    out.close()


def test_frame_picker_exr(root):
    """EXR went through cv2.imread, which is None on the OpenCV 5 wheels (no
    OpenEXR), and then imageio, whose pyav plugin returns uint8 (1,H,W,3):
    the frame arrived with a batch axis, clipped and 255x too bright."""
    print("\n🦇 Frame Picker: EXR")
    fp = sys.modules["batpack.bat_frame_picker"]
    if HAVE_OIIO:
        os.makedirs(f"{root}/pick_exr")
        rgba = np.zeros((H, W, 4), dtype=np.float32)
        rgba[:, :, 0] = 6.0                                  # a specular
        rgba[:, :, 1] = np.linspace(0, 1, W)[None, :]
        rgba[:, :, 2] = -0.25                                # and a negative
        rgba[:, :, 3] = 0.5
        _write_exr(f"{root}/pick_exr/hot.exr", rgba, ["R", "G", "B", "A"])
        arr = fp._load_image_file(f"{root}/pick_exr/hot.exr")
        check("EXR frame is (H,W,3) float32", (arr.shape, arr.dtype), ((H, W, 3), np.float32))
        check("...superwhite and negative values survive",
              (float(arr[0, 0, 0]), float(arr[0, 0, 2])), (6.0, -0.25))
        check("...and the green ramp is intact",
              bool(np.allclose(arr[0, :, 1], rgba[0, :, 1])), True)

        layered = f"{root}/exr/render_1003.exr"             # R = seed / 100 = 0.02
        arr = fp._load_image_file(layered)
        check("multi-layer EXR: the beauty RGB, not a layer",
              (arr.shape, round(float(arr[0, 0, 0]), 4), float(arr[0, 0, 2])),
              ((H, W, 3), 0.02, 0.25))

        depth = np.full((H, W, 1), 42.0, dtype=np.float32)
        _write_exr(f"{root}/pick_exr/depth.exr", depth, ["depth.Z"])
        arr = fp._load_image_file(f"{root}/pick_exr/depth.exr")
        check("single-channel EXR comes back as grey RGB",
              (arr.shape, float(arr.min()), float(arr.max())), ((H, W, 3), 42.0, 42.0))

        body = fp._frame_jpeg(f"{root}/pick_exr/hot.exr", 0, 64)
        check("thumbnail route serves an EXR", bool(body) and body[:2] == b"\xff\xd8", True)
        picked = fp.BatFramePicker().load(f"{root}/exr/render_####.exr", 2)[0]
        check("node output: one EXR frame, batch axis first",
              (tuple(picked.shape), round(float(picked[0, 0, 0, 0]), 4)), ((1, H, W, 3), 0.02))
    else:
        print("  ..   no OpenImageIO: the OIIO-path checks skip")

    # The fallback, made deterministic: cv2 without OpenEXR and imageio's pyav
    # plugin, stubbed to behave exactly as they do on OpenCV 5.
    frame = np.zeros((1, H, W, 3), dtype=np.uint8)
    frame[0, :, :, 0] = 255
    frame[0, :, :, 1] = 51
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.IMREAD_UNCHANGED = cv2_stub.IMREAD_ANYDEPTH = cv2_stub.IMREAD_ANYCOLOR = 0
    cv2_stub.imread = lambda *a, **k: None
    iio_stub = types.ModuleType("imageio.v3")
    iio_stub.imread = lambda *a, **k: frame
    imageio_stub = types.ModuleType("imageio")
    imageio_stub.v3 = iio_stub
    stubs = {"cv2": cv2_stub, "imageio": imageio_stub, "imageio.v3": iio_stub,
             "OpenImageIO": None}                            # None: import raises
    saved = {k: sys.modules.get(k, KeyError) for k in stubs}
    sys.modules.update(stubs)
    try:
        arr = fp._load_image_file(f"{root}/no_oiio.exr")
    finally:
        for k, v in saved.items():
            if v is KeyError:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    check("no OIIO, no OpenEXR in cv2: imageio's batch axis is dropped",
          (arr.shape, arr.dtype), ((H, W, 3), np.float32))
    check("...and uint8 is scaled to 0..1, not passed on as 0..255",
          (float(arr[0, 0, 0]), round(float(arr[0, 0, 1]), 4)), (1.0, 0.2))


def test_scan(root, node):
    print("\nthe node-face scan")
    scan = bat_loader._scan_path
    i = scan(f"{root}/seq/plate_####.png")
    check("sequence frame count", (i["ok"], i["frames"], i["pattern"]), (True, 8, True))
    i = scan(f"{root}/seq/plate_###.png")
    check("wrong padding reports zero frames (the whole point)",
          (i["ok"], i["frames"], i["pattern"]), (True, 0, True))
    i = scan(f"{root}/folder")
    check("folder", (i["kind"], i["frames"]), ("folder", 8))
    i = scan("/nope/nothing.png")
    check("missing path", i["ok"], False)
    with open(f"{root}/notes.txt", "w") as fh:
        fh.write("not media")
    i = scan(f"{root}/notes.txt")
    check("a non-media file is answered like a missing one", i, {"ok": False, "error": "not found"})
    if HAVE_OIIO:
        i = scan(f"{root}/exr/render_1001.exr")
        check("EXR layers are counted from channel prefixes",
              (i["kind"], i["layers"], i["width"]), ("EXR", 3, W))


def test_summary_on_load():
    """Every Loader in a workflow gets its summary line on load.

    onConfigure used to go through one module-wide debounce, so each node's
    call cancelled the previous node's: only the last Loader scanned, the rest
    stayed blank until their path was edited. Runs web/bat_loader.js under
    quickjs with a recording fetch and a manual timer queue.
    """
    try:
        import quickjs
    except ImportError:
        print("  SKIP summary on load — pip install quickjs to run it")
        return
    import re
    sys.path.insert(0, HERE)
    from _harness import auto_stub_js, strip_modules
    src = open(os.path.join(PACK, "web", "bat_loader.js"), encoding="utf-8").read()
    ctx = quickjs.Context()
    ctx.eval(auto_stub_js(src))
    ctx.eval("""
        var ext = null, timers = new Map(), nextId = 1, fetched = [];
        var app = { registerExtension(e) { ext = e; } };
        var api = { apiURL(u) { return u; } };
        function setTimeout(f) { timers.set(nextId, f); return nextId++; }
        function clearTimeout(id) { timers.delete(id); }
        function fetch(url) {
            fetched.push(url);
            return Promise.resolve({ json: () => Promise.resolve(
                { ok: true, kind: "still", frames: 1, width: 4, height: 4 }) });
        }
    """)
    ctx.eval(strip_modules(src))
    ctx.eval("""
        var proto = {};
        ext.beforeRegisterNodeDef({ prototype: proto }, { name: "Bat_Loader" });
        var nodes = [1, 2, 3].map(i => ({ widgets: [{ name: "path", value: "/plates/p" + i + ".png" }],
                                          setDirtyCanvas() {} }));
        nodes.forEach(n => proto.onConfigure.call(n, {}));
        while (timers.size) {
            var [id, f] = timers.entries().next().value; timers.delete(id); f();
        }
    """)
    while ctx.execute_pending_job():
        pass
    check("each of three Loaders scans its own path on load",
          ctx.eval("fetched.length"), 3)
    check("... and each gets its summary",
          ctx.eval("nodes.filter(n => n._batScan && n._batScan.ok).length"), 3)


def main():
    print("BAT Loader verification" + ("" if HAVE_OIIO else "  (no OpenImageIO — EXR tests skip)"))
    root = tempfile.mkdtemp(prefix="bat_loader_")
    try:
        build(root)
        node = BatLoader()
        test_still(root, node)
        test_png_sequence(root, node)
        test_folder(root, node)
        test_exr(root, node)
        test_exr_multipart(root, node)
        test_exr_manifest_metadata(root, node)
        test_exr_sequence(root, node)
        test_exr_folder(root, node)
        test_overscan(root, node)
        test_edges(root, node)
        test_deep_stills(root, node)
        test_hash_paths(root, node)
        test_frame_picker(root)
        test_frame_picker_scale(root)
        test_frame_picker_exr(root)
        test_scan(root, node)
        test_missing_frames(root, node)
        test_unreadable_exr_frame(root, node)
        test_summary_on_load()
        test_is_changed(root, node)     # last: it mutates the material
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
