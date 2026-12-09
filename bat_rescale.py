"""
Bat_Rescale — resolution change with a live preview that does NOT change size
on screen.

What it is for
--------------
The judgement this node exists to serve is "how far down can I take this plate
before I lose something I care about?", which comes up every time a shot is
going through an upscaler. An upscale done on a smaller, perfectly sharp source
beats one done on a bigger, slightly soft source — so the useful move is to
scale a plate *down* to the point just before detail loss becomes visible, and
hand that to the refiner.

Nothing in ComfyUI answers that question, because every preview scales with the
image: halve the resolution and the picture on the node gets smaller, which
tells you nothing about the pixels. This preview holds the picture at a
**constant size on screen** and changes only its resolution underneath — the
image stays the same size in your eye while its detail visibly goes away. That
is the entire point of the node, and it is why the viewer is region-based
rather than fit-based.

The preview
-----------
Two layers, the same shape as ``Bat_AdvancedBlend``'s (see that module for the
reasoning at length):

* **draft** — ``web/bat_rescale.js`` scaling the tile it already has, in the
  browser, on the same frame as your mouse. Approximate: canvas resampling is
  not this module's resampler.
* **truth** — a POST to ``/bat/rescale/render``, which runs *this* file's
  resampler on the cached frame at full resolution and returns a PNG of exactly
  the region on screen. Not a mirror of the render, but the render itself:
  region renders are asserted bit-identical to the same crop of a full-frame
  resize (``tests/verify_rescale.py``).

Both layers are returned as ONE stacked PNG holding the unscaled region on top
and the rescaled-and-magnified region below. That is not a transport
micro-optimisation — it is what makes the wipe trustworthy. The two halves have
to cover exactly the same source area or a wipe shows a subpixel jump at the
divider that reads as detail; rendering them in one call from one snapped
region makes that impossible to get wrong, and the wipe then costs nothing
because it never leaves the browser.

PNG, never JPEG: the subject here is per-pixel sharpness, and a DCT codec puts
its own texture exactly where we are looking.

Why the magnify filter is a viewer control
------------------------------------------
Going back up to screen size is a display decision, not part of the render, so
it lives in the viewer bar rather than in a widget:

* ``pixels`` (default) — nearest, so one output pixel is one visible block and
  you are looking at the real pixel grid rather than at a resampler's opinion
  of it. The default because that is the thing being decided: at a given scale,
  are the pixels still carrying the detail?
* ``smooth`` — resample back up with lanczos. The round-trip test of
  *information*: original versus round-tripped, same size, same subject, so
  what looks missing is what the downscale actually threw away. Reach for it
  when nearest's blockiness is answering a question you did not ask.

Both halves go to the screen with the SAME filter (``_display_filter``), and
zoomed out to fit it is area for both. Until December 2026 the unscaled half
always used lanczos / area while the rescaled half used this setting, so at
scale 1 the identical pixels looked blockier on the rescaled side.

The readout carries an RMS and a PSNR of the round trip over the visible region,
because "noticeable" is a judgement and a number is a useful second opinion —
in practice the eye goes before ~48 dB on grain and long after it on flat CG.

Range
-----
The resampler is separable, runs in float32 and is unclamped, so a scene-linear
plate keeps its values above white; ``clamp_output`` is OFF by default. It is
implemented here rather than borrowed from ``comfy.utils.common_upscale`` for
the same reason ``bat_advanced_blend`` gives: that module's lanczos path
round-trips through PIL, which clamps to [0,1] and quantises to 8-bit.

``ringing`` is the finer tool for the one artefact unclamped output implies:
lanczos and bicubic overshoot a hard edge, and on scene-linear data that dips
below 0. It can clamp just the negatives, or each pixel to its source
neighbourhood's range, and is off by default so nothing changes unasked.

The kernels themselves ARE borrowed from ``bat_advanced_blend`` — one
definition of lanczos in the pack, not two. What is local is the phase-explicit
matrix builder ``_map_matrix``, which resamples an arbitrary *source interval*
to N samples. That generalisation is what buys region-exactness: asking for
destination pixels ``[dx0, dx1)`` of a full-frame resize is the same call as
asking for the whole axis, so the preview cannot drift from the render by
construction. ``tests/verify_rescale.py`` still checks it against
``bat_advanced_blend._resize`` for whole frames, because "by construction" is
an argument and a test is evidence.

The preview is display-only: it is clamped to [0,1] and 8-bit on the way to the
browser, while the node's own output passes through at full float precision.
"""

import asyncio
import io
import json
import logging
import math
import threading
import uuid
import weakref
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image

# The kernels, and the request-value coercion, come from the blend node so the
# pack has one lanczos rather than two that can drift apart.
from . import bat_interrupt as _interrupt
from .bat_advanced_blend import _kernel, _num
from .bat_masks import as_mask_batch
from .bat_ui_ref import stash_ui

logger = logging.getLogger("[Bat_Rescale]")

FILTERS = ["lanczos", "bicubic", "bilinear", "area", "nearest"]
RINGING = ["off", "negative", "local"]
# The kernels with negative lobes — the only ones that can ring. The rest are
# convex averages and already stay inside their inputs' range.
_RINGING_FILTERS = ("lanczos", "bicubic")
MODES = ["factor", "long_edge", "short_edge", "width", "height",
         "megapixels", "match_reference", "box"]
# How `box` mode puts the image in box_width x box_height: inside it (fit),
# covering it and cropped to it (fill), or inside it on a black border (pad).
BOX_FITS = ["fit", "fill", "pad"]

# Frames per chunk through the resampler. A 4K frame is ~100MB of float32, and
# the resample holds an input chunk, an intermediate and an output at once, so a
# 300-frame batch done whole would need tens of GB. Every operation here is
# per-frame, so chunking changes nothing but the peak.
CHUNK_FRAMES = 8

# Largest picture the preview endpoint will return per axis. The client asks for
# its own canvas size, so this is a backstop against a malformed request turning
# into a gigapixel allocation, not a limit anyone should meet.
MAX_OUT_DIM = 4096

# One cached 4K preview frame is 3840*2160*3*4 = 99MB. Four of them is a
# plausible working set for a shot graph with several of these nodes in it;
# past that the LRU evicts and the oldest node's viewer asks for a re-run.
CACHE_MAX_BYTES = 400 << 20

# Ceiling on the memoised resample matrices. The memo exists for the node's own
# chunk loop, where two matrices are reused for every chunk; a count limit alone
# let an 8x upscale (a 30720x3840 matrix is 470MB) stack dozens of them.
MATRIX_CACHE_MAX_BYTES = 512 << 20


# ---------------------------------------------------------------------------
# Size planning
# ---------------------------------------------------------------------------
#
# NOTE: web/bat_rescale.js mirrors plan_size() so the node can show the output
# resolution before you run it. Change one, change the other —
# tests/verify_rescale.py runs the JS against this and asserts they agree.
#
# Rounding is `floor(x + 0.5)` rather than `round()` on purpose: Python's round()
# is banker's rounding and JS's Math.round() is not, so a factor landing exactly
# on .5 (0.5 on a 1921-wide plate) would disagree between the readout and the
# render.

def _round_half_up(x: float) -> int:
    return int(math.floor(float(x) + 0.5))


def _snap(v: int, multiple: int) -> int:
    """Round `v` to the nearest multiple of `multiple`, never below one."""
    if multiple <= 1:
        return max(1, int(v))
    return max(multiple, int(_round_half_up(v / multiple) * multiple))


def plan_size(h, w, mode, scale, target, megapixels, multiple_of,
              ref_h=None, ref_w=None, never_upscale=False, pixel_aspect=1.0,
              box_w=1920, box_h=1080, box_fit="fit"):
    """Output (height, width) for a source of `h`x`w`.

    Aspect ratio is preserved by every mode except ``match_reference``, whose
    whole job is to land on someone else's exact frame size. ``multiple_of``
    then snaps both axes, which can shift the ratio by a fraction of a percent
    — that is the trade for handing a model a size it accepts, and it is why
    the snap is opt-in at 1.
    """
    h, w = max(1, int(h)), max(1, int(w))
    multiple_of = max(1, int(multiple_of))

    if mode == "match_reference":
        if ref_h and ref_w:
            return _snap(ref_h, multiple_of), _snap(ref_w, multiple_of)
        # No reference connected: a silent 1:1 passthrough is the least
        # surprising failure, and the node logs it once per run.
        return _snap(h, multiple_of), _snap(w, multiple_of)

    # Anamorphic: `pixel_aspect` is the width of one source pixel in display
    # terms (2.0 for a 2x squeeze), so every mode sizes the DESQUEEZED frame
    # and the output has square pixels. 1.0 is the old behaviour exactly.
    pa = float(pixel_aspect) if pixel_aspect and float(pixel_aspect) > 0 else 1.0
    we = w * pa

    if mode == "long_edge":
        s = float(target) / max(h, we)
    elif mode == "short_edge":
        s = float(target) / min(h, we)
    elif mode == "width":
        s = float(target) / we
    elif mode == "height":
        s = float(target) / h
    elif mode == "megapixels":
        s = math.sqrt(max(float(megapixels), 1e-6) * 1e6 / (we * h))
    elif mode == "box":
        sx = max(1, int(box_w)) / we
        sy = max(1, int(box_h)) / h
        s = max(sx, sy) if box_fit == "fill" else min(sx, sy)
    else:                                   # "factor"
        s = float(scale)

    if never_upscale:
        s = min(s, 1.0)
    s = max(s, 1e-6)
    return (_snap(_round_half_up(h * s), multiple_of),
            _snap(_round_half_up(we * s), multiple_of))


def box_canvas(out_h, out_w, mode, box_w, box_h, box_fit, multiple_of=1):
    """The final frame size: the resampled size, except `box` fill / pad, which
    land on the box itself (snapped like every other size)."""
    if mode == "box" and box_fit in ("fill", "pad"):
        m = max(1, int(multiple_of))
        return _snap(max(1, int(box_h)), m), _snap(max(1, int(box_w)), m)
    return int(out_h), int(out_w)


def place_on_canvas(t, canvas_h, canvas_w):
    """Centre an (N,H,W,...) batch on a canvas_h x canvas_w frame: cropped
    where it is bigger (fill), on zeros where it is smaller (pad)."""
    n, h, w = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    if (h, w) == (canvas_h, canvas_w):
        return t
    out = torch.zeros((n, canvas_h, canvas_w) + tuple(t.shape[3:]), dtype=t.dtype, device=t.device)
    # Source and destination windows per axis: (start in src, start in dst, length).
    def win(src, dst):
        if src >= dst:
            return (src - dst) // 2, 0, dst
        return 0, (dst - src) // 2, src
    sy, dy, ly = win(h, canvas_h)
    sx, dx, lx = win(w, canvas_w)
    out[:, dy:dy + ly, dx:dx + lx] = t[:, sy:sy + ly, sx:sx + lx]
    return out


# ---------------------------------------------------------------------------
# Resampling — separable, float-safe, phase-explicit
# ---------------------------------------------------------------------------

def _area_weights(x):
    """A HALF-OPEN box: -0.5 <= x < 0.5.

    ``bat_advanced_blend._kernel`` closes the box on both sides (``x.abs() <
    0.5``), which leaves a hole: when an output centre lands exactly on an input
    pixel boundary — which happens for every third sample of a 2:3 resize, so
    480->720 hits it constantly — *both* neighbouring taps evaluate to zero. The
    matrix builder then falls back to nearest for that row, and the fallback's
    rounding is not shift-invariant, so the same output pixel came out
    differently depending on which region it was rendered in. Closing one side
    removes the case entirely rather than papering over it.

    (That is a live, if minor, latent bug in Advanced Blend's `area`
    resize_filter when it is enlarging a plate. Left alone here rather than
    changed under a node this one does not own.)
    """
    return ((x >= -0.5) & (x < 0.5)).to(x.dtype)


def _map_matrix(src_lo, src_hi, slab_lo, n_slab, n_out, filt,
                device, dtype, memo=True, _cache={}):
    """(n_out, n_slab) weights resampling a source interval to `n_out` samples.

    Coordinates are in source pixels of the FULL frame; the slab handed to the
    matmul starts at `slab_lo`. Splitting those two apart is what makes a region
    render exact: the output sample positions are derived from the interval, so
    destination pixels ``[dx0, dx1)`` of a full-frame resize can be requested on
    their own and land on precisely the grid the full resize would have used.

    Memoised: the frame loop is chunked, and rebuilding the matrix per chunk
    costs more than the resample. The preview passes ``memo=False``: its keys
    carry the pan offset, so they almost never repeat, and memoising them only
    parked matrices in VRAM that nothing would ask for again.
    """
    key = (float(src_lo), float(src_hi), int(slab_lo), int(n_slab), int(n_out),
           filt, str(device), str(dtype))
    hit = _cache.get(key) if memo else None
    if hit is not None:
        return hit
    if memo:
        held = sum(t.numel() * t.element_size() for t in _cache.values())
        new = int(n_out) * int(n_slab) * torch.empty((), dtype=dtype).element_size()
        if len(_cache) > 64 or held + new > MATRIX_CACHE_MAX_BYTES:
            _cache.clear()

    span = max(float(src_hi) - float(src_lo), 1e-9)
    scale = n_out / span                       # output samples per source pixel
    # Minification widens the kernel so it averages the pixels it steps over.
    # Skipping this correction is exactly what makes a naive bilinear downscale
    # alias, and aliasing in a tool for judging detail loss would be a lie in
    # the direction of "you lost more than you did".
    widen = 1.0 / scale if scale < 1.0 else 1.0
    fn, _support = _kernel(filt) if filt != "area" else (_area_weights, 0.5)

    centers = float(src_lo) + (torch.arange(n_out, device=device,
                                            dtype=torch.float32) + 0.5) / scale
    j = (torch.arange(n_slab, device=device, dtype=torch.float32)
         + float(slab_lo) + 0.5)
    d = (j[None, :] - centers[:, None]) / widen

    w = fn(d)
    s = w.sum(dim=1, keepdim=True)
    dead = s.abs() < 1e-12
    if bool(dead.any()):
        # Every tap zero — only reachable when the slab does not cover an
        # output centre. Fall back to nearest for those rows rather than
        # emitting NaN into a picture.
        rows = torch.nonzero(dead.squeeze(1), as_tuple=False).squeeze(1)
        # floor, not round: round-half-to-even is not shift-invariant, so a
        # dead row resolved differently depending on where the slab started.
        nearest = (centers - float(slab_lo)).floor().long().clamp(0, n_slab - 1)
        w[rows] = 0.0
        w[rows, nearest[rows]] = 1.0
        s = w.sum(dim=1, keepdim=True)

    out = (w / s).to(dtype)
    if memo:
        _cache[key] = out
    return out


def _nearest_index(src_lo, src_hi, slab_lo, n_slab, n_out, device):
    """Column indices for a nearest-neighbour resample of the same interval."""
    span = max(float(src_hi) - float(src_lo), 1e-9)
    centers = float(src_lo) + (torch.arange(n_out, device=device,
                                            dtype=torch.float32) + 0.5) * (span / n_out)
    return ((centers - float(slab_lo)).long()
            .clamp(0, max(0, n_slab - 1)))


def _local_bounds(x, src_lo, src_hi, slab_lo, n_out, filt):
    """Per-output (min, max) of the input samples under the kernel, last axis.

    `x` is (..., n_slab). The window is the tap footprint — ``support`` input
    pixels either side, widened by the minification ratio like the kernel —
    taken around the pixel holding each output centre, so it can only be a
    pixel wider than the true footprint, never narrower. Same coordinates as
    `_map_matrix`, so a region render clamps exactly as the full frame does.
    """
    n = x.shape[-1]
    span = max(float(src_hi) - float(src_lo), 1e-9)
    scale = n_out / span
    widen = 1.0 / scale if scale < 1.0 else 1.0
    _fn, support = _kernel(filt)
    r = int(math.ceil(support * widen))
    centers = float(src_lo) + (torch.arange(n_out, device=x.device,
                                            dtype=torch.float32) + 0.5) / scale
    idx = (centers - float(slab_lo)).floor().long().clamp(0, n - 1)
    flat = x.reshape(-1, 1, n)
    hi = torch.nn.functional.max_pool1d(flat, 2 * r + 1, stride=1, padding=r)
    lo = -torch.nn.functional.max_pool1d(-flat, 2 * r + 1, stride=1, padding=r)
    return (lo.reshape(x.shape)[..., idx], hi.reshape(x.shape)[..., idx])


def resample_region(img, out_h, out_w, filt,
                    src_x=0.0, src_y=0.0, src_w=None, src_h=None,
                    off_x=0, off_y=0, memo=True, ringing="off"):
    """Resample the source interval ``(src_x, src_y, src_w, src_h)`` of `img` to
    ``out_h`` x ``out_w``.

    `img` is (N, H, W, C) float. ``off_x`` / ``off_y`` say where `img` sits in
    the coordinate system the interval is expressed in, so a slab cut out of a
    bigger frame can be passed straight in. Nothing is clamped or quantised
    unless ``ringing`` asks: "negative" clamps the result at 0, "local" clamps
    each pass to the min/max of the input samples under its kernel. ``memo``
    is handed to `_map_matrix`.
    """
    n, h, w, c = img.shape
    if src_w is None:
        src_w = w
    if src_h is None:
        src_h = h
    out_h, out_w = max(1, int(out_h)), max(1, int(out_w))

    out = img
    if filt == "nearest":
        xs = _nearest_index(src_x, src_x + src_w, off_x, w, out_w, img.device)
        ys = _nearest_index(src_y, src_y + src_h, off_y, h, out_h, img.device)
        out = out[:, ys][:, :, xs]
        return out.clamp(min=0.0) if ringing == "negative" else out
    local = ringing == "local" and filt in _RINGING_FILTERS

    mx = _map_matrix(src_x, src_x + src_w, off_x, w, out_w,
                     filt, img.device, img.dtype, memo)
    # (N,H,W,C) -> (N,H,C,W) @ (W,out_w) -> (N,H,C,out_w) -> back
    #
    # `.contiguous()` before each matmul is worth 8-10x on CPU, where IMAGE
    # tensors live: a batched matmul on a movedim()ed, strided view falls off
    # BLAS's fast path (measured 2.6s -> 0.3s for one 4K frame to 540p).
    xin = out.movedim(2, -1).contiguous()
    res = xin @ mx.transpose(0, 1)
    if local:
        lo, hi = _local_bounds(xin, src_x, src_x + src_w, off_x, out_w, filt)
        res = torch.minimum(torch.maximum(res, lo), hi)
    out = res.movedim(-1, 2)
    my = _map_matrix(src_y, src_y + src_h, off_y, h, out_h,
                     filt, img.device, img.dtype, memo)
    yin = out.movedim(1, -1).contiguous()
    res = yin @ my.transpose(0, 1)
    if local:
        lo, hi = _local_bounds(yin, src_y, src_y + src_h, off_y, out_h, filt)
        res = torch.minimum(torch.maximum(res, lo), hi)
    out = res.movedim(-1, 1)
    if ringing == "negative":
        out = out.clamp(min=0.0)
    return out


def resize_batch(images, out_h, out_w, filt, chunk=CHUNK_FRAMES, ringing="off",
                 device=None, progress=False):
    """Resize an (N,H,W,C) batch, chunked over frames. Unclamped unless
    ``ringing`` says otherwise (see `resample_region`).

    ``device``: where the maths runs (the node passes ComfyUI's compute
    device, the GPU when there is one); the result comes back on the input's
    device, written chunk by chunk into one preallocated batch. A chunk that
    runs out of GPU memory is redone on the CPU, and so is the rest.

    A 4-channel batch is RGBA: it is resampled PREMULTIPLIED and divided back
    afterwards, so a lanczos edge between an opaque pixel and a transparent
    one doesn't pull the transparent pixel's (meaningless) colour into the
    opaque side as a fringe. Fully opaque frames come out the same as before.

    ``progress``: drive ComfyUI's progress bar and honour Cancel between
    chunks (the node does; the preview and mask paths don't).
    """
    n, h, w, c = images.shape
    if (h, w) == (int(out_h), int(out_w)):
        return images
    dev = torch.device(device) if device is not None else images.device
    out = None
    bar = _interrupt.progress(n) if progress else None
    for i in range(0, n, chunk):
        if progress:
            _interrupt.check()
        src = images[i:i + chunk]
        try:
            res = _resize_chunk(src, out_h, out_w, filt, ringing, dev)
        except torch.cuda.OutOfMemoryError:
            logger.warning("Bat_Rescale: out of GPU memory at frame %d; "
                           "finishing on the CPU.", i)
            torch.cuda.empty_cache()
            dev = torch.device("cpu")
            res = _resize_chunk(src, out_h, out_w, filt, ringing, dev)
        if out is None:
            out = torch.empty((n, res.shape[1], res.shape[2], c), dtype=torch.float32,
                              device=images.device)
        out[i:i + src.shape[0]] = res.to(images.device)
        if bar is not None:
            bar.update(int(src.shape[0]))
    return out


def _resize_chunk(src, out_h, out_w, filt, ringing, dev):
    blk = src.to(dev, torch.float32)
    if blk.shape[-1] != 4:
        return resample_region(blk, out_h, out_w, filt, ringing=ringing)
    alpha = blk[..., 3:4]
    pre = torch.cat([blk[..., :3] * alpha, alpha], dim=-1)
    res = resample_region(pre, out_h, out_w, filt, ringing=ringing)
    # Alpha is coverage: lanczos ringing below 0 or above 1 means nothing
    # there, and dividing by a negative alpha would flip the colour's sign.
    a = res[..., 3:4].clamp(0.0, 1.0)
    # Divide back where there is coverage; where the resampled alpha is ~0
    # the colour is undefined, and 0 is what a premultiplied comp would show.
    # Near zero the divide is ill-conditioned on ANY device: at alpha 0.001 a
    # float32 resample is ~3e-4 off the exact (float64) colour, so CPU and GPU
    # can differ there by more than float noise while agreeing to ~1e-6 on
    # what a comp sees (premultiplied colour and alpha). Measured on gpu-01,
    # 8 Dec 2026: GPU vs CPU 6.8e-6 premultiplied, 1.6e-5 where alpha >= 0.01.
    safe = a > 1e-6
    rgb = torch.where(safe, res[..., :3] / torch.where(safe, a, torch.ones_like(a)),
                      torch.zeros_like(res[..., :3]))
    return torch.cat([rgb, a], dim=-1)


# ---------------------------------------------------------------------------
# Preview frame cache
# ---------------------------------------------------------------------------
#
# Keyed by a per-execution uuid rather than by the node id, for the two reasons
# Bat_Framehold's docstring spells out: a node id is only unique within one
# graph (so a reopened workflow can be served another shot's frame), and the id
# this node is handed at execution time is the flattened-prompt id, which does
# not match `node.id` in the browser once the node sits in a subgraph. The node
# id is still recorded, so a re-run drops that node's previous entry instead of
# stacking a second one.
#
# The entry also keeps a WEAK reference to the whole input batch. While the
# upstream node's output is still in ComfyUI's own execution cache — the normal
# case — the viewer can scrub to any frame at full resolution with no re-run and
# no extra memory. When it has been freed (`--cache-none`, a graph edit, a
# different workflow) the reference dies, the viewer falls back to the anchor
# frame and says so, which is a better failure than pinning a gigabyte.

_cache = OrderedDict()          # token -> entry
_cache_lock = threading.Lock()


def _entry_bytes(entry):
    t = entry.get("frame")
    return 0 if t is None else t.numel() * t.element_size()


def _cache_put(token, node_id, frame, batch, meta):
    """Cache one full-resolution preview frame, CPU-side.

    CPU on purpose: holding a 4K frame in VRAM to service a preview takes that
    memory away from the render the artist is actually waiting on. The region
    slice is pushed to the GPU per request instead, which costs a PCIe copy that
    is invisible next to the round trip.
    """
    entry = {
        "node_id": str(node_id),
        "frame": frame.detach().to("cpu", torch.float32).contiguous(),
        "batch": _weak(batch),
        "meta": meta,
    }
    with _cache_lock:
        for old_token, old in list(_cache.items()):
            if old["node_id"] == entry["node_id"]:
                _cache.pop(old_token, None)
        _cache[token] = entry
        total = sum(_entry_bytes(e) for e in _cache.values())
        while len(_cache) > 1 and total > CACHE_MAX_BYTES:
            _, dropped = _cache.popitem(last=False)
            total -= _entry_bytes(dropped)
            logger.debug("preview cache: evicted an entry to stay under %d MB",
                         CACHE_MAX_BYTES >> 20)


def _weak(t):
    try:
        return weakref.ref(t)
    except TypeError:            # not weak-referenceable on this torch build
        return None


def _cache_get(token):
    if not token:
        return None
    with _cache_lock:
        entry = _cache.get(token)
        if entry is not None:
            _cache.move_to_end(token)
        return entry


def _frame_for(entry, index):
    """The requested frame as a (1,H,W,3) CPU float tensor, plus whether it is
    really the frame that was asked for.

    Returns (frame, exact). `exact` is False when the batch has been freed and
    the anchor frame is standing in — the viewer badges that rather than
    pretending, because "this is frame 40" is exactly the claim the artist is
    relying on when they pick a frame to judge on.
    """
    anchor = int(entry["meta"].get("frame", 0))
    index = int(index)
    if index == anchor:
        return entry["frame"], True

    ref = entry.get("batch")
    batch = ref() if ref is not None else None
    if batch is None:
        return entry["frame"], False
    try:
        n = int(batch.shape[0])
        i = max(0, min(index, n - 1))
        f = batch[i:i + 1].detach().to("cpu", torch.float32)
        if f.shape[-1] > 3:
            f = f[..., :3]
        return f.contiguous(), i == index
    except Exception as exc:
        logger.debug("live batch frame %d unavailable (%s); using the anchor",
                     index, exc)
        return entry["frame"], False


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------

class BatRescale:
    """Change resolution, with a preview that holds its size on screen."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (MODES, {
                    "default": "factor",
                    "tooltip":
                        "What the number below means.\n"
                        "\n"
                        "factor — multiply both axes by `scale`\n"
                        "long_edge / short_edge — put that edge on `target` px\n"
                        "width / height — put that axis on `target` px\n"
                        "megapixels — land on `megapixels` total\n"
                        "match_reference — take the exact size of the "
                        "`reference` input (the only mode that may change the "
                        "aspect ratio)\n"
                        "\n"
                        "Every other mode preserves the aspect ratio; "
                        "`multiple_of` can then shift it by a fraction of a "
                        "percent.",
                }),
                "scale": ("FLOAT", {
                    "default": 1.0, "min": 0.01, "max": 8.0, "step": 0.005,
                    "tooltip": "Used by `factor` mode. 0.5 is half resolution "
                               "on each axis (a quarter of the pixels).",
                }),
                "target": ("INT", {
                    "default": 1024, "min": 1, "max": 16384, "step": 1,
                    "tooltip": "Pixels, for the long_edge / short_edge / width "
                               "/ height modes.",
                }),
                "megapixels": ("FLOAT", {
                    "default": 1.0, "min": 0.01, "max": 256.0, "step": 0.01,
                    "tooltip": "Target pixel count, for `megapixels` mode.",
                }),
                "filter": (FILTERS, {
                    "default": "lanczos",
                    "tooltip":
                        "Resampling kernel. lanczos is the sharpest and the "
                        "right default for a downscale you intend to upscale "
                        "again; area is a true box average (no ringing, "
                        "slightly softer); nearest is for when you want the "
                        "pixels themselves and no filtering at all.\n"
                        "\n"
                        "All of them widen the kernel when minifying, so none "
                        "of them alias.",
                }),
                "multiple_of": ("INT", {
                    "default": 1, "min": 1, "max": 256, "step": 1,
                    "tooltip": "Snap both output axes to a multiple of this — "
                               "8, 16 or 64 for models that insist. 1 is off.",
                }),
                "clamp_output": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Clamp the result to [0,1]. Off by default so a "
                               "scene-linear plate keeps its values above "
                               "white — a lanczos resample can also undershoot "
                               "below black around a hard edge, and clamping "
                               "is how you decide whether that survives.",
                }),
                # Appended last on purpose: ComfyUI restores widgets_values
                # positionally, so inserting a widget anywhere else would shift
                # every saved workflow's values by one.
                "preview_frame": ("INT", {
                    "default": 0, "min": 0, "max": 999999, "step": 1,
                    "tooltip": "Which frame of the batch the on-node preview "
                               "shows. Display only — the rescale applies to "
                               "the whole batch either way. Also steppable "
                               "with the arrow keys on the viewer.",
                }),
            },
            "optional": {
                "reference": ("IMAGE", {
                    "tooltip": "Only read by `match_reference` mode: the output "
                               "lands on exactly this image's size.",
                }),
                "mask": ("MASK", {
                    "tooltip": "Resized to the output image's size alongside "
                               "it — area when shrinking, bilinear when "
                               "enlarging, per axis — so a matte stays "
                               "registered with the rescaled plate.",
                }),
                # In `optional`, last: an API prompt saved before it existed
                # then still validates (a missing REQUIRED input is an error),
                # and it is still the last widget, after preview_frame, so
                # positional widgets_values keep their slots. Absent = "off",
                # the output those workflows rendered; web/bat_rescale.js
                # repairs the stray viewer value an old UI save hands it.
                "ringing": (RINGING, {
                    "default": "off",
                    "tooltip":
                        "What to do about lanczos / bicubic ringing — the "
                        "overshoot either side of a hard edge, which on a "
                        "scene-linear plate can dip well below 0 (a 0 -> 50 "
                        "edge undershoots to about -5).\n"
                        "\n"
                        "off — leave it, the resample as computed\n"
                        "negative — clamp only values below 0; everything "
                        "above white survives\n"
                        "local — clamp each pixel to the min/max of the "
                        "source pixels under the kernel: no overshoot past "
                        "the edge in either direction, and no negatives from "
                        "a non-negative plate\n"
                        "\n"
                        "Independent of clamp_output, which clamps to [0,1] "
                        "afterwards.",
                }),
                # Appended after `ringing`, so saved widgets_values keep their
                # slots; their defaults are exactly the old behaviour.
                # web/bat_rescale.js shows each only for the modes it affects
                # and repairs a stray viewer value an old save hands them.
                "never_upscale": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Never make the image bigger than it is: a mode "
                               "asking for more is held at the source size "
                               "(after any pixel_aspect desqueeze).",
                }),
                "pixel_aspect": ("FLOAT", {
                    "default": 1.0, "min": 0.1, "max": 4.0, "step": 0.001,
                    "tooltip": "Anamorphic: the width of one source pixel. 2.0 "
                               "desqueezes a 2x anamorphic plate (1.33, 1.5, 1.8 "
                               "are other common lenses), 0.5 squeezes. Every "
                               "mode then sizes the desqueezed frame; the output "
                               "has square pixels. 1.0 = off.",
                }),
                "box_width": ("INT", {
                    "default": 1920, "min": 1, "max": 16384, "step": 1,
                    "tooltip": "`box` mode: the frame to fit into.",
                }),
                "box_height": ("INT", {
                    "default": 1080, "min": 1, "max": 16384, "step": 1,
                    "tooltip": "`box` mode: the frame to fit into.",
                }),
                "box_fit": (BOX_FITS, {
                    "default": "fit",
                    "tooltip": "`box` mode, aspect always kept:\n"
                               "fit — the whole image inside the box; the output "
                               "is the image's size (one side = the box)\n"
                               "fill — cover the box, centre-cropped to exactly "
                               "box_width x box_height\n"
                               "pad — the whole image inside the box, centred on "
                               "black to exactly box_width x box_height (the mask "
                               "output is 0 on the border)",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    # `mask` is appended last so links saved against the first four keep their
    # slot.
    RETURN_TYPES = ("IMAGE", "INT", "INT", "FLOAT", "MASK")
    RETURN_NAMES = ("image", "width", "height", "scale", "mask")
    OUTPUT_TOOLTIPS = (
        "The rescaled batch.",
        "Output width in pixels.",
        "Output height in pixels.",
        "Output width / input width.",
        "The `mask` input at the output size. With nothing connected it is an "
        "EMPTY mask (all zeros, one frame) at the output size — the same "
        "convention as LoadImage for an image without alpha.",
    )
    FUNCTION = "run"
    CATEGORY = "BAT/image"
    DESCRIPTION = (
        "Change resolution, with a live preview that stays the same size on "
        "screen so you see what the change does to the detail rather than to "
        "the thumbnail. Built for finding how far a plate can come down before "
        "an upscale starts to suffer. Unclamped float resamplers (lanczos / "
        "bicubic / bilinear / area / nearest), aspect preserved, optional "
        "multiple-of snapping."
    )

    def run(self, image, mode, scale, target, megapixels, filter,
            multiple_of, clamp_output, preview_frame=0, ringing="off",
            reference=None, mask=None, unique_id=None, never_upscale=False,
            pixel_aspect=1.0, box_width=1920, box_height=1080, box_fit="fit"):
        if image.ndim != 4:
            raise ValueError(f"expected an (N,H,W,C) batch, got {tuple(image.shape)}")
        n, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])

        ref_h = ref_w = None
        if reference is not None and reference.ndim == 4:
            ref_h, ref_w = int(reference.shape[1]), int(reference.shape[2])
        if mode == "match_reference" and ref_h is None:
            logger.warning("Bat_Rescale: mode is match_reference but nothing is "
                           "connected to `reference`; passing the size through.")

        filt = filter if filter in FILTERS else "lanczos"
        box_fit = box_fit if box_fit in BOX_FITS else "fit"
        out_h, out_w = plan_size(h, w, mode, scale, target, megapixels,
                                 multiple_of, ref_h, ref_w,
                                 never_upscale=bool(never_upscale),
                                 pixel_aspect=pixel_aspect, box_w=box_width,
                                 box_h=box_height, box_fit=box_fit)
        canvas_h, canvas_w = box_canvas(out_h, out_w, mode, box_width, box_height,
                                        box_fit, multiple_of)

        ringing = ringing if ringing in RINGING else "off"
        # On ComfyUI's compute device (the GPU when there is one), with
        # Cancel and the progress bar between chunks.
        out = resize_batch(image, out_h, out_w, filt, ringing=ringing,
                           device=_preview_device(), progress=True)
        if clamp_output:
            out = out.clamp(0.0, 1.0)
        out_mask = _resize_mask(mask, out_h, out_w, image.device)
        # box fill / pad: crop or border onto the box (a no-op otherwise).
        out = place_on_canvas(out, canvas_h, canvas_w)
        out_mask = place_on_canvas(out_mask, canvas_h, canvas_w)

        idx = max(0, min(int(preview_frame), n - 1))
        ui = {
            "frames": [n],
            "src_w": [w], "src_h": [h],
            "out_w": [out_w], "out_h": [out_h],
            # The frame actually output: the box for `box` fill / pad.
            "canvas_w": [int(canvas_w)], "canvas_h": [int(canvas_h)],
            "preview_frame": [idx],
            "scale": [float(out_w) / w],
            # The viewer plans its sizes itself and has no way to learn an
            # IMAGE's size in the browser, so match_reference previewed as a
            # 1:1 no-op until these were shipped. 0 = nothing connected.
            "ref_w": [int(ref_w or 0)], "ref_h": [int(ref_h or 0)],
        }
        if unique_id is not None:
            try:
                ui.update(self._cache_preview(unique_id, image, idx, n, w, h,
                                              ref_w, ref_h))
            except Exception as exc:
                # A preview is never worth failing a render over.
                logger.warning("Bat_Rescale: could not cache the preview frame "
                               "(%s); the viewer will ask for a re-run.", exc)

        # The thumbnail JPEG is stashed to a sidecar so it stays out of the
        # prompt history — see bat_ui_ref.py. The viewer sees the same dict.
        return {"ui": stash_ui(ui), "result": (out, int(canvas_w), int(canvas_h),
                                               float(out_w) / w, out_mask)}

    # ------------------------------------------------------------------
    def _cache_preview(self, unique_id, image, idx, n, w, h,
                       ref_w=None, ref_h=None):
        """Park the anchor frame for the full-resolution preview service.

        `.clone()` rather than a view: a view of the input batch keeps the whole
        batch alive, which is the one thing the weak reference in the entry is
        there to avoid.
        """
        frame = image[idx:idx + 1].detach()
        if frame.shape[-1] > 3:
            frame = frame[..., :3]
        frame = frame.clone()

        token = uuid.uuid4().hex[:16]
        _cache_put(token, unique_id, frame, image,
                   {"frames": int(n), "frame": int(idx),
                    "w": int(w), "h": int(h),
                    "ref_w": int(ref_w or 0), "ref_h": int(ref_h or 0)})

        # 8-bit whole-frame thumbnail. Two jobs: it is the fit-view draft the
        # browser scales while the truth is in flight, and it is the only thing
        # small enough to keep in localStorage so a reopened workflow shows
        # something before the first Run.
        return {"token": [token], "thumb": [_b64_jpeg(frame[0])]}


def _resize_mask(mask, out_h, out_w, device):
    """The `mask` input at (out_h, out_w), or an empty mask when there is none.

    Filter chosen per axis — area where that axis shrinks, bilinear where it
    grows — because a mask wants neither lanczos's ringing (a matte that goes
    negative or past 1 at its edge) nor nearest's stair-steps. Both are convex
    averages, so the result stays inside the input's range with no clamp.
    """
    if mask is None:
        return torch.zeros((1, int(out_h), int(out_w)), dtype=torch.float32,
                           device=device)
    # (N,H,W,1) used to reshape into N*H one-row frames.
    m = as_mask_batch(mask)
    m = m.unsqueeze(-1)
    mh, mw = int(m.shape[1]), int(m.shape[2])
    fx = "area" if out_w < mw else "bilinear"
    fy = "area" if out_h < mh else "bilinear"
    if fx != fy:
        # One axis at a time: resample_region takes one filter, and an axis
        # left at its own size is an exact identity under either of these.
        m = resize_batch(m, mh, out_w, fx)
    m = resize_batch(m, out_h, out_w, fy)
    return m[..., 0]


def _b64_jpeg(frame, max_dim: int = 768, quality: int = 88) -> str:
    """Base64 JPEG of one (H,W,3) float frame, long edge capped."""
    import base64
    arr = (frame.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr, "RGB")
    if max(im.size) > max_dim:
        r = max_dim / max(im.size)
        im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))),
                       Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Full-resolution preview service
# ---------------------------------------------------------------------------

def _pad_interval(lo, hi, n_out, filt, bound_lo, bound_hi):
    """Whole-pixel range covering ``[lo, hi)`` plus one resampling kernel's reach.

    `n_out` is how many samples that interval is being resampled to, which is
    what sets the kernel's width: minification widens it by the scale ratio, so
    the context a region needs grows as it is scaled down. Clamped to
    ``[bound_lo, bound_hi)`` and never empty.
    """
    span = max(float(hi) - float(lo), 1e-9)
    scale = max(1, int(n_out)) / span
    widen = 1.0 / scale if scale < 1.0 else 1.0
    _fn, support = _kernel(filt)
    pad = int(math.ceil(support * widen)) + 2
    a = max(int(bound_lo), int(math.floor(lo)) - pad)
    b = min(int(bound_hi), int(math.ceil(hi)) + pad)
    return a, max(a + 1, b)


def render_pair(entry, p, roi, out_w, out_h, frame_index, magnify="smooth"):
    """Render the unscaled and rescaled versions of one region, stacked.

    `roi` is (x, y, w, h) in SOURCE pixels. The region is snapped outward to the
    destination grid first, so both halves cover exactly the same source area
    and a wipe between them cannot show a subpixel step.

    Returns (stacked_uint8, info) where `stacked` is (2*out_h, out_w, 3) —
    unscaled on top, rescaled below — and `info` carries the real numbers for
    the readout.
    """
    frame, exact = _frame_for(entry, frame_index)
    fh, fw = int(frame.shape[1]), int(frame.shape[2])

    # The reference's size as the last run saw it, unless the request names one.
    meta = entry.get("meta") or {}
    ref_h = p.get("ref_h") or meta.get("ref_h") or None
    ref_w = p.get("ref_w") or meta.get("ref_w") or None
    out_full_h, out_full_w = plan_size(
        fh, fw, p["mode"], p["scale"], p["target"], p["megapixels"],
        p["multiple_of"], ref_h, ref_w, never_upscale=p.get("never_upscale", False),
        pixel_aspect=p.get("pixel_aspect", 1.0), box_w=p.get("box_width", 1920),
        box_h=p.get("box_height", 1080), box_fit=p.get("box_fit", "fit"))
    sx, sy = out_full_w / fw, out_full_h / fh

    x, y, rw, rh = (float(v) for v in roi)
    x = max(0.0, min(x, fw - 1.0))
    y = max(0.0, min(y, fh - 1.0))
    rw = max(1.0, min(rw, fw - x))
    rh = max(1.0, min(rh, fh - y))

    # The visible region, snapped OUT to whole SOURCE pixels. Source-integer
    # rather than destination-integer for one reason: at 1:1 view the unscaled
    # half is then a phase-exact identity resample, and a half-pixel shift on
    # the very picture the artist is comparing against would understate the
    # loss they are trying to see.
    sx0, sy0 = int(math.floor(x)), int(math.floor(y))
    sx1, sy1 = int(math.ceil(x + rw)), int(math.ceil(y + rh))
    sx1, sy1 = min(fw, max(sx0 + 1, sx1)), min(fh, max(sy0 + 1, sy1))

    # That same region expressed in destination pixels — fractional, and left
    # fractional. The magnify step below maps this exact interval to the screen
    # box, which is what keeps the two halves covering identical source area:
    # source and destination coordinates are related by a single linear map, so
    # "the same area" survives the trip through the destination grid.
    dsx0, dsx1 = sx0 * sx, sx1 * sx
    dsy0, dsy1 = sy0 * sy, sy1 * sy

    out_w = max(1, min(int(out_w), MAX_OUT_DIM))
    out_h = max(1, min(int(out_h), MAX_OUT_DIM))

    filt = p["filter"]
    # One display rule for BOTH halves (see _display_filter): the rescaled half
    # used the magnify setting while the reference always got lanczos/area, so
    # at scale 1 the identical pixels looked blockier on the rescaled side.
    magnify_filt = _display_filter(magnify, dsx1 - dsx0, dsy1 - dsy0, out_w, out_h)

    # Whole destination pixels to compute: the interval, plus the context the
    # MAGNIFY kernel reaches for outside it.
    dx0, dx1 = _pad_interval(dsx0, dsx1, out_w, magnify_filt, 0, out_full_w)
    dy0, dy1 = _pad_interval(dsy0, dsy1, out_h, magnify_filt, 0, out_full_h)
    dw, dh = dx1 - dx0, dy1 - dy0

    # ...and the source slab those destination pixels need, plus the context the
    # RESCALE kernel reaches for. Both margins are generous by two taps: too
    # small a slab is right in the middle of a region and wrong in a band around
    # its edge, a seam that only shows up once the artist pans.
    slab_x0, slab_x1 = _pad_interval(dx0 / sx, dx1 / sx, dw, filt, 0, fw)
    slab_y0, slab_y1 = _pad_interval(dy0 / sy, dy1 / sy, dh, filt, 0, fh)

    device = _preview_device()

    # memo=False throughout: see _map_matrix. Every key here carries the pan.
    def _work(dev):
        slab = frame[:, slab_y0:slab_y1, slab_x0:slab_x1].to(dev, non_blocking=True)
        # The rescale, on the real destination grid: bit-identical to cropping
        # [dy0:dy1, dx0:dx1] out of a full-frame resize.
        scaled = resample_region(slab, dh, dw, filt,
                                 src_x=dx0 / sx, src_y=dy0 / sy,
                                 src_w=dw / sx, src_h=dh / sy,
                                 off_x=slab_x0, off_y=slab_y0, memo=False,
                                 ringing=p.get("ringing", "off"))
        # Back up to the screen box. This is the display decision, and it is why
        # the picture does not change size when the resolution does.
        shown = resample_region(scaled, out_h, out_w, magnify_filt,
                                src_x=dsx0, src_y=dsy0,
                                src_w=dsx1 - dsx0, src_h=dsy1 - dsy0,
                                off_x=dx0, off_y=dy0, memo=False)
        # The unscaled half: the same source area, straight to the screen box,
        # with no trip through the destination grid.
        ref = resample_region(slab, out_h, out_w,
                              _display_filter(magnify, sx1 - sx0, sy1 - sy0, out_w, out_h),
                              src_x=sx0, src_y=sy0,
                              src_w=sx1 - sx0, src_h=sy1 - sy0,
                              off_x=slab_x0, off_y=slab_y0, memo=False)
        return ref, shown

    try:
        ref, shown = _work(device)
    except torch.cuda.OutOfMemoryError:
        # A preview must never be why a render fails.
        logger.warning("Bat_Rescale: preview did not fit in VRAM; "
                       "falling back to the host for this request")
        torch.cuda.empty_cache()
        ref, shown = _work(torch.device("cpu"))

    # What the round trip cost, over the visible region. Measured against the
    # reference half rather than against the source frame so it answers the
    # question the artist is actually looking at: same subject, same size, how
    # much of it survived. Clamped first, because a difference in values nobody
    # can see is not the difference being judged.
    a = ref[0].clamp(0, 1)
    b = shown[0].clamp(0, 1)
    mse = float(torch.mean((a - b) ** 2).item())
    rms = math.sqrt(mse)
    psnr = float("inf") if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)

    # Viewer looks, display only; the numbers above stay on the real values.
    # exposure: both halves x 2^EV BEFORE quantising, so a scene-linear
    # plate's superwhites can be brought down into view (and shadows up).
    # diff: the rescaled half becomes |rescaled - original| x diff_gain, what
    # the round trip lost, in float rather than from two 8-bit pictures.
    top, bottom = ref[0], shown[0]
    if p.get("view") == "diff":
        bottom = (shown[0] - ref[0]).abs() * float(p.get("diff_gain", 8.0))
    ev = float(p.get("exposure", 0.0))
    if ev:
        top, bottom = top * (2.0 ** ev), bottom * (2.0 ** ev)
    stacked = torch.cat([top.clamp(0, 1), bottom.clamp(0, 1)], dim=0)
    u8 = (stacked.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

    info = {
        "out": [out_w, out_h],
        "res": [int(out_full_w), int(out_full_h)],
        "src": [fw, fh],
        "scale": out_full_w / fw,
        # The area actually shown, in source pixels — the client draws its
        # region box and its zoom readout from this rather than from what it
        # asked for, so the two can never disagree.
        "src_rect": [sx0, sy0, sx1 - sx0, sy1 - sy0],
        "dest_rect": [int(dsx0), int(dsy0),
                      max(1, int(round(dsx1 - dsx0))),
                      max(1, int(round(dsy1 - dsy0)))],
        "rms": rms,
        "psnr": None if psnr == float("inf") else psnr,
        "frame": int(frame_index),
        "frame_exact": bool(exact),
        "magnify": "nearest" if magnify == "nearest" else "smooth",
    }
    return u8, info


def _preview_device():
    """Where the preview renders: ComfyUI's own compute device.

    Asking ComfyUI rather than `torch.cuda.is_available()` is what makes
    ``--cpu`` mean CPU here too, and picks up MPS / XPU / DirectML. The
    fallback is for running outside ComfyUI (the tests).
    """
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _display_filter(magnify, in_w, in_h, out_w, out_h):
    """How a region goes to the screen box. Applied to the unscaled and the
    rescaled half alike, so the only difference between them is the rescale.

    Shrinking to the canvas (fit zoom) is always area: a true average, where
    nearest would keep one pixel in many and shimmer. Enlarging past 1:1 follows
    the viewer's magnify setting: ``nearest`` ("pixels") shows each half's own
    pixel grid as blocks, ``smooth`` enlarges both with lanczos.
    """
    if out_w < in_w or out_h < in_h:
        return "area"
    return "nearest" if magnify == "nearest" else "lanczos"


def params_from_request(body):
    """Coerce and clamp the client's JSON. This is an HTTP endpoint, and a NaN
    scale reaching plan_size() is an unbounded allocation."""
    mode = str(body.get("mode", "factor"))
    if mode not in MODES:
        mode = "factor"
    filt = str(body.get("filter", "lanczos"))
    if filt not in FILTERS:
        filt = "lanczos"
    ringing = str(body.get("ringing", "off"))
    if ringing not in RINGING:
        ringing = "off"
    return {
        "mode": mode,
        "filter": filt,
        "ringing": ringing,
        "scale": _num(body.get("scale", 1.0), 1.0, 0.01, 8.0),
        "target": int(_num(body.get("target", 1024), 1024, 1, 16384)),
        "megapixels": _num(body.get("megapixels", 1.0), 1.0, 0.01, 256.0),
        "multiple_of": int(_num(body.get("multiple_of", 1), 1, 1, 256)),
        "ref_h": None if body.get("ref_h") in (None, 0) else int(_num(body.get("ref_h"), 0, 1, 16384)),
        "ref_w": None if body.get("ref_w") in (None, 0) else int(_num(body.get("ref_w"), 0, 1, 16384)),
        "never_upscale": body.get("never_upscale") in (True, "true", 1, "1"),
        "pixel_aspect": _num(body.get("pixel_aspect", 1.0), 1.0, 0.1, 4.0),
        "box_width": int(_num(body.get("box_width", 1920), 1920, 1, 16384)),
        "box_height": int(_num(body.get("box_height", 1080), 1080, 1, 16384)),
        "box_fit": body.get("box_fit") if body.get("box_fit") in BOX_FITS else "fit",
        "view": "diff" if body.get("view") == "diff" else "normal",
        "exposure": _num(body.get("exposure", 0.0), 0.0, -10.0, 10.0),
        "diff_gain": _num(body.get("diff_gain", 8.0), 8.0, 1.0, 256.0),
    }


try:
    import server
    from aiohttp import web

    @server.PromptServer.instance.routes.get("/bat/rescale/info")
    async def _bat_rescale_info(request):
        """Is the frame behind this token still cached?

        Called on workflow load, so a reopened graph gets its viewer back
        without a re-run — the browser remembers only the token.
        """
        entry = _cache_get(request.rel_url.query.get("token", ""))
        if entry is None:
            return web.json_response({"ok": False})
        ref = entry.get("batch")
        return web.json_response({
            "ok": True,
            "frames": int(entry["meta"].get("frames", 1)),
            "frame": int(entry["meta"].get("frame", 0)),
            "src_w": int(entry["frame"].shape[2]),
            "src_h": int(entry["frame"].shape[1]),
            # Whether the viewer can scrub frames without a re-run.
            "live_batch": bool(ref is not None and ref() is not None),
            "ref_w": int(entry["meta"].get("ref_w", 0) or 0),
            "ref_h": int(entry["meta"].get("ref_h", 0) or 0),
        })

    @server.PromptServer.instance.routes.post("/bat/rescale/render")
    async def _bat_rescale_render(request):
        """Render one region of the cached frame, unscaled and rescaled.

        POST JSON: {token, frame, roi:[x,y,w,h], out_w, out_h, magnify, ...params}
        Returns a PNG twice the requested height — unscaled on top, rescaled
        below — or 409 when there is nothing cached, at which point the client
        just keeps showing its draft.
        """
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad json"}, status=400)

        entry = _cache_get(str(body.get("token", "")))
        if entry is None:
            return web.json_response(
                {"error": "no cached frame for this token; run the node once"},
                status=409)

        try:
            p = params_from_request(body)
            fh, fw = int(entry["frame"].shape[1]), int(entry["frame"].shape[2])
            roi = body.get("roi") or [0, 0, fw, fh]
            out_w = int(_num(body.get("out_w", 512), 512, 1, MAX_OUT_DIM))
            out_h = int(_num(body.get("out_h", 512), 512, 1, MAX_OUT_DIM))
            frame_index = int(_num(body.get("frame", 0), 0, 0, 999999))
            magnify = "nearest" if str(body.get("magnify")) == "nearest" else "smooth"
        except (TypeError, ValueError) as exc:
            return web.json_response({"error": f"bad request: {exc}"}, status=400)

        loop = asyncio.get_running_loop()
        try:
            # Off the event loop: a fit-view render of a 4K frame is a real
            # torch resample and would otherwise stall every websocket message
            # the frontend is waiting on, execution progress included.
            # The PNG encode too: up to 4096x8192 here, seconds of zlib that
            # stalled the event loop (and progress) on every drag.
            def _render():
                u8, info = render_pair(entry, p, roi, out_w, out_h,
                                       frame_index, magnify)
                buf = io.BytesIO()
                # PNG, not JPEG: the subject is per-pixel sharpness and a DCT
                # codec puts its own texture exactly where we are looking.
                Image.fromarray(u8, "RGB").save(buf, format="PNG", compress_level=1)
                return buf.getvalue(), info

            png, info = await loop.run_in_executor(None, _render)
        except Exception as exc:
            logger.warning("Bat_Rescale: preview render failed: %s", exc,
                           exc_info=True)
            return web.json_response({"error": str(exc)}, status=500)

        return web.Response(
            body=png, content_type="image/png",
            headers={"Cache-Control": "no-store",
                     "X-Bat-Rescale": json.dumps(info)})

except ImportError as _exc:      # pragma: no cover - import-time only
    # No ComfyUI server: unit tests, or the pack imported standalone. The node
    # still works; the viewer just never gets its full-resolution layer.
    logger.debug("preview endpoints not registered (%s)", _exc)
except Exception as _exc:        # pragma: no cover - import-time only
    logger.warning("Bat_Rescale: could not register the preview endpoints; the "
                   "on-node viewer will stay on its draft layer: %s", _exc)
