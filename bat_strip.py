"""
The editors' thumbnail strip: one implementation for Roto, Animated Crop and
Animated Grade.

Each of those nodes sends the input clip to its canvas editor as up to 240
base64 JPEGs (long edge 720 px) so the artist can scrub it. They used to build
the strip three different ways, and all three rebuilt it on every edit even
though the input had not changed: a keyframe nudge re-ran the node on the same
upstream batch and re-encoded up to 240 thumbnails, which on 4K was seconds
per tweak (Animated Grade converted each full-resolution frame to uint8 before
PIL shrank it).

Here the frames are shrunk on torch first (antialiased bilinear, which matches
PIL's area-aware BILINEAR), encoded on a few threads (PIL releases the GIL),
and the result is remembered for the same input tensor. "Same" means the same
object, data pointer, shape and in-place version counter, and the object is
held by weak reference, so a strip can never outlive or mis-identify the batch
it was made from.
"""

import base64
import math
import os
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import torch
from PIL import Image

MAX_FRAMES = 240
MAX_DIM = 720
QUALITY = 78
_CACHE_ENTRIES = 4

_cache = OrderedDict()          # key -> (weakref to tensor, frames_b64, stride)
_lock = threading.Lock()


def _version(t):
    # Inference tensors (anything made under torch.inference_mode(), which is
    # how ComfyUI runs every node) have no version counter: reading _version
    # raises RuntimeError, not AttributeError, so getattr's default never
    # fires. They are keyed on identity, pointer and shape alone — an upstream
    # output edited in place would be a bug in that node anyway, since ComfyUI
    # caches and shares outputs between consumers.
    try:
        return t._version
    except (AttributeError, RuntimeError):
        return None


def _key(t):
    return (id(t), t.data_ptr(), tuple(t.shape), _version(t))


def _encode(arr):
    buf = BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=QUALITY)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _build(images):
    n, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    # ceil, not floor: n // 240 is 1 for anything under 480 frames, so the
    # "cap" let up to 479 thumbnails through.
    stride = max(1, math.ceil(n / MAX_FRAMES))
    r = MAX_DIM / max(h, w)
    th, tw = (max(1, int(h * r)), max(1, int(w * r))) if r < 1 else (h, w)
    arrays = []
    for i in range(0, n, stride):
        fr = images[i][..., :3]
        if fr.shape[-1] != 3:
            # A 1-channel IMAGE: Pillow 13 refuses it as "RGB", show it grey.
            fr = fr[..., :1].expand(*fr.shape[:-1], 3)
        if (th, tw) != (h, w):
            # NCHW-contiguous first: on CPU the antialiased kernel is ~3x
            # slower on the channels-last view the permute alone gives.
            fr = torch.nn.functional.interpolate(
                fr.permute(2, 0, 1).float().contiguous().unsqueeze(0), size=(th, tw),
                mode="bilinear", align_corners=False, antialias=True,
            )[0].permute(1, 2, 0)
        arrays.append((fr.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy())
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        frames_b64 = list(pool.map(_encode, arrays))
    return frames_b64, stride


def preview_strip(images):
    """(frames_b64, stride) for an (N,H,W,C) batch, reused while it's the same batch."""
    key = _key(images)
    with _lock:
        hit = _cache.get(key)
        if hit is not None and hit[0]() is images:
            _cache.move_to_end(key)
            return list(hit[1]), hit[2]
    frames_b64, stride = _build(images)
    try:
        ref = weakref.ref(images)
    except TypeError:               # not weak-referenceable: don't cache it
        return frames_b64, stride
    with _lock:
        _cache[key] = (ref, frames_b64, stride)
        while len(_cache) > _CACHE_ENTRIES:
            _cache.popitem(last=False)
    return list(frames_b64), stride
