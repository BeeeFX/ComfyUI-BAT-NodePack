"""
Bat_Grade — Nuke-style colour grading with a live canvas preview.

Mirrors Nuke's Grade node math (the formula in Foundry's Grade reference;
Nuke's knobs are black = lift, white = gain, add = offset):
    A   = multiply * (gain - lift) / max(whitepoint - blackpoint, 1e-6)
    B   = offset + lift - A * blackpoint
    out = (A * in + B) ** (1 / max(gamma, 1e-6))
          (negative values skip the gamma and pass through linear)
    out = clamp(out, max=1) if clamp_white; clamp(out, min=0) if clamp_black
so blackpoint maps to lift + offset whatever `multiply` is.

``lift_mode = "legacy"`` keeps this node's original formula, which scaled lift
by multiply as well (B = offset + multiply * lift - A * blackpoint): lift 0.1
with multiply 2 lifted black to 0.2 where Nuke gives 0.1. Workflows saved
before the switch load as "legacy" (web/bat_grade.js infers it), so their look
does not change; new nodes default to "nuke".

An optional MASK input gates the grade: where mask == 1 the grade
applies fully, where mask == 0 the pixels pass through unchanged
(linear mix between them).

The live preview on the node body is driven by the sibling
``web/bat_grade.js`` — Python pushes a downscaled thumbnail of the
input image (and, if connected, the mask) back through the
``{"ui": ...}`` channel on every run, so the JS canvas can apply
the grade formula in real time as the artist drags the sliders.
The actual graded output is computed here on the next run.
"""

import base64
import json
import logging
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from .bat_crop import _broadcast_mask_to_n, _mask_batch
from .bat_hdr_preview import hdr_tile
from .bat_ui_ref import stash_ui

logger = logging.getLogger(__name__)

# `lift_mode` values. "nuke" first: it is the default for new nodes.
LIFT_MODES = ["nuke", "legacy"]


def _first(t: torch.Tensor) -> torch.Tensor:
    return t[0:1] if t is not None and t.shape[0] > 1 else t


def _b64_jpeg(arr_hwc: np.ndarray, max_dim: int = 384, quality: int = 80) -> str:
    """Downscaled base64 JPEG of an (H,W,3) uint8 numpy array."""
    # Pillow 13 refuses mode "RGB" for an RGBA or 1-channel array (older
    # Pillow scrambled the preview instead): keep the colour channels, or
    # show a single channel as grey.
    if arr_hwc.shape[-1] != 3:
        arr_hwc = (arr_hwc[..., :3] if arr_hwc.shape[-1] > 3
                   else np.repeat(arr_hwc[..., :1], 3, axis=-1))
    im = Image.fromarray(arr_hwc, "RGB")
    if max(im.size) > max_dim:
        r = max_dim / max(im.size)
        im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))),
                       Image.BILINEAR)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _b64_png_l(arr_hw: np.ndarray, max_dim: int = 384) -> str:
    """Downscaled base64 PNG of an (H,W) uint8 mask array."""
    im = Image.fromarray(arr_hw, "L")
    if max(im.size) > max_dim:
        r = max_dim / max(im.size)
        im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))),
                       Image.BILINEAR)
    buf = BytesIO()
    im.save(buf, format="PNG", optimize=False, compress_level=3)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


CHANNEL_KEYS = ("lift", "gain", "gamma", "offset")
_CH_IDENTITY = {"lift": 0.0, "gain": 1.0, "gamma": 1.0, "offset": 0.0}
_LUMA709 = (0.2126, 0.7152, 0.0722)


def parse_channel_grade(raw):
    """The channel_grade JSON -> ({"r"|"g"|"b": {lift, gain, gamma, offset}}, saturation).

    Per-channel values TRIM the master sliders: lift and offset add, gain and
    gamma multiply. Missing, empty or malformed -> identity, so a workflow
    saved before this widget existed grades exactly as it did.
    """
    chans = {c: dict(_CH_IDENTITY) for c in "rgb"}
    sat = 1.0
    if not raw:
        return chans, sat
    try:
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        logger.warning("[Bat_Grade] channel_grade is not valid JSON; ignoring it")
        return chans, sat
    for c in "rgb":
        for k in CHANNEL_KEYS:
            try:
                v = float((data.get(c) or {}).get(k, _CH_IDENTITY[k]))
            except (TypeError, ValueError, AttributeError):
                continue
            if v == v:          # not NaN
                chans[c][k] = v
    try:
        sat = float(data.get("saturation", 1.0))
    except (TypeError, ValueError):
        sat = 1.0
    return chans, sat


def channel_grade_is_identity(chans, sat):
    return sat == 1.0 and all(chans[c][k] == _CH_IDENTITY[k] for c in "rgb" for k in CHANNEL_KEYS)


def _apply_grade(image: torch.Tensor, mask, *args, **kwargs) -> torch.Tensor:
    """Grade the colour channels only; an alpha (4th) channel passes through
    untouched. The master path used to grade alpha with the colour (lift 0.1
    turned alpha 0 into 0.1) and the per-channel path returned 3 channels, so
    an RGBA clip lost its alpha, and Animated Grade crashed mixing the two."""
    if image.shape[-1] > 3:
        rgb = _apply_grade_core(image[..., :3], mask, *args, **kwargs)
        return torch.cat([rgb, image[..., 3:].to(rgb.dtype)], dim=-1)
    return _apply_grade_core(image, mask, *args, **kwargs)


def _apply_grade_core(
    image: torch.Tensor,      # (N, H, W, 3) float in [0,1]
    mask: torch.Tensor,       # (N, H, W)    float in [0,1], or None
    blackpoint: float,
    whitepoint: float,
    lift: float,
    gain: float,
    multiply: float,
    offset: float,
    gamma: float,
    clamp_white: bool,
    clamp_black: bool,
    lift_mode: str = "nuke",
    channel_grade=None,
) -> torch.Tensor:
    """Apply Nuke's Grade formula. See module docstring for the math.

    `lift_mode` "legacy" is the pre-Nuke-parity formula (lift scaled by
    multiply); anything else is Nuke's. `channel_grade` (see
    parse_channel_grade) trims the master per R/G/B and adds a saturation."""
    img = image.to(torch.float32)
    wp_minus_bp = max(whitepoint - blackpoint, 1e-6)
    g = max(gamma, 1e-6)
    chans, sat = parse_channel_grade(channel_grade)
    per_channel = not channel_grade_is_identity(chans, sat)

    # Pass-through params (the node defaults) are an exact identity; skip the
    # full-batch arithmetic entirely.
    if (blackpoint == 0.0 and whitepoint == 1.0 and lift == 0.0 and gain == 1.0
            and multiply == 1.0 and offset == 0.0 and g == 1.0
            and not clamp_white and not clamp_black and not per_channel):
        return img
    if per_channel:
        return _apply_grade_rgb(img, mask, blackpoint, whitepoint, lift, gain, multiply,
                                offset, gamma, clamp_white, clamp_black, lift_mode, chans, sat)

    # The levels stage is affine in `in`, so it is ONE multiply-add, in * A + B,
    # and everything after it runs in place. The step-by-step version kept
    # base / leveled / out alive together: ~6x the batch at peak versus ~2x.
    # The two modes share A and differ only in whether multiply scales lift.
    a = (gain - lift) / wp_minus_bp * multiply
    if lift_mode == "legacy":
        b = (lift - blackpoint * (gain - lift) / wp_minus_bp) * multiply + offset
    else:
        b = offset + lift - a * blackpoint
    out = img * a
    out.add_(b)

    # pow on negatives is undefined. Negatives pass through LINEAR (Nuke's
    # behaviour) rather than being zeroed, so clamp_black is a real toggle:
    # it used to be a no-op because this step already clamped them to 0.
    if g != 1.0:
        if clamp_black:
            out.clamp_(min=0.0).pow_(1.0 / g)
        else:
            neg = out < 0
            neg_vals = out[neg]
            out.clamp_(min=0.0).pow_(1.0 / g)
            out[neg] = neg_vals

    if clamp_white:
        out.clamp_(max=1.0)
    if clamp_black:
        out.clamp_(min=0.0)

    if mask is not None:
        # A mask batch that is neither 1 nor N used to crash the mix below
        # ("size of tensor a (10) must match … (5)"); hold its last frame /
        # truncate, the same way Bat_Crop brings a mask to the image batch.
        n = img.shape[0]
        if mask.shape[0] not in (1, n):
            mask = _broadcast_mask_to_n(mask, n)
        # mask: (N, H, W) → (N, H, W, 1) for broadcasting against (N,H,W,3)
        m = mask.to(torch.float32).unsqueeze(-1).clamp(0, 1)
        # Resize mask to image spatial size if they differ (e.g. mask is
        # 1/2 res after a downscale).
        if m.shape[1:3] != img.shape[1:3]:
            # NCHW for interpolate
            m_nchw = m.permute(0, 3, 1, 2)
            m_nchw = torch.nn.functional.interpolate(
                m_nchw, size=img.shape[1:3], mode="bilinear", align_corners=False,
            )
            m = m_nchw.permute(0, 2, 3, 1)
        # out*m + img*(1-m), in place.
        out.sub_(img).mul_(m).add_(img)
    return out


def _apply_grade_rgb(img, mask, blackpoint, whitepoint, lift, gain, multiply, offset,
                     gamma, clamp_white, clamp_black, lift_mode, chans, sat):
    """_apply_grade with per-channel lift / gain / gamma / offset and a saturation.

    Same stages and order as the master-only path (levels, gamma with
    negatives passed through linear, saturation, clamps, mask), each with a
    per-channel value: lift/offset = master + channel, gain/gamma = master x
    channel. Kept separate so the master-only path stays bit-identical."""
    wp_minus_bp = max(whitepoint - blackpoint, 1e-6)
    a_l, b_l, g_l = [], [], []
    for c in "rgb":
        ch = chans[c]
        lift_c, gain_c = lift + ch["lift"], gain * ch["gain"]
        off_c, gam_c = offset + ch["offset"], max(gamma * ch["gamma"], 1e-6)
        a = (gain_c - lift_c) / wp_minus_bp * multiply
        b = ((lift_c - blackpoint * (gain_c - lift_c) / wp_minus_bp) * multiply + off_c
             if lift_mode == "legacy" else off_c + lift_c - a * blackpoint)
        a_l.append(a); b_l.append(b); g_l.append(1.0 / gam_c)
    dev = img.device
    A = torch.tensor(a_l, dtype=torch.float32, device=dev)
    B = torch.tensor(b_l, dtype=torch.float32, device=dev)
    inv_g = torch.tensor(g_l, dtype=torch.float32, device=dev)
    out = img[..., :3] * A
    out.add_(B)
    if any(v != 1.0 for v in g_l):
        neg = out < 0
        powed = out.clamp(min=0.0).pow(inv_g)
        out = powed if clamp_black else torch.where(neg, out, powed)
    if sat != 1.0:
        luma = (out * torch.tensor(_LUMA709, dtype=torch.float32, device=dev)).sum(-1, keepdim=True)
        out.sub_(luma).mul_(float(sat)).add_(luma)
    if clamp_white:
        out.clamp_(max=1.0)
    if clamp_black:
        out.clamp_(min=0.0)
    if mask is not None:
        n = img.shape[0]
        if mask.shape[0] not in (1, n):
            mask = _broadcast_mask_to_n(mask, n)
        m = mask.to(torch.float32).unsqueeze(-1).clamp(0, 1)
        if m.shape[1:3] != img.shape[1:3]:
            m = torch.nn.functional.interpolate(m.permute(0, 3, 1, 2), size=img.shape[1:3],
                                                mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        out.sub_(img[..., :3]).mul_(m).add_(img[..., :3])
    return out


class BatGrade:
    """Nuke-style grade with a live canvas preview."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":       ("IMAGE",),
                "blackpoint":  ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.001}),
                "whitepoint":  ("FLOAT", {"default": 1.0, "min": 0.001, "max": 4.0, "step": 0.001}),
                "lift":        ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.001}),
                "gain":        ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.001}),
                "multiply":    ("FLOAT", {"default": 1.0, "min": 0.0,  "max": 4.0, "step": 0.001}),
                "offset":      ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.001}),
                "gamma":       ("FLOAT", {"default": 1.0, "min": 0.01, "max": 4.0, "step": 0.001}),
                "clamp_white": ("BOOLEAN", {"default": False}),
                "clamp_black": ("BOOLEAN", {"default": False}),
                # Which frame of the input batch the live preview uses.
                # Doesn't affect the actual output (the grade still
                # applies to every frame). Lets the artist pick a more
                # representative frame than the default frame 0 — e.g.
                # the middle of a shot where the action is.
                "preview_frame": ("INT", {"default": 0, "min": 0, "max": 9999}),
            },
            "optional": {
                "mask": ("MASK",),
                # Nuke's Grade formula ("nuke") or this node's original one
                # ("legacy", which also scaled lift by multiply). Appended last
                # so saved widgets_values keep their slots; web/bat_grade.js sets
                # "legacy" on load for workflows saved before it existed.
                "lift_mode": (LIFT_MODES, {"default": "nuke", "advanced": True}),
                # Per-channel R/G/B trims + saturation, edited with the channel
                # switch in the preview (web/bat_grade.js), stored as JSON.
                # Appended last; "" = none, so old workflows grade as before.
                "channel_grade": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "grade"
    CATEGORY = "BAT/Colour"
    DESCRIPTION = (
        "Nuke-style grade with blackpoint/whitepoint, lift/gain, "
        "multiply, offset, and gamma. Optional mask gates the grade. "
        "Live canvas preview on the node body."
    )

    def grade(self, image, blackpoint, whitepoint, lift, gain, multiply,
              offset, gamma, clamp_white, clamp_black, preview_frame=0, mask=None,
              lift_mode="nuke", channel_grade=""):
        mask = _mask_batch(mask)
        out = _apply_grade(
            image=image,
            mask=mask,
            blackpoint=float(blackpoint),
            whitepoint=float(whitepoint),
            lift=float(lift),
            gain=float(gain),
            multiply=float(multiply),
            offset=float(offset),
            gamma=float(gamma),
            clamp_white=bool(clamp_white),
            clamp_black=bool(clamp_black),
            lift_mode=str(lift_mode),
            channel_grade=channel_grade,
        )

        # Push a preview thumbnail of the SELECTED frame to the JS
        # canvas so it can apply the grade live as sliders move. The
        # frame index is clamped to the batch length so an aspirational
        # widget value (say "frame 200" on a 24-frame clip) falls back
        # to the last frame instead of erroring.
        idx = max(0, min(int(preview_frame), image.shape[0] - 1))
        preview_img = image[idx:idx + 1]
        img_u8 = (preview_img[0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        ui = {
            "input_image": [_b64_jpeg(img_u8)],
            "w": [int(image.shape[2])],
            "h": [int(image.shape[1])],
            "preview_frame": [int(idx)],
        }

        # Second, high-precision copy of the same frame for the viewer's
        # Inspect mode. The JPEG above is clamped, 8-bit and lossy, so a
        # 16-bit and an 8-bit source are indistinguishable through it; this
        # tile keeps the source's real quantisation steps so a view exposure
        # can reveal banding. See bat_hdr_preview.py. None on failure, and
        # the JS falls back to the JPEG.
        tile = hdr_tile(preview_img[0])
        if tile is not None:
            ui["hdr_tile"] = [tile]
        if mask is not None:
            # Same-frame index for the mask, again clamped to its own
            # batch length (mask may be a single-frame mask used across
            # the whole batch).
            # From idx, not preview_frame: past the end of the image batch the
            # preview shows image frame n-1, and the render pairs that frame
            # with mask frame min(n-1, M-1) (_broadcast_mask_to_n), not with
            # mask frame preview_frame.
            midx = max(0, min(idx, mask.shape[0] - 1))
            preview_mask = mask[midx:midx + 1]
            mask_u8 = (preview_mask[0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            ui["input_mask"] = [_b64_png_l(mask_u8)]

        # No .cpu(): forcing the result to host memory cost a full device->host
        # copy (~750MB for a 300-frame 1080p batch) that the next node has to
        # copy straight back. ComfyUI handles device placement.
        # The preview goes to a sidecar file (bat_ui_ref.py) so the prompt
        # history keeps a token, not the JPEG and 16-bit tile.
        return {"ui": stash_ui(ui), "result": (out,)}
