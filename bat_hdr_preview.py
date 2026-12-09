"""
High-precision preview transport shared by the BAT grading nodes.

The live canvas previews on Bat_Grade / Bat_AnimatedGrade normally ship the
input frame as a downscaled 8-bit JPEG, which is fine for judging a look but
destroys the one thing a bit-depth check needs: the source's quantisation
steps. Four separate stages were flattening it — a clamp to [0,1], a cast to
uint8, JPEG's lossy blocking, and a bilinear downscale that averages banding
away. A 16-bit render and an 8-bit render arrived at the browser byte-identical.

This module builds a second, small payload alongside that JPEG: a 16-bit
buffer of the same frame, point-sampled (never averaged) and zlib-compressed.
The JS side inflates it, grades in float, and only quantises to 8-bit at the
final putImageData — so the display is 8-bit (as every monitor is) but the
*maths* runs on the real data, and stepping a view exposure over a gradient
shows banding on an 8-bit source and smooth ramp on a 16-bit one.

Three deliberate choices:

* **Point sampling by default, not resize.** Any averaging filter is a
  lowpass, and quantisation banding is exactly the high-frequency detail it
  removes — a bilinear downscale would manufacture intermediate levels and
  hide the artefact we are trying to see. Nearest-neighbour keeps every
  surviving pixel's exact value. Callers that *display* the tile rather than
  inspecting it for bit depth want the opposite trade and can pass
  ``sample="area"``; Bat_HDRTonalComposite does, because it composites from
  the tile directly and an aliased tile just looks broken.
* **Log-encoded, not clamped.** Values go through a signed log2 curve and
  are then spread over the frame's own [lo, hi] in that domain, rather than
  clamped to [0,1], so scene-referred data above white (and below 0) survives
  to the viewer instead of being flattened before it leaves Python. The tiles
  used to be spaced LINEARLY between lo and hi, which spends codes evenly in
  absolute terms: one firefly at 200 left everything under ~0.013 linear with
  a handful of codes, and every live canvas showed banded or black shadows
  the render did not have. In log2 each code is the same fraction of a stop
  at any level (about 1e-4 relative across the 24 stops under the peak), so
  shadows keep their precision whatever the highlights do. It still cannot
  invent or merge levels: adjacent 8-bit codes are at least 1/254 apart in
  relative terms, ~15x a tile code, so an 8-bit source still lands on 256
  distinct codes and the banding test stays honest.
* **Small.** 256px max on the long edge by default, so the extra payload is
  tens to a few hundred KB after zlib rather than the megabytes a
  full-resolution float buffer would push through the UI channel on every
  execution. `max_dim` is a parameter, though — a consumer that shows the
  tile full-width on the node body needs more than a bit-depth probe does.
"""

import base64
import logging
import zlib

import numpy as np

logger = logging.getLogger("[Bat_HDRPreview]")

# Long-edge cap for the high-precision tile. Small on purpose — see the module
# docstring. Banding is visible in a few hundred pixels of gradient; what it is
# not visible through is an averaging downscale, which is why the size cap is
# cheap but the sampling method is not negotiable.
HDR_MAX_DIM = 256

# Tile format. Absent / 1 = uint16 spaced linearly between lo and hi (what
# every tile was before format 2, and what a cached payload from an older
# run still holds). 2 = "slog2": see `_slog2`. web/bat_hdr_preview.js decodes
# both and must change together with this.
TILE_VERSION = 2
# Where the log curve turns linear, in stops under the tile's peak magnitude.
# Values that far down are below any display and any exposure slider; 24
# stops keeps a 200 firefly's tile precise down to ~1e-5.
_SLOG2_STOPS = 24


def _slog2(a: np.ndarray, floor: float) -> np.ndarray:
    """Signed log2: sign(a) * log2(1 + |a| / floor). Odd and monotonic, so
    negatives survive, 0 maps to 0, and it is linear (not singular) under
    `floor`. Decoded as sign(y) * floor * (2^|y| - 1)."""
    return np.sign(a) * np.log2(1.0 + np.abs(a) / floor)


def _point_sample(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Nearest-neighbour decimate an (H, W, C) array to fit `max_dim`.

    Deliberately not PIL/cv2 resize: every resampling filter they offer
    averages neighbouring pixels, which smooths out the quantisation steps
    this tile exists to reveal."""
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return arr
    nh = max(1, int(round(h * max_dim / longest)))
    nw = max(1, int(round(w * max_dim / longest)))
    ys = np.minimum((np.arange(nh) * (h / nh)).astype(np.int64), h - 1)
    xs = np.minimum((np.arange(nw) * (w / nw)).astype(np.int64), w - 1)
    return arr[ys][:, xs]


def _area_sample(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Box-average decimate an (H, W, C) array to fit `max_dim`.

    The opposite trade to `_point_sample`, and the right one for any consumer
    that is judging tone or detail rather than bit depth. Nearest-neighbour
    from 1920 to 256 keeps one pixel in 56 and aliases everything else, which
    both looks crunchy and can miss a small highlight entirely or promote a
    stray one; an area average is what the eye expects from a scaled-down
    frame, and it estimates a region's real level rather than sampling one
    arbitrary pixel from it.

    `np.add.reduceat` gives an exact non-overlapping box filter for arbitrary
    (non-integer) ratios, which a simple reshape-and-mean cannot.
    """
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return arr
    nh = max(1, int(round(h * max_dim / longest)))
    nw = max(1, int(round(w * max_dim / longest)))
    ys = (np.arange(nh) * (h / nh)).astype(np.int64)
    xs = (np.arange(nw) * (w / nw)).astype(np.int64)
    # reduceat needs strictly increasing offsets. Guaranteed while we are
    # downscaling (h/nh >= 1), but a degenerate frame shouldn't raise.
    if np.any(np.diff(ys) < 1) or np.any(np.diff(xs) < 1):
        return _point_sample(arr, max_dim)
    cy = np.diff(np.append(ys, h)).astype(np.float32)
    cx = np.diff(np.append(xs, w)).astype(np.float32)
    out = np.add.reduceat(arr, ys, axis=0) / cy[:, None, None]
    out = np.add.reduceat(out, xs, axis=1) / cx[None, :, None]
    return np.ascontiguousarray(out, dtype=np.float32)


def _decimate_on_device(t, max_dim: int, sample: str):
    """Shrink an (H, W, 3) torch tensor to fit `max_dim` BEFORE it leaves its
    device, with the same boxes / sample positions as the numpy samplers above.

    The tile is 256px, but `.cpu()` on the full frame first shipped ~100 MB of
    float32 per 4K execution across the bus just to throw almost all of it
    away. The numpy samplers still run afterwards; on an already-small array
    they are no-ops."""
    import torch  # noqa: PLC0415 - only reached with a torch tensor in hand

    h, w = t.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return t
    nh = max(1, int(round(h * max_dim / longest)))
    nw = max(1, int(round(w * max_dim / longest)))
    ys = (np.arange(nh) * (h / nh)).astype(np.int64)
    xs = (np.arange(nw) * (w / nw)).astype(np.int64)
    if sample != "area" or np.any(np.diff(ys) < 1) or np.any(np.diff(xs) < 1):
        ys_t = torch.from_numpy(np.minimum(ys, h - 1)).to(t.device)
        xs_t = torch.from_numpy(np.minimum(xs, w - 1)).to(t.device)
        return t.index_select(0, ys_t).index_select(1, xs_t)
    # Exact non-overlapping box average, as _area_sample's reduceat: sum each
    # row band into its output row, divide by the band height, then columns.
    t = t.to(torch.float32)
    row_of = torch.from_numpy(np.repeat(np.arange(nh), np.diff(np.append(ys, h)))).to(t.device)
    col_of = torch.from_numpy(np.repeat(np.arange(nw), np.diff(np.append(xs, w)))).to(t.device)
    cy = torch.bincount(row_of, minlength=nh).to(torch.float32)
    cx = torch.bincount(col_of, minlength=nw).to(torch.float32)
    rows = torch.zeros((nh, w, t.shape[2]), dtype=torch.float32, device=t.device)
    rows.index_add_(0, row_of, t)
    rows /= cy[:, None, None]
    out = torch.zeros((nh, nw, t.shape[2]), dtype=torch.float32, device=t.device)
    out.index_add_(1, col_of, rows)
    return out / cx[None, :, None]


def hdr_tile(frame, max_dim: int = HDR_MAX_DIM, sample: str = "point"):
    """Pack one (H, W, C>=3) float frame into the JS-side preview payload.

    Returns a dict of {data, w, h, lo, hi, v, enc, floor, ylo, yhi} —
    `data` being base64'd zlib'd little-endian uint16, RGB interleaved, each
    code spaced evenly between ylo and yhi in `_slog2` with that floor; lo /
    hi are the frame's real min / max — or None if anything goes wrong.
    A preview is never worth failing an artist's run over, so every failure
    path here degrades to the existing 8-bit JPEG rather than raising.

    `sample` selects the decimation filter, and the default stays "point"
    because Bat_Grade's Inspect mode depends on it: averaging would erase the
    quantisation steps that whole feature exists to reveal. Pass "area" when
    the tile is going to be *displayed* rather than inspected for bit depth —
    Bat_HDRTonalComposite does, since it composites from the tile directly and
    a nearest-neighbour tile just looks aliased.
    """
    try:
        t = frame.detach()
        if t.ndim != 3 or t.shape[2] < 3:
            return None
        arr = _decimate_on_device(t[:, :, :3], max_dim, sample).cpu().numpy()
        arr = np.ascontiguousarray(arr[:, :, :3], dtype=np.float32)
        arr = (_area_sample(arr, max_dim) if sample == "area"
               else _point_sample(arr, max_dim))

        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return None
        lo = float(finite.min())
        hi = float(finite.max())
        # A flat frame (or a single-value one) would divide by zero on the JS
        # side; give it a unit span so it decodes back to a flat frame.
        if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) < 1e-9:
            hi = lo + 1.0

        # float64 for the curve: float32's log2 would cost the shadows the
        # precision this encoding exists to keep. The tile is small.
        a = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=hi, neginf=lo)
        peak = max(abs(lo), abs(hi))
        floor = peak * 2.0 ** -_SLOG2_STOPS if peak > 0.0 else 1.0
        y = _slog2(a, floor)
        ylo = float(y.min())
        yhi = float(y.max())
        if (yhi - ylo) < 1e-12:
            yhi = ylo + 1.0
        quantised = np.clip((y - ylo) / (yhi - ylo) * 65535.0 + 0.5, 0, 65535)
        packed = quantised.astype("<u2").tobytes()
        # Level 6 is the knee of the curve here: smooth CG frames compress to
        # a fraction of the raw size, and pushing to 9 costs noticeably more
        # CPU on every execution for a few percent.
        blob = zlib.compress(packed, 6)
        return {
            "data": base64.b64encode(blob).decode("ascii"),
            "w": int(arr.shape[1]),
            "h": int(arr.shape[0]),
            "lo": lo,
            "hi": hi,
            "v": TILE_VERSION,
            "enc": "slog2",
            "floor": floor,
            "ylo": ylo,
            "yhi": yhi,
        }
    except Exception as exc:  # pragma: no cover - preview must never break a run
        logger.warning("high-precision preview tile failed, falling back to JPEG: %s", exc)
        return None
