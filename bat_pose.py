"""
🦇 Pose — pose keypoints for ControlNet: one node, the detector built in.

It replaces comfyui_controlnet_aux's pose preprocessors (DWPreprocessor,
OpenposePreprocessor, AnimalPosePreprocessor). A person (or animal) detector
finds each subject, a top-down pose model places its keypoints, and the node
draws them in the standard 18-point body format ControlNet pose models are
trained on, with hands and face for the whole-body models. The second output
is the keypoints themselves (POSE_KEYPOINT), one dict per frame.

Inference is in bat_pose_runtime.py and the weights in bat_pose_models.py.
This file holds the data format, the drawing, the node and its live preview.

**The drawing is our own implementation of the standard pose format**, written
from a data/visual specification (point order, limb pairs, colour table,
widths) rather than from any existing drawing code: the widely copied
implementation descends from Carnegie Mellon's original, which is
licensed for non-commercial use only.

Geometry: a frame is quantised to uint8, its short side scaled to `resolution`
(the *processing* size — what the detector and the pose crops see), and the
keypoints are mapped to the *output* size, which follows 🦇 Lines' rules
(`match_input_size`, else `output_resolution`, 0 = processing size). The
drawing is made directly at the output size, with every width multiplied by
``line_scale x output short side / processing short side``: the same picture as
drawing at the processing size and scaling it up, but crisp.

`line_scale` also covers controlnet_aux's "scale_stick_for_xinsr_cn" toggle
(thicker sticks for xinsr's SDXL pose ControlNet): that toggle multiplied the
stick width by 1 below 500 px and by min(2 + side // 1000, 7) above, so a
migrated node gets that factor (computed from its resolution) as line_scale.
See xinsr_line_scale().

Live preview: a run caches the preview frame AND its detections. Changing
line_scale, confidence, max_people (downwards), the detect toggles or the
output size only redraws; changing model or resolution re-runs the models on
the cached frame (POST /bat/pose/render).
"""

import asyncio
import colorsys
import io
import json
import logging
import math
import threading
import uuid
from collections import OrderedDict

import cv2
import numpy as np
import torch
from PIL import Image

from . import bat_pose_runtime as rt
from .bat_lines import (_b64_jpeg_u8, _frame_for, _weak, output_hw, processing_size,
                        to_u8)
from .bat_ui_ref import stash_ui

logger = logging.getLogger("[Bat_Pose]")

MODEL_NAMES = list(rt.MODELS)
CACHE_MAX_BYTES = 400 << 20
MAX_RESOLUTION = 16384

# ---------------------------------------------------------------------------
# The format (a data convention: point order, limb pairs, colours)
# ---------------------------------------------------------------------------

# 18-point body: 0 nose, 1 neck, 2 r_shoulder, 3 r_elbow, 4 r_wrist,
# 5 l_shoulder, 6 l_elbow, 7 l_wrist, 8 r_hip, 9 r_knee, 10 r_ankle, 11 l_hip,
# 12 l_knee, 13 l_ankle, 14 r_eye, 15 l_eye, 16 r_ear, 17 l_ear.
# COCO-17: 0 nose, 1 l_eye, 2 r_eye, 3 l_ear, 4 r_ear, 5 l_sho, 6 r_sho,
# 7 l_elb, 8 r_elb, 9 l_wri, 10 r_wri, 11 l_hip, 12 r_hip, 13 l_knee,
# 14 r_knee, 15 l_ank, 16 r_ank. Neck (None) = the shoulders' midpoint.
COCO17_TO_18 = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]

LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]

# 18 colours stepping round the hue wheel (RGB).
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 170), (255, 0, 85)]
LIMB_BRIGHTNESS = 0.6

# 21-point hand: wrist, then four points per finger, thumb first.
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
              (0, 17), (17, 18), (18, 19), (19, 20)]
HAND_JOINT = (0, 0, 255)
FACE_DOT = (255, 255, 255)

# COCO-WholeBody (133): 0-16 body, 17-22 feet, 23-90 face, 91-111 left hand,
# 112-132 right hand.
WB_FEET = slice(17, 23)
WB_FACE = slice(23, 91)
WB_LHAND = slice(91, 112)
WB_RHAND = slice(112, 133)

# AP-10K (17): 0 l_eye, 1 r_eye, 2 nose, 3 neck, 4 root_of_tail, 5 l_shoulder,
# 6 l_elbow, 7 l_front_paw, 8 r_shoulder, 9 r_elbow, 10 r_front_paw, 11 l_hip,
# 12 l_knee, 13 l_back_paw, 14 r_hip, 15 r_knee, 16 r_back_paw.
ANIMAL_LIMBS = [(0, 2), (1, 2), (2, 3), (3, 4),
                (3, 5), (5, 6), (6, 7), (3, 8), (8, 9), (9, 10),
                (4, 11), (11, 12), (12, 13), (4, 14), (14, 15), (15, 16)]

# Widths at line_scale 1, in processing pixels.
LIMB_HALF_WIDTH = 4
JOINT_RADIUS = 4
HAND_LINE = 2
HAND_RADIUS = 4
FACE_RADIUS = 3


def hand_edge_color(e, n=len(HAND_EDGES)):
    r, g, b = colorsys.hsv_to_rgb(e / float(n), 1.0, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def xinsr_line_scale(resolution):
    """The line_scale that stands in for controlnet_aux's
    scale_stick_for_xinsr_cn at a given resolution. That toggle scaled the
    stick by 1 below a 500 px canvas side and by min(2 + side // 1000, 7) from
    500 up. The canvas was the processing size, whose short side is
    `resolution`; the short side is used here (a migration can't know the
    aspect ratio), which matches except where only the long side crosses a
    1000 px step."""
    r = int(resolution)
    if r < 500:
        return 1.0
    return float(min(2 + r // 1000, 7))


def body18(kpts17, scores17):
    """COCO-17 (17, 2) + (17,) -> 18-point (18, 2) + (18,). The neck is the
    shoulders' midpoint and scores the weaker shoulder, so it is valid only
    when both are."""
    pts = np.zeros((18, 2), np.float32)
    sc = np.zeros((18,), np.float32)
    for j, c in enumerate(COCO17_TO_18):
        if c is None:
            pts[j] = (kpts17[5] + kpts17[6]) / 2.0
            sc[j] = min(float(scores17[5]), float(scores17[6]))
        else:
            pts[j] = kpts17[c]
            sc[j] = scores17[c]
    return pts, sc


# ---------------------------------------------------------------------------
# Drawing (our implementation, from the convention above)
# ---------------------------------------------------------------------------

def _px(v):
    return int(round(float(v)))


def _width(base, scale):
    return max(1, int(round(base * scale)))


def draw_limb(canvas, p0, p1, half_width, color):
    """A filled ellipse from p0 to p1, `half_width` across its short axis."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    poly = cv2.ellipse2Poly((_px((x0 + x1) / 2), _px((y0 + y1) / 2)),
                            (max(1, int(length / 2)), int(half_width)), int(round(angle)), 0, 360, 1)
    cv2.fillConvexPoly(canvas, poly, color)


def draw_skeleton(canvas, pts, sc, limbs, conf, scale):
    """Limbs (dimmed) then joints, for one subject; points under `conf` skip."""
    hw = _width(LIMB_HALF_WIDTH, scale)
    r = _width(JOINT_RADIUS, scale)
    for i, (a, b) in enumerate(limbs):
        if sc[a] >= conf and sc[b] >= conf:
            col = tuple(int(c * LIMB_BRIGHTNESS) for c in COLORS[i % len(COLORS)])
            draw_limb(canvas, pts[a], pts[b], hw, col)
    for j in range(len(pts)):
        if sc[j] >= conf:
            cv2.circle(canvas, (_px(pts[j][0]), _px(pts[j][1])), r, COLORS[j % len(COLORS)], -1)


def draw_hand(canvas, pts, sc, conf, scale):
    t = _width(HAND_LINE, scale)
    r = _width(HAND_RADIUS, scale)
    for e, (a, b) in enumerate(HAND_EDGES):
        if sc[a] >= conf and sc[b] >= conf:
            cv2.line(canvas, (_px(pts[a][0]), _px(pts[a][1])), (_px(pts[b][0]), _px(pts[b][1])),
                     hand_edge_color(e), t)
    for j in range(len(pts)):
        if sc[j] >= conf:
            cv2.circle(canvas, (_px(pts[j][0]), _px(pts[j][1])), r, HAND_JOINT, -1)


def draw_face(canvas, pts, sc, conf, scale):
    r = _width(FACE_RADIUS, scale)
    for j in range(len(pts)):
        if sc[j] >= conf:
            cv2.circle(canvas, (_px(pts[j][0]), _px(pts[j][1])), r, FACE_DOT, -1)


# ---------------------------------------------------------------------------
# Detections -> picture + keypoints
# ---------------------------------------------------------------------------

def _flat(pts, sc, conf):
    """Flat [x, y, c, ...] in output pixels; points under `conf` are 0, 0, 0
    and confidences are clipped to 1 (SimCC scores are logits and can pass it)."""
    out = []
    for (x, y), s in zip(pts, sc):
        if s >= conf:
            out += [round(float(x), 2), round(float(y), 2), round(min(float(s), 1.0), 4)]
        else:
            out += [0.0, 0.0, 0.0]
    return out


def _zeros(n):
    """n missing points: [0.0, 0.0, 0.0] * n."""
    return [0.0] * (3 * n)


def parts_for(kind, p):
    """Which parts this model draws with these toggles."""
    if kind == "animal":
        return {"body": True, "hands": False, "face": False}
    return {"body": bool(p.get("detect_body", True)),
            "hands": kind == "wholebody" and bool(p.get("detect_hands", True)),
            "face": kind == "wholebody" and bool(p.get("detect_face", True))}


def select_subjects(analysis, p):
    """(subjects, found): the detections that pass `confidence` / max_people.
    For animals with none, the whole-frame attempt stands in when its mean
    point confidence passes; `found` is False when nothing is left."""
    conf = float(p["confidence"])
    limit = max(0, int(p["max_people"]))
    subs = [s for s in analysis["people"] if s["score"] >= conf][:limit]
    if subs or analysis["kind"] != "animal":
        return subs, bool(subs)
    whole = analysis.get("whole")
    if whole is not None and limit > 0 and float(np.mean(whole["scores"])) >= conf:
        return [whole], True
    return [], False


def render(analysis, p, out_hw=None):
    """(canvas (H, W, 3) uint8 RGB, keypoint dict, found) for one analysed
    frame at the output size (None = processing size)."""
    ht, wt = analysis["hw"]
    oh, ow = (int(out_hw[0]), int(out_hw[1])) if out_hw is not None else (ht, wt)
    sx, sy = ow / float(wt), oh / float(ht)
    scale = float(p["line_scale"]) * min(oh, ow) / float(min(ht, wt))
    conf = float(p["confidence"])
    kind = analysis["kind"]
    parts = parts_for(kind, p)
    canvas = np.zeros((oh, ow, 3), np.uint8)
    subs, found = select_subjects(analysis, p)
    k = np.array([sx, sy], np.float32)

    if kind == "animal":
        animals = []
        for s in subs:
            pts = s["kpts"] * k
            draw_skeleton(canvas, pts, s["scores"], ANIMAL_LIMBS, conf, scale)
            animals.append(_flat(pts, s["scores"], conf))
        return canvas, {"animals": animals, "canvas_width": ow, "canvas_height": oh}, found

    people = []
    bodies = []
    for s in subs:
        pts, sc = s["kpts"] * k, s["scores"]
        b_pts, b_sc = body18(pts[:17], sc[:17])
        bodies.append((pts, sc, b_pts, b_sc))
        # A part that is off (or that the model can't give) is all zeros at
        # its full length: confidence 0 already means "missing" in this
        # format, and consumers (core's SDPose Draw Keypoints among them)
        # reshape these lists to (n, 3) without a guard.
        person = {"pose_keypoints_2d": _flat(b_pts, b_sc, conf) if parts["body"] else _zeros(18),
                  "face_keypoints_2d": _zeros(70), "hand_left_keypoints_2d": _zeros(21),
                  "hand_right_keypoints_2d": _zeros(21)}
        if kind == "wholebody":
            if parts["body"]:
                person["foot_keypoints_2d"] = _flat(pts[WB_FEET], sc[WB_FEET], conf)
            if parts["face"]:
                # 68 landmarks + right eye + left eye (body 14, 15), as core
                # ComfyUI's pose nodes read them.
                person["face_keypoints_2d"] = _flat(
                    np.concatenate([pts[WB_FACE], b_pts[[14, 15]]]),
                    np.concatenate([sc[WB_FACE], b_sc[[14, 15]]]), conf)
            if parts["hands"]:
                person["hand_left_keypoints_2d"] = _flat(pts[WB_LHAND], sc[WB_LHAND], conf)
                person["hand_right_keypoints_2d"] = _flat(pts[WB_RHAND], sc[WB_RHAND], conf)
        people.append(person)

    if parts["body"]:
        for _, _, b_pts, b_sc in bodies:
            draw_skeleton(canvas, b_pts, b_sc, LIMBS, conf, scale)
    if parts["hands"]:
        for pts, sc, _, _ in bodies:
            draw_hand(canvas, pts[WB_LHAND], sc[WB_LHAND], conf, scale)
            draw_hand(canvas, pts[WB_RHAND], sc[WB_RHAND], conf, scale)
    if parts["face"]:
        for pts, sc, _, _ in bodies:
            draw_face(canvas, pts[WB_FACE], sc[WB_FACE], conf, scale)
    return canvas, {"people": people, "canvas_width": ow, "canvas_height": oh}, found


def to_processing(u8, resolution):
    """The frame at the processing size (short side = resolution, 0 = as is)."""
    h, w = u8.shape[:2]
    ht, wt = processing_size(h, w, int(resolution))
    if (ht, wt) == (h, w):
        return u8
    shrink = ht < h
    return cv2.resize(u8, (wt, ht), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def analyse_frame(frame, p, floor=rt.SCORE_FLOOR):
    """Detections for one (H, W, C) float frame, at the processing size."""
    rgb = np.ascontiguousarray(to_processing(to_u8(frame), int(p["resolution"])))
    return rt.analyse(rgb, p["model"], int(p["max_people"]),
                      bool(p.get("auto_download", True)), floor)


# ---------------------------------------------------------------------------
# Live preview cache: the cached frame (as Lines) plus its detections
# ---------------------------------------------------------------------------

_cache = OrderedDict()          # token -> entry
_cache_lock = threading.Lock()
_run_lock = threading.Lock()    # the node and the preview share the sessions
_MAX_ANALYSES = 8


def _entry_bytes(entry):
    t = entry.get("frame")
    return 0 if t is None else t.numel() * t.element_size()


def _cache_put(token, node_id, frame, batch, meta, analyses=None):
    entry = {"node_id": str(node_id),
             "frame": frame.detach().to("cpu", torch.float32).contiguous(),
             "batch": _weak(batch), "meta": meta,
             "analyses": OrderedDict(analyses or {})}
    with _cache_lock:
        for old_token, old in list(_cache.items()):
            if old["node_id"] == entry["node_id"]:
                _cache.pop(old_token, None)
        _cache[token] = entry
        total = sum(_entry_bytes(e) for e in _cache.values())
        while len(_cache) > 1 and total > CACHE_MAX_BYTES:
            _, dropped = _cache.popitem(last=False)
            total -= _entry_bytes(dropped)


def _cache_get(token):
    if not token:
        return None
    with _cache_lock:
        entry = _cache.get(token)
        if entry is not None:
            _cache.move_to_end(token)
        return entry


def _analysis_key(frame_index, p):
    return (int(frame_index), p["model"], int(p["resolution"]))


class PreviewBusy(Exception):
    """The preview would have to run the models while a job is executing."""


def _job_running():
    """True while ComfyUI is executing a prompt (any node, any client)."""
    try:
        import server
        running, _queued = server.PromptServer.instance.prompt_queue.get_current_queue_volatile()
        return bool(running)
    except Exception:
        return False


def render_preview(entry, p, frame_index):
    """The preview picture for one cached frame at the node's output size.
    Re-runs the models only when the cached detections can't answer: another
    model, resolution or frame, or more people than were looked for."""
    frame, exact = _frame_for(entry, frame_index)
    used = int(frame_index) if exact else int(entry["meta"].get("frame", 0))
    key = _analysis_key(used, p)
    an = entry["analyses"].get(key)
    reran = False
    if an is None or an["max_people"] < int(p["max_people"]):
        # Re-running ONNX from an HTTP request happens outside ComfyUI's model
        # management, so it must not compete with a job for the GPU. Redrawing
        # from cached detections (style, size, colours) is always fine.
        if _job_running():
            raise PreviewBusy("A job is running: the preview runs the pose models again "
                              "once it has finished.")
        with _run_lock:
            an = analyse_frame(frame, p)
        entry["analyses"][key] = an
        while len(entry["analyses"]) > _MAX_ANALYSES:
            entry["analyses"].popitem(last=False)
        reran = True
    else:
        entry["analyses"].move_to_end(key)
    h, w = int(frame.shape[0]), int(frame.shape[1])
    canvas, kp, found = render(an, p, output_hw(p, h, w))
    n = len(kp.get("people", kp.get("animals", [])))
    note = "" if found or an["kind"] != "animal" else f"no animal found on frame {used}"
    return canvas, {"exact": exact, "w": int(canvas.shape[1]), "h": int(canvas.shape[0]),
                    "reran": reran, "count": n, "kind": an["kind"], "note": note}


def source_preview(entry, frame_index, max_dim=1600):
    frame, exact = _frame_for(entry, frame_index)
    u8 = to_u8(frame)
    h, w = u8.shape[:2]
    if max(h, w) > max_dim:
        r = max_dim / max(h, w)
        u8 = cv2.resize(u8, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA)
    return u8, exact


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------

def _defaults():
    out = {}
    for name, spec in BatPose.INPUT_TYPES()["required"].items():
        if name == "image":
            continue
        kind, opts = spec[0], (spec[1] if len(spec) > 1 else {})
        out[name] = opts.get("default", kind[0] if isinstance(kind, list) else None)
    return out


class BatPose:
    """Pose keypoints (body, hands, face, or animals) with a live preview."""

    @classmethod
    def INPUT_TYPES(cls):
        # Fixed order — widgets_values are positional (saved workflows and the
        # controlnet_aux migrations rely on it). New widgets go at the END.
        # web/bat_pose.js hides what the chosen model can't use.
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (MODEL_NAMES, {"default": MODEL_NAMES[0], "tooltip":
                    "DWPose-L: body, hands and face (133 points). RTMW-l*: the same "
                    "points, a newer model. Body only (RTMPose-x): 17 body "
                    "points. Animal (RTMPose AP-10K): 17 animal points."}),
                "detect_body": ("BOOLEAN", {"default": True, "tooltip": "Draw and output the body."}),
                "detect_hands": ("BOOLEAN", {"default": True, "tooltip": "Draw and output the hands."}),
                "detect_face": ("BOOLEAN", {"default": True, "tooltip": "Draw and output the face."}),
                "max_people": ("INT", {"default": 10, "min": 1, "max": 100, "tooltip":
                    "At most this many people (or animals) per frame, most confident first."}),
                "confidence": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip":
                    "Detections and points below this are dropped. Higher = fewer, surer points."}),
                "line_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05, "tooltip":
                    "Thickness of sticks and dots. 1 = the standard look at the processing "
                    "size (it follows the output size). xinsr's SDXL pose ControlNet wants "
                    "2 at 512-999 px, 3 at 1000-1999 px."}),
                "resolution": ("INT", {"default": 512, "min": 0, "max": MAX_RESOLUTION, "step": 64,
                    "tooltip": "Short side the detector and pose models see. 0 = the image's "
                               "own size. Where the drawing comes out is match_input_size / "
                               "output_resolution."}),
                "match_input_size": ("BOOLEAN", {"default": True, "tooltip":
                    "On: the drawing comes out at the input image's size. Off: choose it "
                    "with output_resolution."}),
                "output_resolution": ("INT", {"default": 0, "min": 0, "max": MAX_RESOLUTION, "step": 64,
                    "tooltip": "Short side of the output when match_input_size is off. "
                               "0 = the processing size (what comfyui_controlnet_aux returned)."}),
                "auto_download": ("BOOLEAN", {"default": False, "tooltip":
                    "Fetch the model's missing weights on first use (pinned + "
                    "checksummed) into the shared pose model folder. Only when the "
                    "studio allows downloads (BAT_ALLOW_DOWNLOADS=1, off by default) "
                    "and never into the ComfyUI install. Otherwise the node stops "
                    "and says which file to put where."}),
                "preview_frame": ("INT", {"default": 0, "min": 0, "max": 99999, "tooltip":
                    "Which frame of the batch the live preview shows."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "POSE_KEYPOINT")
    RETURN_NAMES = ("pose", "keypoints")
    OUTPUT_TOOLTIPS = (
        "The pose drawing (RGB, black background), one per frame.",
        "One dict per frame: {people: [{pose_keypoints_2d, face_keypoints_2d, "
        "hand_left_keypoints_2d, hand_right_keypoints_2d}], canvas_width, canvas_height} "
        "(animals: {animals: [...]}); flat x, y, confidence lists in output pixels.",
    )
    FUNCTION = "run"
    CATEGORY = "BAT/image"
    DESCRIPTION = (
        "Pose keypoints for ControlNet: people (body, hands, face) or animals, "
        "drawn in the standard 18-point format pose ControlNets use, plus the "
        "keypoints as POSE_KEYPOINT. Detector built in; live preview. Weights "
        "are Apache-2.0, pinned and checksummed (models/pose)."
    )

    def run(self, image, unique_id=None, **params):
        if image.ndim != 4:
            raise ValueError(f"expected an (N,H,W,C) batch, got {tuple(image.shape)}")
        p = _defaults()
        p.update({k: v for k, v in params.items() if k in p})
        if p["model"] not in rt.MODELS:
            raise ValueError(f"unknown model {p['model']!r}")
        n, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        out_hw = output_hw(p, h, w)
        pidx = max(0, min(int(p["preview_frame"]), n - 1))
        conf = float(p["confidence"])

        # Fail before the loop, with the download instructions.
        from . import bat_pose_models as weights
        weights.ensure(rt.DETECTOR, bool(p["auto_download"]))
        weights.ensure(rt.MODELS[p["model"]]["key"], bool(p["auto_download"]))

        try:
            import comfy.utils
            pbar = comfy.utils.ProgressBar(n)
        except Exception:
            pbar = None

        out, keypoints, missing = None, [], []
        preview_an = None
        with _run_lock:
            for i in range(n):
                # The preview frame keeps every box >= the floor, so the preview
                # can lower `confidence` without re-running; the others only
                # need what passes.
                floor = rt.SCORE_FLOOR if i == pidx else max(rt.SCORE_FLOOR, conf)
                an = analyse_frame(image[i], p, floor)
                canvas, kp, found = render(an, p, out_hw)
                if i == pidx:
                    preview_an = an
                if an["kind"] == "animal" and not found:
                    missing.append(i)
                if out is None:
                    out = torch.empty((n, canvas.shape[0], canvas.shape[1], 3), dtype=torch.float32)
                out[i] = torch.from_numpy(canvas.astype(np.float32) / 255.0)
                keypoints.append(kp)
                if pbar is not None:
                    pbar.update(1)

        note = ""
        if missing:
            note = _missing_note(missing)
            logger.warning("%s", note)
            print(f"[🦇 Pose] {note} — black frame(s), empty 'animals'")
        ui = {"frames": [n], "src_w": [w], "src_h": [h],
              "out_w": [int(out.shape[2])], "out_h": [int(out.shape[1])], "note": [note]}
        if unique_id is not None:
            try:
                ui.update(self._cache_preview(unique_id, image, out, pidx, n, w, h, p, preview_an))
            except Exception as exc:
                logger.warning("could not cache the preview frame (%s)", exc)
        return {"ui": stash_ui(ui), "result": (out, keypoints)}

    def _cache_preview(self, unique_id, image, out, idx, n, w, h, p, an):
        frame = image[idx:idx + 1].detach()
        if frame.shape[-1] > 3:
            frame = frame[..., :3]
        frame = frame.clone()      # a view would keep the whole batch alive
        token = uuid.uuid4().hex[:16]
        analyses = {_analysis_key(idx, p): an} if an is not None else None
        _cache_put(token, unique_id, frame, image, {"frames": n, "frame": idx, "w": w, "h": h},
                   analyses)
        return {"token": [token], "preview_frame": [idx],
                "thumb": [_b64_jpeg_u8((out[idx].numpy() * 255.0 + 0.5).astype(np.uint8))],
                "source": [_b64_jpeg_u8(to_u8(frame[0]))]}


def _missing_note(frames):
    shown = ", ".join(str(f) for f in frames[:12]) + (" …" if len(frames) > 12 else "")
    return f"no animal found on frame{'s' if len(frames) > 1 else ''} {shown}"


# ---------------------------------------------------------------------------
# Preview endpoints
# ---------------------------------------------------------------------------

def _coerce(name, value, default):
    spec = BatPose.INPUT_TYPES()["required"][name]
    kind, opts = spec[0], (spec[1] if len(spec) > 1 else {})
    if isinstance(kind, list):
        return value if value in kind else default
    if kind == "BOOLEAN":
        return bool(value)
    try:
        v = (int if kind == "INT" else float)(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(v):
        return default
    return max(opts.get("min", v), min(opts.get("max", v), v))


def params_from_request(body):
    p = _defaults()
    for k in list(p):
        if k in body:
            p[k] = _coerce(k, body[k], p[k])
    return p


rt.install_unload_hook()

try:
    import server
    from aiohttp import web

    @server.PromptServer.instance.routes.get("/bat/pose/info")
    async def _bat_pose_info(request):
        entry = _cache_get(request.rel_url.query.get("token", ""))
        if entry is None:
            return web.json_response({"ok": False})
        ref = entry.get("batch")
        return web.json_response({
            "ok": True,
            "frames": int(entry["meta"].get("frames", 1)),
            "frame": int(entry["meta"].get("frame", 0)),
            "live_batch": bool(ref is not None and ref() is not None),
        })

    @server.PromptServer.instance.routes.post("/bat/pose/render")
    async def _bat_pose_render(request):
        """Redraw (or re-run, when the cached detections can't answer) the
        cached frame. POST {token, frame, ...params} -> PNG, or 409 when
        nothing is cached for the token. {"want": "source"} -> the source frame
        as a JPEG, for the viewer's wipe."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad json"}, status=400)
        entry = _cache_get(str(body.get("token", "")))
        if entry is None:
            return web.json_response(
                {"error": "no cached frame for this token; run the node once"}, status=409)
        p = params_from_request(body)
        try:
            frame_index = int(body.get("frame", entry["meta"].get("frame", 0)))
        except (TypeError, ValueError):
            frame_index = int(entry["meta"].get("frame", 0))
        loop = asyncio.get_running_loop()
        if body.get("want") == "source":
            u8, exact = await loop.run_in_executor(None, source_preview, entry, frame_index)
            buf = io.BytesIO()
            Image.fromarray(u8).save(buf, format="JPEG", quality=90)
            return web.Response(body=buf.getvalue(), content_type="image/jpeg",
                                headers={"Cache-Control": "no-store",
                                         "X-Bat-Pose": json.dumps({"exact": exact})})
        try:
            canvas, info = await loop.run_in_executor(None, render_preview, entry, p, frame_index)
        except PreviewBusy as exc:
            return web.json_response({"error": str(exc), "busy": True}, status=423)
        except Exception as exc:
            logger.warning("preview render failed: %s", exc, exc_info=True)
            return web.json_response({"error": str(exc)}, status=500)
        buf = io.BytesIO()
        Image.fromarray(canvas).save(buf, format="PNG", compress_level=1)
        return web.Response(body=buf.getvalue(), content_type="image/png",
                            headers={"Cache-Control": "no-store",
                                     "X-Bat-Pose": json.dumps(info)})

except ImportError as _exc:      # pragma: no cover - no ComfyUI server (tests)
    logger.debug("preview endpoints not registered (%s)", _exc)
except Exception as _exc:        # pragma: no cover
    logger.warning("could not register the preview endpoints: %s", _exc)
