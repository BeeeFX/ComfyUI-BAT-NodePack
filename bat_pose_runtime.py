"""
🦇 Pose's inference: the detector, the pose models, and their ONNX sessions.

Everything here works in *processing* pixels — the frame after it was scaled to
`resolution` on its short side — and returns plain numpy. Drawing and the JSON
are bat_pose.py's job.

Pipeline (top-down, the standard RTMPose recipe):

1. **YOLOX-L** finds people (COCO class 0) or animals (classes 14-23). Input is
   BGR uint8, no normalisation, letterboxed into the TOP-LEFT corner of a
   640x640 canvas padded with 114. The raw [1, 8400, 85] grid is decoded at
   strides 8/16/32; score = objectness x class (both already sigmoided). Boxes
   under 0.1 are dropped, then a class-agnostic NMS at IoU 0.45. The user's
   `confidence` is applied later (bat_pose.py), so the live preview can move it
   without re-running anything: with boxes sorted by score, a higher threshold
   only ever removes a tail.
2. Each box is grown x1.25, padded to the pose model's width/height ratio and
   affine-warped (no rotation) to the model's input size. Input is **RGB**,
   mean [123.675, 116.28, 103.53], std [58.395, 57.12, 57.375].
3. The SimCC heads are decoded by argmax over simcc_x / simcc_y divided by the
   split ratio 2.0; a point's score is the smaller of its two maxima. Points go
   back to the frame with ``kpt / input_wh * scale + center - scale / 2``.

The input size is read from each ONNX session and asserted against what the
model is documented to take — the ``pipeline.json`` inside the OpenMMLab zips
carries a stale size, so it is never consulted.

Sessions: CUDAExecutionProvider on ComfyUI's GPU when onnxruntime has it, else
the CPU (``BAT_POSE_ORT_DEVICE=cpu`` forces the CPU). They are cached per model
file. ORT sessions are not torch modules, so ComfyUI's ModelPatcher can't move
them like the pack's torch runtimes (SeC, SAM 3.1, Lines); instead
``comfy.model_management.free_memory`` is wrapped — the one function both
"Unload models" (via unload_all_models) and every model load's eviction go
through — and the sessions are dropped there: all of them on an unload-all, the
GPU ones whenever ComfyUI is short of VRAM on their device.
"""

import gc
import logging
import os
import threading
from collections import OrderedDict

import cv2
import numpy as np

from . import bat_pose_models as weights

logger = logging.getLogger("[Bat_Pose]")

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# Widget label -> what it runs. Order is the dropdown's order.
#
# `score_scale`: SimCC scores are raw logits, not probabilities, and RTMW's run
# about five times DWPose's (a clearly visible joint scores 3-7 where DWPose
# gives ~1; hidden hands 0.5-1.5 where DWPose gives 0.1-0.3). One `confidence`
# also thresholds the detector's 0-1 box scores, so RTMW's are brought onto
# DWPose's scale instead of asking for a per-model threshold. Measured on the
# README's train shot (tests/verify_pose.py's crop); an empirical factor.
MODELS = OrderedDict([
    ("DWPose-L",                {"key": "dwpose",         "kind": "wholebody", "input": (288, 384)}),
    ("RTMW-l*",                 {"key": "rtmw",           "kind": "wholebody", "input": (288, 384),
                                 "score_scale": 0.2}),
    ("Body only (RTMPose-x)",   {"key": "rtmpose",        "kind": "body",      "input": (288, 384)}),
    ("Animal (RTMPose AP-10K)", {"key": "rtmpose_animal", "kind": "animal",    "input": (256, 256)}),
])
DETECTOR = "yolox"
DET_SIZE = 640

PERSON_CLASSES = (0,)
ANIMAL_CLASSES = tuple(range(14, 24))   # bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

NMS_IOU = 0.45
SCORE_FLOOR = 0.1
BOX_PADDING = 1.25
SIMCC_SPLIT = 2.0
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def num_keypoints(kind):
    return {"wholebody": 133, "body": 17, "animal": 17}[kind]


# ---------------------------------------------------------------------------
# YOLOX
# ---------------------------------------------------------------------------

def letterbox(bgr, size=DET_SIZE):
    """(size, size, 3) uint8 canvas of 114 with the frame scaled into its
    top-left corner, and the scale used."""
    h, w = bgr.shape[:2]
    ratio = min(size / h, size / w)
    nh, nw = max(1, int(h * ratio)), max(1, int(w * ratio))
    out = np.full((size, size, 3), 114, np.uint8)
    out[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, ratio


def yolox_decode(raw, ratio, size=DET_SIZE, strides=(8, 16, 32)):
    """Raw YOLOX grid [1, N, 5 + C] (or [N, 5 + C]) -> (boxes xyxy in frame
    pixels (N, 4), class scores obj x cls (N, C))."""
    pred = np.asarray(raw, np.float32).reshape(-1, raw.shape[-1])
    grids, steps = [], []
    for s in strides:
        g = size // s
        yv, xv = np.mgrid[0:g, 0:g]
        grids.append(np.stack([xv.ravel(), yv.ravel()], 1))
        steps.append(np.full((g * g, 1), s, np.float32))
    grid = np.concatenate(grids).astype(np.float32)
    step = np.concatenate(steps)
    if grid.shape[0] != pred.shape[0]:
        raise ValueError(f"YOLOX grid has {pred.shape[0]} cells, expected {grid.shape[0]}")
    xy = (pred[:, :2] + grid) * step
    wh = np.exp(pred[:, 2:4]) * step
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / ratio
    scores = pred[:, 4:5] * pred[:, 5:]
    return boxes, scores


def nms(boxes, scores, iou=NMS_IOU):
    """Greedy non-maximum suppression; indices kept, best first."""
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.maximum(0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        union = areas[i] + areas[rest] - inter
        ov = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[ov <= iou]
    return np.asarray(keep, np.int64)


def select_boxes(boxes, class_scores, classes, floor=SCORE_FLOOR, iou=NMS_IOU,
                 limit=None, frame_hw=None):
    """Boxes of `classes` scoring >= floor after NMS, best first:
    (boxes (M, 4), scores (M,)). Class-agnostic NMS on the best of `classes`,
    so a dog also scored as a cat stays one animal. Boxes are clipped to the
    frame when its (h, w) is given."""
    sc = class_scores[:, list(classes)].max(axis=1)
    m = sc >= floor
    b, s = boxes[m], sc[m]
    if frame_hw is not None:
        h, w = frame_hw
        b = b.copy()
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        ok = (b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1)
        b, s = b[ok], s[ok]
    keep = nms(b, s, iou)
    if limit is not None:
        keep = keep[:max(0, int(limit))]
    return b[keep], s[keep]


# ---------------------------------------------------------------------------
# Top-down crops and SimCC
# ---------------------------------------------------------------------------

def box_center_scale(box, padding=BOX_PADDING):
    x1, y1, x2, y2 = [float(v) for v in box]
    return (np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32),
            np.array([(x2 - x1) * padding, (y2 - y1) * padding], np.float32))


def fix_aspect(scale, input_wh):
    """Grow the (w, h) box size to the model's width/height ratio."""
    w, h = float(scale[0]), float(scale[1])
    ar = input_wh[0] / input_wh[1]
    if w > h * ar:
        return np.array([w, w / ar], np.float32)
    return np.array([h * ar, h], np.float32)


def warp_matrix(center, scale, input_wh):
    """2x3 affine taking the (center, scale) box onto the model input."""
    k = input_wh[0] / float(scale[0])           # == input_h / scale_h after fix_aspect
    return np.array([[k, 0.0, input_wh[0] / 2.0 - center[0] * k],
                     [0.0, k, input_wh[1] / 2.0 - center[1] * k]], np.float32)


def crop(rgb, center, scale, input_wh):
    return cv2.warpAffine(rgb, warp_matrix(center, scale, input_wh),
                          (int(input_wh[0]), int(input_wh[1])), flags=cv2.INTER_LINEAR)


def to_input(crops_rgb):
    """List of (h, w, 3) uint8 RGB crops -> (N, 3, h, w) float32, normalised."""
    x = (np.stack(crops_rgb).astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def simcc_decode(simcc_x, simcc_y, split=SIMCC_SPLIT):
    """(N, K, Wx), (N, K, Wy) -> (locations in input pixels (N, K, 2), scores
    (N, K)); score = the smaller of the two maxima."""
    x = np.argmax(simcc_x, axis=2).astype(np.float32) / split
    y = np.argmax(simcc_y, axis=2).astype(np.float32) / split
    score = np.minimum(simcc_x.max(axis=2), simcc_y.max(axis=2))
    return np.stack([x, y], axis=2), score.astype(np.float32)


def to_frame(locs, input_wh, center, scale):
    """Model-input coordinates -> frame coordinates, for one crop."""
    return locs / np.asarray(input_wh, np.float32) * scale + center - scale / 2


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

_sessions = OrderedDict()        # (path, provider) -> session
_sessions_lock = threading.RLock()
_MAX_SESSIONS = 3                # the detector + two pose models
# Weights paths whose CUDA session failed to build. Without this every frame
# asked for the CUDA key, missed (the fallback is cached under the CPU key),
# failed again and built a new CPU session: ~300 builds and warnings on a
# 300-frame clip. Cleared by an unload of every model, so "Unload models"
# (after fixing the GPU, say) gives CUDA another try.
_cuda_failed = set()


def _comfy_mm():
    try:
        import comfy.model_management as mm
        return mm
    except Exception:
        return None


def _ort():
    try:
        import onnxruntime
        return onnxruntime
    except ImportError as e:
        raise RuntimeError(
            "🦇 Pose needs onnxruntime in the Python that runs ComfyUI: "
            "`python -m pip install onnxruntime-gpu` (NVIDIA) or `onnxruntime` (CPU).") from e


def _providers():
    """[(provider, options)] for a new session, best first."""
    ort = _ort()
    if os.environ.get("BAT_POSE_ORT_DEVICE", "").lower() == "cpu":
        return [("CPUExecutionProvider", {})]
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" not in avail:
        return [("CPUExecutionProvider", {})]
    device_id = 0
    mm = _comfy_mm()
    if mm is not None:
        try:
            dev = mm.get_torch_device()
            if getattr(dev, "type", "") != "cuda":
                return [("CPUExecutionProvider", {})]
            device_id = dev.index if dev.index is not None else 0
        except Exception:
            pass
    return [("CUDAExecutionProvider", {"device_id": int(device_id)}),
            ("CPUExecutionProvider", {})]


def session(key, auto_download=True):
    """The cached ORT session for a weights key, built on first use."""
    path = weights.ensure(key, auto_download)
    ort = _ort()
    provs = _providers()
    if provs[0][0] != "CPUExecutionProvider" and path in _cuda_failed:
        provs = [("CPUExecutionProvider", {})]
    ck = (path, provs[0][0])
    with _sessions_lock:
        s = _sessions.get(ck)
        if s is not None:
            _sessions.move_to_end(ck)
            return s
        opts = ort.SessionOptions()
        opts.log_severity_level = 3          # the exports carry unused initialisers
        try:
            s = ort.InferenceSession(path, sess_options=opts,
                                     providers=[p for p, _ in provs],
                                     provider_options=[o for _, o in provs])
        except Exception as e:
            if provs[0][0] == "CPUExecutionProvider":
                raise
            logger.warning("CUDA session for %s failed (%s); using the CPU until "
                           "ComfyUI unloads all models", path, e)
            _cuda_failed.add(path)
            ck = (path, "CPUExecutionProvider")
            s = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        _sessions[ck] = s
        while len(_sessions) > _MAX_SESSIONS:
            _sessions.popitem(last=False)
        return s


def release(gpu_only=False, reason=""):
    """Drop cached sessions (the GPU ones only, if asked). Returns how many."""
    with _sessions_lock:
        drop = [k for k in _sessions if not gpu_only or k[1] != "CPUExecutionProvider"]
        for k in drop:
            _sessions.pop(k, None)
        if not gpu_only:
            _cuda_failed.clear()
    if drop:
        logger.info("released %d ONNX session(s)%s", len(drop), f" ({reason})" if reason else "")
        gc.collect()
    return len(drop)


def _on_free_memory(mm, args, kwargs):
    memory_required = args[0] if args else kwargs.get("memory_required", 0)
    device = args[1] if len(args) > 1 else kwargs.get("device")
    if memory_required is not None and float(memory_required) >= 1e29:
        release(reason="ComfyUI unloaded all models")
        return
    with _sessions_lock:
        on_gpu = any(k[1] != "CPUExecutionProvider" for k in _sessions)
    if not on_gpu or device is None or getattr(device, "type", "") != "cuda":
        return
    if mm.get_free_memory(device) < float(memory_required):
        release(gpu_only=True, reason="ComfyUI needs the VRAM")


def install_unload_hook(mm=None):
    """Wrap comfy.model_management.free_memory (once) so ComfyUI's unloads
    reach our sessions. Arguments are forwarded untouched."""
    mm = mm or _comfy_mm()
    if mm is None or not hasattr(mm, "free_memory"):
        return False
    orig = mm.free_memory
    if getattr(orig, "_bat_pose_hook", False):
        return True

    def free_memory(*args, **kwargs):
        try:
            _on_free_memory(mm, args, kwargs)
        except Exception as e:      # never get in the way of ComfyUI's own unload
            logger.debug("pose session release failed: %s", e)
        return orig(*args, **kwargs)

    free_memory._bat_pose_hook = True
    free_memory.__wrapped__ = orig
    mm.free_memory = free_memory
    return True


def input_wh(sess, model_label):
    """The (w, h) the session takes, asserted against the documented size."""
    shape = sess.get_inputs()[0].shape
    got = (int(shape[3]), int(shape[2]))
    want = MODELS[model_label]["input"]
    if got != want:
        raise RuntimeError(f"🦇 Pose: {model_label} takes {got[0]}x{got[1]} input, "
                           f"expected {want[0]}x{want[1]} — wrong weights file?")
    return got


# ---------------------------------------------------------------------------
# One frame
# ---------------------------------------------------------------------------

def detect(rgb, classes, auto_download=True, limit=None, floor=SCORE_FLOOR):
    """Boxes (M, 4) and scores (M,) of `classes` in an RGB uint8 frame."""
    sess = session(DETECTOR, auto_download)
    shape = sess.get_inputs()[0].shape
    if (int(shape[2]), int(shape[3])) != (DET_SIZE, DET_SIZE):
        raise RuntimeError(f"🦇 Pose: the detector takes {shape}, expected 640x640")
    img, ratio = letterbox(np.ascontiguousarray(rgb[:, :, ::-1]))
    x = img.transpose(2, 0, 1)[None].astype(np.float32)
    raw = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    boxes, scores = yolox_decode(raw, ratio)
    return select_boxes(boxes, scores, classes, floor=floor, limit=limit,
                        frame_hw=rgb.shape[:2])


def estimate(rgb, model_label, boxes, auto_download=True, padding=BOX_PADDING):
    """Keypoints (M, K, 2) in frame pixels and scores (M, K) for each box."""
    info = MODELS[model_label]
    k = num_keypoints(info["kind"])
    if len(boxes) == 0:
        return np.zeros((0, k, 2), np.float32), np.zeros((0, k), np.float32)
    sess = session(info["key"], auto_download)
    wh = input_wh(sess, model_label)
    crops, cs = [], []
    for b in boxes:
        c, s = box_center_scale(b, padding)
        s = fix_aspect(s, wh)
        crops.append(crop(rgb, c, s, wh))
        cs.append((c, s))
    sx, sy = sess.run(None, {sess.get_inputs()[0].name: to_input(crops)})[:2]
    locs, scores = simcc_decode(sx, sy)
    scores = scores * float(info.get("score_scale", 1.0))
    if locs.shape[1] != k:
        raise RuntimeError(f"🦇 Pose: {model_label} returned {locs.shape[1]} points, expected {k}")
    pts = np.stack([to_frame(locs[i], wh, c, s) for i, (c, s) in enumerate(cs)])
    return pts.astype(np.float32), scores


def analyse(rgb, model_label, max_people=10, auto_download=True, floor=SCORE_FLOOR):
    """Everything the drawing needs for one processing-size RGB uint8 frame.

    {"kind", "hw": (h, w), "people": [{"box", "score", "kpts" (K, 2), "scores" (K,)}],
     "whole": the same for the whole-frame attempt (animals only) or None}.
    People are best-first and every box >= `floor` is kept (up to max_people),
    so the confidence threshold can be applied afterwards.
    """
    info = MODELS[model_label]
    h, w = rgb.shape[:2]
    classes = ANIMAL_CLASSES if info["kind"] == "animal" else PERSON_CLASSES
    boxes, scores = detect(rgb, classes, auto_download, limit=max_people, floor=floor)
    run_boxes = list(boxes)
    if info["kind"] == "animal":
        # The whole frame too, always: when nothing is detected at the chosen
        # confidence the node falls back to it, and having it cached lets the
        # preview move the threshold without running anything.
        run_boxes.append(np.array([0, 0, w, h], np.float32))
    pts, sc = estimate(rgb, model_label, np.asarray(run_boxes, np.float32).reshape(-1, 4),
                       auto_download, padding=BOX_PADDING)
    people = [{"box": boxes[i].tolist(), "score": float(scores[i]),
               "kpts": pts[i], "scores": sc[i]} for i in range(len(boxes))]
    whole = None
    if info["kind"] == "animal":
        whole = {"box": [0.0, 0.0, float(w), float(h)], "score": 0.0,
                 "kpts": pts[-1], "scores": sc[-1]}
    return {"kind": info["kind"], "model": model_label, "hw": (h, w),
            "max_people": int(max_people), "people": people, "whole": whole}
